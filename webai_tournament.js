#!/usr/bin/env node
// 网页六档 AI + 全部 ≤5 固定循环 的循环赛 / Elo 排名。
//
// 引擎与 AI 直接取自 docs/意识迷途-可玩版.html（同一份代码），
// 因此在 Node 里跑的就是网页里的“新手/简单/中等/困难/愚者/纳什”。
//
// 用法：
//   node webai_tournament.js --selftest
//   node webai_tournament.js --workers 8 --samples 1 --out logs/xxx.json

const fs = require('fs');
const path = require('path');
const os = require('os');
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');

const HTML_PATH = path.join(__dirname, 'docs', '意识迷途-可玩版.html');
const HTML = fs.readFileSync(HTML_PATH, 'utf8');
const LINES = HTML.split('\n');

// 按标记切出“引擎 + AI”（UI 之前）与 v9 推理段，避免行号随页面改动失效
const CORE_START = HTML.indexOf('const COLORS');
const CORE_END = HTML.indexOf('// ===== UI =====');
const V9_START = HTML.indexOf('let V9_WEIGHTS = null;');
const V9_END = HTML.indexOf('const AI_DESC = {');
if ([CORE_START, CORE_END, V9_START, V9_END].some(x => x < 0)) {
  throw new Error('页面结构已变：找不到引擎/AI 标记（COLORS / UI / V9_WEIGHTS / AI_DESC）');
}
let CORE_SRC = HTML.slice(CORE_START, CORE_END);
// 只把 cloneState 换成等价的浅拷贝（log/cfg/book 在搜索中不会被读或写），
// 决策完全一致，但 4/5 层搜索快 3–4 倍。
const CLONE_ORIG = 'function cloneState(state){\n  return JSON.parse(JSON.stringify(state));\n}';
if (!CORE_SRC.includes(CLONE_ORIG)) throw new Error('cloneState 未找到，网页结构可能已变');
CORE_SRC = CORE_SRC.replace(CLONE_ORIG, `function cloneState(state){
  return {
    A: {hp:state.A.hp, atk:state.A.atk, dfn:state.A.dfn, cre:state.A.cre, queue:state.A.queue.slice()},
    B: {hp:state.B.hp, atk:state.B.atk, dfn:state.B.dfn, cre:state.B.cre, queue:state.B.queue.slice()},
    round: state.round, over: state.over, winner: state.winner,
    log: state.log, book: state.book, cfg: state.cfg
  };
}`);
const V9_SRC = HTML.slice(V9_START, V9_END);
const B64 = (HTML.match(/<script id="v9-weights"[^>]*>([\s\S]*?)<\/script>/) || [])[1] || '';

function buildEngine() {
  const docStub = {
    getElementById(id) {
      if (id === 'v9-weights') return { textContent: B64 };
      return null;
    },
  };
  const factory = new Function(
    'document',
    CORE_SRC + '\n' + V9_SRC + '\n' +
    'return {COLORS, COLOR_NAME, makeState, cloneState, simulateRound, applyRound, ' +
    'endCheck, evaluate, outputs, aiChoose, bookChoose, ruleChoose, expectiChoose, ' +
    'nashEnsembleChoose, nashChoose, nashValue, nashMatrix, nashChoose, getV9};'
  );
  return factory(docStub);
}

// ---------- 参赛者 ----------

const WEB_AI = [
  { id: 'web:strong',   label: '新手 · 基础预判（4 层）',   level: 'strong' },
  { id: 'web:rules',    label: '简单 · 规则打法（4 规则 combo）', level: 'rules' },
  { id: 'web:adaptive', label: '中等 · 自适应（4/5 层+开局书）', level: 'adaptive' },
  { id: 'web:v9',       label: '困难 · 识途（v9avg）',      level: 'v9' },
  { id: 'web:fool',     label: '愚者 · 三蓝（B-seed）',      level: 'fool' },
  { id: 'web:nash',     label: '纳什 · 均衡（3/4/5 集成）',  level: 'nash' },
];

function allCycles(maxLen = 5) {
  const out = [];
  const colors = ['R', 'G', 'B'];
  for (let len = 1; len <= maxLen; len++) {
    const total = Math.pow(3, len);
    for (let n = 0; n < total; n++) {
      let x = n, s = '';
      for (let i = 0; i < len; i++) { s += colors[x % 3]; x = (x / 3) | 0; }
      out.push(s);
    }
  }
  return out;
}

function minimalPeriod(s) {
  for (let p = 1; p <= s.length; p++) {
    if (s.length % p) continue;
    let ok = true;
    for (let i = 0; i < s.length; i++) if (s[i] !== s[i % p]) { ok = false; break; }
    if (ok) return s.slice(0, p);
  }
  return s;
}

// ---------- 策略 ----------

function cyclePolicy(cycle) {
  return { act: (st) => cycle[(st.round - 1) % cycle.length] };
}

// 网页 AI 只会算“自己坐 B”；坐 A 时用镜像局面喂给它。
function webPolicy(E, level) {
  let book = null;
  function mirrored(real) {
    const m = {
      A: real.B, B: real.A, round: real.round, over: real.over,
      winner: real.winner === 'A' ? 'B' : real.winner === 'B' ? 'A' : real.winner,
      log: real.log.map(l => ({
        round: l.round,
        actions: { A: l.actions.B, B: l.actions.A },
        hpBefore: { A: l.hpBefore.B, B: l.hpBefore.A },
        hpAfter: { A: l.hpAfter.B, B: l.hpAfter.A },
        dmg: { A: l.dmg.B, B: l.dmg.A },
        pops: l.pops.map(p => ({ ...p, side: p.side === 'A' ? 'B' : 'A' })),
        over: l.over,
        winner: l.winner === 'A' ? 'B' : l.winner === 'B' ? 'A' : l.winner,
      })),
      book,
      cfg: real.cfg,
    };
    return m;
  }
  return {
    actB: (st) => {
      st.book = book;
      const mv = E.aiChoose(st, level);
      book = st.book;
      return mv;
    },
    actA: (st) => {
      const ms = mirrored(st);
      ms.book = book;
      const mv = E.aiChoose(ms, level);
      book = ms.book;
      return mv;
    },
  };
}

// ---------- 对局 ----------

// 搜索型 AI 会 cloneState(含 log)；log 只被自适应开局库读取（action 序列 + 长度）。
// 这里只保留 action/回合，决策完全一致，但 clone 成本从数十 KB 降到几十字节。
const ZERO_HP = { A: 0, B: 0 };
function slimLog(log) {
  return {
    round: log.round,
    actions: { A: log.actions.A, B: log.actions.B },
    hpBefore: ZERO_HP,
    hpAfter: ZERO_HP,
    dmg: ZERO_HP,
    pops: [],
    over: log.over,
    winner: log.winner,
  };
}

// seat: 'B' = 网页 AI 坐 B（对手坐 A）；'A' = 网页 AI 坐 A（对手坐 B）
function playGame(E, aiLevel, opponentCycle, aiSeat, addMed = true) {
  const st = E.makeState(addMed);
  const cyc = cyclePolicy(opponentCycle);
  const ai = webPolicy(E, aiLevel);
  let guard = 0;
  while (!st.over && guard++ < 500) {
    let a, b;
    if (aiSeat === 'B') {
      a = cyc.act(st);
      b = ai.actB(st);
    } else {
      a = ai.actA(st);
      b = cyc.act(st);
    }
    st.log.unshift(slimLog(E.applyRound(st, a, b)));
  }
  const w = st.winner;
  if (w === 'draw') return 0.5;
  return w === aiSeat ? 1 : 0;
}

function playCycleGame(E, cA, cB, addMed = true) {
  const st = E.makeState(addMed);
  const pa = cyclePolicy(cA), pb = cyclePolicy(cB);
  let guard = 0;
  while (!st.over && guard++ < 500) {
    st.log.unshift(slimLog(E.applyRound(st, pa.act(st), pb.act(st))));
  }
  if (st.winner === 'draw') return 0.5;
  return st.winner === 'A' ? 1 : 0;
}

// 两个网页 AI 互相对局：lvA 坐 A（镜像喂给 aiChoose），lvB 坐 B。
function playAIGame(E, lvA, lvB, addMed = true) {
  const st = E.makeState(addMed);
  const pa = webPolicy(E, lvA), pb = webPolicy(E, lvB);
  let guard = 0;
  while (!st.over && guard++ < 500) {
    const a = pa.actA(st);
    const b = pb.actB(st);
    st.log.unshift(slimLog(E.applyRound(st, a, b)));
  }
  return st.winner; // 'A' = lvA 胜
}

// ---------- worker ----------

function eloFromScores(ids, score, games, opts = {}) {
  const n = ids.length;
  const iters = opts.iters || 4000;
  // Bradley-Terry（平局 = 两方各 0.5 胜），MM/Zermelo 迭代 + Gamma(1.5,1.5) 先验防止 0/全胜发散
  let s = new Float64Array(n).fill(1);
  const wins = new Float64Array(n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) wins[i] += score[i * n + j];
  for (let it = 0; it < iters; it++) {
    const next = new Float64Array(n);
    let maxDelta = 0, sum = 0;
    for (let i = 0; i < n; i++) {
      let denom = 1.0; // 先验项
      for (let j = 0; j < n; j++) {
        const g = games[i * n + j];
        if (!g) continue;
        denom += g / (s[i] + s[j]);
      }
      next[i] = (wins[i] + 0.5) / denom;
      sum += next[i];
    }
    for (let i = 0; i < n; i++) {
      next[i] = next[i] / sum * n;
      maxDelta = Math.max(maxDelta, Math.abs(Math.log(next[i]) - Math.log(s[i])));
    }
    s = next;
    if (maxDelta < 1e-10) break;
  }
  let mean = 0;
  for (let i = 0; i < n; i++) mean += Math.log(s[i]);
  mean /= n;
  const scale = 400 / Math.LN10;
  return ids.map((id, i) => ({ id, theta: Math.log(s[i]) - mean, elo: 1500 + scale * (Math.log(s[i]) - mean), i }));
}

if (!isMainThread) {
  const { mode, cycles, aiLevels, samples, cyclesMaxLen, addMed = true } = workerData;
  const E = buildEngine();
  if (mode === 'selftest') {
    const checks = [];
    const cases = [
      { lv: 'v9', cyc: 'RRGRG', want: 'loss' },
      { lv: 'v9', cyc: 'BRBGG', want: 'loss' },
      { lv: 'v9', cyc: 'BG', want: 'win' },
      { lv: 'v9', cyc: 'GGBB', want: 'win' },
      { lv: 'adaptive', cyc: 'GGBB', want: 'win' },
      { lv: 'adaptive', cyc: 'GGRR', want: 'win' },
      { lv: 'rules', cyc: 'RRRRR', want: 'win' },
      { lv: 'fool', cyc: 'RGRGR', want: 'win' },
    ];
    for (const c of cases) {
      const s1 = playGame(E, c.lv, c.cyc, 'B');
      const s2 = playGame(E, c.lv, c.cyc, 'A');
      checks.push({ ...c, seatB: s1, seatA: s2 });
    }
    // 循环 vs 循环自检
    const cycChecks = [];
    for (const [a, b] of [['GGRR', 'GGBB'], ['B', 'R'], ['BG', 'RB']]) {
      cycChecks.push({ a, b, s1: playCycleGame(E, a, b), s2: playCycleGame(E, b, a) });
    }
    parentPort.postMessage({ mode: 'selftest', checks, cycChecks });
    return;
  }
  if (mode === 'aiJobs') {
    const out = [];
    for (const job of workerData.jobs) {
      const { aiIndex, cycIndex } = job;
      const lv = aiLevels[aiIndex];
      const cyc = cycles[cycIndex];
      let wB = 0, wA = 0, d = 0, n = samples;
      for (let k = 0; k < n; k++) {
        const sb = playGame(E, lv.level, cyc, 'B', addMed);
        const sa = playGame(E, lv.level, cyc, 'A', addMed);
        wB += sb === 1 ? 1 : 0;
        wA += sa === 1 ? 1 : 0;
        d += (sb === 0.5 ? 1 : 0) + (sa === 0.5 ? 1 : 0);
      }
      out.push({ aiIndex, cycIndex, wB, wA, draws: d, games: 2 * n });
    }
    parentPort.postMessage({ mode: 'aiJobs', rows: out });
    return;
  }
  if (mode === 'aiVsAi') {
    const out = [];
    for (const job of workerData.jobs) {
      const { i, j } = job;
      let wins = 0, draws = 0, games = 0;
      for (let k = 0; k < samples; k++) {
        let w = playAIGame(E, aiLevels[i].level, aiLevels[j].level, addMed); // i 坐 A
        wins += w === 'A' ? 1 : 0; draws += w === 'draw' ? 1 : 0; games++;
        w = playAIGame(E, aiLevels[j].level, aiLevels[i].level, addMed);      // i 坐 B
        wins += w === 'B' ? 1 : 0; draws += w === 'draw' ? 1 : 0; games++;
      }
      out.push({ i, j, wins, draws, games });
    }
    parentPort.postMessage({ mode: 'aiVsAi', rows: out });
    return;
  }
  if (mode === 'cycleJobs') {
    const out = [];
    for (const job of workerData.jobs) {
      const { i, j } = job;
      const s = playCycleGame(E, cycles[i], cycles[j], addMed); // i 坐 A
      out.push({ i, j, s });
    }
    parentPort.postMessage({ mode: 'cycleJobs', rows: out });
    return;
  }
  return;
}

// ---------- main ----------

function runPool(workerMode, jobs, chunks, extra) {
  return new Promise((resolve, reject) => {
    const per = Math.ceil(jobs.length / chunks);
    let done = 0;
    const rows = [];
    for (let c = 0; c < chunks; c++) {
      const slice = jobs.slice(c * per, (c + 1) * per);
      if (!slice.length) { done++; continue; }
      const w = new Worker(__filename, {
        workerData: { mode: workerMode, ...extra, jobs: slice },
      });
      w.on('message', (m) => {
        rows.push(...m.rows);
        if (++done === chunks) resolve(rows);
      });
      w.on('error', reject);
    }
    if (done === chunks) resolve(rows);
  });
}


// 取当前 Elo 榜前 N，在同一小组内跑两套规则（add_med 开/关）的两两循环赛。
// 只有规则不同、对手集合完全相同，所以可以直接比较名次与得分率的变化。
async function runTopCompare(args, getArg) {
  const basePath = getArg('--base', path.join(__dirname, 'logs', 'webai_round_robin_elo_2026-12-16.json'));
  const base = JSON.parse(fs.readFileSync(basePath, 'utf8'));
  const N = Number(getArg('--top', 42));
  const workers = Number(getArg('--workers', Math.min(8, os.cpus().length)));
  const samples = Number(getArg('--samples', 3));
  const outPath = getArg('--out', path.join(__dirname, 'logs', 'webai_top42_compare_2026-12-16.json'));

  const top = base.ranking.slice(0, N).map(r => r.id);
  const cycles = top.filter(x => x.startsWith('cyc:')).map(x => x.slice(4));
  const aiLevels = top.filter(x => x.startsWith('web:')).map(x => WEB_AI.find(a => 'web:' + a.level === x));
  const ids = [...cycles.map(c => 'cyc:' + c), ...aiLevels.map(a => 'web:' + a.level)];
  const n = ids.length;
  const nCyc = cycles.length;
  console.log(`对比池 ${n} 人：循环 ${nCyc} + AI ${aiLevels.length}（取自 ${basePath} 前 ${N}）`);

  const cycleJobs = [];
  for (let i = 0; i < nCyc; i++) for (let j = i + 1; j < nCyc; j++) cycleJobs.push({ i, j });
  const aiJobs = [];
  for (let a = 0; a < aiLevels.length; a++) for (let c = 0; c < nCyc; c++) aiJobs.push({ aiIndex: a, cycIndex: c });
  const aiPairJobs = [];
  for (let a = 0; a < aiLevels.length; a++) for (let b = a + 1; b < aiLevels.length; b++) aiPairJobs.push({ i: a, j: b });

  const runs = {};
  for (const addMed of [true, false]) {
    const score = new Float64Array(n * n);
    const games = new Float64Array(n * n);
    const t0 = Date.now();
    const r1 = await runPool('cycleJobs', cycleJobs, workers, { cycles, aiLevels, samples, addMed });
    for (const r of r1) {
      score[r.i * n + r.j] += r.s;
      score[r.j * n + r.i] += 1 - r.s;
      games[r.i * n + r.j] += 1;
      games[r.j * n + r.i] += 1;
    }
    const r2 = await runPool('aiJobs', aiJobs, workers, { cycles, aiLevels, samples, addMed });
    for (const r of r2) {
      const i = nCyc + r.aiIndex;
      const j = r.cycIndex;
      const sAI = (r.wB + r.wA + 0.5 * r.draws) / r.games;
      score[i * n + j] += sAI * r.games;
      score[j * n + i] += (1 - sAI) * r.games;
      games[i * n + j] += r.games;
      games[j * n + i] += r.games;
    }
    const r3 = await runPool('aiVsAi', aiPairJobs, Math.min(workers, aiPairJobs.length), { cycles, aiLevels, samples, addMed });
    for (const r of r3) {
      const a = nCyc + r.i;
      const b = nCyc + r.j;
      const sA = (r.wins + 0.5 * r.draws) / r.games;
      score[a * n + b] += sA * r.games;
      score[b * n + a] += (1 - sA) * r.games;
      games[a * n + b] += r.games;
      games[b * n + a] += r.games;
    }
    const rated = eloFromScores(ids, score, games).sort((a, b) => b.elo - a.elo);
    const rows = rated.map((r, k) => {
      let sc = 0, g = 0;
      for (let j = 0; j < n; j++) { sc += score[r.i * n + j]; g += games[r.i * n + j]; }
      return { id: r.id, rank: k + 1, elo: Math.round(r.elo), rate: g ? +(sc / g).toFixed(4) : null };
    });
    runs[addMed ? 'addMed' : 'noAddMed'] = rows;
    console.log(`  addMed=${addMed} 完成 ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  }

  const byId = v => new Map(runs[v].map(r => [r.id, r]));
  const A = byId('addMed'), B = byId('noAddMed');
  const labelOf = id => id.startsWith('web:')
    ? WEB_AI.find(a => 'web:' + a.level === id).label
    : id.slice(4);
  const compare = ids.map(id => {
    const a = A.get(id), b = B.get(id);
    return {
      id,
      label: labelOf(id),
      kind: id.startsWith('web:') ? 'ai' : 'cyc',
      addMed: { rank: a.rank, elo: a.elo, rate: a.rate },
      noAddMed: { rank: b.rank, elo: b.elo, rate: b.rate },
      rankDelta: a.rank - b.rank,
      rateDelta: +(b.rate - a.rate).toFixed(4),
    };
  }).sort((x, y) => x.noAddMed.rank - y.noAddMed.rank);

  fs.writeFileSync(outPath, JSON.stringify({
    date: new Date().toISOString().slice(0, 10),
    pool: { n, source: basePath, topN: N, cycles: nCyc, ai: aiLevels.map(a => a.level), samplesPerSeat: samples },
    note: 'v9Choose 的输入不含 cfg.addMed，取消三异色后它仍是 add_med 训练出的同一策略；其余五个 AI 会读取 state.cfg.addMed。',
    runs,
    compare,
  }, null, 2));

  const pct = x => (x.rate * 100).toFixed(1) + '%';
  console.log('\n=== 六个 AI ===');
  console.log('名次(叠加→取消)  Δ   得分率(叠加→取消)  档位');
  for (const r of compare.filter(x => x.kind === 'ai')) {
    console.log(
      `${String(r.addMed.rank).padStart(2)} → ${String(r.noAddMed.rank).padStart(2)}   ` +
      `${String(r.rankDelta >= 0 ? '+' + r.rankDelta : r.rankDelta).padStart(3)}   ` +
      `${pct(r.addMed)} → ${pct(r.noAddMed)}   ${r.label}`
    );
  }
  console.log('\n=== 名次上升最多 ===');
  for (const r of [...compare].sort((x, y) => y.rankDelta - x.rankDelta).slice(0, 8)) {
    console.log(`+${r.rankDelta}  ${String(r.addMed.rank).padStart(2)} → ${String(r.noAddMed.rank).padStart(2)}  ${r.label}  ${pct(r.addMed)}→${pct(r.noAddMed)}`);
  }
  console.log('\n=== 名次下降最多 ===');
  for (const r of [...compare].sort((x, y) => x.rankDelta - y.rankDelta).slice(0, 8)) {
    console.log(`${r.rankDelta}  ${String(r.addMed.rank).padStart(2)} → ${String(r.noAddMed.rank).padStart(2)}  ${r.label}  ${pct(r.addMed)}→${pct(r.noAddMed)}`);
  }
  console.log('\n写入 ' + outPath);
}

async function main() {
  const args = process.argv.slice(2);
  const getArg = (k, dflt) => {
    const i = args.indexOf(k);
    return i >= 0 ? args[i + 1] : dflt;
  };
  const selftest = args.includes('--selftest');
  const workers = Number(getArg('--workers', Math.min(8, os.cpus().length)));
  const samples = Number(getArg('--samples', 1));
  const outPath = getArg('--out', path.join(__dirname, 'logs', 'webai_round_robin_elo.json'));
  const maxLen = Number(getArg('--max-len', 5));

  if (args.includes('--top42-compare')) {
    await runTopCompare(args, getArg);
    return;
  }
  if (args.includes('--validate')) {
    const E = buildEngine();
    const cycles = allCycles(maxLen).map(minimalPeriod).filter((v, i, a) => a.indexOf(v) === i);
    const bad = [];
    for (const c of cycles) {
      const b = playGame(E, 'v9', c, 'B');
      const a = playGame(E, 'v9', c, 'A');
      if (b !== 1 || a !== 1) bad.push({ cycle: c, seatB: b, seatA: a });
    }
    console.log(`v9 vs ${cycles.length} 循环：全胜 ${cycles.length - bad.length}，非全胜 ${bad.length}`);
    console.log(JSON.stringify(bad));
    return;
  }
  if (selftest) {
    const results = await new Promise((res, rej) => {
      const w = new Worker(__filename, {
        workerData: { mode: 'selftest', cycles: [], aiLevels: WEB_AI, samples: 1, cyclesMaxLen: maxLen },
      });
      w.on('message', res);
      w.on('error', rej);
    });
    console.log(JSON.stringify(results, null, 2));
    return;
  }

  // 参赛者：345 个最短周期循环 + 6 个网页 AI
  const all = allCycles(maxLen);
  let canon = [];
  const seen = new Set();
  for (const s of all) {
    const p = minimalPeriod(s);
    if (seen.has(p)) continue;
    seen.add(p);
    canon.push(p);
  }
  canon.sort((a, b) => (a.length - b.length) || a.localeCompare(b));
  if (args.includes('--smoke')) canon = canon.slice(0, 4); // 冒烟测试：只取 4 个循环

  const ids = [...canon.map(c => 'cyc:' + c), ...WEB_AI.map(a => 'web:' + a.level)];
  const n = ids.length;
  console.log(`参赛者 ${n}：循环 ${canon.length}（363 字符串去重后）+ 网页 AI ${WEB_AI.length}；样本 ${samples}`);

  const score = new Float64Array(n * n);
  const games = new Float64Array(n * n);

  // 1) 循环 vs 循环（每个配对两座位）
  const cycleJobs = [];
  for (let i = 0; i < canon.length; i++)
    for (let j = i + 1; j < canon.length; j++) cycleJobs.push({ i, j });
  console.log(`循环配对 ${cycleJobs.length}（${cycleJobs.length * 2} 局）…`);
  const t0 = Date.now();
  const cycleRows = await runPool('cycleJobs', cycleJobs, workers, { cycles: canon, aiLevels: WEB_AI, samples });
  for (const r of cycleRows) {
    score[r.i * n + r.j] += r.s;
    score[r.j * n + r.i] += 1 - r.s;
    games[r.i * n + r.j] += 1;
    games[r.j * n + r.i] += 1;
  }
  console.log(`  完成 ${((Date.now() - t0) / 1000).toFixed(1)}s`);

  // 2) 网页 AI vs 全部循环（每个配对两座位 × samples）
  const aiJobs = [];
  for (let a = 0; a < WEB_AI.length; a++)
    for (let c = 0; c < canon.length; c++) aiJobs.push({ aiIndex: a, cycIndex: c });
  console.log(`AI×循环配对 ${aiJobs.length}（${aiJobs.length * 2 * samples} 局）…`);
  const t1 = Date.now();
  const aiRows = await runPool('aiJobs', aiJobs, Math.max(1, Math.min(workers, 12)), {
    cycles: canon, aiLevels: WEB_AI, samples,
  });
  for (const r of aiRows) {
    const i = canon.length + r.aiIndex; // AI 行
    const j = r.cycIndex;               // 循环行
    const sAI = (r.wB + r.wA + 0.5 * r.draws) / r.games;
    score[i * n + j] += sAI * r.games;
    score[j * n + i] += (1 - sAI) * r.games;
    games[i * n + j] += r.games;
    games[j * n + i] += r.games;
  }
  console.log(`  完成 ${((Date.now() - t1) / 1000).toFixed(1)}s`);

  // 3) 网页 AI 之间（每个配对两座位 × samples）
  const aiPairs = [];
  for (let i = 0; i < WEB_AI.length; i++)
    for (let j = i + 1; j < WEB_AI.length; j++) aiPairs.push({ i, j });
  console.log(`AI×AI 配对 ${aiPairs.length}（${aiPairs.length * 2 * samples} 局）…`);
  const t2 = Date.now();
  const aiAiRows = await runPool('aiVsAi', aiPairs, Math.min(workers, aiPairs.length), {
    cycles: canon, aiLevels: WEB_AI, samples,
  });
  for (const r of aiAiRows) {
    const a = canon.length + r.i;
    const b = canon.length + r.j;
    const sA = (r.wins + 0.5 * r.draws) / r.games;
    score[a * n + b] += sA * r.games;
    score[b * n + a] += (1 - sA) * r.games;
    games[a * n + b] += r.games;
    games[b * n + a] += r.games;
  }
  console.log(`  完成 ${((Date.now() - t2) / 1000).toFixed(1)}s`);

  // 3) Elo
  const rated = eloFromScores(ids, score, games).sort((a, b) => b.elo - a.elo);
  const label = new Map();
  for (const a of WEB_AI) label.set('web:' + a.level, a.label);
  for (const c of canon) label.set('cyc:' + c, c);

  const ranking = rated.map((r, k) => ({
    rank: k + 1,
    id: r.id,
    label: label.get(r.id),
    elo: Math.round(r.elo),
    winRate: (() => {
      let s = 0, g = 0;
      for (let j = 0; j < n; j++) { s += score[r.i * n + j]; g += games[r.i * n + j]; }
      return g ? +(s / g).toFixed(4) : null;
    })(),
  }));

  const payload = {
    date: new Date().toISOString().slice(0, 10),
    config: {
      engine: 'docs/意识迷途-可玩版.html（同一份 JS 引擎与 AI）',
      rules: 'v3.4 + add_med 默认',
      entrants: n,
      cycles: canon.length,
      cyclesFrom: `${all.length} 个长度 ≤${maxLen} 字符串，按最短周期去重`,
      webAI: WEB_AI,
      samplesPerSeat: samples,
      pairing: '每个配对双座位各 1 局；平局记 0.5',
      eloModel: 'Bradley-Terry（平局记 0.5，MM 迭代 + Gamma 先验），1500 为中心，400/ln10 缩放',
      workers,
    },
    ranking,
    // 原始对战矩阵（行 = ids 顺序）：便于离线重算 Elo 或做其它排名
    matrix: {
      ids,
      games: Array.from(games),
      score: Array.from(score),
    },
  };
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));

  // 控制台摘要
  const show = (k) => `${String(k.rank).padStart(3)}  ${String(k.elo).padStart(5)}  ${k.winRate == null ? '  —  ' : (k.winRate * 100).toFixed(1).padStart(5) + '%'}  ${k.label}`;
  console.log('\n=== 前 25 ===');
  console.log('rank   elo  总胜率  参赛者');
  for (const r of ranking.slice(0, 25)) console.log(show(r));
  console.log('\n=== 六档网页 AI ===');
  for (const r of ranking.filter(x => x.id.startsWith('web:'))) console.log(show(r));
  console.log('\n=== 后 8 ===');
  for (const r of ranking.slice(-8)) console.log(show(r));
  console.log('\n完整排名写入 ' + outPath);
}

main().catch(err => { console.error(err); process.exit(1); });
