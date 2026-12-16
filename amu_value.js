#!/usr/bin/env node
// 第 1 步（价值头）：αμ 自对弈生成价值数据 + 用训练好的价值网络重跑 363 审计。
//
// 生成数据：
//   node amu_value.js --mode gen --games 625 --seed 1 --out logs/amu_value_data_1.jsonl
// 审计（v9 叶子基线 / 新价值叶子）：
//   node amu_value.js --mode audit --depth 3 --out logs/amu_d3_v9leaf.json
//   node amu_value.js --mode audit --depth 3 --value amu_value_v1.json --out logs/amu_d3_netleaf.json
//
// 观测：49 维（与 v9 相同）+ addMed + stale/20 = 51 维。

const fs = require('fs');
const path = require('path');

const HTML = fs.readFileSync(path.join(__dirname, 'docs', '意识迷途-可玩版.html'), 'utf8');
const CORE_START = HTML.indexOf('const COLORS'), CORE_END = HTML.indexOf('// ===== UI =====');
const V9_START = HTML.indexOf('let V9_WEIGHTS = null;'), V9_END = HTML.indexOf('const AI_DESC = {');
if ([CORE_START, CORE_END, V9_START, V9_END].some(x => x < 0)) throw new Error('页面结构已变');
const B64 = (HTML.match(/<script id="v9-weights"[^>]*>([\s\S]*?)<\/script>/) || [])[1] || '';
const E = new Function('document', HTML.slice(CORE_START, CORE_END) + '\n' + HTML.slice(V9_START, V9_END) +
  '\nreturn {COLORS, makeState, simulateRound, applyRound, solveNash3, getV9, aiChoose};')(
  { getElementById: id => (id === 'v9-weights' ? { textContent: B64 } : null) }
);
const COLORS = E.COLORS, IDX = { R: 0, G: 1, B: 2 }, EMPTY_LOG = [];

// ---------- v9（49 维） ----------
const V9 = E.getV9();
const O49 = new Float32Array(49), H1 = new Float32Array(128), H2 = new Float32Array(128), Q = new Float32Array(3);
function encode49(agent, opp, rd) {
  O49.fill(0);
  O49[0] = agent.hp / 20; O49[1] = agent.atk / 10; O49[2] = agent.dfn / 10; O49[3] = agent.cre / 10;
  for (let i = 0; i < agent.queue.length && i < 5; i++) O49[4 + i * 4 + IDX[agent.queue[i]]] = 1;
  O49[24] = opp.hp / 20; O49[25] = opp.atk / 10; O49[26] = opp.dfn / 10; O49[27] = opp.cre / 10;
  for (let i = 0; i < opp.queue.length && i < 5; i++) O49[28 + i * 4 + IDX[opp.queue[i]]] = 1;
  O49[48] = rd / 60;
  return O49;
}
function v9Forward(st) {
  const x = encode49(st.B, st.A, st.round - 1);
  for (let o = 0; o < 128; o++) {
    let s = V9.b1[o]; const base = o * 49;
    for (let i = 0; i < 49; i++) s += V9.W1[base + i] * x[i];
    H1[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < 128; o++) {
    let s = V9.b2[o]; const base = o * 128;
    for (let i = 0; i < 128; i++) s += V9.W2[base + i] * H1[i];
    H2[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < 3; o++) {
    let s = V9.b3[o]; const base = o * 128;
    for (let i = 0; i < 128; i++) s += V9.W3[base + i] * H2[i];
    Q[o] = s;
  }
  return Q;
}
function v9Action(st) {
  const q = v9Forward(st);
  let b = 0;
  for (let i = 1; i < 3; i++) if (q[i] > q[b]) b = i;
  return COLORS[b];
}

// ---------- 51 维观测（给价值网络） ----------
const W51 = new Float32Array(51);
function encode51(agent, opp, rd, stale) {
  W51.fill(0);
  W51[0] = agent.hp / 20; W51[1] = agent.atk / 10; W51[2] = agent.dfn / 10; W51[3] = agent.cre / 10;
  for (let i = 0; i < agent.queue.length && i < 5; i++) W51[4 + i * 4 + IDX[agent.queue[i]]] = 1;
  W51[24] = opp.hp / 20; W51[25] = opp.atk / 10; W51[26] = opp.dfn / 10; W51[27] = opp.cre / 10;
  for (let i = 0; i < opp.queue.length && i < 5; i++) W51[28 + i * 4 + IDX[opp.queue[i]]] = 1;
  W51[48] = rd / 60;
  W51[49] = 1;                       // add_med 开启（当前所有实验都在默认规则下）
  W51[50] = Math.min(1, stale / 20);
  return W51;
}

// ---------- 可选的外部价值网络 ----------
let NET = null;
let BLEND = 0;   // >0 时叶子 = BLEND*net + (1-BLEND)*v9max
function loadNet(p) {
  const j = JSON.parse(fs.readFileSync(p, 'utf8'));
  NET = {
    W1: Float32Array.from(j.W1), b1: Float32Array.from(j.b1),
    W2: Float32Array.from(j.W2), b2: Float32Array.from(j.b2),
    W3: Float32Array.from(j.W3), b3: Float32Array.from(j.b3),
    hidden: j.hidden || 192,
  };
  console.error(`loaded value net ${p}: 51→${NET.hidden}→${NET.hidden}→1`);
}
const NH1 = new Float32Array(512), NH2 = new Float32Array(512);
function netForward(x) {
  const h = NET.hidden;
  for (let o = 0; o < h; o++) {
    let s = NET.b1[o]; const base = o * 51;
    for (let i = 0; i < 51; i++) s += NET.W1[base + i] * x[i];
    NH1[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < h; o++) {
    let s = NET.b2[o]; const base = o * h;
    for (let i = 0; i < h; i++) s += NET.W2[base + i] * NH1[i];
    NH2[o] = s > 0 ? s : 0;
  }
  let s = NET.b3[0];
  for (let i = 0; i < h; i++) s += NET.W3[i] * NH2[i];
  return Math.tanh(s);
}

// ---------- 可选策略网络 ----------
let PNET = null;
function loadPolicy(p) {
  const j = JSON.parse(fs.readFileSync(p, 'utf8'));
  PNET = {
    W1: Float32Array.from(j.W1), b1: Float32Array.from(j.b1),
    W2: Float32Array.from(j.W2), b2: Float32Array.from(j.b2),
    W3: Float32Array.from(j.W3), b3: Float32Array.from(j.b3),
    hidden: j.hidden || 192,
  };
  console.error(`loaded policy net ${p}: 51→${PNET.hidden}→${PNET.hidden}→3`);
}
const PH1 = new Float32Array(512), PH2 = new Float32Array(512), PL = new Float32Array(3);
function policyAction(st) {
  const h = PNET.hidden;
  const x = encode51(st.B, st.A, st.round - 1, 0);
  for (let o = 0; o < h; o++) {
    let s = PNET.b1[o]; const base = o * 51;
    for (let i = 0; i < 51; i++) s += PNET.W1[base + i] * x[i];
    PH1[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < h; o++) {
    let s = PNET.b2[o]; const base = o * h;
    for (let i = 0; i < h; i++) s += PNET.W2[base + i] * PH1[i];
    PH2[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < 3; o++) {
    let s = PNET.b3[o]; const base = o * h;
    for (let i = 0; i < h; i++) s += PNET.W3[base + i] * PH2[i];
    PL[o] = s;
  }
  let b = 0;
  for (let i = 1; i < 3; i++) if (PL[i] > PL[b]) b = i;
  return COLORS[b];
}

// ---------- 叶子 ----------
const CFG = { LATE: 30, STALE: 10, DECAY: 400 };
function clone(st) {
  return {
    A: { hp: st.A.hp, atk: st.A.atk, dfn: st.A.dfn, cre: st.A.cre, queue: st.A.queue.slice() },
    B: { hp: st.B.hp, atk: st.B.atk, dfn: st.B.dfn, cre: st.B.cre, queue: st.B.queue.slice() },
    round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg,
  };
}
function leaf(st, stale) {
  if (st.over) return st.winner === 'draw' ? 0 : (st.winner === 'B' ? 1 : -1);
  if (stale >= CFG.STALE) return 0;
  if (NET) {
    const vn = netForward(encode51(st.B, st.A, st.round - 1, stale));
    if (!BLEND) return vn;
    const q = v9Forward(st);
    return BLEND * vn + (1 - BLEND) * Math.max(q[0], q[1], q[2]);
  }
  if (st.round > CFG.LATE) {
    return Math.max(-1, Math.min(1, (st.B.hp - st.A.hp) / 10)) * Math.max(0, 1 - (st.round - CFG.LATE) / 80);
  }
  const q = v9Forward(st);
  return Math.max(q[0], q[1], q[2]) * Math.max(0, 1 - st.round / CFG.DECAY);
}

// ---------- αμ ----------
function value(st, d, stale) {
  if (st.over || d <= 0) return leaf(st, stale);
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let ai = 0; ai < 3; ai++) for (let pl = 0; pl < 3; pl++) {
    const c = clone(st);
    E.simulateRound(c, COLORS[pl], COLORS[ai]);
    const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
    M[ai][pl] = value(c, d - 1, stuck ? stale + 1 : 0);
  }
  return E.solveNash3(M).v;
}
function chooseValue(st, d, stale, sample) {
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let ai = 0; ai < 3; ai++) for (let pl = 0; pl < 3; pl++) {
    const c = clone(st);
    E.simulateRound(c, COLORS[pl], COLORS[ai]);
    const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
    M[ai][pl] = value(c, d - 1, stuck ? stale + 1 : 0);
  }
  const sol = E.solveNash3(M);
  let mv;
  if (!sample) {
    let b = 0;
    for (let i = 1; i < 3; i++) if (sol.p[i] > sol.p[b]) b = i;
    mv = COLORS[b];
  } else {
    let r = Math.random(), acc = 0, pick = COLORS[2];
    for (let i = 0; i < 3; i++) { acc += Math.max(0, sol.p[i]); if (r <= acc) { pick = COLORS[i]; break; } }
    mv = pick;
  }
  return { mv, v: Math.max(-1, Math.min(1, sol.v)), p: [sol.p[0], sol.p[1], sol.p[2]] };
}
function choose(st, d, stale, sample) { return chooseValue(st, d, stale, sample).mv; }

// ---------- 自对弈数据 ----------
function genGames(n, seed, outPath) {
  let x = seed >>> 0;
  const rnd = () => { x = (x * 1664525 + 1013904223) >>> 0; return x / 4294967296; };
  const lines = [];
  for (let g = 0; g < n; g++) {
    const st = E.makeState(true);
    const states = [];   // {a, b, rd, stale}
    let stale = 0, guard = 0;
    const depth = 2 + Math.floor(rnd() * 2);   // 2–3 层（d4 太慢，数据量优先）
    while (!st.over && guard++ < 60) {
      const a = choose(st, depth, stale, true);
      // 对手视角：镜像后同样用 αμ
      const ms = { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
      const b = choose(ms, depth, stale, true);
      const hpA = st.A.hp, hpB = st.B.hp;
      E.applyRound(st, a, b);
      states.push({
        a: { hp: st.A.hp, atk: st.A.atk, dfn: st.A.dfn, cre: st.A.cre, queue: st.A.queue.slice() },
        b: { hp: st.B.hp, atk: st.B.atk, dfn: st.B.dfn, cre: st.B.cre, queue: st.B.queue.slice() },
        rd: st.round - 1, stale,
      });
      stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
    }
    if (!st.over) continue;   // 长僵局直接丢弃，避免 400 回合拖慢数据生成
    const zA = st.winner === 'draw' ? 0 : (st.winner === 'A' ? 1 : -1);
    for (const s of states) {
      const xb = Array.from(encode51(s.b, s.a, s.rd, s.stale));
      const xa = Array.from(encode51(s.a, s.b, s.rd, s.stale));
      lines.push(JSON.stringify({ x: xb.map(v => +v.toFixed(4)), z: zA === 0 ? 0 : -zA }));
      lines.push(JSON.stringify({ x: xa.map(v => +v.toFixed(4)), z: zA }));
    }
  }
  fs.writeFileSync(outPath, lines.join('\n') + '\n');
  console.log(`写入 ${outPath}: ${lines.length} 个样本（${n} 局）`);
}

// ---------- 搜索值蒸馏数据 ----------
function genDistill(n, seed, depth, outPath) {
  let x = seed >>> 0;
  const rnd = () => { x = (x * 1664525 + 1013904223) >>> 0; return x / 4294967296; };
  const lines = [];
  let kept = 0;
  for (let g = 0; g < n; g++) {
    const st = E.makeState(true);
    const snaps = [];
    let stale = 0, guard = 0, last = null, aborted = false;
    while (!st.over && guard++ < 60) {
      const rB = chooseValue(st, depth, stale, true);
      if (last) last.v = rB.v;                       // 上一个“回合后状态”的价值 = 现在的搜索值
      const ms = { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
      const rA = chooseValue(ms, depth, stale, true);
      const hpA = st.A.hp, hpB = st.B.hp;
      E.applyRound(st, rA.mv, rB.mv);
      last = {
        a: { hp: st.A.hp, atk: st.A.atk, dfn: st.A.dfn, cre: st.A.cre, queue: st.A.queue.slice() },
        b: { hp: st.B.hp, atk: st.B.atk, dfn: st.B.dfn, cre: st.B.cre, queue: st.B.queue.slice() },
        rd: st.round - 1, stale, v: 0,
      };
      snaps.push(last);
      stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
    }
    if (!st.over) aborted = true;
    const zB = st.winner === 'draw' ? 0 : (st.winner === 'B' ? 1 : -1);
    if (last) last.v = zB;                            // 终局状态用真实结果
    if (aborted) continue;
    kept++;
    for (const s of snaps) {
      lines.push(JSON.stringify({ x: Array.from(encode51(s.b, s.a, s.rd, s.stale)).map(v => +v.toFixed(4)), z: s.v }));
      lines.push(JSON.stringify({ x: Array.from(encode51(s.a, s.b, s.rd, s.stale)).map(v => +v.toFixed(4)), z: -s.v }));
    }
  }
  fs.writeFileSync(outPath, lines.join('\n') + '\n');
  console.log(`写入 ${outPath}: ${lines.length} 个样本（${kept} 局，teacher d${depth}）`);
}

// ---------- 策略蒸馏数据（αμ 的均衡分布） ----------
function genPolicy(n, seed, depth, outPath) {
  let x = seed >>> 0;
  const rnd = () => { x = (x * 1664525 + 1013904223) >>> 0; return x / 4294967296; };
  const lines = [];
  let kept = 0;
  for (let g = 0; g < n; g++) {
    const st = E.makeState(true);
    const snaps = [];
    let stale = 0, guard = 0, aborted = false;
    while (!st.over && guard++ < 60) {
      const rB = chooseValue(st, depth, stale, true);
      const ms = { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
      const rA = chooseValue(ms, depth, stale, true);
      const xB = Array.from(encode51(st.B, st.A, st.round - 1, stale)).map(v => +v.toFixed(4));
      const xA = Array.from(encode51(st.A, st.B, st.round - 1, stale)).map(v => +v.toFixed(4));
      snaps.push({ xB, xA, p: rB.p });
      E.applyRound(st, rA.mv, rB.mv);
      const hpA = st.A.hp, hpB = st.B.hp;
      stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
    }
    if (!st.over) aborted = true;
    if (aborted) continue;
    kept++;
    for (const s of snaps) {
      lines.push(JSON.stringify({ x: s.xB, p: s.p }));
      lines.push(JSON.stringify({ x: s.xA, p: s.p }));
    }
  }
  fs.writeFileSync(outPath, lines.join('\n') + '\n');
  console.log(`写入 ${outPath}: ${lines.length} 个策略样本（${kept} 局，teacher d${depth}）`);
}

// ---------- 363 审计 ----------
function allCycles() {
  const out = [], C = ['R', 'G', 'B'];
  for (let len = 1; len <= 5; len++) {
    const total = 3 ** len;
    for (let n = 0; n < total; n++) {
      let x = n, s = '';
      for (let i = 0; i < len; i++) { s += C[x % 3]; x = (x / 3) | 0; }
      out.push(s);
    }
  }
  return out;
}
function audit(depth, outPath) {
  const cycles = allCycles();
  let fullWins = 0, seatWins = 0, draws = 0;
  const bad = [];
  for (const cyc of cycles) {
    let w = 0;
    for (const seat of ['B', 'A']) {
      const st = E.makeState(true);
      let g = 0, stale = 0;
      while (!st.over && g++ < 500) {
        const opp = cyc[(st.round - 1) % cyc.length];
        let mv;
        if (seat === 'B') mv = choose(st, depth, stale, false);
        else {
          const ms = { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
          mv = choose(ms, depth, stale, false);
        }
        const hpA = st.A.hp, hpB = st.B.hp;
        E.applyRound(st, seat === 'B' ? opp : mv, seat === 'B' ? mv : opp);
        stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
      }
      if (st.winner === 'draw') draws++;
      else if (st.winner === seat) w++;
      seatWins += st.winner === 'draw' ? 0.5 : (st.winner === seat ? 1 : 0);
    }
    if (w === 2) fullWins++; else bad.push(cyc + `(${w}/2)`);
  }
  const payload = {
    date: new Date().toISOString().slice(0, 10), mode: 'audit', depth,
    leaf: NET ? 'net' : 'v9', cycles: cycles.length, fullWins, seatWins, draws, nonFull: bad,
  };
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));
  console.log(`审计：全胜 ${fullWins}/${cycles.length}，座位 ${seatWins}/${cycles.length * 2}，平 ${draws}`);
  console.log('非全胜：' + (bad.length ? bad.join(' ') : '无'));
  console.log('写入 ' + outPath);
}

// ---------- 与网页 AI 对局（策略/搜索） ----------
function playVs(level, games, aiSeat, useSearch) {
  let wins = 0, draws = 0, rounds = 0;
  for (let k = 0; k < games; k++) {
    const st = E.makeState(true);
    let g = 0, stale = 0;
    while (!st.over && g++ < 500) {
      const oppState = aiSeat === 'B'
        ? { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg }
        : { A: st.A, B: st.B, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
      const oppMove = E.aiChoose(oppState, level);
      let a, b;
      if (aiSeat === 'B') {
        a = oppMove;
        b = useSearch ? choose(st, 3, stale, false) : policyAction(st);
      } else {
        const ms = { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
        a = useSearch ? choose(ms, 3, stale, false) : policyAction(ms);
        b = oppMove;
      }
      const hpA = st.A.hp, hpB = st.B.hp;
      const log = E.applyRound(st, a, b);
      st.log.unshift({ round: log.round, actions: log.actions, hpBefore: { A: 0, B: 0 }, hpAfter: { A: 0, B: 0 }, dmg: { A: 0, B: 0 }, pops: [], over: log.over, winner: log.winner });
      stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
    }
    if (st.winner === 'draw') draws++;
    else if (st.winner === aiSeat) wins++;
    rounds += st.round - 1;
  }
  return { wins, draws, games, rounds, winRate: (wins + 0.5 * draws) / games };
}

// ---------- main ----------
const args = process.argv.slice(2);
const getArg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const mode = getArg('--mode', 'gen');
if (getArg('--value', null)) loadNet(getArg('--value'));
if (getArg('--policy', null) && getArg('--policy') !== 'search') loadPolicy(getArg('--policy'));
BLEND = Number(getArg('--blend', 0));

if (mode === 'gen') {
  const games = Number(getArg('--games', 100));
  const seed = Number(getArg('--seed', 1));
  const out = getArg('--out', path.join(__dirname, 'logs', 'amu_value_data.jsonl'));
  const target = getArg('--target', 'outcome');
  if (target === 'search') genDistill(games, seed, Number(getArg('--teacher-depth', 3)), out);
  else if (target === 'policy') genPolicy(games, seed, Number(getArg('--teacher-depth', 3)), out);
  else genGames(games, seed, out);
} else if (mode === 'vs') {
  const level = getArg('--vs', 'adaptive');
  const games = Number(getArg('--games', 10));
  const useSearch = getArg('--policy', 'search') === 'search';
  const b = playVs(level, games, 'B', useSearch);
  const a = playVs(level, games, 'A', useSearch);
  const payload = { date: new Date().toISOString().slice(0, 10), mode: 'vs', vs: level,
    brain: useSearch ? 'search-d3' : 'policy', gamesPerSeat: games, seatB: b, seatA: a,
    winRate: +((b.winRate + a.winRate) / 2).toFixed(3) };
  fs.writeFileSync(getArg('--out', path.join(__dirname, 'logs', 'amu_policy_vs.json')), JSON.stringify(payload, null, 2));
  console.log(`vs ${level} [${payload.brain}]: B ${b.wins}-${b.draws}-${games - b.wins - b.draws}, A ${a.wins}-${a.draws}-${games - a.wins - a.draws}, 得分率 ${(payload.winRate * 100).toFixed(1)}%`);
} else if (mode === 'audit') {
  audit(Number(getArg('--depth', 3)), getArg('--out', path.join(__dirname, 'logs', 'amu_value_audit.json')));
} else {
  throw new Error('未知 --mode ' + mode);
}
