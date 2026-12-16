#!/usr/bin/env node
// αμ 第 0 步探针：用 v9avg 的 Q 值当叶子价值，每个节点解 3×3 矩阵 Nash。
// 只做离线审计（363 个 ≤5 循环 + 双座位），不改网页、不训练新模型。
//
// 用法：
//   node amu_probe.js --depth 3                 # 363 循环双座位审计
//   node amu_probe.js --depth 3 --limit 40      # 先跑前 40 个
//   node amu_probe.js --depth 3 --mode sample   # 按均衡分布采样出牌
//   node amu_probe.js --depth 3 --out logs/amu_d3.json

const fs = require('fs');
const path = require('path');

const HTML = fs.readFileSync(path.join(__dirname, 'docs', '意识迷途-可玩版.html'), 'utf8');
const CORE_START = HTML.indexOf('const COLORS'), CORE_END = HTML.indexOf('// ===== UI =====');
const V9_START = HTML.indexOf('let V9_WEIGHTS = null;'), V9_END = HTML.indexOf('const AI_DESC = {');
if ([CORE_START, CORE_END, V9_START, V9_END].some(x => x < 0)) throw new Error('页面结构已变');
const B64 = (HTML.match(/<script id="v9-weights"[^>]*>([\s\S]*?)<\/script>/) || [])[1] || '';
const SOURCE = HTML.slice(CORE_START, CORE_END) + '\n' + HTML.slice(V9_START, V9_END);
const E = new Function('document', SOURCE + '\nreturn {COLORS, makeState, simulateRound, applyRound, endCheck, solveNash3, getV9, evaluate};')(
  { getElementById: id => (id === 'v9-weights' ? { textContent: B64 } : null) }
);

const W = E.getV9();
const COLORS = E.COLORS;
const IDX = { R: 0, G: 1, B: 2 };

// ---------- 更快的 v9 前向（复用缓冲区） ----------
const OBS = new Float32Array(49);
const H1 = new Float32Array(128), H2 = new Float32Array(128), Q = new Float32Array(3);
function forward(st) {
  const me = st.B, op = st.A;
  OBS.fill(0);
  OBS[0] = me.hp / 20; OBS[1] = me.atk / 10; OBS[2] = me.dfn / 10; OBS[3] = me.cre / 10;
  for (let i = 0; i < me.queue.length && i < 5; i++) OBS[4 + i * 4 + IDX[me.queue[i]]] = 1;
  OBS[24] = op.hp / 20; OBS[25] = op.atk / 10; OBS[26] = op.dfn / 10; OBS[27] = op.cre / 10;
  for (let i = 0; i < op.queue.length && i < 5; i++) OBS[28 + i * 4 + IDX[op.queue[i]]] = 1;
  OBS[48] = (st.round - 1) / 60;

  for (let o = 0; o < 128; o++) {
    let s = W.b1[o]; const base = o * 49;
    for (let i = 0; i < 49; i++) s += W.W1[base + i] * OBS[i];
    H1[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < 128; o++) {
    let s = W.b2[o]; const base = o * 128;
    for (let i = 0; i < 128; i++) s += W.W2[base + i] * H1[i];
    H2[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < 3; o++) {
    let s = W.b3[o]; const base = o * 128;
    for (let i = 0; i < 128; i++) s += W.W3[base + i] * H2[i];
    Q[o] = s;
  }
  return Q;
}

// v9 只在它训练过的时域内可信（对局多为 12–14 回合）。
// 超过 LATE 回合后改用 HP 差并随时间衰减，避免“Q 值幻觉”把 400 回合僵局当成优势。
let LATE = 30;
let STALE = 10;   // 连续 N 回合双方都 0 伤害 → 视为和棋（记 0）
let DECAY = 400;  // 非终局价值按 (1 - 回合/400) 衰减；400 回合即赛制上限

function leaf(st, stale) {
  if (st.over) return st.winner === 'draw' ? 0 : (st.winner === 'B' ? 1 : -1);
  if (stale >= STALE) return 0;                       // 僵局 = 平局
  let v;
  if (st.round > LATE) {
    v = Math.max(-1, Math.min(1, (st.B.hp - st.A.hp) / 10));
  } else {
    const q = forward(st);
    v = Math.max(q[0], q[1], q[2]);
  }
  return DECAY > 0 ? v * Math.max(0, 1 - st.round / DECAY) : v;
}

function clone(st) {
  return {
    A: { hp: st.A.hp, atk: st.A.atk, dfn: st.A.dfn, cre: st.A.cre, queue: st.A.queue.slice() },
    B: { hp: st.B.hp, atk: st.B.atk, dfn: st.B.dfn, cre: st.B.cre, queue: st.B.queue.slice() },
    round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg,
  };
}
const EMPTY_LOG = [];

// ---------- αμ：每节点 3×3 矩阵 Nash ----------
function amuValue(st, depth, stale) {
  if (st.over || depth <= 0) return leaf(st, stale);
  if (isBr()) {
    const opp = oppAction(st);
    let best = -Infinity;
    for (let ai = 0; ai < 3; ai++) {
      const c = clone(st);
      E.simulateRound(c, opp, COLORS[ai]);
      const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
      const v = amuValue(c, depth - 1, stuck ? stale + 1 : 0);
      if (v > best) best = v;
    }
    return best;
  }
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let ai = 0; ai < 3; ai++) {
    for (let pl = 0; pl < 3; pl++) {
      const c = clone(st);
      E.simulateRound(c, COLORS[pl], COLORS[ai]);  // A = 对手, B = AI
      const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
      M[ai][pl] = amuValue(c, depth - 1, stuck ? stale + 1 : 0);
    }
  }
  return E.solveNash3(M).v;
}

let ANCHOR = null;   // null = 纯 αμ；数值 = 至少要超过 v9 动作这么多才改
let OPP_MODE = 'nash';   // 'nash' = 矩阵均衡；'br' = 已知对手动作的最优反制
let OPP_CYCLE = null;
function oppAction(st) { return OPP_CYCLE[(st.round - 1) % OPP_CYCLE.length]; }
function isBr() { return OPP_MODE === 'br' && OPP_CYCLE; }
function v9Action(st) {
  const q = forward(st);
  let b = 0;
  for (let i = 1; i < 3; i++) if (q[i] > q[b]) b = i;
  return COLORS[b];
}
function amuPolicy(depth, mode) {
  return {
    // AI 坐 B：直接用真实局面
    stale: 0,
    actB(st) {
      if (isBr()) {
        const opp = oppAction(st);
        let best = -Infinity, bestA = COLORS[0];
        for (let ai = 0; ai < 3; ai++) {
          const c = clone(st);
          E.simulateRound(c, opp, COLORS[ai]);
          const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
          const v = amuValue(c, depth - 1, stuck ? this.stale + 1 : 0);
          if (v > best + 1e-12) { best = v; bestA = COLORS[ai]; }
        }
        return bestA;
      }
      const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      for (let ai = 0; ai < 3; ai++) {
        for (let pl = 0; pl < 3; pl++) {
          const c = clone(st);
          E.simulateRound(c, COLORS[pl], COLORS[ai]);
          const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
          M[ai][pl] = amuValue(c, depth - 1, stuck ? this.stale + 1 : 0);
        }
      }
      const sol = E.solveNash3(M);
      if (mode === 'sample') {
        let r = Math.random(), acc = 0;
        for (let i = 0; i < 3; i++) { acc += Math.max(0, sol.p[i]); if (r <= acc) return COLORS[i]; }
        return COLORS[2];
      }
      let best = 0;
      for (let i = 1; i < 3; i++) if (sol.p[i] > sol.p[best]) best = i;
      if (ANCHOR !== null) {
        const qv = sol.q || [1/3, 1/3, 1/3];
        const row = i => M[i][0] * qv[0] + M[i][1] * qv[1] + M[i][2] * qv[2];
        const v9a = v9Action(st);
        const v9i = COLORS.indexOf(v9a);
        if (row(best) - row(v9i) <= ANCHOR) return v9a;
      }
      return COLORS[best];
    },
    // AI 坐 A：镜像成 B 再决策
    actA(st) {
      const ms = {
        A: st.B, B: st.A, round: st.round, over: st.over,
        winner: st.winner === 'A' ? 'B' : st.winner === 'B' ? 'A' : st.winner,
        log: EMPTY_LOG, book: null, cfg: st.cfg,
      };
      return this.actB(ms);
    },
  };
}

function play(cyc, depth, mode, aiSeat, trace) {
  OPP_CYCLE = cyc;
  const st = E.makeState(true);
  const pol = amuPolicy(depth, mode);
  let g = 0, decisions = 0, stale = 0;
  while (!st.over && g++ < 500) {
    const opp = cyc[(st.round - 1) % cyc.length];
    let a, b;
    if (aiSeat === 'B') { a = opp; b = pol.actB(st); }
    else { a = pol.actA(st); b = opp; }
    if (trace) {
      const mat = [[0,0,0],[0,0,0],[0,0,0]];
      const ms = aiSeat === 'B' ? st : { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
      for (let ai = 0; ai < 3; ai++) for (let pl = 0; pl < 3; pl++) {
        const c = clone(ms);
        E.simulateRound(c, COLORS[pl], COLORS[ai]);
        const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
        mat[ai][pl] = amuValue(c, depth - 1, stuck ? pol.stale + 1 : 0);
      }
      const sol = E.solveNash3(mat);
      if (st.round <= 12 || st.round % 50 === 0) {
        console.log(` rd${st.round} HP ${st.A.hp}/${st.B.hp} ai=${b} opp=${a} p=[${sol.p.map(x=>x.toFixed(2)).join(',')}] v=${sol.v.toFixed(2)}`);
      }
    }
    decisions++;
    pol.stale = stale;
    const hpA0 = st.A.hp, hpB0 = st.B.hp;
    const log = E.applyRound(st, a, b);
    stale = (st.A.hp === hpA0 && st.B.hp === hpB0) ? stale + 1 : 0;
    st.log.unshift({
      round: log.round, actions: log.actions, hpBefore: { A: 0, B: 0 }, hpAfter: { A: 0, B: 0 },
      dmg: { A: 0, B: 0 }, pops: [], over: log.over, winner: log.winner,
    });
  }
  return { win: st.winner === 'draw' ? 0.5 : (st.winner === aiSeat ? 1 : 0), rounds: st.round - 1, decisions };
}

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

function main() {
  const args = process.argv.slice(2);
  const getArg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
  const depth = Number(getArg('--depth', 3));
  const mode = getArg('--mode', 'argmax');
  const limit = Number(getArg('--limit', 0));
  const outPath = getArg('--out', path.join(__dirname, 'logs', `amu_d${depth}_${mode}${process.argv.includes('--anchor') ? '_anchor' + getArg('--anchor', '') : ''}.json`));
  const traceCycle = getArg('--trace', null);
  const reps = Number(getArg('--repeat', 1));
  LATE = Number(getArg('--late', 30));
  STALE = Number(getArg('--stale', 10));
  DECAY = Number(getArg('--decay', 400));
  OPP_MODE = getArg('--opp', 'nash');
  const anchorArg = getArg('--anchor', null);
  ANCHOR = anchorArg === null ? null : Number(anchorArg);
  let cycles = allCycles();
  const only = getArg('--cycles', null);
  if (only) cycles = only.split(',').map(x => x.trim()).filter(Boolean);
  if (limit) cycles = cycles.slice(0, limit);

  console.log(`αμ 探针：depth=${depth}, mode=${mode}, 循环=${cycles.length}, 双座位`);
  if (traceCycle) {
    const r = play(traceCycle, depth, mode, 'B', true);
    console.log(`trace ${traceCycle}: win=${r.win} rounds=${r.rounds}`);
    return;
  }
  const t0 = Date.now();
  const rows = [];
  let fullWins = 0, seatWins = 0, draws = 0, losses = 0, decisions = 0;
  for (const c of cycles) {
    let w = 0, d = 0, dec = 0;
    for (let r = 0; r < reps; r++) {
      const b = play(c, depth, mode, 'B');
      const a = play(c, depth, mode, 'A');
      w += b.win + a.win;
      d += (b.win === 0.5 ? 1 : 0) + (a.win === 0.5 ? 1 : 0);
      dec += b.decisions + a.decisions;
    }
    seatWins += w;
    draws += d;
    decisions += dec;
    if (w === 2 * reps) fullWins++;
    else {
      losses += 2 * reps - w;
      rows.push({ cycle: c, winSum: w, games: 2 * reps, draws: d });
    }
    if (rows.length && rows.length % 20 === 0) {
      console.log(`  …${rows.length} 个非全胜（${c}）`);
    }
  }
  const dt = (Date.now() - t0) / 1000;
  const payload = {
    reps,
    date: new Date().toISOString().slice(0, 10),
    method: 'amu: v9avg Q as leaf value + 3x3 Nash matrix per node (solveNash3)',
    depth, mode,
    cycles: cycles.length,
    fullWins,
    seatWins: +seatWins.toFixed(1),
    draws,
    losses,
    nonFull: rows,
    seconds: +dt.toFixed(1),
    msPerDecision: +(dt * 1000 / decisions).toFixed(1),
  };
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));
  console.log(`\n全胜 ${fullWins}/${cycles.length}；座位 ${seatWins}/${cycles.length * 2 * reps}（平 ${draws}）；耗时 ${dt.toFixed(1)}s，`
    + `${payload.msPerDecision} ms/决策`);
  console.log('非全胜：' + (rows.length ? rows.map(r => `${r.cycle}(${r.winSum}/${r.games})`).join(' ') : '无'));
  console.log('写入 ' + outPath);
}

main();
