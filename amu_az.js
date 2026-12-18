#!/usr/bin/env node
// 纯原版 AlphaZero（尽量不加任何手工改进）：
//   - 一个网络：策略 3 + 价值 1，51 维状态输入（不蒸馏 v9、不加历史特征）
//   - 搜索：MCTS。因为每回合是同时暗牌，节点选择用 3×3 矩阵博弈的均衡分布
//     （PUCT 的单动作版本在这里会让"搜索假设对手配合"，必须换成矩阵均衡）
//   - 训练：自对弈，策略标签 = 根节点访问分布，价值标签 = 终局 z，迭代多轮
//   - 不用：开局定式、周期检测、br、对手专属数据
//
// 用法：
//   node amu_az.js --mode selfplay --games 2000 --sims 32 --net amu_az_it1.json --out logs/az_2.jsonl
//   node amu_az.js --mode audit --sims 64 --net amu_az_it3.json --out logs/az_audit.json
//   node amu_az.js --mode vs --vs adaptive --games 10 --sims 64 --net amu_az_it3.json
//   node amu_az.js --mode elo --sims 64 --net amu_az_it3.json --out logs/az_elo_row.json

const fs = require('fs');
const path = require('path');

const HTML = fs.readFileSync(path.join(__dirname, 'docs', '意识迷途-可玩版.html'), 'utf8');
const CORE_START = HTML.indexOf('const COLORS'), CORE_END = HTML.indexOf('// ===== UI =====');
const V9_START = HTML.indexOf('let V9_WEIGHTS = null;'), V9_END = HTML.indexOf('const AI_DESC = {');
if ([CORE_START, CORE_END, V9_START, V9_END].some(x => x < 0)) throw new Error('页面结构已变');
const B64 = (HTML.match(/<script id="v9-weights"[^>]*>([\s\S]*?)<\/script>/) || [])[1] || '';
const E = new Function('document', HTML.slice(CORE_START, CORE_END) + '\n' + HTML.slice(V9_START, V9_END) +
  '\nreturn {COLORS, makeState, simulateRound, applyRound, solveNash3, aiChoose};')(
  { getElementById: id => (id === 'v9-weights' ? { textContent: B64 } : null) }
);
const COLORS = E.COLORS, IDX = { R: 0, G: 1, B: 2 }, EMPTY_LOG = [];

// ---------- 观测 ----------
function encode51(agent, opp, rd, stale) {
  const x = new Array(51).fill(0);
  x[0] = agent.hp / 20; x[1] = agent.atk / 10; x[2] = agent.dfn / 10; x[3] = agent.cre / 10;
  for (let i = 0; i < agent.queue.length && i < 5; i++) x[4 + i * 4 + IDX[agent.queue[i]]] = 1;
  x[24] = opp.hp / 20; x[25] = opp.atk / 10; x[26] = opp.dfn / 10; x[27] = opp.cre / 10;
  for (let i = 0; i < opp.queue.length && i < 5; i++) x[28 + i * 4 + IDX[opp.queue[i]]] = 1;
  x[48] = rd / 60; x[49] = 1; x[50] = Math.min(1, stale / 20);
  return x;
}

// ---------- 网络 ----------
let NET = null;
function loadNet(p) {
  const j = JSON.parse(fs.readFileSync(p, 'utf8'));
  NET = {
    hidden: j.hidden || 256, inDim: j.inDim || 51,
    W1: Float32Array.from(j.W1), b1: Float32Array.from(j.b1),
    W2: Float32Array.from(j.W2), b2: Float32Array.from(j.b2),
    WP: Float32Array.from(j.WP), bP: Float32Array.from(j.bP),
    WV: Float32Array.from(j.WV), bV: Float32Array.from(j.bV),
  };
  console.error(`loaded ${p}: ${NET.inDim}→${NET.hidden}→${NET.hidden}→{p3,v1}`);
}
const H1 = new Float32Array(512), H2 = new Float32Array(512);
function netForward(x) {
  const h = NET.hidden;
  for (let o = 0; o < h; o++) {
    let s = NET.b1[o]; const base = o * NET.inDim;
    for (let i = 0; i < NET.inDim; i++) s += NET.W1[base + i] * x[i];
    H1[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < h; o++) {
    let s = NET.b2[o]; const base = o * h;
    for (let i = 0; i < h; i++) s += NET.W2[base + i] * H1[i];
    H2[o] = s > 0 ? s : 0;
  }
  const lg = [0, 0, 0];
  for (let o = 0; o < 3; o++) {
    let s = NET.bP[o]; const base = o * h;
    for (let i = 0; i < h; i++) s += NET.WP[base + i] * H2[i];
    lg[o] = s;
  }
  let v = NET.bV[0];
  for (let i = 0; i < h; i++) v += NET.WV[i] * H2[i];
  return { lg, v };
}
function priors(st, stale) {
  if (!NET) return { p: [1 / 3, 1 / 3, 1 / 3], v: 0 };
  const r = netForward(encode51(st.B, st.A, st.round - 1, stale));
  const mx = Math.max(r.lg[0], r.lg[1], r.lg[2]);
  const ex = r.lg.map(v => Math.exp(v - mx));
  const z = ex[0] + ex[1] + ex[2];
  return { p: ex.map(v => v / z), v: r.v };
}

// ---------- 状态工具 ----------
function clone(st) {
  return {
    A: { hp: st.A.hp, atk: st.A.atk, dfn: st.A.dfn, cre: st.A.cre, queue: st.A.queue.slice() },
    B: { hp: st.B.hp, atk: st.B.atk, dfn: st.B.dfn, cre: st.B.cre, queue: st.B.queue.slice() },
    round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg,
  };
}
function mirror(st) {
  return {
    A: st.B, B: st.A, round: st.round, over: st.over,
    winner: st.winner === 'A' ? 'B' : st.winner === 'B' ? 'A' : st.winner,
    log: EMPTY_LOG, book: null, cfg: st.cfg,
  };
}
function terminal(st) {
  if (!st.over) return null;
  return st.winner === 'draw' ? 0 : (st.winner === 'B' ? 1 : -1);
}
function jointStep(st, i, j, stale) {
  const c = clone(st);
  E.simulateRound(c, COLORS[j], COLORS[i]);   // A = 对手 j，B = 我方 i
  const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
  return { st: c, stale: stuck ? stale + 1 : 0, term: terminal(c) };
}

// ---------- MCTS（矩阵博弈节点选择） ----------
const AZ = { C: 1.2, MAXD: 8 };
function expand(node) {
  const pr = priors(node.st, node.stale);
  const op = priors(mirror(node.st), node.stale).p;
  node.pi = pr.p;
  node.expanded = true;
  node.W = new Float64Array(9); node.N = new Float64Array(9);
  node.rows = [0, 0, 0];
  for (let k = 0; k < 3; k++) for (let l = 0; l < 3; l++) node.rows[k] += 0; void op;
  node.prior = new Float64Array(9);
  let s = 0;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { node.prior[i * 3 + j] = pr.p[i] * op[j]; s += node.prior[i * 3 + j]; }
  if (s > 0) for (let k = 0; k < 9; k++) node.prior[k] /= s;
  node.kids = new Array(9).fill(null);
  node.Ntot = 0;
  return pr.v;
}
function selectJoint(node) {
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const scale = Math.sqrt(node.Ntot + 1);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    const k = i * 3 + j;
    const q = node.N[k] > 0 ? node.W[k] / node.N[k] : 0;
    M[i][j] = q + AZ.C * node.prior[k] * scale / (1 + node.N[k]);
  }
  const sol = E.solveNash3(M);
  return { p: sol.p, q: sol.q || [1 / 3, 1 / 3, 1 / 3] };
}
function sampleDist(p) {
  let r = Math.random(), acc = 0;
  for (let i = 0; i < 3; i++) { acc += Math.max(0, p[i]); if (r <= acc) return i; }
  return 2;
}
function visit(node, depth) {
  const t = terminal(node.st);
  if (t !== null) return t;
  if (depth >= AZ.MAXD) return priors(node.st, node.stale).v;
  if (!node.expanded) return expand(node);
  const { p, q } = selectJoint(node);
  const i = sampleDist(p), j = sampleDist(q);
  const k = i * 3 + j;
  if (!node.kids[k]) node.kids[k] = { st: null, stale: 0, expanded: false };
  const kid = node.kids[k];
  if (!kid.st) {
    const s = jointStep(node.st, i, j, node.stale);
    kid.st = s.st; kid.stale = s.stale;
  }
  const v = visit(kid, depth + 1);
  node.W[k] += v; node.N[k] += 1; node.Ntot += 1;
  return v;
}
function mcts(st, stale, sims, sample) {
  const root = { st, stale, expanded: false };
  expand(root);
  for (let s = 0; s < sims; s++) visit(root, 0);
  const visits = [0, 0, 0];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) visits[i] += root.N[i * 3 + j];
  const tot = visits[0] + visits[1] + visits[2];
  let pi;
  if (tot === 0) pi = root.pi.slice();
  else pi = visits.map(v => v / tot);
  let pick = 0;
  if (sample) pick = sampleDist(pi);
  else { for (let i = 1; i < 3; i++) if (pi[i] > pi[pick]) pick = i; }
  return { mv: COLORS[pick], pi, visits, n: tot };
}

// ---------- 自对弈 ----------
function selfplay(games, sims, seed, outPath) {
  let x = seed >>> 0;
  const rnd = () => { x = (x * 1664525 + 1013904223) >>> 0; return x / 4294967296; };
  const lines = [];
  let kept = 0;
  for (let g = 0; g < games; g++) {
    const st = E.makeState(true);
    const recs = [];
    let stale = 0, guard = 0, aborted = false;
    while (!st.over && guard++ < 40) {
      const rB = mcts(st, stale, sims, st.round <= 8);
      const rA = mcts(mirror(st), stale, sims, st.round <= 8);
      recs.push({ xB: encode51(st.B, st.A, st.round - 1, stale), pB: rB.pi,
                  xA: encode51(st.A, st.B, st.round - 1, stale), pA: rA.pi });
      const hpA = st.A.hp, hpB = st.B.hp;
      E.applyRound(st, rA.mv, rB.mv);
      stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
    }
    if (!st.over) aborted = true;
    if (aborted) continue;
    kept++;
    const zB = st.winner === 'draw' ? 0 : (st.winner === 'B' ? 1 : -1);
    for (const r of recs) {
      lines.push(JSON.stringify({ x: r.xB, p: r.pB, z: zB, src: 'az' }));
      lines.push(JSON.stringify({ x: r.xA, p: r.pA, z: -zB, src: 'az' }));
    }
  }
  fs.writeFileSync(outPath, lines.join('\n') + '\n');
  console.log(`selfplay: ${lines.length} 条 / ${kept} 局（sims=${sims}, net=${NET ? 'net' : 'random'}）→ ${outPath}`);
}

// ---------- 审计 / 对局 ----------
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
function playCycle(cyc, sims, seat) {
  const st = E.makeState(true);
  let g = 0, stale = 0;
  while (!st.over && g++ < 500) {
    const opp = cyc[(st.round - 1) % cyc.length];
    const me = seat === 'B' ? st : mirror(st);
    const mv = mcts(me, stale, sims, false).mv;
    const hpA = st.A.hp, hpB = st.B.hp;
    E.applyRound(st, seat === 'B' ? opp : mv, seat === 'B' ? mv : opp);
    stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
  }
  return { win: st.winner === 'draw' ? 0.5 : (st.winner === seat ? 1 : 0), winner: st.winner };
}
function audit(sims, outPath) {
  const cycles = allCycles();
  let fullWins = 0, seatWins = 0, draws = 0;
  const bad = [];
  for (const cyc of cycles) {
    let w = 0;
    for (const seat of ['B', 'A']) {
      const r = playCycle(cyc, sims, seat);
      if (r.winner === 'draw') draws++;
      else if (r.winner === seat) w++;
      seatWins += r.win;
    }
    if (w === 2) fullWins++; else bad.push(cyc + `(${w}/2)`);
  }
  const payload = { mode: 'az-audit', sims, cycles: cycles.length, fullWins, seatWins, draws, nonFull: bad };
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));
  console.log(`AZ 审计[sims=${sims}]：全胜 ${fullWins}/${cycles.length}，座位 ${seatWins}/${cycles.length * 2}，平 ${draws}`);
  console.log('非全胜：' + (bad.length ? bad.join(' ') : '无'));
}
function aiView(st, log, book) {
  return { A: st.A, B: st.B, round: st.round, over: st.over, winner: st.winner, log, book, cfg: st.cfg };
}
function oppTurnState(st) {
  return { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
}
function playAI(level, sims, aiSeat) {
  const st = E.makeState(true);
  const oppBook = { book: null, log: [] };
  let g = 0, stale = 0;
  const mySeat = aiSeat === 'B' ? 'A' : 'B';
  while (!st.over && g++ < 500) {
    const me = aiSeat === 'B' ? mirror(st) : st;
    const view = aiView(oppTurnState(me), oppBook.log, oppBook.book);
    const opp = E.aiChoose(view, level);
    oppBook.book = view.book;
    const mv = mcts(me, stale, sims, false).mv;
    const hpA = st.A.hp, hpB = st.B.hp;
    const log = aiSeat === 'A' ? E.applyRound(st, opp, mv) : E.applyRound(st, mv, opp);
    oppBook.log.unshift({ round: log.round, actions: { A: mv, B: opp } });
    stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
  }
  return { win: st.winner === 'draw' ? 0.5 : (st.winner === mySeat ? 1 : 0), winner: st.winner };
}
function vs(level, games, sims, outPath) {
  const b = [], a = [];
  for (let k = 0; k < games; k++) { b.push(playAI(level, sims, 'B')); a.push(playAI(level, sims, 'A')); }
  const rate = arr => arr.reduce((x, r) => x + r.win, 0) / arr.length;
  const payload = { level, sims, gamesPerSeat: games, seatB: rate(b), seatA: rate(a), winRate: (rate(b) + rate(a)) / 2 };
  if (outPath) fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));
  console.log(`vs ${level}: B ${(rate(b) * 100).toFixed(0)}% A ${(rate(a) * 100).toFixed(0)}% → ${(payload.winRate * 100).toFixed(1)}%`);
  return payload;
}

// ---------- 对 351 个池内对手算一行 Elo 数据 ----------
function eloRow(sims, outPath) {
  const base = JSON.parse(fs.readFileSync(path.join(__dirname, 'logs', 'webai_round_robin_elo_2026-12-16.json'), 'utf8'));
  const ids = base.matrix.ids;
  const row = [];
  for (const id of ids) {
    let s = 0, g = 0;
    if (id.startsWith('cyc:')) {
      const cyc = id.slice(4);
      for (const seat of ['B', 'A']) { s += playCycle(cyc, sims, seat).win; g++; }
    } else {
      const lv = id.slice(4);
      for (const seat of ['B', 'A']) for (let k = 0; k < 3; k++) { s += playAI(lv, sims, seat).win; g++; }
    }
    row.push({ id, score: s, games: g });
  }
  fs.writeFileSync(outPath, JSON.stringify({ sims, row }, null, 2));
  const tot = row.reduce((x, r) => x + r.score, 0), gn = row.reduce((x, r) => x + r.games, 0);
  console.log(`elo-row: ${row.length} 个对手，${gn} 局，总得分 ${(tot / gn * 100).toFixed(1)}% → ${outPath}`);
}

// ---------- main ----------
const args = process.argv.slice(2);
const getArg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const mode = getArg('--mode', 'selfplay');
const out = getArg('--out', path.join(__dirname, 'logs', `az_${mode}.json`));
const sims = Number(getArg('--sims', 32));
if (getArg('--net', null) && getArg('--net') !== 'none') loadNet(getArg('--net'));
AZ.C = Number(getArg('--cpuct', AZ.C));
AZ.MAXD = Number(getArg('--maxd', AZ.MAXD));

if (mode === 'selfplay') selfplay(Number(getArg('--games', 500)), sims, Number(getArg('--seed', 1)), out);
else if (mode === 'audit') audit(sims, out);
else if (mode === 'vs') vs(getArg('--vs', 'adaptive'), Number(getArg('--games', 10)), sims, out);
else if (mode === 'elo') eloRow(sims, out);
else throw new Error('未知 --mode ' + mode);
