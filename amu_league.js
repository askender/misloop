#!/usr/bin/env node
// 第 1 步（单一双头模型 · 51 维）：平衡联赛数据生成 + 单个网络的对局/审计。
//
// 观测统一 51 维（v9 的 49 维 + add_med + stale/20）；网络 51→192→192→{p:3, v:1}。
//
// 数据源（训练时按配比平衡采样，生成量天然不等）：
//   self    αμ(d3) 自对弈，策略标签 = 均衡分布 π，价值标签 = 根节点均衡值
//   cycle   br 打 363 个 ≤5 循环（带随机开局前缀），标签 = br 动作 one-hot + br 值
//   ai      br 打网页六档 AI（带随机开局前缀），同上
//   dagger  当前网络出牌、教师（br/αμ）重标注
//
// 用法：
//   node amu_league.js --mode gen-self  --games 2000 --seed 1 --out logs/lg_self_1.jsonl
//   node amu_league.js --mode gen-cycle --prefix-max 6 --out logs/lg_cycle.jsonl
//   node amu_league.js --mode gen-ai    --levels strong,rules,adaptive,v9,fool,nash --games 12 --out logs/lg_ai.jsonl
//   node amu_league.js --mode gen-dagger --net amu_dual_v1.json --games 40 --out logs/lg_dag_1.jsonl
//   node amu_league.js --mode audit --net amu_dual_v1.json --brain search1 --out logs/lg_audit.json
//   node amu_league.js --mode vs    --net amu_dual_v1.json --vs adaptive --games 10 --brain policy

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

// ---------- v9 前向（αμ 叶子） ----------
const V9 = E.getV9();
const O49 = new Float32Array(49), VH1 = new Float32Array(128), VH2 = new Float32Array(128), VQ = new Float32Array(3);
function v9Forward(st) {
  const x = O49; x.fill(0);
  const me = st.B, op = st.A;
  x[0] = me.hp / 20; x[1] = me.atk / 10; x[2] = me.dfn / 10; x[3] = me.cre / 10;
  for (let i = 0; i < me.queue.length && i < 5; i++) x[4 + i * 4 + IDX[me.queue[i]]] = 1;
  x[24] = op.hp / 20; x[25] = op.atk / 10; x[26] = op.dfn / 10; x[27] = op.cre / 10;
  for (let i = 0; i < op.queue.length && i < 5; i++) x[28 + i * 4 + IDX[op.queue[i]]] = 1;
  x[48] = (st.round - 1) / 60;
  for (let o = 0; o < 128; o++) {
    let s = V9.b1[o]; const base = o * 49;
    for (let i = 0; i < 49; i++) s += V9.W1[base + i] * x[i];
    VH1[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < 128; o++) {
    let s = V9.b2[o]; const base = o * 128;
    for (let i = 0; i < 128; i++) s += V9.W2[base + i] * VH1[i];
    VH2[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < 3; o++) {
    let s = V9.b3[o]; const base = o * 128;
    for (let i = 0; i < 128; i++) s += V9.W3[base + i] * VH2[i];
    VQ[o] = s;
  }
  return VQ;
}

// ---------- 51 维观测 ----------
function encode51(agent, opp, rd, stale) {
  const x = new Array(51).fill(0);
  x[0] = agent.hp / 20; x[1] = agent.atk / 10; x[2] = agent.dfn / 10; x[3] = agent.cre / 10;
  for (let i = 0; i < agent.queue.length && i < 5; i++) x[4 + i * 4 + IDX[agent.queue[i]]] = 1;
  x[24] = opp.hp / 20; x[25] = opp.atk / 10; x[26] = opp.dfn / 10; x[27] = opp.cre / 10;
  for (let i = 0; i < opp.queue.length && i < 5; i++) x[28 + i * 4 + IDX[opp.queue[i]]] = 1;
  x[48] = rd / 60; x[49] = 1; x[50] = Math.min(1, stale / 20);
  return x.map(v => +v.toFixed(4));
}

// ---------- 99 维观测：51 维 + 双方最近 8 手 one-hot ----------
let DIM = 51;
function encode99(agent, opp, rd, stale, histAgent, histOpp) {
  const x = encode51(agent, opp, rd, stale);
  for (let i = 51; i < 99; i++) x[i] = 0;
  const ha = histAgent || [], ho = histOpp || [];
  for (let i = 0; i < 8; i++) {
    const a = ha[ha.length - 1 - i], o = ho[ho.length - 1 - i];
    if (a) x[51 + i * 3 + IDX[a]] = 1;
    if (o) x[75 + i * 3 + IDX[o]] = 1;
  }
  return x;
}
// st 里 B 是“我”；hist.B 是我的历史，hist.A 是对手历史
function obs(st, stale) {
  const h = st.hist || { A: [], B: [] };
  return DIM === 99
    ? encode99(st.B, st.A, st.round - 1, stale, h.B, h.A)
    : encode51(st.B, st.A, st.round - 1, stale);
}
function pushHist(h, c) { h.push(c); if (h.length > 8) h.shift(); }
// 模拟一回合（同时维护 8 手历史）
function simRound(c, actA, actB) {
  E.simulateRound(c, actA, actB);
  if (c.hist) { pushHist(c.hist.A, actA); pushHist(c.hist.B, actB); }
}
function pushPair(st, actA, actB) {
  if (!st.hist) return;
  pushHist(st.hist.A, actA); pushHist(st.hist.B, actB);
}
function newState() { const st = E.makeState(true); st.hist = { A: [], B: [] }; return st; }

// ---------- 克隆 / 叶子 ----------
const CFG = { LATE: 30, STALE: 10, DECAY: 400 };
function clone(st) {
  return {
    A: { hp: st.A.hp, atk: st.A.atk, dfn: st.A.dfn, cre: st.A.cre, queue: st.A.queue.slice() },
    B: { hp: st.B.hp, atk: st.B.atk, dfn: st.B.dfn, cre: st.B.cre, queue: st.B.queue.slice() },
    round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg,
    hist: st.hist ? { A: st.hist.A.slice(), B: st.hist.B.slice() } : null,
  };
}
function mirror(st) {
  return {
    A: st.B, B: st.A, round: st.round, over: st.over,
    winner: st.winner === 'A' ? 'B' : st.winner === 'B' ? 'A' : st.winner,
    log: EMPTY_LOG, book: null, cfg: st.cfg,
    hist: st.hist ? { A: st.hist.B.slice(), B: st.hist.A.slice() } : null,
  };
}
function leaf(st, stale) {
  if (st.over) return st.winner === 'draw' ? 0 : (st.winner === 'B' ? 1 : -1);
  if (stale >= CFG.STALE) return 0;
  if (st.round > CFG.LATE) return Math.max(-1, Math.min(1, (st.B.hp - st.A.hp) / 10)) * Math.max(0, 1 - (st.round - CFG.LATE) / 80);
  const q = v9Forward(st);
  return Math.max(q[0], q[1], q[2]) * Math.max(0, 1 - st.round / CFG.DECAY);
}

// ---------- αμ（对称 Nash 备份） ----------
function nashValue(st, d, stale) {
  if (st.over || d <= 0) return leaf(st, stale);
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let ai = 0; ai < 3; ai++) for (let pl = 0; pl < 3; pl++) {
    const c = clone(st);
    simRound(c, COLORS[pl], COLORS[ai]);
    const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
    M[ai][pl] = nashValue(c, d - 1, stuck ? stale + 1 : 0);
  }
  return E.solveNash3(M).v;
}
function nashAct(st, d, stale, sample) {
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let ai = 0; ai < 3; ai++) for (let pl = 0; pl < 3; pl++) {
    const c = clone(st);
    simRound(c, COLORS[pl], COLORS[ai]);
    const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
    M[ai][pl] = nashValue(c, d - 1, stuck ? stale + 1 : 0);
  }
  const sol = E.solveNash3(M);
  const p = [sol.p[0], sol.p[1], sol.p[2]].map(v => Math.max(0, v));
  const sum = p[0] + p[1] + p[2] || 1;
  for (let i = 0; i < 3; i++) p[i] /= sum;
  let pick = 2;
  if (sample) {
    let r = Math.random(), acc = 0;
    for (let i = 0; i < 3; i++) { acc += p[i]; if (r <= acc) { pick = i; break; } }
  } else {
    let b = 0;
    for (let i = 1; i < 3; i++) if (p[i] > p[b]) b = i;
    pick = b;
  }
  return { mv: COLORS[pick], v: Math.max(-1, Math.min(1, sol.v)), p };
}

// ---------- br（已知对手动作时单列取 max） ----------
function brValue(st, d, stale, oppFn) {
  if (st.over || d <= 0) return leaf(st, stale);
  const opp = oppFn(st);
  let best = -Infinity;
  for (let ai = 0; ai < 3; ai++) {
    const c = clone(st);
    simRound(c, opp, COLORS[ai]);
    const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
    const v = brValue(c, d - 1, stuck ? stale + 1 : 0, oppFn);
    if (v > best) best = v;
  }
  return best;
}
function brAct(st, d, stale, oppFn) {
  const opp = oppFn(st);
  const vs = [0, 0, 0];
  for (let ai = 0; ai < 3; ai++) {
    const c = clone(st);
    simRound(c, opp, COLORS[ai]);
    const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
    vs[ai] = brValue(c, d - 1, stuck ? stale + 1 : 0, oppFn);
  }
  let b = 0;
  for (let i = 1; i < 3; i++) if (vs[i] > vs[b] + 1e-12) b = i;
  return { mv: COLORS[b], v: Math.max(-1, Math.min(1, vs[b])), p: vs };
}

// ---------- 对手模型 ----------
// 网页 AI 的视角：AI 坐 B，我方坐 A；log 最新在前，actions.A = 我方动作。
function aiView(st, log, book) {
  return { A: st.A, B: st.B, round: st.round, over: st.over, winner: st.winner, log, book, cfg: st.cfg };
}
// 我们在 st 里坐 B（st.A = 对手）。AI 坐在 A 位：镜像后 A/B 交换。
function oppTurnState(st) {
  return { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
}
function oppModel(level) { return (st) => E.aiChoose(oppTurnState(st), level); }

// ---------- 随机开局前缀 ----------
function makeRng(seed) {
  let x = seed >>> 0;
  return () => { x = (x * 1664525 + 1013904223) >>> 0; return x / 4294967296; };
}
function randomPrefix(st, k, rnd) {
  for (let i = 0; i < k && !st.over; i++) {
    simRound(st, COLORS[Math.floor(rnd() * 3)], COLORS[Math.floor(rnd() * 3)]);
  }
  return st;
}
function snapshot(st, stale) {
  return {
    a: { hp: st.A.hp, atk: st.A.atk, dfn: st.A.dfn, cre: st.A.cre, queue: st.A.queue.slice() },
    b: { hp: st.B.hp, atk: st.B.atk, dfn: st.B.dfn, cre: st.B.cre, queue: st.B.queue.slice() },
    rd: st.round - 1, stale,
  };
}

// ---------- 数据生成：αμ 自对弈 ----------
function genSelf(n, seed, depth, outPath) {
  const rnd = makeRng(seed);
  const lines = [];
  let kept = 0;
  for (let g = 0; g < n; g++) {
    const st = newState();
    let stale = 0, guard = 0, aborted = false;
    const recs = [];
    while (!st.over && guard++ < 60) {
      const rB = nashAct(st, depth, stale, true);
      const rA = nashAct(mirror(st), depth, stale, true);
      recs.push({
        x: obs(st, stale),
        p: rB.p,
        v: rB.v,
      });
      const hpA = st.A.hp, hpB = st.B.hp;
      E.applyRound(st, rA.mv, rB.mv);
      pushPair(st, rA.mv, rB.mv);
      stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
    }
    if (!st.over) aborted = true;
    if (aborted) continue;
    kept++;
    for (const r of recs) lines.push(JSON.stringify({ x: r.x, p: r.p, z: r.v, src: 'self' }));
  }
  fs.writeFileSync(outPath, lines.join('\n') + '\n');
  console.log(`self: ${lines.length} 条 / ${kept} 局（αμ d${depth} 自对弈）→ ${outPath}`);
}

// ---------- 数据生成：随机游走状态（只用于价值头，标签 = v9 maxQ） ----------
function genRand(n, seed, outPath) {
  const rnd = makeRng(seed);
  const lines = [];
  let states = 0;
  for (let g = 0; g < n; g++) {
    const st = newState();
    let guard = 0;
    while (!st.over && guard++ < 40) {
      const x = obs(st, 0);
      lines.push(JSON.stringify({ x, z: +Math.max(-3, Math.min(3, vmax(st))).toFixed(4), src: 'rand' }));
      states++;
      // 偏向合法动作：三连同色直接报废，随机时也让它出现，覆盖“报废”状态
      const a = COLORS[Math.floor(rnd() * 3)], b = COLORS[Math.floor(rnd() * 3)];
      simRound(st, a, b);
    }
  }
  fs.writeFileSync(outPath, lines.join('\n') + '\n');
  console.log(`rand: ${states} 个状态（${n} 局随机游走）→ ${outPath}`);
}

// ---------- 数据生成：br 打 363 循环 ----------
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
function genCycle(depth, prefixMax, seed, outPath) {
  const rnd = makeRng(seed);
  const cycles = allCycles();
  const lines = [];
  for (const cyc of cycles) {
    for (const seat of ['B', 'A']) {
      // 循环相位偏移：用随机前缀打乱起始相位，同时增加状态多样性
      const off = Math.floor(rnd() * cyc.length);
      const oppAt = (round) => cyc[(round - 1 + off) % cyc.length];
      const st = newState();
      randomPrefix(st, Math.floor(rnd() * (prefixMax + 1)), rnd);
      if (st.over) continue;
      const oppFn = (s) => oppAt(s.round);
      let stale = 0, guard = 0;
      while (!st.over && guard++ < 80) {
        const me = seat === 'B' ? st : mirror(st);
        const r = brAct(me, depth, stale, oppFn);
        const x = obs(me, stale);
        const onehot = [0, 0, 0]; onehot[COLORS.indexOf(r.mv)] = 1;
        lines.push(JSON.stringify({ x, p: onehot, z: r.v, src: 'cycle' }));
        const opp = oppAt(st.round);
        const hpA = st.A.hp, hpB = st.B.hp;
        if (seat === 'B') E.applyRound(st, opp, r.mv); else E.applyRound(st, r.mv, opp);
        pushPair(st, seat === 'B' ? opp : r.mv, seat === 'B' ? r.mv : opp);
        stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
      }
    }
  }
  fs.writeFileSync(outPath, lines.join('\n') + '\n');
  console.log(`cycle: ${lines.length} 条（363 循环 × 双座位，br d${depth}，前缀 0–${prefixMax}）→ ${outPath}`);
}

// ---------- 数据生成：br 打网页 AI ----------
function genVsAI(levels, games, depth, prefixMax, seed, outPath) {
  const rnd = makeRng(seed);
  const lines = [];
  for (const level of levels) {
    for (const seat of ['B', 'A']) {
      for (let k = 0; k < games; k++) {
        const st = newState();
        randomPrefix(st, Math.floor(rnd() * (prefixMax + 1)), rnd);
        if (st.over) continue;
        // 对手的开局库需要真实 log（AI 坐 A：log.actions.A = 我方动作）
        const oppBook = { book: null, log: [] };
        const oppFn = oppModel(level);
        let stale = 0, guard = 0;
        while (!st.over && guard++ < 80) {
          const me = seat === 'B' ? st : mirror(st);
          const r = brAct(me, depth, stale, oppFn);
          const x = obs(me, stale);
          const onehot = [0, 0, 0]; onehot[COLORS.indexOf(r.mv)] = 1;
          lines.push(JSON.stringify({ x, p: onehot, z: r.v, src: 'ai' }));
          // 真实对手动作：用带 log/book 的视角问一次（会写 book）。AI 视角里它自己坐 B。
          const view = aiView(oppTurnState(me), oppBook.log, oppBook.book);
          const opp = E.aiChoose(view, level);
          oppBook.book = view.book;
          const myMove = r.mv;
          const hpA = st.A.hp, hpB = st.B.hp;
          const log = seat === 'B' ? E.applyRound(st, opp, myMove) : E.applyRound(st, myMove, opp);
          pushPair(st, seat === 'B' ? opp : myMove, seat === 'B' ? myMove : opp);
          // log 是 AI 视角：actions.A = 我方动作，actions.B = AI 动作
          oppBook.log.unshift({ round: log.round, actions: { A: myMove, B: opp } });
          stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
        }
      }
    }
  }
  fs.writeFileSync(outPath, lines.join('\n') + '\n');
  console.log(`ai: ${lines.length} 条（${levels.join('/')} × 双座位 × ${games} 局，br d${depth}）→ ${outPath}`);
}

// ---------- 双头网络 ----------
let NET = null;
function loadNet(p) {
  const j = JSON.parse(fs.readFileSync(p, 'utf8'));
  NET = {
    hidden: j.hidden || 192, inDim: j.inDim || 51,
    W1: Float32Array.from(j.W1), b1: Float32Array.from(j.b1),
    W2: Float32Array.from(j.W2), b2: Float32Array.from(j.b2),
    WP: Float32Array.from(j.WP), bP: Float32Array.from(j.bP),
    WV: Float32Array.from(j.WV), bV: Float32Array.from(j.bV),
  };
  DIM = NET.inDim;
  console.error(`loaded dual net ${p}: ${NET.inDim}→${NET.hidden}→${NET.hidden}→{p3,v1}`);
}
const N1 = new Float32Array(512), N2 = new Float32Array(512);
function netForward(x) {
  const h = NET.hidden;
  for (let o = 0; o < h; o++) {
    let s = NET.b1[o]; const base = o * NET.inDim;
    for (let i = 0; i < NET.inDim; i++) s += NET.W1[base + i] * x[i];
    N1[o] = s > 0 ? s : 0;
  }
  for (let o = 0; o < h; o++) {
    let s = NET.b2[o]; const base = o * h;
    for (let i = 0; i < h; i++) s += NET.W2[base + i] * N1[i];
    N2[o] = s > 0 ? s : 0;
  }
  const p = [0, 0, 0];
  for (let o = 0; o < 3; o++) {
    let s = NET.bP[o]; const base = o * h;
    for (let i = 0; i < h; i++) s += NET.WP[base + i] * N2[i];
    p[o] = s;
  }
  let v = NET.bV[0];
  for (let i = 0; i < h; i++) v += NET.WV[i] * N2[i];
  return { logits: p, v };
}
function netPolicy(st, stale) {
  const r = netForward(obs(st, stale));
  let b = 0;
  for (let i = 1; i < 3; i++) if (r.logits[i] > r.logits[b]) b = i;
  return COLORS[b];
}

// ---------- 对局大脑 ----------
// policy: 策略头 argmax；searchN: 以价值头为叶子、策略头为唯一先验的 N 层矩阵搜索
function netLeaf(st, stale) {
  if (st.over) return st.winner === 'draw' ? 0 : (st.winner === 'B' ? 1 : -1);
  if (stale >= CFG.STALE) return 0;
  // 与 v9 叶子同构：LATE 之后用血量差，否则价值头 × 步数衰减
  if (st.round > CFG.LATE) return Math.max(-1, Math.min(1, (st.B.hp - st.A.hp) / 10)) * Math.max(0, 1 - (st.round - CFG.LATE) / 80);
  const v = netForward(obs(st, stale)).v;
  return v * Math.max(0, 1 - st.round / CFG.DECAY);
}
function netValue(st, d, stale) {
  if (st.over || d <= 0) return netLeaf(st, stale);
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let ai = 0; ai < 3; ai++) for (let pl = 0; pl < 3; pl++) {
    const c = clone(st);
    simRound(c, COLORS[pl], COLORS[ai]);
    const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
    M[ai][pl] = netValue(c, d - 1, stuck ? stale + 1 : 0);
  }
  return E.solveNash3(M).v;
}
function makeBrain(kind) {
  if (kind === 'policy') return (st, stale) => netPolicy(st, stale);
  if (kind === 'v9pure') return (st) => { const q = v9Forward(st); let b = 0; for (let i = 1; i < 3; i++) if (q[i] > q[b]) b = i; return COLORS[b]; };
  if (kind === 'mm1' || kind === 'mm2' || kind === 'mm3') {
    const d = Number(kind.slice(2));
    return (st, stale) => mmAct(st, d, stale).mv;
  }
  if (kind === 'v9n1' || kind === 'v9n2' || kind === 'v9n3') {
    const d = Number(kind.slice(3));
    return (st, stale) => nashAct(st, d, stale, false).mv;
  }
  const d = kind === 'search2' ? 2 : kind === 'search3' ? 3 : 1;
  if (kind.startsWith('phase')) {
    // 前 K 回合听策略头，之后听价值搜索（全局相位切换，而不是逐手混用）
    const K = Number(kind.slice(5));
    const search = makeBrain('search2');
    return (st, stale) => (st.round <= K ? netPolicy(st, stale) : search(st, stale));
  }
  const prior = kind.startsWith('prior') ? Number(process.env.PRIOR || 1.0) : 0;
  return (st, stale) => {
    const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let ai = 0; ai < 3; ai++) for (let pl = 0; pl < 3; pl++) {
      const c = clone(st);
      simRound(c, COLORS[pl], COLORS[ai]);
      const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
      M[ai][pl] = netValue(c, d - 1, stuck ? stale + 1 : 0);
    }
    if (kind === 'gated') {
      // 价值搜索“无差别”且策略头“很自信”时，听策略头；否则听搜索
      const GP = Number(process.env.GP || 0.9), GM = Number(process.env.GM || 0.05);
      const rowV = [0, 1, 2].map(ai => { let m = Infinity; for (let pl = 0; pl < 3; pl++) if (M[ai][pl] < m) m = M[ai][pl]; return m; });
      const order = [0, 1, 2].sort((a, b) => rowV[b] - rowV[a]);
      const lg = netForward(obs(st, stale)).logits;
      const mx = Math.max(lg[0], lg[1], lg[2]);
      const ex = lg.map(v => Math.exp(v - mx));
      const zz = ex[0] + ex[1] + ex[2];
      const pp = ex.map(v => v / zz);
      const pa = pp.indexOf(Math.max(...pp));
      if (pp[pa] >= GP && rowV[order[0]] - rowV[order[1]] <= GM) return COLORS[pa];
      // 否则按 Nash 解选
    }
    if (prior > 0) {
      const lg = netForward(obs(st, stale)).logits;
      const mx = Math.max(lg[0], lg[1], lg[2]);
      const ex = lg.map(v => Math.exp(v - mx));
      const z = ex[0] + ex[1] + ex[2];
      for (let ai = 0; ai < 3; ai++) {
        const bonus = prior * Math.log(ex[ai] / z + 1e-9);
        for (let pl = 0; pl < 3; pl++) M[ai][pl] += bonus;
      }
    }
    const sol = E.solveNash3(M);
    let b = 0;
    const p = sol.p;
    for (let i = 1; i < 3; i++) if (p[i] > p[b]) b = i;
    return COLORS[b];
  };
}

// max-min 备份（对手按最坏列走）——对照 Nash 备份
function mmValue(st, d, stale) {
  if (st.over || d <= 0) return netLeaf(st, stale);
  let best = -Infinity;
  for (let ai = 0; ai < 3; ai++) {
    let worst = Infinity;
    for (let pl = 0; pl < 3; pl++) {
      const c = clone(st);
      simRound(c, COLORS[pl], COLORS[ai]);
      const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
      const v = mmValue(c, d - 1, stuck ? stale + 1 : 0);
      if (v < worst) worst = v;
    }
    if (worst > best) best = worst;
  }
  return best;
}
function mmAct(st, d, stale) {
  let best = -Infinity, mv = COLORS[0];
  const vs = [];
  for (let ai = 0; ai < 3; ai++) {
    let worst = Infinity;
    for (let pl = 0; pl < 3; pl++) {
      const c = clone(st);
      simRound(c, COLORS[pl], COLORS[ai]);
      const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
      const v = mmValue(c, d - 1, stuck ? stale + 1 : 0);
      if (v < worst) worst = v;
    }
    vs.push(worst);
    if (worst > best) { best = worst; mv = COLORS[ai]; }
  }
  return { mv, v: best, p: vs };
}

// ---------- 363 审计 ----------
function audit(brainKind, outPath, limit) {
  const brain = makeBrain(brainKind);
  let cycles = allCycles();
  if (limit > 0) cycles = cycles.slice(0, limit);
  let fullWins = 0, seatWins = 0, draws = 0;
  const bad = [], detail = [];
  const t0 = Date.now();
  for (const cyc of cycles) {
    let w = 0;
    const seats = [];
    for (const seat of ['B', 'A']) {
      const st = newState();
      let g = 0, stale = 0;
      while (!st.over && g++ < 500) {
        const opp = cyc[(st.round - 1) % cyc.length];
        const me = seat === 'B' ? st : mirror(st);
        const mv = brain(me, stale);
        const hpA = st.A.hp, hpB = st.B.hp;
        E.applyRound(st, seat === 'B' ? opp : mv, seat === 'B' ? mv : opp);
        pushPair(st, seat === 'B' ? opp : mv, seat === 'B' ? mv : opp);
        stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
      }
      if (st.winner === 'draw') draws++;
      else if (st.winner === seat) w++;
      seatWins += st.winner === 'draw' ? 0.5 : (st.winner === seat ? 1 : 0);
      seats.push(st.winner === 'draw' ? '平' : (st.winner === seat ? '胜' : '负'));
    }
    if (w === 2) fullWins++; else { bad.push(cyc + `(${w}/2)`); detail.push({ cycle: cyc, seatB: seats[0], seatA: seats[1] }); }
  }
  const payload = {
    date: new Date().toISOString().slice(0, 10), mode: 'audit', brain: brainKind,
    cycles: cycles.length, fullWins, seatWins, draws, nonFull: bad, detail,
    seconds: +((Date.now() - t0) / 1000).toFixed(1),
  };
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));
  console.log(`审计[${brainKind}]：全胜 ${fullWins}/${cycles.length}，座位 ${seatWins}/${cycles.length * 2}，平 ${draws}，${payload.seconds}s`);
  console.log('非全胜：' + (bad.length ? bad.join(' ') : '无'));
}

// ---------- br（只在根节点取 max，往深仍用 Nash——与 amu_probe 的 363 版一致） ----------
function brRoot(st, d, stale, oppFn) {
  const opp = oppFn(st);
  let best = -Infinity, mv = COLORS[0];
  for (let ai = 0; ai < 3; ai++) {
    const c = clone(st);
    simRound(c, opp, COLORS[ai]);
    const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
    const v = nashValue(c, d - 1, stuck ? stale + 1 : 0);
    if (v > best + 1e-12) { best = v; mv = COLORS[ai]; }
  }
  return mv;
}

// ---------- 周期检测 + br 补丁（不改网络，只加一层"对手在重复"的识别） ----------
function detectAgent(brainKind, depth) {
  const fallback = makeBrain(brainKind);
  return {
    moves: [], L: null, pending: null, misses: 0, falseLocks: 0, confirmedAt: null,
    act(st, stale) {
      if (!this.L) return fallback(st, stale);
      const moves = this.moves, L = this.L;
      const oppFn = (s) => moves[(s.round - 1) % L];
      return brRoot(st, depth, stale, oppFn);
    },
    observe(m, round) {
      this.moves.push(m);
      const n = this.moves.length;
      if (this.L) {
        if (m !== this.moves[n - 1 - this.L]) { this.misses++; this.falseLocks++; this.L = null; this.pending = null; this.confirmedAt = null; }
        return;
      }
      if (this.pending) {
        if (m === this.moves[n - 1 - this.pending.L]) {
          if (++this.pending.hits >= 2) { this.L = this.pending.L; this.confirmedAt = round; this.pending = null; }
        } else this.pending = null;
        return;
      }
      for (let L = 1; L <= 5; L++) {
        if (n < 2 * L) continue;
        let ok = true;
        for (let i = L; i < n; i++) if (this.moves[i] !== this.moves[i - L]) { ok = false; break; }
        if (ok) { this.pending = { L, hits: 0 }; return; }
      }
    },
  };
}
function auditDetect(brainKind, depth, out) {
  const cycles = allCycles();
  let fullWins = 0, seatWins = 0, draws = 0, confirmSum = 0, confirms = 0, misses = 0, locks = 0;
  const bad = [];
  const t0 = Date.now();
  for (const cyc of cycles) {
    let w = 0;
    const seats = [];
    for (const seat of ['B', 'A']) {
      const st = newState();
      const agent = detectAgent(brainKind, depth);
      let g = 0, stale = 0;
      while (!st.over && g++ < 500) {
        const opp = cyc[(st.round - 1) % cyc.length];
        const me = seat === 'B' ? st : mirror(st);
        const mv = agent.act(me, stale);
        if (process.env.DBG_CYCLE === cyc && seat === 'B') console.error(`  r${st.round} 敌${opp} 我${mv} L=${agent.L} hp ${st.A.hp}/${st.B.hp}`);
        const hpA = st.A.hp, hpB = st.B.hp;
        const log = seat === 'B' ? E.applyRound(st, opp, mv) : E.applyRound(st, mv, opp);
        pushPair(st, seat === 'B' ? opp : mv, seat === 'B' ? mv : opp);
        agent.observe(opp, log.round);
        stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
      }
      if (agent.confirmedAt) { confirms++; confirmSum += agent.confirmedAt; }
      misses += agent.misses; locks += agent.falseLocks;
      if (st.winner === 'draw') draws++;
      else if (st.winner === seat) w++;
      seatWins += st.winner === 'draw' ? 0.5 : (st.winner === seat ? 1 : 0);
      seats.push(st.winner === 'draw' ? '平' : (st.winner === seat ? '胜' : '负'));
    }
    if (w === 2) fullWins++; else bad.push({ cycle: cyc, seatB: seats[0], seatA: seats[1] });
  }
  const payload = {
    date: new Date().toISOString().slice(0, 10), mode: 'audit-detect', brain: brainKind, depth,
    cycles: cycles.length, fullWins, seatWins, draws,
    confirms, avgConfirmRound: +(confirmSum / (confirms || 1)).toFixed(2), postConfirmMisses: misses, falseLocks: locks,
    nonFull: bad, seconds: +((Date.now() - t0) / 1000).toFixed(1),
  };
  fs.writeFileSync(out, JSON.stringify(payload, null, 2));
  console.log(`检测版[${brainKind}+br d${depth}]：全胜 ${fullWins}/${cycles.length}，座位 ${seatWins}/${cycles.length * 2}，平 ${draws}，${payload.seconds}s`);
  console.log(`确认 ${confirms}/726 局，平均第 ${payload.avgConfirmRound} 回合确认，确认后失配 ${misses}，误锁 ${locks}`);
  console.log('非全胜：' + (bad.length ? bad.map(b => `${b.cycle}(${b.seatB}/${b.seatA})`).join(' ') : '无'));
}

// ---------- 明牌 br 审计（对照：从第 1 回合就知道循环） ----------
function auditKnown(depth, out) {
  const cycles = allCycles();
  let fullWins = 0, seatWins = 0, draws = 0;
  const bad = [];
  for (const cyc of cycles) {
    let w = 0;
    for (const seat of ['B', 'A']) {
      const st = newState();
      const oppFn = (s) => cyc[(s.round - 1) % cyc.length];
      let g = 0, stale = 0;
      while (!st.over && g++ < 500) {
        const opp = oppFn(st);
        const me = seat === 'B' ? st : mirror(st);
        const mv = brRoot(me, depth, stale, oppFn);
        if (process.env.DBG_CYCLE === cyc && seat === 'B') console.error(`  rd${st.round} HP ${st.A.hp}/${st.B.hp} me=${mv} opp=${opp} stale=${stale}`);
        const hpA = st.A.hp, hpB = st.B.hp;
        if (seat === 'B') E.applyRound(st, opp, mv); else E.applyRound(st, mv, opp);
        pushPair(st, seat === 'B' ? opp : mv, seat === 'B' ? mv : opp);
        stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
      }
      if (st.winner === 'draw') draws++;
      else if (st.winner === seat) w++;
      seatWins += st.winner === 'draw' ? 0.5 : (st.winner === seat ? 1 : 0);
    }
    if (w === 2) fullWins++; else bad.push(cyc + `(${w}/2)`);
  }
  const payload = { mode: 'audit-known', depth, cycles: cycles.length, fullWins, seatWins, draws, nonFull: bad };
  fs.writeFileSync(out, JSON.stringify(payload, null, 2));
  console.log(`明牌 br d${depth}：全胜 ${fullWins}/${cycles.length}，座位 ${seatWins}/${cycles.length * 2}，平 ${draws}`);
  console.log('非全胜：' + (bad.length ? bad.join(' ') : '无'));
}

// ---------- 对网页 AI 双座位 ----------
function runVsAI(level, games, brainKind, aiSeat) {
  const brain = makeBrain(brainKind);
  let wins = 0, draws = 0, rounds = 0;
  for (let k = 0; k < games; k++) {
    const st = newState();
    const oppBook = { book: null, log: [] };
    let g = 0, stale = 0;
    while (!st.over && g++ < 500) {
      const me = aiSeat === 'B' ? mirror(st) : st;   // 我方视角（我坐 B）
      const view = aiView(oppTurnState(me), oppBook.log, oppBook.book);   // AI 视角（它坐 B）
      const opp = E.aiChoose(view, level);
      oppBook.book = view.book;
      const mv = brain(me, stale);
      const hpA = st.A.hp, hpB = st.B.hp;
      // 我方真实座位：AI 坐 B 时我们坐 A —— 两种座位下 mv 都必须落到我方那一列
      const log = aiSeat === 'A' ? E.applyRound(st, opp, mv) : E.applyRound(st, mv, opp);
      pushPair(st, aiSeat === 'A' ? opp : mv, aiSeat === 'A' ? mv : opp);
      oppBook.log.unshift({ round: log.round, actions: { A: mv, B: opp } });
      stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
    }
    const mySeat = aiSeat === 'B' ? 'A' : 'B';
    if (st.winner === 'draw') draws++;
    else if (st.winner === mySeat) wins++;
    rounds += st.round - 1;
  }
  return { wins, draws, games, rounds, winRate: (wins + 0.5 * draws) / games };
}

// ---------- DAgger 数据 ----------
const DAG_LEVELS = ['strong', 'rules', 'adaptive', 'v9', 'fool', 'nash'];
function genDagger(games, seed, prefixMax, outPath) {
  const rnd = makeRng(seed);
  const brain = makeBrain('policy');
  const lines = [];
  // 一半打网页 AI（教师 = br 对该 AI），一半打循环（教师 = br 对该循环）
  const cycles = allCycles();
  const total = games;
  for (let k = 0; k < total; k++) {
    const useAI = k % 2 === 0;
    const level = useAI ? DAG_LEVELS[Math.floor(rnd() * DAG_LEVELS.length)] : null;
    const cyc = useAI ? null : cycles[Math.floor(rnd() * cycles.length)];
    const off = useAI ? 0 : Math.floor(rnd() * cyc.length);
    const oppAt = (s) => cyc[(s.round - 1 + off) % cyc.length];
    const oppFn = useAI ? oppModel(level) : oppAt;
    const st = newState();
    randomPrefix(st, Math.floor(rnd() * (prefixMax + 1)), rnd);
    if (st.over) continue;
    const oppBook = { book: null, log: [] };
    let stale = 0, guard = 0;
    while (!st.over && guard++ < 80) {
      const me = st;
      const mine = brain(me, stale);                       // 当前网络出牌（on-policy 分布）
      const r = brAct(me, 3, stale, oppFn);                // 教师：br(d3) 重标注
      lines.push(JSON.stringify({
        x: obs(me, stale),
        p: [0, 1, 2].map(i => (COLORS[i] === r.mv ? 1 : 0)),
        z: r.v, src: 'dagger', mine,
      }));
      const opp = useAI ? E.aiChoose(oppTurnState(me), level) : oppAt(st.round);
      if (useAI) {
        oppBook.log.unshift({ round: st.round, actions: { A: mine, B: opp } });
      }
      const hpA = st.A.hp, hpB = st.B.hp;
      E.applyRound(st, opp, mine);
      pushPair(st, opp, mine);
      stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
    }
  }
  fs.writeFileSync(outPath, lines.join('\n') + '\n');
  console.log(`dagger: ${lines.length} 条（策略头出牌、br d3 重标注）→ ${outPath}`);
}

// ---------- 诊断：v9 的 Q 尺度 & 初始局面 αμ 值 ----------
function decodeX(x) {
  const st = {
    A: { hp: x[24] * 20, atk: x[25] * 10, dfn: x[26] * 10, cre: x[27] * 10, queue: [] },
    B: { hp: x[0] * 20, atk: x[1] * 10, dfn: x[2] * 10, cre: x[3] * 10, queue: [] },
    round: Math.round(x[48] * 60) + 1, over: false, winner: null, log: EMPTY_LOG, book: null,
    cfg: { addMed: true },
  };
  for (let q = 0; q < 5; q++) {
    for (let c = 0; c < 3; c++) {
      if (x[4 + q * 4 + c] === 1) st.B.queue.push(COLORS[c]);
      if (x[28 + q * 4 + c] === 1) st.A.queue.push(COLORS[c]);
    }
  }
  return st;
}
function vmax(st) { const q = v9Forward(st); return Math.max(q[0], q[1], q[2]); }
function qstat(file) {
  const lines = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean);
  const step = Math.max(1, Math.floor(lines.length / 20000));
  const vals = [];
  for (let i = 0; i < lines.length; i += step) vals.push(vmax(decodeX(JSON.parse(lines[i]).x)));
  vals.sort((a, b) => a - b);
  const qz = (p) => vals[Math.min(vals.length - 1, Math.floor(p * vals.length))].toFixed(3);
  console.log(`v9 maxQ: n=${vals.length}  min ${qz(0)}  p10 ${qz(0.1)}  p50 ${qz(0.5)}  p90 ${qz(0.9)}  max ${qz(0.999)}`);
}
// 把数据里的价值标签换成 v9 的 maxQ（即 356 版 αμ 真正用的叶子），供价值头蒸馏
function retarget(inFile, outFile, srcOverride) {
  const lines = fs.readFileSync(inFile, 'utf8').split('\n').filter(Boolean);
  const out = [];
  for (const line of lines) {
    const d = JSON.parse(line);
    const q = vmax(decodeX(d.x));
    d.z = Math.max(-3, Math.min(3, q));
    if (srcOverride) d.src = srcOverride;
    out.push(JSON.stringify(d));
  }
  fs.writeFileSync(outFile, out.join('\n') + '\n');
  console.log(`retarget: ${out.length} 条 → ${outFile}`);
}
function probe() {
  const st = newState();
  if (NET) {
    const r = netForward(obs(st, 0));
    const lg = r.logits, mx = Math.max(...lg), ex = lg.map(v => Math.exp(v - mx)), z = ex[0] + ex[1] + ex[2];
    console.log(`初始局面策略头: logits ${lg.map(v => v.toFixed(3))}  π ${ex.map(v => (v / z).toFixed(3))}  → ${COLORS[lg.indexOf(Math.max(...lg))]}  价值 ${r.v.toFixed(3)}`);
  }
  for (const d of [1, 2, 3]) console.log(`αμ d${d} 初始局面值: ${nashValue(st, d, 0).toFixed(4)}`);
  const cyc = 'RRGRR';
  const st2 = newState();
  const oppFn = (s) => cyc[(s.round - 1) % cyc.length];
  for (const d of [1, 2, 3, 5]) {
    const r = brAct(st2, d, 0, oppFn);
    console.log(`br d${d} vs ${cyc} 初始: 动作 ${r.mv} 值 ${r.v.toFixed(3)} 各动作 ${r.p.map(v => v.toFixed(2))}`);
  }
}

// ---------- 两个价值网络的集成蒸馏（产出新的 z 标签） ----------
function distillEns(netA, netB, inFile, outFile) {
  const A = JSON.parse(fs.readFileSync(netA, 'utf8'));
  const B = JSON.parse(fs.readFileSync(netB, 'utf8'));
  const mk = j => ({
    hidden: j.hidden,
    W1: Float32Array.from(j.W1), b1: Float32Array.from(j.b1),
    W2: Float32Array.from(j.W2), b2: Float32Array.from(j.b2),
    WP: Float32Array.from(j.WP), bP: Float32Array.from(j.bP),
    WV: Float32Array.from(j.WV), bV: Float32Array.from(j.bV),
  });
  const nets = [mk(A), mk(B)];
  const vals = [];
  const old = NET;
  for (const n of nets) { NET = n; vals.push(null); }
  const lines = fs.readFileSync(inFile, 'utf8').split('\n').filter(Boolean);
  const out = [];
  for (const line of lines) {
    const d = JSON.parse(line);
    let sum = 0;
    for (const n of nets) { NET = n; sum += netForward(d.x).v; }
    d.z = +(sum / nets.length).toFixed(4);
    out.push(JSON.stringify(d));
  }
  NET = old;
  fs.writeFileSync(outFile, out.join('\n') + '\n');
  console.log(`distill-ens: ${out.length} 条（${path.basename(netA)} + ${path.basename(netB)} 的均值）→ ${outFile}`);
}

// ---------- 诊断：策略头置信度 vs 价值搜索的领先幅度 ----------
function diag(level, games, out) {
  const search = makeBrain('search2');
  const rows = [];
  for (const seat of ['B', 'A']) {
    for (let k = 0; k < games; k++) {
      const st = newState();
      const oppBook = { book: null, log: [] };
      let stale = 0, g = 0;
      while (!st.over && g++ < 500) {
        const me = seat === 'B' ? mirror(st) : st;
        const view = aiView(oppTurnState(me), oppBook.log, oppBook.book);
        const opp = E.aiChoose(view, level);
        oppBook.book = view.book;
        // d2 价值矩阵的行最小值（对手取最坏列）
        const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        for (let ai = 0; ai < 3; ai++) for (let pl = 0; pl < 3; pl++) {
          const c = clone(me);
          simRound(c, COLORS[pl], COLORS[ai]);
          const stuck = (c.A.hp === me.A.hp && c.B.hp === me.B.hp);
          M[ai][pl] = netValue(c, 1, stuck ? stale + 1 : 0);
        }
        const rowV = [0, 1, 2].map(ai => Math.min(M[ai][0], M[ai][1], M[ai][2]));
        const sorted = rowV.slice().sort((a, b) => b - a);
        const lg = netForward(obs(me, stale)).logits;
        const mx = Math.max(lg[0], lg[1], lg[2]);
        const ex = lg.map(v => Math.exp(v - mx));
        const zz = ex[0] + ex[1] + ex[2];
        const pp = ex.map(v => v / zz);
        const pa = pp.indexOf(Math.max(...pp));
        const mv = search(me, stale);
        rows.push({ conf: pp[pa], margin: sorted[0] - sorted[1], agree: pa === COLORS.indexOf(mv) });
        const hpA = st.A.hp, hpB = st.B.hp;
        if (seat === 'A') E.applyRound(st, opp, mv); else E.applyRound(st, mv, opp);
        pushPair(st, seat === 'A' ? opp : mv, seat === 'A' ? mv : opp);
        stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
      }
    }
  }
  const mean = k => rows.reduce((a, r) => a + r[k], 0) / rows.length;
  const payload = { vs: level, n: rows.length, conf: +mean('conf').toFixed(3), margin: +mean('margin').toFixed(3),
    agree: +(rows.filter(r => r.agree).length / rows.length).toFixed(3) };
  fs.writeFileSync(out, JSON.stringify(payload, null, 2));
  console.log(`diag ${level}: n=${rows.length} 策略置信 ${payload.conf} 价值领先 ${payload.margin} 一致率 ${payload.agree}`);
}

// ---------- 轨迹打印：看清开局到底走了什么 ----------
function trace(level, brainKind, seat, out) {
  const brain = makeBrain(brainKind);
  const st = newState();
  const oppBook = { book: null, log: [] };
  let stale = 0, g = 0;
  const rows = [];
  while (!st.over && g++ < 60) {
    const me = seat === 'B' ? mirror(st) : st;
    const view = aiView(oppTurnState(me), oppBook.log, oppBook.book);
    const opp = E.aiChoose(view, level);
    const bookBefore = view.book;
    oppBook.book = view.book;
    const mv = brain(me, stale);
    const hpA = st.A.hp, hpB = st.B.hp;
    const log = seat === 'A' ? E.applyRound(st, opp, mv) : E.applyRound(st, mv, opp);
    oppBook.log.unshift({ round: log.round, actions: { A: mv, B: opp } });
    rows.push({ rd: st.round - 1, mine: mv, opp, book: !!bookBefore, hpA: st.A.hp, hpB: st.B.hp });
    pushPair(st, seat === 'A' ? opp : mv, seat === 'A' ? mv : opp);
    stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
  }
  const mine = rows.map(r => r.mine).join('');
  const theirs = rows.map(r => r.opp).join('');
  console.log(`${brainKind} vs ${level}（我坐${seat === 'B' ? 'A' : 'B'}）: 我 ${mine}  对手 ${theirs}  胜者 ${st.winner === 'draw' ? '平' : (st.winner === (seat === 'B' ? 'A' : 'B') ? '我' : '对手')}`);
  for (const r of rows.slice(0, 10)) {
    console.log(`  r${String(r.rd).padStart(2)} 我${r.mine} 敌${r.opp}${r.book ? ' [对方开局库]' : ''}  HP ${r.hpA}/${r.hpB}`);
  }
  if (out) fs.writeFileSync(out, JSON.stringify({ level, brain: brainKind, seat, mine, theirs, winner: st.winner, rows }, null, 2));
}

// ---------- 第一手价值：强制第 1 回合走某个颜色，看胜率 ----------
function firstmovePlay(brain, oppKind, seat, forced, games) {
  const rows = [];
  const n = oppKind.type === 'cycle' ? 1 : games;
  for (let k = 0; k < n; k++) {
    const st = newState();
    const oppBook = { book: null, log: [] };
    let stale = 0, g = 0, oppFirst = null;
    while (!st.over && g++ < 500) {
      const me = seat === 'B' ? mirror(st) : st;
      let opp;
      if (oppKind.type === 'cycle') opp = oppKind.cyc[(st.round - 1) % oppKind.cyc.length];
      else {
        const view = aiView(oppTurnState(me), oppBook.log, oppBook.book);
        opp = E.aiChoose(view, oppKind.level);
        oppBook.book = view.book;
      }
      const mv = (st.round === 1 && forced) ? forced : brain(me, stale);
      if (st.round === 1) oppFirst = opp;
      const hpA = st.A.hp, hpB = st.B.hp;
      const log = seat === 'A' ? E.applyRound(st, opp, mv) : E.applyRound(st, mv, opp);
      if (oppKind.type !== 'cycle') oppBook.log.unshift({ round: log.round, actions: { A: mv, B: opp } });
      pushPair(st, seat === 'A' ? opp : mv, seat === 'A' ? mv : opp);
      stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
    }
    const mySeat = seat === 'B' ? 'A' : 'B';
    const score = st.winner === 'draw' ? 0.5 : (st.winner === mySeat ? 1 : 0);
    rows.push({ oppFirst, score, rounds: st.round - 1 });
  }
  return rows;
}
function firstmove(brainKind, games, out) {
  const brain = makeBrain(brainKind);
  const cycles = allCycles();
  const levels = ['strong', 'rules', 'adaptive', 'v9', 'fool', 'nash'];
  const result = { brain: brainKind, gamesPerSeat: games, byForced: {}, cells: {} };
  const cellKey = (f, o) => `${f || '自然'}|${o}`;
  const bump = (store, key, score) => {
    if (!store[key]) store[key] = { n: 0, score: 0 };
    store[key].n++; store[key].score += score;
  };
  for (const forced of [null, 'R', 'G', 'B']) {
    const label = forced || '自然';
    const agg = { n: 0, score: 0, cycle: { n: 0, score: 0 }, ai: {} };
    for (const lv of levels) agg.ai[lv] = { n: 0, score: 0 };
    for (const cyc of cycles) for (const seat of ['B', 'A']) {
      for (const r of firstmovePlay(brain, { type: 'cycle', cyc }, seat, forced, 1)) {
        agg.n++; agg.score += r.score; agg.cycle.n++; agg.cycle.score += r.score;
        bump(result.cells, cellKey(forced, r.oppFirst), r.score);
      }
    }
    for (const lv of levels) for (const seat of ['B', 'A']) {
      for (const r of firstmovePlay(brain, { type: 'ai', level: lv }, seat, forced, games)) {
        agg.n++; agg.score += r.score;
        agg.ai[lv].n++; agg.ai[lv].score += r.score;
        bump(result.cells, cellKey(forced, r.oppFirst), r.score);
      }
    }
    result.byForced[label] = agg;
    const pct = (x) => (100 * x.score / Math.max(1, x.n)).toFixed(1);
    console.log(`第一手 ${label}: 总 ${pct(agg)}%  | 循环 ${pct(agg.cycle)}%  | ` +
      levels.map(lv => `${lv} ${pct(agg.ai[lv])}%`).join('  '));
  }
  fs.writeFileSync(out, JSON.stringify(result, null, 2));
  console.log('写入 ' + out);
}

// ---------- 统一评估：363 循环 + 六档 AI ----------
function ladder(brainKind, games, out) {
  const t0 = Date.now();
  const auditPath = out.replace(/\.json$/, '_cycles.json');
  audit(brainKind, auditPath, 0);
  const auditData = JSON.parse(fs.readFileSync(auditPath, 'utf8'));
  const ais = {};
  for (const lv of ['strong', 'rules', 'adaptive', 'v9', 'fool', 'nash']) {
    const b = runVsAI(lv, games, brainKind, 'B');
    const a = runVsAI(lv, games, brainKind, 'A');
    ais[lv] = { seatB: b, seatA: a, winRate: +((b.winRate + a.winRate) / 2).toFixed(3) };
    console.log(`  vs ${lv}: ${(ais[lv].winRate * 100).toFixed(0)}%（B ${b.wins}-${b.draws}-${games - b.wins - b.draws}, A ${a.wins}-${a.draws}-${games - a.wins - a.draws}）`);
  }
  const payload = {
    date: new Date().toISOString().slice(0, 10), brain: brainKind, gamesPerSeat: games,
    cycles: { fullWins: auditData.fullWins, total: auditData.cycles, seatWins: auditData.seatWins, draws: auditData.draws, nonFull: auditData.nonFull },
    ais, seconds: +((Date.now() - t0) / 1000).toFixed(1),
  };
  fs.writeFileSync(out, JSON.stringify(payload, null, 2));
  console.log(`ladder[${brainKind}] → ${out}`);
  return payload;
}

// ---------- main ----------
const args = process.argv.slice(2);
const getArg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const mode = getArg('--mode', 'gen-self');
const out = getArg('--out', path.join(__dirname, 'logs', `amu_league_${mode}.jsonl`));
const depth = Number(getArg('--depth', 3));
const seed = Number(getArg('--seed', 1));
const prefixMax = Number(getArg('--prefix-max', 6));
DIM = Number(getArg('--dims', 51));
if (getArg('--net', null)) loadNet(getArg('--net'));

if (mode === 'gen-self') {
  genSelf(Number(getArg('--games', 500)), seed, depth, out);
} else if (mode === 'gen-rand') {
  genRand(Number(getArg('--games', 500)), seed, out);
} else if (mode === 'gen-cycle') {
  genCycle(depth, prefixMax, seed, out);
} else if (mode === 'gen-ai') {
  const levels = (getArg('--levels', 'strong,rules,adaptive,v9,fool,nash')).split(',');
  genVsAI(levels, Number(getArg('--games', 10)), depth, prefixMax, seed, out);
} else if (mode === 'gen-dagger') {
  genDagger(Number(getArg('--games', 40)), seed, prefixMax, out);
} else if (mode === 'qstat') {
  qstat(getArg('--data', 'logs/league/lg_self_1.jsonl'));
} else if (mode === 'retarget') {
  retarget(getArg('--in', 'logs/league/lg_self_1.jsonl'), getArg('--out', 'logs/league/lg_self_1_q.jsonl'), getArg('--src', null));
} else if (mode === 'distill-ens') {
  distillEns(getArg('--net', 'amu_dual_v3.json'), getArg('--net2', 'amu_dual_v5.json'),
    getArg('--in', 'logs/league/lg_rand_31.jsonl'), getArg('--out', 'logs/league/lg_rand_ens.jsonl'));
} else if (mode === 'firstmove') {
  firstmove(getArg('--brain', 'search2'), Number(getArg('--games', 6)), out);
} else if (mode === 'trace') {
  trace(getArg('--vs', 'adaptive'), getArg('--brain', 'phase4'), getArg('--seat', 'B'), out);
} else if (mode === 'diag') {
  diag(getArg('--vs', 'adaptive'), Number(getArg('--games', 3)), out);
} else if (mode === 'ladder') {
  ladder(getArg('--brain', 'search2'), Number(getArg('--games', 10)), out);
} else if (mode === 'probe') {
  probe();
} else if (mode === 'audit-known') {
  auditKnown(Number(getArg('--depth', 5)), out);
} else if (mode === 'audit-detect') {
  auditDetect(getArg('--brain', 'phase4'), Number(getArg('--depth', 5)), out);
} else if (mode === 'audit') {
  audit(getArg('--brain', 'policy'), out, Number(getArg('--limit', 0)));
} else if (mode === 'vs') {
  const level = getArg('--vs', 'adaptive');
  const games = Number(getArg('--games', 10));
  const brainKind = getArg('--brain', 'policy');
  const b = runVsAI(level, games, brainKind, 'B');
  const a = runVsAI(level, games, brainKind, 'A');
  const payload = {
    date: new Date().toISOString().slice(0, 10), mode: 'vs', vs: level, brain: brainKind,
    gamesPerSeat: games, seatB: b, seatA: a,
    winRate: +((b.winRate + a.winRate) / 2).toFixed(3),
  };
  fs.writeFileSync(out, JSON.stringify(payload, null, 2));
  console.log(`vs ${level} [${brainKind}]: B ${b.wins}-${b.draws}-${games - b.wins - b.draws}, A ${a.wins}-${a.draws}-${games - a.wins - a.draws}, 得分率 ${(payload.winRate * 100).toFixed(1)}%`);
} else {
  throw new Error('未知 --mode ' + mode);
}
