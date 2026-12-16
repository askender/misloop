#!/usr/bin/env node
// 第 0 步收尾的两个验证：
//   A) 周期检测 + 确认 + br5（不再预先告诉它循环）→ 跑 363 循环
//   B) br 把网页 AI 当对手模型直接调用 → 对六档 AI 双座位评估
//
// 用法：
//   node amu_step1.js --mode detect --depth 5
//   node amu_step1.js --mode vs --vs v9 --depth 5 --games 10
//   node amu_step1.js --mode vs --vs adaptive --depth 2 --games 10

const fs = require('fs');
const path = require('path');

const HTML = fs.readFileSync(path.join(__dirname, 'docs', '意识迷途-可玩版.html'), 'utf8');
const CORE_START = HTML.indexOf('const COLORS'), CORE_END = HTML.indexOf('// ===== UI =====');
const V9_START = HTML.indexOf('let V9_WEIGHTS = null;'), V9_END = HTML.indexOf('const AI_DESC = {');
if ([CORE_START, CORE_END, V9_START, V9_END].some(x => x < 0)) throw new Error('页面结构已变');
const B64 = (HTML.match(/<script id="v9-weights"[^>]*>([\s\S]*?)<\/script>/) || [])[1] || '';
const E = new Function('document', HTML.slice(CORE_START, CORE_END) + '\n' + HTML.slice(V9_START, V9_END) +
  '\nreturn {COLORS, makeState, simulateRound, applyRound, endCheck, solveNash3, getV9, aiChoose};')(
  { getElementById: id => (id === 'v9-weights' ? { textContent: B64 } : null) }
);

const W = E.getV9();
const COLORS = E.COLORS;
const IDX = { R: 0, G: 1, B: 2 };
const EMPTY_LOG = [];

// ---------- v9 前向 ----------
const OBS = new Float32Array(49), H1 = new Float32Array(128), H2 = new Float32Array(128), Q = new Float32Array(3);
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
function v9Action(st) {
  const q = forward(st);
  let b = 0;
  for (let i = 1; i < 3; i++) if (q[i] > q[b]) b = i;
  return COLORS[b];
}

// ---------- 51 维观测 ----------
const X51 = new Float32Array(51);
function encode51(agent, opp, rd, stale) {
  X51.fill(0);
  X51[0] = agent.hp / 20; X51[1] = agent.atk / 10; X51[2] = agent.dfn / 10; X51[3] = agent.cre / 10;
  for (let i = 0; i < agent.queue.length && i < 5; i++) X51[4 + i * 4 + IDX[agent.queue[i]]] = 1;
  X51[24] = opp.hp / 20; X51[25] = opp.atk / 10; X51[26] = opp.dfn / 10; X51[27] = opp.cre / 10;
  for (let i = 0; i < opp.queue.length && i < 5; i++) X51[28 + i * 4 + IDX[opp.queue[i]]] = 1;
  X51[48] = rd / 60; X51[49] = 1; X51[50] = Math.min(1, stale / 20);
  return X51;
}

// ---------- 搜索 ----------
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
  let v;
  if (st.round > CFG.LATE) v = Math.max(-1, Math.min(1, (st.B.hp - st.A.hp) / 10));
  else { const q = forward(st); v = Math.max(q[0], q[1], q[2]); }
  return CFG.DECAY > 0 ? v * Math.max(0, 1 - st.round / CFG.DECAY) : v;
}
// oppFn(st) 必须返回对手在 st 这一回合的真实动作；为 null 时解矩阵 Nash
function value(st, d, stale, oppFn) {
  if (st.over || d <= 0) return leaf(st, stale);
  if (oppFn) {
    const opp = oppFn(st);
    let best = -Infinity;
    for (let ai = 0; ai < 3; ai++) {
      const c = clone(st);
      E.simulateRound(c, opp, COLORS[ai]);
      const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
      const v = value(c, d - 1, stuck ? stale + 1 : 0, oppFn);
      if (v > best) best = v;
    }
    return best;
  }
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let ai = 0; ai < 3; ai++) for (let pl = 0; pl < 3; pl++) {
    const c = clone(st);
    E.simulateRound(c, COLORS[pl], COLORS[ai]);
    const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
    M[ai][pl] = value(c, d - 1, stuck ? stale + 1 : 0, null);
  }
  return E.solveNash3(M).v;
}
function choose(st, d, stale, oppFn) {
  if (oppFn) {
    const opp = oppFn(st);
    let best = -Infinity, mv = COLORS[0];
    for (let ai = 0; ai < 3; ai++) {
      const c = clone(st);
      E.simulateRound(c, opp, COLORS[ai]);
      const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
      const v = value(c, d - 1, stuck ? stale + 1 : 0, oppFn);
      if (v > best + 1e-12) { best = v; mv = COLORS[ai]; }
    }
    return mv;
  }
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let ai = 0; ai < 3; ai++) for (let pl = 0; pl < 3; pl++) {
    const c = clone(st);
    E.simulateRound(c, COLORS[pl], COLORS[ai]);
    const stuck = (c.A.hp === st.A.hp && c.B.hp === st.B.hp);
    M[ai][pl] = value(c, d - 1, stuck ? stale + 1 : 0, null);
  }
  const sol = E.solveNash3(M);
  let b = 0;
  for (let i = 1; i < 3; i++) if (sol.p[i] > sol.p[b]) b = i;
  return COLORS[b];
}
function mirror(st) {
  return {
    A: st.B, B: st.A, round: st.round, over: st.over,
    winner: st.winner === 'A' ? 'B' : st.winner === 'B' ? 'A' : st.winner,
    log: EMPTY_LOG, book: null, cfg: st.cfg,
  };
}

// ---------- A：周期检测 + 确认 + br ----------
const DETECT = { CONFIRM: Number(process.env.CONFIRM || 2), MAXL: 5 };
const FALLBACK = process.env.FALLBACK || 'v9';   // 未确认时用 v9 还是 αμ(d3)
function detectAgent(depth) {
  return {
    moves: [],          // 观察到的对手动作（按回合顺序）
    L: null,
    pending: null,
    confirmedAt: null,
    misses: 0,
    falseLocks: 0,
    actB(st) {
      // 未确认：回退 v9；确认后：br + 预测窗口
      if (!this.L) return FALLBACK === 'nash' ? choose(st, 3, 0, null) : v9Action(st);
      const moves = this.moves, L = this.L;
      // 对手从第 1 回合起就是这个周期，第 r 回合的动作 = moves[(r-1) % L]
      const oppFn = (s) => moves[(s.round - 1) % L];
      return choose(st, depth, 0, oppFn);
    },
    actA(st) { return this.actB(mirror(st)); },
    observe(oppMove, round) {
      this.moves.push(oppMove);
      const n = this.moves.length;
      if (this.L) {
        // 用窗口预测本回合（预测在上一回合已经由 actB 使用；这里只校验）
        const pred = this.moves[n - 1 - this.L];
        if (oppMove !== pred) {
          if (process.env.DBG) console.log('MISS', JSON.stringify({ L: this.L, round, moves: this.moves.join(''), pred, oppMove }));
          this.misses++;
          this.falseLocks++;
          this.L = null;
          this.confirmedAt = null;
        }
        return;
      }
      if (this.pending) {
        const pred = this.moves[n - 1 - this.pending.L];
        if (oppMove === pred) {
          this.pending.hits++;
          if (this.pending.hits >= DETECT.CONFIRM) {
            this.L = this.pending.L;
            if (process.env.DBG) console.log('LOCK', JSON.stringify({ L: this.L, round, moves: this.moves.join('') }));
            this.confirmedAt = round;
            this.pending = null;
          }
        } else {
          this.pending = null;
        }
        return;
      }
      // 尝试发现候选周期：至少观察 2 个周期，且“整段历史”都满足 moves[i]==moves[i-L]
      // （只看最近 2L 会在 GRRRR 这种后缀重复的循环上误锁 L=1）
      for (let L = 1; L <= DETECT.MAXL; L++) {
        if (n < 2 * L) continue;
        let ok = true;
        for (let i = L; i < n; i++) if (this.moves[i] !== this.moves[i - L]) { ok = false; break; }
        if (ok) {
          if (DETECT.CONFIRM <= 0) { this.L = L; this.confirmedAt = round; }
          else this.pending = { L, hits: 0 };
          return;
        }
      }
    },
  };
}

// ---------- B：把网页 AI 当对手模型 ----------
function modelOpp(level) {
  return (st) => E.aiChoose(mirror(st), level);
}

// ---------- 记录 br 对某 AI 的走法 ----------
function genPolicyVs(level, games, depth, outPath) {
  const lines = [];
  for (let k = 0; k < games; k++) {
    const st = E.makeState(true);
    let g = 0, stale = 0;
    const oppFn = modelOpp(level);
    while (!st.over && g++ < 60) {
      const oppState = { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
      const oppMove = E.aiChoose(oppState, level);
      const mv = choose(st, depth, stale, oppFn);   // br 动作（我们坐 B）
      const x = Array.from(encode51(st.B, st.A, st.round - 1, stale)).map(v => +v.toFixed(4));
      const onehot = [0, 0, 0]; onehot[COLORS.indexOf(mv)] = 1;
      lines.push(JSON.stringify({ x, p: onehot }));
      const hpA = st.A.hp, hpB = st.B.hp;
      E.applyRound(st, oppMove, mv);
      stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
    }
  }
  fs.writeFileSync(outPath, lines.join('\n') + '\n');
  console.log(`写入 ${outPath}: ${lines.length} 条（${games} 局 vs ${level}, br d${depth}）`);
}

// ---------- 对局 ----------
function runCycle(cyc, depth, aiSeat, agentFactory) {
  const st = E.makeState(true);
  const agent = agentFactory();
  let g = 0, stale = 0;
  while (!st.over && g++ < 500) {
    const oppMove = cyc[(st.round - 1) % cyc.length];
    let a, b;
    if (aiSeat === 'B') { a = oppMove; b = agent.actB(st); }
    else { a = agent.actA(st); b = oppMove; }
    const hpA = st.A.hp, hpB = st.B.hp;
    const log = E.applyRound(st, a, b);
    st.log.unshift({ round: log.round, actions: log.actions, hpBefore: { A: 0, B: 0 }, hpAfter: { A: 0, B: 0 }, dmg: { A: 0, B: 0 }, pops: [], over: log.over, winner: log.winner });
    agent.observe(oppMove, log.round);
    stale = (st.A.hp === hpA && st.B.hp === hpB) ? stale + 1 : 0;
  }
  return {
    win: st.winner === 'draw' ? 0.5 : (st.winner === aiSeat ? 1 : 0),
    rounds: st.round - 1,
    confirmedAt: agent.confirmedAt,
    misses: agent.misses,
    locks: agent.falseLocks,
  };
}

function runVsAI(level, depth, games, aiSeat) {
  let wins = 0, draws = 0, rounds = 0;
  for (let k = 0; k < games; k++) {
    const st = E.makeState(true);
    let g = 0, stale = 0;
    const oppFn = modelOpp(level);
    while (!st.over && g++ < 500) {
      // 对手动作：把“对手”摆到 B 位再问它
      const oppState = aiSeat === 'B'
        ? { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg }
        : { A: st.A, B: st.B, round: st.round, over: st.over, winner: st.winner, log: EMPTY_LOG, book: null, cfg: st.cfg };
      const oppMove = E.aiChoose(oppState, level);
      let a, b;
      if (aiSeat === 'B') { a = oppMove; b = choose(st, depth, stale, oppFn); }
      else { a = choose(mirror(st), depth, stale, oppFn); b = oppMove; }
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
  const mode = getArg('--mode', 'detect');
  const depth = Number(getArg('--depth', 5));
  const outPath = getArg('--out', path.join(__dirname, 'logs', `amu_step1_${mode}.json`));

  if (mode === 'detect') {
    const cycles = allCycles();
    const t0 = Date.now();
    let fullWins = 0, seatWins = 0, draws = 0, confirmed = 0, sumConfirmRound = 0, misses = 0, locks = 0;
    const rows = [];
    for (const c of cycles) {
      const b = runCycle(c, depth, 'B', () => detectAgent(depth));
      const a = runCycle(c, depth, 'A', () => detectAgent(depth));
      const w = b.win + a.win;
      seatWins += w;
      draws += (b.win === 0.5 ? 1 : 0) + (a.win === 0.5 ? 1 : 0);
      for (const r of [b, a]) {
        if (r.confirmedAt) { confirmed++; sumConfirmRound += r.confirmedAt; }
        misses += r.misses; locks += r.locks;
      }
      if (w === 2) fullWins++;
      else rows.push({ cycle: c, seatB: b.win, seatA: a.win, confirmedAt: [b.confirmedAt, a.confirmedAt], misses: b.misses + a.misses });
    }
    const payload = {
      date: new Date().toISOString().slice(0, 10), mode: 'detect', depth,
      cycles: cycles.length, fullWins, seatWins, draws,
      confirmedGames: confirmed, avgConfirmRound: +(sumConfirmRound / (confirmed || 1)).toFixed(2),
      postConfirmMisses: misses, falseLocks: locks,
      nonFull: rows, seconds: +((Date.now() - t0) / 1000).toFixed(1),
    };
    fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));
    console.log(`检测版：全胜 ${fullWins}/${cycles.length}，座位 ${seatWins}/${cycles.length * 2}，平 ${draws}`);
    console.log(`确认 ${confirmed}/${cycles.length * 2} 局，平均第 ${payload.avgConfirmRound} 回合确认；确认后失配 ${misses}`);
    console.log('非全胜：' + (rows.length ? rows.map(r => `${r.cycle}(${r.seatB}/${r.seatA},@${r.confirmedAt})`).join(' ') : '无'));
    console.log('写入 ' + outPath);
    return;
  }

  if (mode === 'gen-policy') {
    const level = getArg('--vs', 'adaptive');
    const games = Number(getArg('--games', 50));
    genPolicyVs(level, games, depth, getArg('--out', path.join(__dirname, 'logs', `amu_pol_${level}.jsonl`)));
    return;
  }
  if (mode === 'vs') {
    const level = getArg('--vs', 'v9');
    const games = Number(getArg('--games', 10));
    const t0 = Date.now();
    const b = runVsAI(level, depth, games, 'B');
    const a = runVsAI(level, depth, games, 'A');
    const payload = {
      date: new Date().toISOString().slice(0, 10), mode: 'vs', vs: level, depth, gamesPerSeat: games,
      seatB: b, seatA: a,
      winRate: +((b.winRate + a.winRate) / 2).toFixed(3),
      seconds: +((Date.now() - t0) / 1000).toFixed(1),
    };
    fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));
    console.log(`br(d${depth}) vs ${level}: 座位B ${b.wins}-${b.draws}-${b.games - b.wins - b.draws}，座位A ${a.wins}-${a.draws}-${a.games - a.wins - a.draws}，得分率 ${(payload.winRate * 100).toFixed(1)}%`);
    console.log('写入 ' + outPath);
    return;
  }
  throw new Error('未知 --mode ' + mode);
}

main();
