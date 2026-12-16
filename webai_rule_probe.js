#!/usr/bin/env node
// 测量六个网页 AI 在 add_med 开/关下的出牌结构（颜色分布与连击触发次数）。
// 用法：node webai_rule_probe.js > logs/webai_rule_probe_2026-12-16.json
const fs = require('fs');
const path = require('path');
const HTML = fs.readFileSync(path.join(__dirname, 'docs', '意识迷途-可玩版.html'), 'utf8');
const CORE_START = HTML.indexOf('const COLORS'), CORE_END = HTML.indexOf('// ===== UI =====');
const V9_START = HTML.indexOf('let V9_WEIGHTS = null;'), V9_END = HTML.indexOf('const AI_DESC = {');
const B64 = (HTML.match(/<script id="v9-weights"[^>]*>([\s\S]*?)<\/script>/) || [])[1] || '';
const E = new Function('document', HTML.slice(CORE_START, CORE_END) + '\n' + HTML.slice(V9_START, V9_END) +
  '\nreturn {makeState, applyRound, aiChoose};')({ getElementById: id => id === 'v9-weights' ? { textContent: B64 } : null });

const LEVELS = ['strong', 'rules', 'adaptive', 'v9', 'fool', 'nash'];
const CYCLES = ['GGBB', 'BRRBB', 'BGRB'];

function play(level, cyc, addMed, aiSeat) {
  const st = E.makeState(addMed);
  const stats = { acts: { R: 0, G: 0, B: 0 }, tags: {}, rounds: 0 };
  let g = 0;
  while (!st.over && g++ < 500) {
    const mv = aiSeat === 'B' ? E.aiChoose(st, level) : (() => {
      const ms = { A: st.B, B: st.A, round: st.round, over: st.over, winner: st.winner,
        log: st.log.map(l => ({ round: l.round, actions: { A: l.actions.B, B: l.actions.A } })), book: null, cfg: st.cfg };
      return E.aiChoose(ms, level);
    })();
    const opp = cyc[(st.round - 1) % cyc.length];
    const log = aiSeat === 'B' ? E.applyRound(st, opp, mv) : E.applyRound(st, mv, opp);
    st.log.unshift(log);
    stats.acts[mv]++;
    const own = log.outs[aiSeat];
    for (const t of own.tags) {
      const key = t.startsWith('三色+') ? '三色' : t;
      stats.tags[key] = (stats.tags[key] || 0) + 1;
      if (t.startsWith('三色+')) stats.medSum = (stats.medSum || 0) + Number(t.slice(3));
    }
    stats.rounds++;
  }
  const win = st.winner === 'draw' ? 0.5 : (st.winner === aiSeat ? 1 : 0);
  return { stats, win };
}

const out = { date: new Date().toISOString().slice(0, 10), cycles: CYCLES, levels: {} };
for (const level of LEVELS) {
  out.levels[level] = {};
  for (const addMed of [true, false]) {
    const agg = { games: 0, wins: 0, rounds: 0, acts: { R: 0, G: 0, B: 0 }, tags: {} };
    for (const cyc of CYCLES) {
      for (const seat of ['B', 'A']) {
        const { stats, win } = play(level, cyc, addMed, seat);
        agg.games++; agg.wins += win; agg.rounds += stats.rounds;
        for (const k of ['R', 'G', 'B']) agg.acts[k] += stats.acts[k];
        for (const [t, n] of Object.entries(stats.tags)) agg.tags[t] = (agg.tags[t] || 0) + n;
        agg.medSum = (agg.medSum || 0) + (stats.medSum || 0);
      }
    }
    const total = agg.acts.R + agg.acts.G + agg.acts.B;
    agg.share = { R: +(agg.acts.R / total).toFixed(3), G: +(agg.acts.G / total).toFixed(3), B: +(agg.acts.B / total).toFixed(3) };
    agg.winRate = +(agg.wins / agg.games).toFixed(3);
    out.levels[level][addMed ? 'addMed' : 'noAddMed'] = agg;
  }
}
console.log(JSON.stringify(out, null, 1));
