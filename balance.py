#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""平衡性对比（属性上限10）：
  A. 无绝对优势组合 —— 王者的克制者数量、对全场胜率（0 克制者 = 退化，如 v1 纯绿 / 穿透蓝）
  B. 每种颜色都有不错的出场机会 —— 各色"主力"（占比≥1/3）套路的最好名次与战绩、
     顶级套路的颜色出场率、Nash 均衡根混合
对比 hp20+cre2 vs hp20+cre3，附 cre4（蓝加强）与 cre上限6（削蓝旋钮）两个参照。"""
from math import gcd
from itertools import product

import game as gm
from game import COLORS


def score_vs(fa, fb, cfg, cap=100):
    r1, _ = gm.play_game(fa, fb, cfg, cap=cap)
    r2, _ = gm.play_game(fb, fa, cfg, cap=cap)
    w1 = (r1 == 1) + (r2 == 2)
    w2 = (r1 == 2) + (r2 == 1)
    return w1, 2 - w1 - w2, w2


def sweep(pats, cfg, cap=100):
    rec = {p: [0, 0, 0] for p in pats}
    for i, p1 in enumerate(pats):
        f1 = gm.pattern(p1)
        for p2 in pats[i + 1:]:
            w, d, l = score_vs(f1, gm.pattern(p2), cfg, cap)
            rec[p1][0] += w; rec[p1][1] += d; rec[p1][2] += l
            rec[p2][0] += l; rec[p2][1] += d; rec[p2][2] += w
    order = sorted(pats, key=lambda p: (rec[p][0] - rec[p][2], rec[p][0]), reverse=True)
    return order, rec


def counts_over_15(p):
    """按周期展开到 15 的公倍数长度，统计各色出牌次数。"""
    L = len(p) * 15 // gcd(len(p), 15)
    moves = p * (L // len(p))
    return [moves.count(c) for c in COLORS], L


def color_metrics(order, rec, pats):
    per_color = {}
    for i, c in enumerate(COLORS):
        cands = [p for p in pats if counts_over_15(p)[0][i] * 3 >= counts_over_15(p)[1]]
        if cands:
            best = min(cands, key=lambda p: order.index(p))
            w, d, l = rec[best]
            per_color[c] = (order.index(best) + 1, len(pats), w, d, l, best)
        else:
            per_color[c] = None
    comp = [0, 0, 0]
    for p in order[:10]:
        cs, _ = counts_over_15(p)
        for i in range(3):
            comp[i] += cs[i]
    tot = sum(comp)
    return per_color, [x / tot for x in comp]


def king_metrics(order, rec, pats, cfg):
    king = order[0]
    w, d, l = rec[king]
    beaters = [p for p in pats if p != king
               and score_vs(gm.pattern(king), gm.pattern(p), cfg)[2] > 0]
    return king, w, d, l, beaters


def report(name, cfg, pats):
    print(f"◆ {name}")
    order, rec = sweep(pats, cfg)
    king, w, d, l, beaters = king_metrics(order, rec, pats, cfg)
    print(f"  王者 {king}: {w}胜 {d}平 {l}负（分出胜负时胜率 {w / (w + l):.0%}），"
          f"克制者 {len(beaters)} 个 {beaters[:6]}{' …' if len(beaters) > 6 else ''}")
    per_color, comp = color_metrics(order, rec, pats)
    for c in COLORS:
        m = per_color[c]
        if m:
            rank, tot, w2, d2, l2, best = m
            print(f"  {c}色主力: {best} 第{rank}/{tot}名（{w2}胜 {d2}平 {l2}负）")
        else:
            print(f"  {c}色主力: 不存在任何占比≥1/3的套路")
    print(f"  Top10 套路颜色出场率: R {comp[0]:.0%} / G {comp[1]:.0%} / B {comp[2]:.0%}")
    return order, rec


pats4 = ["".join(t) for L in range(1, 5) for t in product(COLORS, repeat=L)]
pats5 = ["".join(t) for L in range(1, 6) for t in product(COLORS, repeat=L)]

print("=" * 72)
print("① ≤4 海选（120 模式，属性上限10，严格5格）")
report("cre=2 hp=20", gm.Config(), pats4)
report("cre=3 hp=20", gm.Config(cre_start=3), pats4)
report("cre=4 hp=20（蓝加强参照）", gm.Config(cre_start=4), pats4)
report("cre=3 + 创意上限6（削蓝旋钮）", gm.Config(cre_start=3, cap_cre=6), pats4)

print("=" * 72)
print("② ≤5 全场（363 模式）主对比")
report("cre=2 hp=20", gm.Config(), pats5)
report("cre=3 hp=20", gm.Config(cre_start=3), pats5)

print("=" * 72)
print("③ Nash 均衡根混合（属性上限10）")
import nash  # noqa: E402

for name, cfg in (("cre=2", gm.Config()), ("cre=3", gm.Config(cre_start=3))):
    solve = nash.nash_factory(6, cfg)
    for d in (5, 6):
        v, p, q = solve(gm.start(cfg), gm.start(cfg), d)
        print(f"  [{name} 深度{d}] R/G/B = {nash.pct(p)} | 熵 {nash.entropy(p):.2f} bit"
              f" | 价值 {v:+.2f}")

print("=" * 72)
print("④ 相克环复核（cre=3 cap10）")
cfg3 = gm.Config(cre_start=3)
for a, b in (("RRG", "GRGG"), ("GRGG", "BBGBG"), ("BBGBG", "RRG")):
    w, d, l = score_vs(gm.pattern(a), gm.pattern(b), cfg3)
    print(f"  {a} vs {b}: {w}-{d}-{l}")
