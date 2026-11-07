#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""followup：找出击败 RRG 的长度5挑战者；精英圈循环赛 + 对抗全部≤4模式，找真正的王。"""
from itertools import product

import game as gm

cfg = gm.Config()
RRG = gm.pattern("RRG")


def score_vs(fa, fb, cap=80):
    """两个固定周期策略，两个座位。返回 (a胜, 平, b胜)。"""
    r1, _ = gm.play_game(fa, fb, cfg, cap=cap)
    r2, _ = gm.play_game(fb, fa, cfg, cap=cap)
    w1 = (r1 == 1) + (r2 == 2)
    w2 = (r1 == 2) + (r2 == 1)
    return w1, 2 - w1 - w2, w2


# 1) 长度5中击败过 RRG 的挑战者
pats5 = ["".join(t) for t in product(gm.COLORS, repeat=5)]
beaters = []
for p in pats5:
    w, d, l = score_vs(RRG, gm.pattern(p))
    if l:
        beaters.append((p, w, d, l))
print(f"== 1. 长度5中头对头击败过 RRG 的挑战者（{len(beaters)}/243）==")
for p, w, d, l in beaters:
    print(f"  {p}: RRG 对它 {w}胜 {d}平 {l}负")

# 2) 精英圈：RRG 及其相克者 + 击败者，各自 vs 全部≤4模式 + 精英互练
elite = ["RRG", "GRR", "RGR", "GGR", "GGB", "RRGR", "RGRR", "GGRR", "BBG"]
elite += [p for p, _, _, _ in beaters]
elite = list(dict.fromkeys(elite))

pats4 = ["".join(t) for L in range(1, 5) for t in product(gm.COLORS, repeat=L)]
rec = {p: [0, 0, 0] for p in elite}          # 胜 平 负
print(f"== 2. 精英圈（{len(elite)} 个）每人 vs 全部120个≤4模式（两个座位） ==")
for p in elite:
    f = gm.pattern(p)
    for q in pats4:
        if q == p:
            continue
        w, d, l = score_vs(f, gm.pattern(q), cap=60)
        rec[p][0] += w; rec[p][1] += d; rec[p][2] += l
for i, p1 in enumerate(elite):
    for p2 in elite[i + 1:]:
        w, d, l = score_vs(gm.pattern(p1), gm.pattern(p2))
        rec[p1][0] += w; rec[p1][1] += d; rec[p1][2] += l
        rec[p2][0] += l; rec[p2][1] += d; rec[p2][2] += w

print(f"  {'模式':<8}{'胜':>5}{'平':>5}{'负':>5}{'净胜':>7}")
for p in sorted(elite, key=lambda x: rec[x][0] - rec[x][2], reverse=True):
    w, d, l = rec[p]
    print(f"  {p:<8}{w:>5}{d:>5}{l:>5}{w - l:>+7}")
