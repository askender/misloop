#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""削蓝旋钮测试：cre=3 下创意属性上限 10/8/7/6 对平衡的影响。
关注：王者、蓝主力名次、Top10 蓝出场率、相克环（尤其 GRGG 是否重新克制 BBGBG）、
BBGBG 的克制者数量。"""
from itertools import product
from math import gcd

import game as gm
from game import COLORS

pats4 = ["".join(t) for L in range(1, 5) for t in product(COLORS, repeat=L)]
pats5 = ["".join(t) for L in range(1, 6) for t in product(COLORS, repeat=L)]


def make_sv(cfg):
    def sv(fa, fb, cap=100):
        r1, _ = gm.play_game(fa, fb, cfg, cap=cap)
        r2, _ = gm.play_game(fb, fa, cfg, cap=cap)
        w1 = (r1 == 1) + (r2 == 2)
        w2 = (r1 == 2) + (r2 == 1)
        return w1, 2 - w1 - w2, w2
    return sv


def b_mainstream(order, pats):
    """蓝占比≥1/3 的最好名次。"""
    best, rank = None, None
    for p in pats:
        L = len(p) * 15 // gcd(len(p), 15)
        moves = p * (L // len(p))
        if moves.count("B") * 3 >= L:
            r = order.index(p) + 1
            if rank is None or r < rank:
                best, rank = p, r
    return best, rank


for cc in (10, 8, 7, 6):
    cfg = gm.Config(cre_start=3, cap_cre=cc)
    sv = make_sv(cfg)
    rec = {p: [0, 0, 0] for p in pats4}
    for i, p1 in enumerate(pats4):
        f1 = gm.pattern(p1)
        for p2 in pats4[i + 1:]:
            w, d, l = sv(f1, gm.pattern(p2))
            rec[p1][0] += w; rec[p1][1] += d; rec[p1][2] += l
            rec[p2][0] += l; rec[p2][1] += d; rec[p2][2] += w
    order = sorted(pats4, key=lambda p: (rec[p][0] - rec[p][2], rec[p][0]), reverse=True)
    best_b, rank_b = b_mainstream(order, pats4)
    comp = [0, 0, 0]
    for p in order[:10]:
        L = len(p) * 15 // gcd(len(p), 15)
        moves = p * (L // len(p))
        for i, c in enumerate(COLORS):
            comp[i] += moves.count(c)
    tot = sum(comp)
    circle = []
    for x, y in (("RRG", "GRGG"), ("GRGG", "BBGBG"), ("BBGBG", "RRG")):
        w, d, l = sv(gm.pattern(x), gm.pattern(y))
        circle.append(f"{x}>{y} {w}-{d}-{l}")
    fk = gm.pattern("BBGBG")
    n_beat = sum(1 for p in pats5 if p != "BBGBG" and sv(fk, gm.pattern(p))[2] > 0)
    print(f"◆ cre=3, 创意上限={cc}")
    print(f"  ≤4王者: {order[0]}（{rec[order[0]][0]}胜{rec[order[0]][2]}负）| "
          f"蓝主力: {best_b} 第{rank_b}/120名 | Top10蓝出场率 {comp[2] / tot:.0%}")
    print(f"  相克环: {' | '.join(circle)}")
    print(f"  BBGBG 在≤5的克制者: {n_beat} 个")
