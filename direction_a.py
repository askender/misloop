#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""方向 A 实验：双绿当轮攻击 = 防御力 + k（或 dfn+atk+cre 求和模式）。
在 v2.1 基准（cre=2 + every=2 + 三连完全无效 + 上限10）之上扫描。"""
from itertools import product
from math import gcd
import sys

import game as gm
from game import COLORS

pats5 = ["".join(t) for L in range(1, 6) for t in product(COLORS, repeat=L)]


def make_sv(cfg):
    def sv(fa, fb, cap=150):
        r1, _ = gm.play_game(fa, fb, cfg, cap=cap)
        r2, _ = gm.play_game(fb, fa, cfg, cap=cap)
        w1 = (r1 == 1) + (r2 == 2)
        w2 = (r1 == 2) + (r2 == 1)
        return w1, 2 - w1 - w2, w2
    return sv


def sweep5(sv):
    rec = {p: [0, 0, 0] for p in pats5}
    for i, p1 in enumerate(pats5):
        f1 = gm.pattern(p1)
        for p2 in pats5[i + 1:]:
            w, d, l = sv(f1, gm.pattern(p2))
            rec[p1][0] += w; rec[p1][1] += d; rec[p1][2] += l
            rec[p2][0] += l; rec[p2][1] += d; rec[p2][2] += w
    order = sorted(pats5, key=lambda p: (rec[p][0] - rec[p][2], rec[p][0]), reverse=True)
    return order, rec


def analyze(name, cfg):
    sv = make_sv(cfg)
    order, rec = sweep5(sv)
    king = order[0]
    n_king = sum(1 for p in pats5 if p != king and sv(gm.pattern(king), gm.pattern(p))[2] > 0)
    wk, dk, lk = rec[king]
    zero = sum(1 for p in pats5 if rec[p][2] == 0)
    comp = [0, 0, 0]
    for p in order[:10]:
        L = len(p) * 15 // gcd(len(p), 15)
        m = p * (L // len(p))
        for i, c in enumerate(COLORS):
            comp[i] += m.count(c)
    t = sum(comp)
    ranks = {}
    for p in ("BBGBG", "RRG", "GRGG", "RRRG"):
        ranks[p] = (order.index(p) + 1, rec[p][0], rec[p][1], rec[p][2])
    print(f"◆ {name}")
    print(f"  王者 {king}: {wk}胜{dk}平{lk}负，克制者 {n_king} | 0负模式: {zero}")
    print(f"  Top10: R{comp[0]/t:.0%}/G{comp[1]/t:.0%}/B{comp[2]/t:.0%}")
    for p, (rk, w, d, l) in ranks.items():
        print(f"    {p:<6} 第{rk}/363名（{w}胜 {d}平 {l}负）")
    w1, d1, l1 = sv(gm.pattern("BBGBG"), gm.pattern("RRG"))
    w2, d2, l2 = sv(gm.pattern("RRG"), gm.pattern("GRGG"))
    w3, d3, l3 = sv(gm.pattern("GRGG"), gm.pattern("BBGBG"))
    print(f"  三角: BBGBG>RRG {w1}-{d1}-{l1} | RRG>GRGG {w2}-{d2}-{l2} | GRGG>BBGBG {w3}-{d3}-{l3}")
    return order, rec


if __name__ == "__main__":
    variants = sys.argv[1:] or ["k1"]
    for v in variants:
        if v == "k1":
            analyze("every=2, k=1", gm.Config(cre_upgrade_every=2, gg_bonus_k=1))
        elif v == "k2":
            analyze("every=2, k=2", gm.Config(cre_upgrade_every=2, gg_bonus_k=2))
        elif v == "k3":
            analyze("every=2, k=3", gm.Config(cre_upgrade_every=2, gg_bonus_k=3))
        elif v == "sum":
            analyze("every=2, 求和(dfn+atk+cre)", gm.Config(cre_upgrade_every=2, gg_sum_mode=True))
        elif v == "e1k1":
            analyze("every=1, k=1", gm.Config(gg_bonus_k=1))
        elif v == "e1sum":
            analyze("every=1, 求和", gm.Config(gg_sum_mode=True))
