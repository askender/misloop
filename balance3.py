#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""绿限定防御（作者确认：打红/蓝当轮无防御）下的 meta 重测。
对比 cre=2 vs cre=3（±创意上限8），复核：王者、蓝出场、相克环、BBGBG 状态、BBRRBR、僵局。"""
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


def sweep(pats, sv):
    rec = {p: [0, 0, 0] for p in pats}
    for i, p1 in enumerate(pats):
        f1 = gm.pattern(p1)
        for p2 in pats[i + 1:]:
            w, d, l = sv(f1, gm.pattern(p2))
            rec[p1][0] += w; rec[p1][1] += d; rec[p1][2] += l
            rec[p2][0] += l; rec[p2][1] += d; rec[p2][2] += w
    order = sorted(pats, key=lambda p: (rec[p][0] - rec[p][2], rec[p][0]), reverse=True)
    return order, rec


def comp_top(order, k=10):
    comp = [0, 0, 0]
    for p in order[:k]:
        L = len(p) * 15 // gcd(len(p), 15)
        m = p * (L // len(p))
        for i, c in enumerate(COLORS):
            comp[i] += m.count(c)
    t = sum(comp)
    return [x / t for x in comp]


def b_mainstream(order, pats):
    best, rank = None, None
    for p in pats:
        L = len(p) * 15 // gcd(len(p), 15)
        m = p * (L // len(p))
        if m.count("B") * 3 >= L:
            r = order.index(p) + 1
            if rank is None or r < rank:
                best, rank = p, r
    return best, rank


def report(name, cfg, pats, sv):
    order, rec = sweep(pats, sv)
    king = order[0]
    n_king = sum(1 for p in pats if p != king and sv(gm.pattern(king), gm.pattern(p))[2] > 0)
    w, d, l = rec[king]
    unbeaten = sum(1 for p in pats if rec[p][2] == 0)
    comp = comp_top(order)
    best_b, rank_b = b_mainstream(order, pats)
    wb, db, lb = rec[best_b]
    print(f"◆ {name}")
    print(f"  王者 {king}: {w}胜{d}平{l}负，克制者 {n_king} | 全场0负模式: {unbeaten}")
    print(f"  Top10 出场率: R {comp[0]:.0%} / G {comp[1]:.0%} / B {comp[2]:.0%}"
          f" | 蓝主力 {best_b} #{rank_b}/{len(pats)}（{wb}胜{db}平{lb}负）")
    return order, rec


print("== ① ≤4 海选（120 模式，绿限定防御）==")
sv2 = make_sv(gm.Config())
o2, r2_ = report("cre=2 hp=20", gm.Config(), pats4, sv2)
sv3 = make_sv(gm.Config(cre_start=3))
o3, r3_ = report("cre=3 hp=20", gm.Config(cre_start=3), pats4, sv3)
sv8 = make_sv(gm.Config(cre_start=3, cap_cre=8))
o8, r8_ = report("cre=3 + 创意上限8", gm.Config(cre_start=3, cap_cre=8), pats4, sv8)

print("== ② ≤5 全场（363 模式）主对比 ==")
O2, R2 = report("cre=2 hp=20", gm.Config(), pats5, sv2)
O3, R3 = report("cre=3 hp=20", gm.Config(cre_start=3), pats5, sv3)

print("== ③ 关键复核（cre=3 cap10）==")
fk = gm.pattern("BBGBG")
n = sum(1 for p in pats5 if p != "BBGBG" and sv3(fk, gm.pattern(p))[2] > 0)
w, d, l = R3["BBGBG"]
print(f"  BBGBG: 第{O3.index('BBGBG') + 1}/363名（{w}胜{d}平{l}负），克制者 {n} 个")
for x, y in (("RRG", "GRGG"), ("GRGG", "BBGBG"), ("BBGBG", "RRG")):
    w, d, l = sv3(gm.pattern(x), gm.pattern(y))
    print(f"  环 {x} vs {y}: {w}-{d}-{l}")

print("== ④ BBRRBR（用户套路）在新防御规则下 ==")
def bbrrbr(my, opp, rd):
    if rd <= 2: return "B"
    if rd <= 4: return "R"
    return "B" if rd % 2 == 1 else "R"
W = D = L = 0
cnt = []
for p in pats5:
    w, d, l = sv8(bbrrbr, gm.pattern(p))
    W += w; D += d; L += l
    if l: cnt.append(p)
print(f"  BBRRBR（cre3+创意上限8）: {W}胜 {D}平 {L}负 / 726 局"
      f"（分出胜负胜率 {W / (W + L):.0%}），克制者 {len(cnt)} 个")
w, d, l = sv8(bbrrbr, gm.pattern("GRGG"))
print(f"  vs GRGG: {w}-{d}-{l}（绿堆叠依旧克制）")
