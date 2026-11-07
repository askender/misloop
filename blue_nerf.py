#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""削蓝新旋钮：cre_upgrade_every=2（每2个蓝色弹出才+1创意）。
问题：是否一下子削弱很多？B 的出场几率是否极度降低？
对比 cre=3/every=1（蓝 #2、仅2负）与 cre=3/every=2，参照 cre=2（蓝边缘化）。"""
from itertools import product
from math import gcd

import game as gm
from game import COLORS

pats5 = ["".join(t) for L in range(1, 6) for t in product(COLORS, repeat=L)]
pats4 = ["".join(t) for L in range(1, 5) for t in product(COLORS, repeat=L)]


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


print("== ① 机制验证：BBGBG 的创意力成长轨迹（每回合弹出后） ==")
for every in (1, 2):
    cfg = gm.Config(cre_start=3, cre_upgrade_every=every)
    a = gm.start(cfg)
    tr = []
    for rd, c in enumerate("BBGBGBBGBGBBGBGBBGBG", 1):
        if len(a.queue) == 5:
            a = gm._upgraded(a, a.queue[0], cfg)
            a = gm.replace(a, queue=a.queue[1:])
        a = gm.replace(a, queue=a.queue + (c,))
        tr.append(a.cre)
    print(f"  every={every}: 创意 r1→r20 = {tr}")

print("== ② cre=3 + every=2：≤5 全场（363 模式） ==")
cfg = gm.Config(cre_start=3, cre_upgrade_every=2)
sv = make_sv(cfg)
order, rec = sweep(pats5, sv)
for p in order[:6]:
    w, d, l = rec[p]
    print(f"  {p:<6} {w}胜 {d}平 {l}负")
king = order[0]
n_king = sum(1 for p in pats5 if p != king and sv(gm.pattern(king), gm.pattern(p))[2] > 0)
w, d, l = rec[king]
print(f"  王者 {king}: {w}胜{d}平{l}负，克制者 {n_king} 个")
comp = comp_top(order)
print(f"  Top10 出场率: R {comp[0]:.0%} / G {comp[1]:.0%} / B {comp[2]:.0%}")
bb = rank_bb = None
best_b, rank_bb = b_mainstream(order, pats5)
w, d, l = rec[best_b]
print(f"  蓝主力: {best_b} 第{rank_bb}/363名（{w}胜 {d}平 {l}负）")
fk = gm.pattern("BBGBG")
if "BBGBG" in rec:
    w, d, l = rec["BBGBG"]
    n_bb = sum(1 for p in pats5 if p != "BBGBG" and sv(fk, gm.pattern(p))[2] > 0)
    print(f"  BBGBG: 第{order.index('BBGBG') + 1}/363名（{w}胜 {d}平 {l}负），克制者 {n_bb} 个")
unbeaten = [p for p in pats5 if rec[p][2] == 0]
print(f"  全场 0 负模式: {len(unbeaten)} 个 {unbeaten[:6]}")

print("== ③ 相克环（every=2） ==")
for x, y in (("RRG", "GRGG"), ("GRGG", "BBGBG"), ("BBGBG", "RRG")):
    w, d, l = sv(gm.pattern(x), gm.pattern(y))
    print(f"  {x} vs {y}: {w}-{d}-{l}")

print("== ④ 蓝主力名次对照表（≤5 全场） ==")
print("  cre=2 every=1   → 蓝主力 BBGBG #29（578胜116平30负）[balance.py]")
print("  cre=3 every=1   → 蓝主力 BBGBG #2（654胜68平2负，仅2负）[balance.py]")
w, d, l = rec[best_b]
print(f"  cre=3 every=2   → 蓝主力 {best_b} #{rank_bb}（{w}胜{d}平{l}负）")
