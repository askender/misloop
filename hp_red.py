#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cre=2 + 绿限定防御下的三个问题：
① 创意上限 10/8/7：是否值得降？
② 血量 20/30/40：BBGBG 的统治是否被 RRG（红翻倍）追上？
③ 高血量下 RRG vs GGR 谁强？G堆叠/R堆叠是否失效？"""
from itertools import product

import game as gm
from game import COLORS

pats5 = ["".join(t) for L in range(1, 6) for t in product(COLORS, repeat=L)]

POLICIES = ("BBGBG", "RRG", "GGR", "GGRR", "GRGG", "RRRG", "R")


def make_sv(cfg):
    def sv(fa, fb, cap=150):
        r1, _ = gm.play_game(fa, fb, cfg, cap=cap)
        r2, _ = gm.play_game(fb, fa, cfg, cap=cap)
        w1 = (r1 == 1) + (r2 == 2)
        w2 = (r1 == 2) + (r2 == 1)
        return w1, 2 - w1 - w2, w2
    return sv


def field_record(pol, sv, pats5, self_key="BBGBG"):
    """pol 对 ≤5 全场（除自身同类）。返回 W-D-L、克制者数。"""
    W = D = L = 0
    beat = 0
    for p in pats5:
        if p == self_key and pol is not None and getattr(pol, "__name__", "") == "":
            pass
        w, d, l = sv(pol, gm.pattern(p))
        W += w; D += d; L += l
        if l:
            beat += 1
    return W, D, L, beat


print("== ① 创意上限扫描（cre=2 hp=20）==")
pats5 = ["".join(t) for L in range(1, 6) for t in product(COLORS, repeat=L)]
for cc in (10, 8, 7):
    cfg = gm.Config(cap_cre=cc)
    sv = make_sv(cfg)
    fk = gm.pattern("BBGBG")
    W = D = L = 0
    beat = 0
    for p in pats5:
        if p == "BBGBG":
            continue
        w, d, l = sv(fk, gm.pattern(p))
        W += w; D += d; L += l
        beat += 1 if l else 0
    print(f"  cap_cre={cc}: BBGBG 对≤5全场 {W}胜 {D}平 {L}负，克制者 {beat} 个")

print("== ② 血量扫描（cre=2 创意上限10）==")
print(f"  {'hp':<4}" + "".join(f"{p:>9}" for p in POLICIES) + "   （对≤5全场胜-平-负见下）")
for hp in (20, 30, 40):
    cfg = gm.Config(hp_start=hp)
    sv = make_sv(cfg)
    print(f"  hp={hp}")
    for p in POLICIES:
        W, D, L, beat = field_record(gm.pattern(p), sv, pats5, self_key=p)
        print(f"    {p:<6} {W}胜 {D}平 {L}负（胜率 {W / (W + L):.0%}，克制者 {beat}）")
    print("    头对头（行 vs 列，两座位合计 胜-平-负）:")
    heads = ("BBGBG", "RRG", "GGR", "GRGG")
    print("        " + "".join(f"{x:>10}" for x in heads))
    for a in heads:
        row = f"    {a:<6}"
        for b in heads:
            if a == b:
                row += f"{'—':>10}"
            else:
                w, d, l = sv(gm.pattern(a), gm.pattern(b))
                row += f"{f'{w}-{d}-{l}':>10}"
        print(row)
