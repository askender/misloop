#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 数值实验：
A. 创意力初始 3 —— 蓝色会不会过于强？
B. 三蓝攻击 = 创意力 + 伤害穿透 —— 会不会过于强？

判定"过于强"的标准（参照 v1 纯绿的教训）：
蓝色系模式登顶全场，且几乎无人能在头对头中克制它（相克网坍缩成一家独大）。"""
from dataclasses import replace
from itertools import product

import game as gm
from game import COLORS


def score_vs(fa, fb, cfg, cap=60):
    """两个固定周期策略，两个座位。返回 (a胜, 平, b胜)。"""
    r1, _ = gm.play_game(fa, fb, cfg, cap=cap)
    r2, _ = gm.play_game(fb, fa, cfg, cap=cap)
    w1 = (r1 == 1) + (r2 == 2)
    w2 = (r1 == 2) + (r2 == 1)
    return w1, 2 - w1 - w2, w2


ELITE = ["RRG", "GRR", "RGR", "GGR", "GGB", "RRGR", "RGRR", "GGRR",
         "RRRGG", "RRGG", "GGGR", "GGGB", "BGBGB", "BGBBG", "BBGBG",
         "BBGBR", "BR", "BBRB", "R", "G", "B"]


def sweep(cfg, max_len=4, cap=50):
    pats = ["".join(t) for L in range(1, max_len + 1) for t in product(COLORS, repeat=L)]
    rec = {p: [0, 0, 0] for p in pats}
    for i, p1 in enumerate(pats):
        f1 = gm.pattern(p1)
        for p2 in pats[i + 1:]:
            w, d, l = score_vs(f1, gm.pattern(p2), cfg, cap)
            rec[p1][0] += w; rec[p1][1] += d; rec[p1][2] += l
            rec[p2][0] += l; rec[p2][1] += d; rec[p2][2] += w
    order = sorted(pats, key=lambda p: rec[p][0] - rec[p][2], reverse=True)
    return order, rec


def beater_count(pat, cfg, pats):
    """pats 中有多少模式曾在任一座位击败 pat。"""
    f = gm.pattern(pat)
    return sum(1 for p in pats if p != pat
               and score_vs(f, gm.pattern(p), cfg)[2] > 0)


def main():
    pats4 = ["".join(t) for L in range(1, 5) for t in product(COLORS, repeat=L)]
    pats5 = ["".join(t) for t in product(COLORS, repeat=5)]
    variants = [
        ("基线 cre=2 无穿透", gm.Config()),
        ("A. 创意=3", gm.Config(cre_start=3)),
        ("B. 三蓝穿透", gm.Config(blue_pierce=True)),
        ("C. 创意=3 + 穿透", gm.Config(cre_start=3, blue_pierce=True)),
    ]
    for name, cfg in variants:
        print("=" * 72)
        print(f"◆ {name}")
        order, rec = sweep(cfg)
        print("  ≤4海选 Top5:")
        for p in order[:5]:
            w, d, l = rec[p]
            print(f"    {p:<6} {w}胜 {d}平 {l}负")
        blue_best = next(p for p in order if p.count("B") >= 2)
        w, d, l = rec[blue_best]
        print(f"  含蓝≥2最好: {blue_best} 第{order.index(blue_best) + 1}名"
              f"（{w}胜 {d}平 {l}负）")
        w, d, l = rec["BR"]
        print(f"  蓝红BR: 第{order.index('BR') + 1}名（{w}胜 {d}平 {l}负）")

        er = {p: [0, 0, 0] for p in ELITE}
        for i, p1 in enumerate(ELITE):
            for p2 in ELITE[i + 1:]:
                w, d, l = score_vs(gm.pattern(p1), gm.pattern(p2), cfg)
                er[p1][0] += w; er[p1][1] += d; er[p1][2] += l
                er[p2][0] += l; er[p2][1] += d; er[p2][2] += w
        eorder = sorted(ELITE, key=lambda p: er[p][0] - er[p][2], reverse=True)
        print("  精英圈(21) 前5 + 关注行:")
        for p in eorder[:5]:
            w, d, l = er[p]
            print(f"    {p:<6} {w}胜 {d}平 {l}负")
        for p in ("RRG", "RRRGG", "BGBGB", "BR"):
            w, d, l = er[p]
            print(f"    [{p}] 第{eorder.index(p) + 1}名 {w}胜 {d}平 {l}负")

        king = eorder[0]
        nb = beater_count(king, cfg, pats4)
        warn = " ←⚠️ ≤4场无人能克！" if nb == 0 else ""
        print(f"  精英冠军 {king}: ≤4场中 {nb} 个模式克制过它{warn}")
        if nb == 0:
            nb5 = beater_count(king, cfg, pats5)
            print(f"    长度5场中克制它的: {nb5} 个"
                  f"{' ←⚠️ 全场无人能克，规则退化！' if nb5 == 0 else ''}")


if __name__ == "__main__":
    main()
