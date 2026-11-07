#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""深入分析：RRG（红红绿）是不是真的最优？谁能击败它？"""
from itertools import product

import game as gm

cfg = gm.Config()
RRG = gm.pattern("RRG")


def score_vs(f_a, f_b, cap=80):
    """两个固定周期策略打两个座位。返回 (a胜, 平, b胜)。"""
    r1, _ = gm.play_game(f_a, f_b, cfg, cap=cap)
    r2, _ = gm.play_game(f_b, f_a, cfg, cap=cap)
    w1 = (r1 == 1) + (r2 == 2)
    w2 = (r1 == 2) + (r2 == 1)
    return w1, 2 - w1 - w2, w2


print("== A. 长度≤4 中对 RRG 有得分（胜或平）的模式 ==")
pats4 = ["".join(t) for L in range(1, 5) for t in product(gm.COLORS, repeat=L)]
for p in pats4:
    if p == "RRG":
        continue
    w, d, l = score_vs(RRG, gm.pattern(p), cap=60)
    if w < 2:
        print(f"  {p:<5}: RRG 对它 {w}胜 {d}平 {l}负")

print("== B. 头部周期模式两两对战（行视角 胜-平-负，两个座位合计） ==")
top8 = ["RRG", "GRR", "RGR", "RRGG", "RGRR", "RRRG", "RRGR", "GGRR"]
for i, p1 in enumerate(top8):
    for p2 in top8[i + 1:]:
        w1, d, w2 = score_vs(gm.pattern(p1), gm.pattern(p2), cap=60)
        print(f"  {p1} vs {p2}: {w1}-{d}-{w2}")

print("== C. 全部长度5周期挑战者 vs RRG（不败者名单） ==")
found = []
for t in product(gm.COLORS, repeat=5):
    p = "".join(t)
    w, d, l = score_vs(RRG, gm.pattern(p), cap=80)
    if l == 0:
        found.append((p, w, d))
for p, w, d in sorted(found, key=lambda x: (-x[1], x[0])):
    print(f"  {p}: 对 RRG {w}胜 {d}平 0负")
print(f"  （{len(found)} 个不败者 / 243）")

print("== D. 已知对手策略时的最优应对搜索（对手=RRG，看能否翻盘） ==")


def best_response(seq, depth=10, cap_check=None):
    """对手策略已知且确定时，我方的最大-min搜索（分支=3）。返回(我方是否不败, 开局)。"""
    opp = gm.pattern(seq)
    memo = {}

    def value(a, b, rd, d):
        if a.hp <= 0 or b.hp <= 0:
            if a.hp <= 0 and b.hp <= 0:
                return 0.0 if a.hp == b.hp else (gm.BIG if a.hp > b.hp else -gm.BIG)
            return -gm.BIG if a.hp <= 0 else gm.BIG
        if d == 0:
            return gm.eval_for(a, b)
        key = (a, b, rd, d)
        v = memo.get(key)
        if v is None:
            cb = opp(b, a, rd)
            v = max(gm.value if False else value(*gm.step(a, b, cx, cb, cfg)[:2], rd + 1, d - 1)
                    for cx in gm.COLORS)
            memo[key] = v
        return v

    a = b = gm.START
    opening = []
    for rd in range(1, 60):
        if a.hp <= 0 or b.hp <= 0:
            break
        cb = opp(b, a, rd)
        best, bv = None, None
        for cx in gm.COLORS:
            v = value(*gm.step(a, b, cx, cb, cfg)[:2], rd + 1, depth - 1)
            if bv is None or v > bv:
                best, bv = cx, v
        opening.append(best)
        a, b, _, _ = gm.step(a, b, best, cb, cfg)
    return a, b, opening


a, b, opening = best_response("RRG", depth=10)
print(f"  最优应对开局: {''.join(opening)}")
print(f"  终局: 我方 hp={a.hp} (攻{a.atk}防{a.dfn}创{a.cre}) | RRG hp={b.hp} (攻{b.atk}防{b.dfn}创{b.cre})")
verdict = "我方胜" if b.hp <= 0 < a.hp else ("我方不败(平)" if a.hp > 0 else "我方仍败")
print(f"  结论: {verdict}")
