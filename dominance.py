#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""创意=3 变体下：是否存在"绝对领先"的策略？

① 全部长度≤5 周期策略循环赛（363 个）——找 0 负者
② 不败者搜索扩展到长度 6（729 个，top-20 过滤后全查）
③ 完全信息自适应应对 vs 冠军（已知对手策略，能否被翻盘）
④ Nash 根价值（对称博弈值应为 0 → 必胜策略在理论上不存在）
"""
from itertools import product

import game as gm
from game import COLORS

cfg = gm.Config(cre_start=3)


def score_vs(fa, fb, cap=50):
    r1, _ = gm.play_game(fa, fb, cfg, cap=cap)
    r2, _ = gm.play_game(fb, fa, cfg, cap=cap)
    w1 = (r1 == 1) + (r2 == 2)
    w2 = (r1 == 2) + (r2 == 1)
    return w1, 2 - w1 - w2, w2


print("== ① 全部长度≤5 周期策略循环赛（363 个，cre=3）==")
pats5 = ["".join(t) for L in range(1, 6) for t in product(COLORS, repeat=L)]
rec = {p: [0, 0, 0] for p in pats5}
for i, p1 in enumerate(pats5):
    f1 = gm.pattern(p1)
    for p2 in pats5[i + 1:]:
        w, d, l = score_vs(f1, gm.pattern(p2))
        rec[p1][0] += w; rec[p1][1] += d; rec[p1][2] += l
        rec[p2][0] += l; rec[p2][1] += d; rec[p2][2] += w
order = sorted(pats5, key=lambda p: (rec[p][0] - rec[p][2], rec[p][0]), reverse=True)
for p in order[:8]:
    w, d, l = rec[p]
    print(f"  {p:<6} {w}胜 {d}平 {l}负")
unbeaten5 = [p for p in pats5 if rec[p][2] == 0]
print(f"  0负（不败）模式: {len(unbeaten5)} 个 {unbeaten5[:8]}")
king = order[0]
w, d, l = rec[king]
print(f"  冠军 {king}（{w}胜{d}平{l}负）的克制者:")
for p in pats5:
    if p == king:
        continue
    kw, kd, kl = score_vs(gm.pattern(king), gm.pattern(p))   # kw=king胜, kl=king负
    if kl:
        print(f"    {p}: 对 king {kl}胜 {kd}平 {kw}负")

print("== ② 不败者搜索扩展到长度 6（729 个；先用 ≤5 top-20 过滤）==")
pats6 = ["".join(t) for t in product(COLORS, repeat=6)]
top20 = [gm.pattern(p) for p in order[:20]]
survivors = []
for idx, q in enumerate(pats6):
    fq = gm.pattern(q)
    lost = False
    for f20 in top20:
        _, _, ll = score_vs(fq, f20)
        if ll:
            lost = True
            break
    if not lost:
        survivors.append(q)
print(f"  vs top-20 全不败的长度6模式: {len(survivors)} 个 {survivors[:10]}")
final_unbeaten = []
for q in survivors:
    fq = gm.pattern(q)
    lost = False
    for p in pats5:
        if p == q:
            continue
        _, _, ll = score_vs(fq, gm.pattern(p))
        if ll:
            lost = True
            break
    if not lost:
        for q2 in pats6:
            if q2 == q:
                continue
            _, _, ll = score_vs(fq, gm.pattern(q2))
            if ll:
                lost = True
                break
    if not lost:
        final_unbeaten.append(q)
print(f"  ≤6 全场（363+729）无人能克的模式: {len(final_unbeaten)} 个 {final_unbeaten[:8]}")

print("== ③ 完全信息自适应应对 vs 冠军（已知对手 = 固定套路，深度10）==")
opp = gm.pattern(king)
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
        v = max(value(*gm.step(a, b, cx, cb, cfg)[:2], rd + 1, d - 1) for cx in COLORS)
        memo[key] = v
    return v


a = b = gm.start(cfg)
opening = []
for rd in range(1, 60):
    if a.hp <= 0 or b.hp <= 0:
        break
    cb = opp(b, a, rd)
    best, bv = None, None
    for cx in COLORS:
        v = value(*gm.step(a, b, cx, cb, cfg)[:2], rd + 1, 9)
        if bv is None or v > bv:
            best, bv = cx, v
    opening.append(best)
    a, b, _, _ = gm.step(a, b, best, cb, cfg)
print(f"  应对 {king} 的最优开局: {''.join(opening)}")
print(f"  终局: 应对方 hp={a.hp}(攻{a.atk}防{a.dfn}) | {king} hp={b.hp}(攻{b.atk}防{b.dfn})")
print(f"  结论: {'自适应应对可翻盘冠军' if b.hp <= 0 < a.hp else ('平/不败' if a.hp > 0 else '冠军守住')}")

print("== ④ Nash 根价值（cre=3，对称博弈值应≈0 → 必胜策略理论上不存在）==")
import nash
solve = nash.nash_factory(6, cfg)
for depth in (4, 5, 6):
    v, p, q = solve(gm.start(cfg), gm.start(cfg), depth)
    print(f"  深度{depth}: 价值 {v:+.2f} | 根混合 R/G/B = {nash.pct(p)}"
          f" | 熵 {nash.entropy(p):.2f} bit")
