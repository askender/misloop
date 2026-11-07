#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""① BBRB 等三蓝判定验证（新默认：须满5格）；
② 血量 20/30/40 × 创意 2/3：海选结论是否改变？蓝色是否相对变弱？
③ 关键旧结论复核（严格5格下）：相克环、穿透退化。"""
from dataclasses import replace
from itertools import product

import game as gm
from game import COLORS, Side, _outputs

print("== ① 三蓝判定验证（队列 → 当轮输出攻击/防御）==")
for q in (("B", "B", "R", "B"),          # BBRB：3蓝但只有4格
          ("B", "B", "G", "B", "G"),     # BBGBG：3蓝满5格
          ("B", "B", "R", "B", "B")):    # BBRBB：4蓝
    s = Side(hp=20, atk=1, dfn=1, cre=3, queue=q)
    strict = _outputs(s, gm.Config())
    lenient = _outputs(s, replace(gm.Config(), blue_need_full5=False))
    print(f"  队列{''.join(q)}: 新默认(须满5格) → 攻{strict[0]}{'穿' if strict[2] else ''}/防{strict[1]}"
          f" | 旧宽松 → 攻{lenient[0]}{'穿' if lenient[2] else ''}/防{lenient[1]}")


def sv(fa, fb, cfg, cap=100):
    r1, _ = gm.play_game(fa, fb, cfg, cap=cap)
    r2, _ = gm.play_game(fb, fa, cfg, cap=cap)
    w1 = (r1 == 1) + (r2 == 2)
    w2 = (r1 == 2) + (r2 == 1)
    return w1, 2 - w1 - w2, w2


pats = ["".join(t) for L in range(1, 5) for t in product(COLORS, repeat=L)]


def sweep(cfg, cap=100):
    rec = {p: [0, 0, 0] for p in pats}
    for i, p1 in enumerate(pats):
        f1 = gm.pattern(p1)
        for p2 in pats[i + 1:]:
            w, d, l = sv(f1, gm.pattern(p2), cfg, cap)
            rec[p1][0] += w; rec[p1][1] += d; rec[p1][2] += l
            rec[p2][0] += l; rec[p2][1] += d; rec[p2][2] += w
    order = sorted(pats, key=lambda p: rec[p][0] - rec[p][2], reverse=True)
    return order, rec


print("== ② 血量 × 创意 海选（严格5格规则，回合上限100）==")
results = {}
for cre in (2, 3):
    for hp in (20, 30, 40):
        cfg = gm.Config(cre_start=cre, hp_start=hp)
        order, rec = sweep(cfg)
        results[(cre, hp)] = (order, rec)
        print(f"◆ cre={cre} hp={hp}")
        for p in order[:4]:
            w, d, l = rec[p]
            print(f"    {p:<5} {w}胜 {d}平 {l}负")
        bb = next(p for p in order if p.count("B") >= 2)
        w, d, l = rec[bb]
        print(f"    蓝系(含蓝≥2)最好: {bb} 第{order.index(bb) + 1}名（{w}胜{d}平{l}负）"
              f" | BR 第{order.index('BR') + 1}名")

print("== ③ 相克环随血量的稳定性（cre=3）==")
for hp in (20, 30, 40):
    cfg = gm.Config(cre_start=3, hp_start=hp)
    line = []
    for a, b in (("RRG", "GRGG"), ("GRGG", "BBGBG"), ("BBGBG", "RRG")):
        w, d, l = sv(gm.pattern(a), gm.pattern(b), cfg)
        line.append(f"{a}>{b} {w}-{d}-{l}")
    print(f"  hp={hp}: " + " | ".join(line))

print("== ④ 旧结论复核（严格5格下）==")
pats5 = ["".join(t) for L in range(1, 6) for t in product(COLORS, repeat=L)]
cfgB = gm.Config(blue_pierce=True)
fk = gm.pattern("BBGBG")
n = sum(1 for p in pats5 if p != "BBGBG" and sv(fk, gm.pattern(p), cfgB)[2] > 0)
print(f"  穿透变体 BBGBG 被克制数: {n}/363（0 = 退化结论不变）")
cfg3 = gm.Config(cre_start=3)
n3 = sum(1 for p in pats5 if p != "BBGBG" and sv(fk, gm.pattern(p), cfg3)[2] > 0)
print(f"  cre=3 BBGBG 被克制数: {n3}/363（>0 = 相克网健在）")
