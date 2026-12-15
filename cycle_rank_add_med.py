#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_med 下的 363 循环全场排名 + 四类效果触发检查。

四类效果: RR(双红) / GG(双绿) / 3B(三蓝) / RGB(三异色)
"""
import json
import math
import time
from itertools import product

import game as gm
from game import COLORS


def sv(fa, fb, cap=100):
    r1, _ = gm.play_game(fa, fb, gm.Config(), cap=cap)
    r2, _ = gm.play_game(fb, fa, gm.Config(), cap=cap)
    w1 = (r1 == 1) + (r2 == 2)
    w2 = (r1 == 2) + (r2 == 1)
    return w1, 2 - w1 - w2, w2


def effects(seq, rounds=60):
    L = len(seq)
    q = []
    flags = set()
    for r in range(1, rounds + 1):
        ch = seq[(r - 1) % L]
        q.append(ch)
        if len(q) > 5:
            q.pop(0)
        if len(q) >= 2 and q[-2] == q[-1] == "R":
            flags.add("RR")
        if len(q) >= 2 and q[-2] == q[-1] == "G":
            flags.add("GG")
        if len(q) >= 3 and len(set(q[-3:])) == 3:
            flags.add("RGB")
        if len(q) == 5 and q.count("B") == 3 and ch == "B" \
                and "BBB" not in "".join(q):
            flags.add("3B")
    return flags


def main():
    pats = ["".join(t) for L in range(1, 6) for t in product(COLORS, repeat=L)]
    rec = {p: [0, 0, 0] for p in pats}
    t0 = time.time()
    for i, p1 in enumerate(pats):
        f1 = gm.pattern(p1)
        for p2 in pats[i + 1:]:
            w, d, l = sv(f1, gm.pattern(p2))
            rec[p1][0] += w; rec[p1][1] += d; rec[p1][2] += l
            rec[p2][0] += l; rec[p2][1] += d; rec[p2][2] += w
    order = sorted(pats, key=lambda p: (rec[p][0] + 0.5 * rec[p][1], rec[p][0]),
                   reverse=True)
    rows = []
    for rank, p in enumerate(order, 1):
        w, d, l = rec[p]
        flags = effects(p)
        rows.append({"rank": rank, "cycle": p, "w": w, "d": d, "l": l,
                     "score": round((w + 0.5 * d) / (w + d + l), 4),
                     "flags": sorted(flags), "none": not flags})
    print(f"363 循环 add_med 排名完成，{time.time()-t0:.1f}s")
    print(f"{'#':>3} {'循环':<7}{'战绩':>14}{'得分率':>8}  触发")
    for r in rows[:30]:
        print(f"{r['rank']:>3} {r['cycle']:<7}{r['w']}-{r['d']}-{r['l']:<9}"
              f"{r['score']:>8.3f}  {','.join(r['flags']) or 'NONE'}")
    for N in (10, 20, 30, 50):
        none = [r["cycle"] for r in rows[:N] if r["none"]]
        print(f"\nTop{N} 中不触发任何四类效果的循环: {len(none)} {none}")
    with open("logs/cycle_rank_add_med.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("\n已写入 logs/cycle_rank_add_med.json")


if __name__ == "__main__":
    main()
