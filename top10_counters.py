#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_med 前 10 循环：克星列表 + 自适应定向针对可行性。

克星：363 循环双座位对打，前 10 循环的得分（胜1/平0.5）最低者。
自适应：known3 精确可达性，判断知道对手循环时能否从开局严格取胜，
        以及最少颜色集（RGB/GR/BG/BR）；并抽取一条胜线检查是否非固定循环。
"""
import json

import game as gm
import known3
from game import COLORS
from cycle_rank_add_med import effects

ALL = ["".join(t) for L in range(1, 6) for t in __import__("itertools").product(COLORS, repeat=L)]


def sv(o, c, cfg):
    r1, log1 = gm.play_game(gm.pattern(o), gm.pattern(c), cfg, cap=100, record=True)
    r2, log2 = gm.play_game(gm.pattern(c), gm.pattern(o), cfg, cap=100, record=True)
    w = (r1 == 1) + (r2 == 2)
    l = (r1 == 2) + (r2 == 1)
    m1 = (log1[-1][5].hp - log1[-1][6].hp) if log1 else 0
    m2 = (log2[-1][6].hp - log2[-1][5].hp) if log2 else 0
    return w, 2 - w - l, l, (m1 + m2) / 2


def extract(can, k, actions, cfg, cap=36):
    a = b = gm.start(cfg)
    seq, rd, L = [], 0, len(k)
    while a.hp > 0 and b.hp > 0 and rd < cap:
        rn = rd + 1
        ca = k[(rn - 1) % L]
        for cb in actions:
            a2, b2, _, _ = gm.step(a, b, ca, cb, cfg)
            if can(a2, b2, rn) or can(a2, b2, rn, strict=False):
                seq.append(cb); a, b, rd = a2, b2, rn
                break
        else:
            break
    return "".join(seq), a, b


def prefix_compatible(seq):
    return any(all(seq[i] == c[i % len(c)] for i in range(len(seq))) for c in ALL)


def main():
    cfg = gm.Config()                      # add_med
    known3.CAP = 36
    rows = json.load(open("logs/cycle_rank_add_med.json"))
    top10 = [r["cycle"] for r in rows[:10]]
    out = []
    for o in top10:
        # 克星
        cs = []
        for c in ALL:
            if c == o:
                continue
            w, d, l, margin = sv(o, c, cfg)
            cs.append({"cycle": c, "w": w, "d": d, "l": l,
                       "score": round((w + 0.5 * d) / 2, 3),
                       "margin": round(margin, 2),
                       "flags": sorted(effects(c))})
        cs.sort(key=lambda x: (x["score"], x["margin"]))
        counters = [x for x in cs if x["score"] < 0.5][:5]

        # 自适应定向：各颜色集能否从开局严格胜
        adapt = {}
        for acts in ("RGB", "GR", "BG", "BR"):
            can = known3.make_can(o, cfg, actions=acts)
            ok = can(gm.start(cfg), gm.start(cfg), 0)
            rec = {"win": ok}
            if ok:
                actions = tuple(c for c in ("G", "R", "B") if c in set(acts))
                line, ea, eb = extract(can, o, actions, cfg)
                rec.update({"line_len": len(line), "line": line,
                            "non_fixed": not prefix_compatible(line),
                            "end_hp_me_opp": [eb.hp, ea.hp]})
            adapt[acts] = rec

        out.append({"cycle": o, "counters": counters,
                    "best_counter": counters[0]["cycle"] if counters else None,
                    "adaptive": adapt})

    for x in out:
        print(f"=== {x['cycle']} ===")
        print("  克星(前5): " + ", ".join(
            f"{c['cycle']}(O视角{c['w']}-{c['d']}-{c['l']}, HP{c['margin']:+}, {','.join(c['flags']) or 'NONE'})"
            for c in x["counters"]))
        for acts in ("RGB", "GR", "BG", "BR"):
            a = x["adaptive"][acts]
            if a["win"]:
                print(f"  自适应 {acts}: 严格胜 ✓  胜线长 {a['line_len']}  "
                      f"非固定循环={a['non_fixed']}  终局我/对 {a['end_hp_me_opp']}")
            else:
                print(f"  自适应 {acts}: ✗")
        print()

    with open("logs/top10_counters_add_med.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("已写入 logs/top10_counters_add_med.json")


if __name__ == "__main__":
    main()
