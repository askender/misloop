#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""双边自适应：双方都用受限颜色的保守 max-min（无固定循环）跑色集循环赛。

这是 catchup.py 的“双边”对照：catchup 是领先方固定、落后方单边调整；这里
双方都从第 1 回合起自适应（或用 --commit N 让双方先按本命线固定 N 回合，
再同时转自适应）。

色集:
  GR / BG / BR   双色，每个决策层只准用这两色（SelfDualBot）
  RGB            三色，全色 max-min（minimax_policy）

规则变体:
  default / add_min / add_med

用法:
  python3 adaptive_duel.py --rules default
  python3 adaptive_duel.py --rules add_med --depth 4
  python3 adaptive_duel.py --rules add_med --commit 4   # 先固定4回合，再双边自适应

输出: 控制台得分矩阵 + 总分 + 3 环统计；JSON 含逐局记录。
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import game as gm
from catchup import RULES, config_for, make_adaptive, make_switch

# 各色集的“本命线”，仅用于 --commit > 0 的固定承诺阶段。
HOME = {"GR": "GGRR", "BG": "BBGG", "BR": "BBRR", "RGB": "BRBGB"}
AGENTS = ["GR", "BG", "BR", "RGB"]


def make_agent(colors, depth, commit, cfg):
    adapt = make_adaptive(colors, depth, cfg)
    if commit <= 0:
        return adapt
    return make_switch(HOME[colors], adapt, commit + 1)


def play_pair(pa, pb, cfg, cap):
    """双座位；返回 A 视角得分（胜1/平0.5/负0）与两局结果。"""
    r1, _ = gm.play_game(pa, pb, cfg, cap=cap)
    r2, _ = gm.play_game(pb, pa, cfg, cap=cap)
    s1 = 1.0 if r1 == 1 else (0.5 if r1 == 0 else 0.0)
    s2 = 1.0 if r2 == 2 else (0.5 if r2 == 0 else 0.0)
    return (s1 + s2) / 2, r1, r2


def find_cycles(matrix, names):
    """返回严格多数（>0.5）的三元克制环。"""
    cycles = []
    for a, b, c in itertools.permutations(names, 3):
        if matrix[a][b] > 0.5 and matrix[b][c] > 0.5 and matrix[c][a] > 0.5:
            cycles.append((a, b, c))
    return cycles


def print_matrix(matrix, names):
    print(f"\n{'':<6}" + "".join(f"{n:>8}" for n in names))
    for a in names:
        row = "".join(f"{matrix[a][b]:>8.2f}" for b in names)
        print(f"{a:<6}{row}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", choices=sorted(RULES), default="default")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--commit", type=int, default=0,
                    help="双方先按本命线固定 N 回合，再转自适应（0=一开始就自适应）")
    ap.add_argument("--cap", type=int, default=100, help="回合安全上限（耗尽记平）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = config_for(args.rules)
    names = AGENTS
    matrix = {a: {b: None for b in names} for a in names}
    records = []

    t0 = time.time()
    for a, b in itertools.combinations(names, 2):
        pa = make_agent(a, args.depth, args.commit, cfg)
        pb = make_agent(b, args.depth, args.commit, cfg)
        score_a, r1, r2 = play_pair(pa, pb, cfg, args.cap)
        matrix[a][b] = score_a
        matrix[b][a] = 1.0 - score_a
        records.append({"a": a, "b": b, "score_a": score_a,
                        "result_a_seatA": r1, "result_a_seatB": r2})
    for a in names:
        matrix[a][a] = 0.5

    ratings = {a: sum(matrix[a][b] for b in names if b != a) / (len(names) - 1)
               for a in names}
    cycles = find_cycles(matrix, names)

    print(f"规则={args.rules}  深度={args.depth}  承诺={args.commit}回合  上限={args.cap}")
    print_matrix(matrix, names)
    print("\n== 对全场均分 ==")
    for a in sorted(names, key=lambda x: ratings[x], reverse=True):
        print(f"  {a:<5} {ratings[a]:.3f}")
    print(f"\n== 三元克制环（严格多数）: {len(cycles)} 个 ==")
    for a, b, c in cycles:
        print(f"  {a} > {b} > {c} > {a}")

    out = args.out or f"logs/adaptive_duel_{args.rules}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "rules": args.rules, "depth": args.depth, "commit": args.commit,
            "cap": args.cap, "names": names, "matrix": matrix,
            "ratings": ratings, "cycles": cycles, "records": records,
            "time_s": round(time.time() - t0, 1),
        }, f, ensure_ascii=False, indent=1)
    print(f"\n已写入 {out}（{len(records)} 个配对 × 2 座位，{round(time.time() - t0, 1)}s）")


if __name__ == "__main__":
    main()
