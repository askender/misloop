#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""固定循环可达性审计：所有 <=L 循环 × 我方颜色集，精确判定是否存在严格胜线。

对手是明牌固定循环 k（坐 A），我方坐 B，知道 k 的完整周期；用 known3 的
精确可达性求解（无评估函数、无搜索深度截断）回答：
  - 是否存在“从开局就能严格取胜”的状态相关策略？
  - 只用双色（GR/BG/BR）够不够？哪些循环只有三色能解？
  - 抽取出的胜线是否是“另一个 <=5 固定循环”的前缀？（检验“只能靠固定循环”）

用法:
  python3 reach_audit.py
  python3 reach_audit.py --maxlen 5 --actions GR BG BR RGB
  python3 reach_audit.py --out logs/reach_audit_363.json
"""
import argparse
import json
import time
from itertools import product

import game as gm
import known3
from known3 import make_can


def extract(can, k, actions, cfg, cap):
    """在给定颜色集内沿 can 表走出一条可达胜线。"""
    a = b = gm.start(cfg)
    seq = []
    rd = 0
    L = len(k)
    while a.hp > 0 and b.hp > 0 and rd < cap:
        rn = rd + 1
        ca = k[(rn - 1) % L]
        for cb in actions:
            a2, b2, _, _ = gm.step(a, b, ca, cb, cfg)
            if can(a2, b2, rn) or can(a2, b2, rn, strict=False):
                seq.append(cb)
                a, b, rd = a2, b2, rn
                break
        else:
            break
    return "".join(seq), a, b


def prefix_compatible(seq, cycles):
    """seq 是否与某个 <=L 固定循环的重复前缀一致。"""
    return any(all(seq[i] == c[i % len(c)] for i in range(len(seq))) for c in cycles)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maxlen", type=int, default=5, help="循环最大长度（默认 5）")
    ap.add_argument("--actions", nargs="+", default=["GR", "BG", "BR", "RGB"],
                    help="我方颜色集列表")
    ap.add_argument("--cap", type=int, default=36, help="可达性搜索回合上限")
    ap.add_argument("--out", default="logs/reach_audit.json")
    args = ap.parse_args()

    known3.CAP = args.cap
    cfg = gm.Config()
    cycles = ["".join(t) for L in range(1, args.maxlen + 1)
              for t in product(gm.COLORS, repeat=L)]
    sets = [s.upper() for s in args.actions]
    t0 = time.time()

    result = {"maxlen": args.maxlen, "cap": args.cap, "cycles": len(cycles),
              "sets": {}, "per_cycle": {}}
    for s in sets:
        result["sets"][s] = {"wins": 0, "failures": []}

    for k in cycles:
        row = {}
        for s in sets:
            can = make_can(k, cfg, actions=s)
            ok = can(gm.start(cfg), gm.start(cfg), 0)
            row[s] = ok
            if ok:
                result["sets"][s]["wins"] += 1
            else:
                result["sets"][s]["failures"].append(k)
        result["per_cycle"][k] = row

    # 胜线形态：用全色（或第一个可用颜色集）抽取，统计“非 <=L 固定循环前缀”
    probe_set = "RGB" if "RGB" in sets else sets[0]
    probe_actions = tuple(c for c in ("G", "R", "B") if c in set(probe_set))
    lines = {"total": 0, "non_fixed_prefix": 0, "examples_nonfixed": [],
             "lengths": []}
    for k in cycles:
        if not result["per_cycle"][k].get(probe_set):
            continue
        can = make_can(k, cfg, actions=probe_set)
        seq, ea, eb = extract(can, k, probe_actions, cfg, args.cap)
        if not seq:
            continue
        lines["total"] += 1
        lines["lengths"].append(len(seq))
        if not prefix_compatible(seq, cycles):
            lines["non_fixed_prefix"] += 1
            if len(lines["examples_nonfixed"]) < 8:
                lines["examples_nonfixed"].append({"opp": k, "line": seq,
                                                   "end_hp_me_opp": [eb.hp, ea.hp]})

    # 双色覆盖：任何一对是否都不行；只有三色是否可解
    pairs = [s for s in sets if len(set(s)) == 2]
    only3 = []
    no_two = []
    for k in cycles:
        row = result["per_cycle"][k]
        if row.get("RGB") and not any(row.get(p) for p in pairs):
            only3.append(k)
        if not any(row.get(p) for p in pairs):
            no_two.append(k)

    result["two_color"] = {p: result["sets"][p]["wins"] for p in pairs}
    result["only_three_color"] = only3
    result["no_two_color_pair_wins"] = no_two
    result["lines"] = lines
    result["time_s"] = round(time.time() - t0, 1)

    print(f"循环数 {len(cycles)}（<= {args.maxlen}），CAP={args.cap}")
    for s in sets:
        print(f"  {s:<4} 严格胜线覆盖 {result['sets'][s]['wins']}/{len(cycles)}")
    print(f"  只有三色可解: {len(only3)} {only3[:10]}")
    print(f"  任何双色都不行: {len(no_two)} {no_two[:10]}")
    print(f"  胜线抽取 {lines['total']} 条，其中非 <= {args.maxlen} 固定循环前缀: "
          f"{lines['non_fixed_prefix']} 条")
    if lines["examples_nonfixed"]:
        print("  非固定循环胜线示例:")
        for x in lines["examples_nonfixed"][:5]:
            print(f"    对手 {x['opp']:<6} 我的线 {x['line']:<24} 终局 hp 我/对 {x['end_hp_me_opp']}")
    print(f"耗时 {result['time_s']}s")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
