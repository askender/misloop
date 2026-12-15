#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""完整游戏的双色随机应变化理理性基线（原规则三连报废、无限时域）。

定义：
  · 双方开局同时秘密选择整局固定色对 GR / GB / RB；之后每回合只能在
    自己的色对内行动，但可根据公开状态使用任意混合策略；
  · 允许三连报废（完整游戏早期蓄力不可删除），无限非终局路径为平局 0；
  · 对每个有序色对组合，构建完整可达图并用 SCC + 矩阵纳什不动点求解；
  · 九个组合的价值再组成 3×3“色对选择”矩阵，求第二层纳什。

这才是“固定双色、整局随机应变”的完整 maximin 算法，而非 SelfDualBot 的
有限深度启发式。若完整图超过资源或不动点不收敛，工具明确报告“未解”，
不会用截断/评估值冒充完整游戏最优。

用法：
  python3 rational_full.py solve --colors GB --opp-colors GB --max-states 500000
  python3 rational_full.py meta --max-states 500000       # 九个子博弈 + 色对元博弈
  python3 rational_full.py selftest                       # 小型满状态图验证
"""
import argparse
import json
import time

import game as gm
from infinite_endgame import (GraphTooLarge, InfiniteEndgameSolver, NotConverged,
                              StateGraph)
from nash import solve_matrix

PALETTES = ("GR", "GB", "RB")


def pct(p):
    return "/".join(f"{x:.3%}" for x in p)


def solve_palette(colors_a, colors_b, hp=20, max_states=500_000,
                  tol=1e-9, max_iter=20_000, forbid_triple=False, keep_graph=False):
    """求一个有序色对子博弈。A/B 初始均为标准 start。"""
    cfg = gm.Config(hp_start=hp)
    start = gm.start(cfg)
    graph = StateGraph(start, start, cfg=cfg, forbid_triple=forbid_triple,
                       max_states=max_states, colors_a=colors_a, colors_b=colors_b)
    solver = InfiniteEndgameSolver(graph, tol=tol, max_iter=max_iter).solve()
    result = solver.result()
    if keep_graph:
        return result, graph, solver
    return result


def cmd_solve(args):
    colors_b = args.opp_colors or args.colors
    t0 = time.time()
    result = solve_palette(args.colors, colors_b, hp=args.hp,
                           max_states=args.max_states, tol=args.tol,
                           max_iter=args.max_iter, forbid_triple=args.forbid_triple)
    print(f"完整游戏双色子博弈: A={args.colors}, B={colors_b}, hp={args.hp}")
    print(f"规则: {'禁三连变体' if args.forbid_triple else '原规则允许三连报废'} | 无限时域")
    print(f"状态 {result['states']:,} / 边 {result['edges']:,}")
    print(f"A 价值: {result['value']:+.10f}")
    print(f"A 开局 R/G/B: {pct(result['pa'])} | B 开局 R/G/B: {pct(result['pb'])}")
    print(f"SCC 无环/有环: {result['acyclic_components']}/{result['cyclic_components']}"
          f" | 残差 {result['max_residual']:.3g} | {time.time()-t0:.2f}s")


def cmd_meta(args):
    t0 = time.time()
    matrix = []
    records = []
    for pa in PALETTES:
        row = []
        for pb in PALETTES:
            print(f"求解 A={pa} vs B={pb} ...", flush=True)
            try:
                result = solve_palette(pa, pb, hp=args.hp, max_states=args.max_states,
                                       tol=args.tol, max_iter=args.max_iter,
                                       forbid_triple=args.forbid_triple)
            except (GraphTooLarge, NotConverged) as exc:
                raise SystemExit(f"色对子博弈 A={pa}/B={pb} 未解：{exc}\n"
                                 "因此不能构造完整 3×3 色对元博弈；不输出伪均衡。")
            row.append(result["value"])
            records.append({"a": pa, "b": pb, **result})
            print(f"  V={result['value']:+.8f}, states={result['states']:,}, "
                  f"residual={result['max_residual']:.2g}", flush=True)
        matrix.append(row)

    value, pa, pb = solve_matrix(matrix)
    print("\n== 色对价值矩阵（行=A: GR/GB/RB；列=B: GR/GB/RB）==")
    for name, row in zip(PALETTES, matrix):
        print(f"  {name}: " + " ".join(f"{v:+.6f}" for v in row))
    print(f"色对元博弈值: {value:+.10f}")
    print(f"A 色对混合 GR/GB/RB: {pct(pa)}")
    print(f"B 色对混合 GR/GB/RB: {pct(pb)}")
    print(f"总耗时: {time.time()-t0:.2f}s")
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as f:
            json.dump({"matrix": matrix, "value": value, "pa": pa, "pb": pb,
                       "records": records}, f, ensure_ascii=False, indent=2)
        print(f"摘要: {args.summary}")


def cmd_selftest(args):
    """用满属性 1 血小图验证三个双色镜像子博弈；对称价值必须全为 0。"""
    start = gm.start()
    a = gm.replace(start, hp=1, atk=10, dfn=10, cre=10, queue=tuple("RGB"))
    for palette in PALETTES:
        graph = StateGraph(a, a, forbid_triple=False, max_states=args.max_states,
                           colors_a=palette, colors_b=palette)
        solver = InfiniteEndgameSolver(graph, tol=1e-9).solve()
        result = solver.result()
        assert abs(result["value"]) < 1e-8, (palette, result)
        print(f"{palette} 镜像: value={result['value']:+.6f}, states={result['states']}, "
              f"cyclic={result['cyclic_components']}, residual={result['max_residual']:.2g}")
    print("selftest 通过：三个双色动作集的图生成、SCC 与对称价值均正确")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--hp", type=int, default=20)
        p.add_argument("--max-states", type=int, default=500_000)
        p.add_argument("--max-iter", type=int, default=20_000)
        p.add_argument("--tol", type=float, default=1e-9)
        p.add_argument("--forbid-triple", action="store_true",
                       help="仅对照：禁三连；完整游戏默认允许三连报废")

    solve = sub.add_parser("solve", help="求一个完整双色子博弈")
    solve.add_argument("--colors", choices=PALETTES, default="GB", help="A 的整局固定色对")
    solve.add_argument("--opp-colors", choices=PALETTES + ("RGB",), default="",
                       help="B 色对；默认同 A，也可设 RGB 检验自己双色对三色对手")
    common(solve)
    solve.set_defaults(func=cmd_solve)

    meta = sub.add_parser("meta", help="九个子博弈 + 色对选择元博弈")
    common(meta)
    meta.add_argument("--summary", default="")
    meta.set_defaults(func=cmd_meta)

    test = sub.add_parser("selftest")
    test.add_argument("--max-states", type=int, default=200_000)
    test.set_defaults(func=cmd_selftest)
    args = ap.parse_args()
    try:
        args.func(args)
    except (GraphTooLarge, NotConverged) as exc:
        raise SystemExit(f"未解：{exc}")


if __name__ == "__main__":
    main()
