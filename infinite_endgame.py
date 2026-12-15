#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无限时域残局理性基线：禁三连 + SCC + 矩阵纳什不动点。

与 endgame.py 的有限时域版本不同，本求解器的状态**不含剩余回合**：
  · 残局阶段禁止第三张连续同色（最近两手同色时禁出该色）；
  · 从给定状态生成全部合法可达状态，终局收益胜+1/负-1/平0；
  · 永不终局的路径收益为 0（平局）；
  · SCC  condensation 的无环部分逐状态精确反向求解；
  · 有环 SCC 内从零初始化做同步矩阵纳什价值迭代。迭代次数只是算法参数，
    不是游戏状态；只有 Bellman 残差低于 tol 才接受结果，不收敛则明确失败。

这求的是有限时域价值当时域趋于无穷的极限（若收敛），返回稳定的马尔可夫
混合策略；不使用对手历史或对手类型判断，也不使用启发式评估。

用法：
  python3 infinite_endgame.py solve --a 1,10,10,10,RGB --b 1,10,10,10,RGB
  python3 infinite_endgame.py solve --a 3,10,10,10,GBR --b 2,10,10,10,RBG \
      --max-states 200000 --tol 1e-9 --dump logs/infinite_example.jsonl.gz
  python3 infinite_endgame.py selftest
"""
import argparse
import gzip
import json
import time
from collections import deque

import game as gm
from game import COLORS
from endgame import parse_side, side_text, terminal_value
from nash import solve_matrix


class GraphTooLarge(RuntimeError):
    pass


class NotConverged(RuntimeError):
    pass


def legal_actions(side, forbid_triple=True, colors=COLORS):
    """限制色对/原色集；若最近两手同色，第三手禁止继续出该色。"""
    allowed = tuple(c for c in COLORS if c in set(colors))
    if not allowed:
        raise ValueError("动作色集不能为空")
    if forbid_triple and len(side.queue) >= 2 and side.queue[-1] == side.queue[-2]:
        return tuple(c for c in allowed if c != side.queue[-1])
    return allowed


class StateGraph:
    """按需生成的完整双方状态图。children[i][a][b] = 后继状态编号。"""

    def __init__(self, a, b, cfg=None, forbid_triple=True, max_states=100_000,
                 colors_a=COLORS, colors_b=COLORS):
        self.cfg = cfg or gm.Config()
        self.forbid_triple = forbid_triple
        self.colors_a = tuple(colors_a)
        self.colors_b = tuple(colors_b)
        self.max_states = max_states
        self.states = []
        self.index = {}
        self.terminal = []
        self.actions_a = []
        self.actions_b = []
        self.children = []
        self.edges = 0
        self.root = self._add(a, b)
        self._build()

    def _add(self, a, b):
        tv = terminal_value(a, b)
        # 终局不再有任何决策，属性/队列不再影响价值：严格等价地合并为三个汇点。
        key = (a, b) if tv is None else ("terminal", tv)
        idx = self.index.get(key)
        if idx is not None:
            return idx
        if len(self.states) >= self.max_states:
            raise GraphTooLarge(
                f"可达状态超过 {self.max_states:,}；提高 --max-states 或缩小残局范围。"
                "这是资源中止，不是近似解。")
        idx = len(self.states)
        self.index[key] = idx
        self.states.append((a, b))
        self.terminal.append(tv)
        self.actions_a.append(())
        self.actions_b.append(())
        self.children.append([])
        return idx

    def _build(self):
        cursor = 0
        while cursor < len(self.states):
            i = cursor
            cursor += 1
            if self.terminal[i] is not None:
                continue
            a, b = self.states[i]
            aa = legal_actions(a, self.forbid_triple, self.colors_a)
            ab = legal_actions(b, self.forbid_triple, self.colors_b)
            rows = []
            for ca in aa:
                row = []
                for cb in ab:
                    child = self._add(*gm.step(a, b, ca, cb, self.cfg)[:2])
                    row.append(child)
                    self.edges += 1
                rows.append(row)
            self.actions_a[i] = aa
            self.actions_b[i] = ab
            self.children[i] = rows


def scc_decompose(graph):
    """迭代 Kosaraju。返回 comp[node]、components、每个分量的后继节点集合。"""
    n = len(graph.states)
    succ = []
    pred = [[] for _ in range(n)]
    for i, rows in enumerate(graph.children):
        targets = sorted({child for row in rows for child in row})
        succ.append(targets)
        for j in targets:
            pred[j].append(i)

    visited = bytearray(n)
    order = []
    for root in range(n):
        if visited[root]:
            continue
        visited[root] = 1
        stack = [(root, 0)]
        while stack:
            node, pos = stack[-1]
            if pos < len(succ[node]):
                child = succ[node][pos]
                stack[-1] = (node, pos + 1)
                if not visited[child]:
                    visited[child] = 1
                    stack.append((child, 0))
            else:
                order.append(node)
                stack.pop()

    comp = [-1] * n
    components = []
    for root in reversed(order):
        if comp[root] >= 0:
            continue
        cid = len(components)
        nodes = []
        stack = [root]
        comp[root] = cid
        while stack:
            node = stack.pop()
            nodes.append(node)
            for parent in pred[node]:
                if comp[parent] < 0:
                    comp[parent] = cid
                    stack.append(parent)
        components.append(nodes)
    return comp, components, succ


class InfiniteEndgameSolver:
    def __init__(self, graph, tol=1e-9, max_iter=20_000):
        self.g = graph
        self.tol = tol
        self.max_iter = max_iter
        self.values = [tv if tv is not None else 0.0 for tv in graph.terminal]
        self.policies = [None] * len(graph.states)
        self.iterations = 0
        self.max_residual = 0.0
        self.cyclic_components = 0
        self.acyclic_components = 0

    def _bellman(self, node, values):
        g = self.g
        # 禁三连后为 2×3/2×2 等矩阵。把非法动作嵌入为严格劣势的虚拟动作：
        # A 非法行=-2（A 最大化，绝不选），B 非法列=+2（B 最小化，绝不选）。
        # 合法格价值始终在 [-1,1]，因此均衡中非法动作概率必为 0。
        aa, ab = g.actions_a[node], g.actions_b[node]
        matrix = []
        for ca in COLORS:
            row = []
            for cb in COLORS:
                if ca not in aa:
                    row.append(-2.0)
                elif cb not in ab:
                    row.append(2.0)
                else:
                    row.append(values[g.children[node][aa.index(ca)][ab.index(cb)]])
            matrix.append(row)
        return solve_matrix(matrix)

    def _solve_acyclic(self, node):
        value, pa, pb = self._bellman(node, self.values)
        self.values[node] = value
        self.policies[node] = (pa, pb)

    def _solve_cyclic(self, nodes):
        self.cyclic_components += 1
        # 内部值从 0 开始，等价于有限时域值的极限初值；外部 SCC 已精确求出。
        for node in nodes:
            if self.g.terminal[node] is None:
                self.values[node] = 0.0
        residual = None
        for iteration in range(1, self.max_iter + 1):
            updated = {}
            for node in nodes:
                value, _, _ = self._bellman(node, self.values)
                updated[node] = value
            residual = max(abs(updated[node] - self.values[node]) for node in nodes)
            for node, value in updated.items():
                self.values[node] = value
            self.iterations += 1
            if residual <= self.tol:
                # 用最终值再求一次策略，确保输出与接受的不动点一致。
                for node in nodes:
                    value, pa, pb = self._bellman(node, self.values)
                    self.policies[node] = (pa, pb)
                self.max_residual = max(self.max_residual, residual)
                return
        raise NotConverged(
            f"含环 SCC（{len(nodes)} 状态）在 {self.max_iter} 次迭代后仍未收敛，"
            f"残差 {residual:.3g} > {self.tol:.3g}；不输出伪精确策略。")

    def solve(self):
        g = self.g
        comp, components, succ = scc_decompose(g)
        comp_succ = [set() for _ in components]
        comp_pred = [set() for _ in components]
        for node, targets in enumerate(succ):
            c = comp[node]
            for child in targets:
                cc = comp[child]
                if c != cc:
                    comp_succ[c].add(cc)
                    comp_pred[cc].add(c)

        outdegree = [len(x) for x in comp_succ]
        ready = deque(c for c, degree in enumerate(outdegree) if degree == 0)
        solved = 0
        while ready:
            cid = ready.popleft()
            nodes = components[cid]
            cyclic = len(nodes) > 1 or nodes[0] in succ[nodes[0]]
            if cyclic:
                self._solve_cyclic(nodes)
            else:
                self.acyclic_components += 1
                node = nodes[0]
                if g.terminal[node] is None:
                    self._solve_acyclic(node)
            solved += 1
            for parent in comp_pred[cid]:
                outdegree[parent] -= 1
                if outdegree[parent] == 0:
                    ready.append(parent)
        if solved != len(components):
            raise RuntimeError("SCC condensation 拓扑处理不完整")
        return self

    def result(self):
        root = self.g.root
        policy = self.policies[root]
        pa, pb = policy if policy is not None else (None, None)
        return {"value": self.values[root], "pa": pa, "pb": pb,
                "states": len(self.g.states), "edges": self.g.edges,
                "acyclic_components": self.acyclic_components,
                "cyclic_components": self.cyclic_components,
                "iterations": self.iterations, "max_residual": self.max_residual,
                "forbid_triple": self.g.forbid_triple,
                "colors_a": "".join(self.g.colors_a), "colors_b": "".join(self.g.colors_b)}


def pct(p):
    return "/".join(f"{x:.3%}" for x in p)


def cmd_solve(args):
    t0 = time.time()
    graph = StateGraph(args.a, args.b, forbid_triple=not args.allow_triple,
                       max_states=args.max_states)
    print(f"状态图: {len(graph.states):,} 状态 / {graph.edges:,} 联合动作边 | 建图 {time.time()-t0:.2f}s")
    solver = InfiniteEndgameSolver(graph, tol=args.tol, max_iter=args.max_iter).solve()
    result = solver.result()
    print(f"A: {side_text(args.a)}\nB: {side_text(args.b)}")
    print(f"规则: {'残局禁三连' if not args.allow_triple else '原规则允许三连报废'} | 无限时域，非终局循环=平")
    print(f"A 视角博弈值: {result['value']:+.10f}（胜+1/负-1/平0）")
    if result['pa'] is not None:
        print(f"A 最优 R/G/B: {pct(result['pa'])}")
        print(f"B 最优 R/G/B: {pct(result['pb'])}")
    else:
        print("输入状态已经终局，无后续策略。")
    print(f"SCC: 无环 {result['acyclic_components']}, 有环 {result['cyclic_components']}"
          f" | 迭代 {result['iterations']} | 最大残差 {result['max_residual']:.3g}")
    print(f"总耗时: {time.time()-t0:.2f}s")

    if args.dump:
        with gzip.open(args.dump, "wt", encoding="utf-8") as f:
            for i, (a, b) in enumerate(graph.states):
                policy = solver.policies[i]
                f.write(json.dumps({"a": side_text(a), "b": side_text(b),
                                    "terminal": graph.terminal[i], "v": solver.values[i],
                                    "pa": policy[0] if policy else None,
                                    "pb": policy[1] if policy else None},
                                   ensure_ascii=False, separators=(",", ":")) + "\n")
        print(f"全状态策略表: {args.dump}")


def cmd_selftest(args):
    from game import Side
    s = Side(hp=5, atk=1, dfn=1, cre=4, queue=("G", "G"))
    assert legal_actions(s) == ("R", "B")
    assert legal_actions(s, forbid_triple=False) == COLORS

    # 满属性、双方 1 血：图较小且对称根价值必须为 0；终局严格合并为三个汇点。
    start = gm.start()
    a = gm.replace(start, hp=1, atk=10, dfn=10, cre=10, queue=tuple("RGB"))
    graph = StateGraph(a, a, max_states=args.max_states)
    solver = InfiniteEndgameSolver(graph, tol=1e-9).solve()
    result = solver.result()
    assert abs(result["value"]) < 1e-8, result
    assert sum(tv is not None for tv in graph.terminal) == 3
    for node, tv in enumerate(graph.terminal):
        if tv is not None:
            assert abs(solver.values[node] - tv) < 1e-8
    for node, policy in enumerate(solver.policies):
        if policy is None:
            continue
        pa, pb = policy
        for i, c in enumerate(COLORS):
            if c not in graph.actions_a[node]:
                assert pa[i] < 1e-7
            if c not in graph.actions_b[node]:
                assert pb[i] < 1e-7
    print(f"selftest 通过：禁三连、非法动作零概率、终局三汇点、对称残局值=0、循环收敛")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    solve = sub.add_parser("solve", help="无限时域残局精确/收敛求解")
    solve.add_argument("--a", type=parse_side, required=True)
    solve.add_argument("--b", type=parse_side, required=True)
    solve.add_argument("--max-states", type=int, default=100_000)
    solve.add_argument("--max-iter", type=int, default=20_000)
    solve.add_argument("--tol", type=float, default=1e-9)
    solve.add_argument("--allow-triple", action="store_true", help="对照：允许三连报废而非禁三连")
    solve.add_argument("--dump", default="", help="输出 gzip JSONL 全状态价值与策略")
    solve.set_defaults(func=cmd_solve)
    test = sub.add_parser("selftest")
    test.add_argument("--max-states", type=int, default=200_000)
    test.set_defaults(func=cmd_selftest)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
