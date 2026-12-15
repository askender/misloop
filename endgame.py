#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""残局精确求解与有界全库实验（v3.4，同时行动零和矩阵纳什）。

定义：状态 = 双方 Side(hp/atk/dfn/cre/queue/...) + 剩余回合 d。
  V_d(s) = 当前 3×3 矩阵 [V_{d-1}(child)] 的纳什值；
  终局 = 胜 +1 / 负 -1 / 平 0；d=0 尚未分胜负 = 规则回合耗尽的平局 0。
返回 A 视角价值与双方均衡混合，不做任何对手类型判断。

三种用法：
  # 任意残局按需精确求解（a/b = hp,atk,dfn,cre,queue；- 表示空队列）
  python3 endgame.py solve --a 3,2,1,4,GBR --b 2,1,2,3,RBG --depth 8

  # 估算全库规模（队列长度 0..Q；属性各 1..A；双方 hp 各 1..H）
  python3 endgame.py estimate --hp 20 --attr 10 --queue 5 --depth 400

  # 穷举一批小型种子状态及其搜索闭包；可导出 gzip JSONL 表
  python3 endgame.py build --hp 2 --attr 2 --queue 2 --depth 5 \
      --dump logs/endgame_micro.jsonl.gz

  python3 endgame.py selftest
  python3 endgame.py reach --rounds 6   # 从真实开局前向计数可达状态

矩阵求解使用纯鞍点/支撑枚举的快速路径，退化支撑由 scipy LP 精确兜底；
20,000 个随机整数矩阵已与双向 LP 交叉验证，价值和纳什不等式全部通过。
注意：build 的 hp/attr/queue 是**种子状态范围**，不是对规则打补丁；搜索中的
升级和入队可自然超出该范围。真正完整 v3.4 闭包仍允许属性到 10、队列到 5。
"""
import argparse
import gzip
import json
import time
from itertools import product

import game as gm
from game import COLORS, Side
from nash import solve_matrix


def side_key(s):
    return (s.hp, s.atk, s.dfn, s.cre, s.queue, s.cre_pend, s.bcool)


def terminal_value(a, b):
    """A 视角精确终局收益；未终局返回 None。"""
    if a.hp > 0 and b.hp > 0:
        return None
    if a.hp <= 0 and b.hp <= 0:
        return 0.0 if a.hp == b.hp else (1.0 if a.hp > b.hp else -1.0)
    return -1.0 if a.hp <= 0 else 1.0


class EndgameSolver:
    """有限剩余回合的精确矩阵纳什求解器；记忆化 + 双方座位对称规范化。"""

    def __init__(self, cfg=None, use_symmetry=True):
        self.cfg = cfg or gm.Config()
        self.use_symmetry = use_symmetry
        self.memo = {}                 # (canonical a, b, d) -> (v, pa, pb)
        self.calls = 0
        self.cache_hits = 0
        self.matrix_calls = 0

    def solve(self, a, b, d):
        """返回 (A 视角价值, A 的 R/G/B 概率, B 的 R/G/B 概率)。"""
        if d < 0:
            raise ValueError("剩余回合必须 >= 0")
        self.calls += 1
        tv = terminal_value(a, b)
        if tv is not None:
            return tv, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]
        if d == 0:
            return 0.0, [1 / 3] * 3, [1 / 3] * 3

        if self.use_symmetry and side_key(a) > side_key(b):
            v, pb, pa = self.solve(b, a, d)
            return -v, pa, pb

        key = (a, b, d)
        hit = self.memo.get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit

        self.matrix_calls += 1
        matrix = [[self.solve(*gm.step(a, b, ca, cb, self.cfg)[:2], d - 1)[0]
                   for cb in COLORS] for ca in COLORS]
        result = solve_matrix(matrix)
        self.memo[key] = result
        return result

    def stats(self):
        return {"cached_matrix_states": len(self.memo), "matrix_calls": self.matrix_calls,
                "recursive_calls": self.calls, "cache_hits": self.cache_hits}


def parse_side(text):
    try:
        hp, atk, dfn, cre, queue = text.strip().upper().split(",")
        queue = "" if queue == "-" else queue
        if len(queue) > 5 or any(c not in COLORS for c in queue):
            raise ValueError("队列须为 0~5 个 R/G/B")
        return Side(hp=int(hp), atk=int(atk), dfn=int(dfn), cre=int(cre), queue=tuple(queue))
    except Exception as exc:
        raise argparse.ArgumentTypeError(f"Side 格式应为 hp,atk,dfn,cre,queue: {text!r}") from exc


def side_text(s):
    return f"{s.hp},{s.atk},{s.dfn},{s.cre},{''.join(s.queue) or '-'}"


def pct(p):
    return "/".join(f"{x:.2%}" for x in p)


def cmd_solve(args):
    solver = EndgameSolver()
    t0 = time.time()
    value, pa, pb = solver.solve(args.a, args.b, args.depth)
    print(f"A: {side_text(args.a)}\nB: {side_text(args.b)}\n剩余回合: {args.depth}")
    print(f"A 视角精确博弈值: {value:+.9f}  (胜+1/负-1/平0)")
    print(f"A 均衡 R/G/B: {pct(pa)} | B 均衡 R/G/B: {pct(pb)}")
    print(f"类型: {'纯策略' if max(pa) > 1-1e-8 and max(pb) > 1-1e-8 else '需要混合'}")
    print(f"搜索: {solver.stats()} | {time.time()-t0:.3f}s")


def queue_count(q):
    return (3 ** (q + 1) - 1) // 2


def estimate(hp, attr, queue, depth):
    sides = hp * attr ** 3 * queue_count(queue)
    ordered = sides ** 2
    unordered = sides * (sides + 1) // 2
    entries = unordered * depth
    return {"per_side": sides, "ordered_pairs": ordered, "unordered_pairs": unordered,
            "horizon_entries": entries, "raw_32_bytes": entries * 32}


def human_int(n):
    return f"{n:,}"


def human_bytes(n):
    units = ["B", "KB", "MB", "GB", "TB", "PB", "EB"]
    value = float(n)
    for unit in units:
        if value < 1000 or unit == units[-1]:
            return f"{value:.2f}{unit}"
        value /= 1000


def print_estimate(hp, attr, queue, depth):
    e = estimate(hp, attr, queue, depth)
    print(f"范围: 双方 hp 1..{hp}, 三属性各 1..{attr}, 队列长度 0..{queue}, 剩余回合 1..{depth}")
    print(f"单方队列组合: {queue_count(queue)}")
    print(f"单方状态: {human_int(e['per_side'])}")
    print(f"双方有序状态: {human_int(e['ordered_pairs'])}")
    print(f"利用座位对称后的无序状态: {human_int(e['unordered_pairs'])}")
    print(f"乘剩余回合后的最大表项: {human_int(e['horizon_entries'])}")
    print(f"仅按 32 字节/项的极简存储下界: {human_bytes(e['raw_32_bytes'])}")
    print("注: 这是笛卡尔积上界，不含不可达状态剪枝；也不含 Python/索引实际开销。")


def cmd_estimate(args):
    print_estimate(args.hp, args.attr, args.queue, args.depth)


def generate_sides(hp_cap, attr_cap, queue_cap):
    queues = ["".join(p) for n in range(queue_cap + 1) for p in product(COLORS, repeat=n)]
    return [Side(hp=hp, atk=atk, dfn=dfn, cre=cre, queue=tuple(queue))
            for hp, atk, dfn, cre, queue in product(
                range(1, hp_cap + 1), range(1, attr_cap + 1),
                range(1, attr_cap + 1), range(1, attr_cap + 1), queues)]


def cmd_build(args):
    sides = generate_sides(args.hp, args.attr, args.queue)
    solver = EndgameSolver()
    t0 = time.time()
    pairs = len(sides) * (len(sides) + 1) // 2
    done = 0
    print(f"种子单方状态 {len(sides):,}，无序双方种子 {pairs:,}，深度 {args.depth}")
    for i, a in enumerate(sides):
        for b in sides[i:]:
            solver.solve(a, b, args.depth)
            done += 1
        if (i + 1) % max(1, len(sides) // 10) == 0:
            print(f"  {done:,}/{pairs:,} 种子 | 缓存 {len(solver.memo):,} | {time.time()-t0:.1f}s",
                  flush=True)
    elapsed = time.time() - t0
    summary = {"seed_hp": args.hp, "seed_attr": args.attr, "seed_queue": args.queue,
               "depth": args.depth, "seed_sides": len(sides), "seed_pairs": pairs,
               "elapsed_seconds": round(elapsed, 3), **solver.stats()}
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.dump:
        with gzip.open(args.dump, "wt", encoding="utf-8") as f:
            for (a, b, d), (value, pa, pb) in solver.memo.items():
                f.write(json.dumps({"d": d, "a": side_text(a), "b": side_text(b),
                                    "v": value, "pa": pa, "pb": pb},
                                   ensure_ascii=False, separators=(",", ":")) + "\n")
        print(f"完整缓存表已写入: {args.dump}")
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"摘要已写入: {args.summary}")


def cmd_selftest(_):
    """对称优化 vs 不优化，以及交换座位/初始对称局的交叉验证。"""
    import random
    rng = random.Random(7)
    opt, brute = EndgameSolver(use_symmetry=True), EndgameSolver(use_symmetry=False)
    for case in range(30):
        def random_side():
            queue = tuple(rng.choice(COLORS) for _ in range(rng.randrange(4)))
            return Side(hp=rng.randint(1, 3), atk=rng.randint(1, 3),
                        dfn=rng.randint(1, 3), cre=rng.randint(1, 4), queue=queue)
        a, b, d = random_side(), random_side(), rng.randint(1, 4)
        va, pa, qa = opt.solve(a, b, d)
        vb, pb, qb = opt.solve(b, a, d)
        vc, pc, qc = brute.solve(a, b, d)
        assert abs(va + vb) < 1e-8, (case, va, vb)
        assert abs(va - vc) < 1e-8, (case, va, vc)
        assert max(abs(x-y) for x, y in zip(pa, qb)) < 1e-8
        assert max(abs(x-y) for x, y in zip(qa, pb)) < 1e-8
        assert max(abs(x-y) for x, y in zip(pa, pc)) < 1e-8
        assert max(abs(x-y) for x, y in zip(qa, qc)) < 1e-8
    start = gm.start()
    for d in range(1, 6):
        value, _, _ = opt.solve(start, start, d)
        assert abs(value) < 1e-8, (d, value)
    print(f"selftest 通过：30 个随机残局（对称/非对称求解一致）+ 初始对称 d1..5 价值=0")
    print(f"优化求解器: {opt.stats()}")
    print(f"无对称求解器: {brute.stats()}")


def cmd_reach(args):
    """从真实 v3.4 开局前向枚举有序双方可达状态（不借助笛卡尔积估计）。"""
    cfg = gm.Config()
    start = gm.start(cfg)
    current = {(start, start)}
    print("从真实开局前向枚举；每轮展开 9 个联合动作，终局不再展开")
    print(f"r0: {len(current):,}")
    for rd in range(1, args.rounds + 1):
        t0 = time.time()
        following = set()
        terminal = 0
        for a, b in current:
            if terminal_value(a, b) is not None:
                terminal += 1
                following.add((a, b))
                continue
            for ca in COLORS:
                for cb in COLORS:
                    following.add(gm.step(a, b, ca, cb, cfg)[:2])
        generated = (len(current) - terminal) * 9 + terminal
        current = following
        print(f"r{rd}: {len(current):,} 可达状态 | 本轮去重 {generated-len(current):,}"
              f" | 上代终局 {terminal:,} | {time.time()-t0:.2f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    solve = sub.add_parser("solve", help="任意残局精确求解")
    solve.add_argument("--a", type=parse_side, required=True, help="hp,atk,dfn,cre,queue")
    solve.add_argument("--b", type=parse_side, required=True, help="hp,atk,dfn,cre,queue")
    solve.add_argument("--depth", type=int, default=8, help="剩余回合")
    solve.set_defaults(func=cmd_solve)

    est = sub.add_parser("estimate", help="估算笛卡尔积全库规模")
    est.add_argument("--hp", type=int, default=20)
    est.add_argument("--attr", type=int, default=10)
    est.add_argument("--queue", type=int, default=5)
    est.add_argument("--depth", type=int, default=400)
    est.set_defaults(func=cmd_estimate)

    build = sub.add_parser("build", help="穷举小型种子残局及搜索闭包")
    build.add_argument("--hp", type=int, default=2)
    build.add_argument("--attr", type=int, default=2)
    build.add_argument("--queue", type=int, default=2)
    build.add_argument("--depth", type=int, default=5)
    build.add_argument("--dump", default="", help="输出 gzip JSONL 全表")
    build.add_argument("--summary", default="", help="输出 JSON 摘要")
    build.set_defaults(func=cmd_build)

    test = sub.add_parser("selftest", help="对称与穷举求解交叉验证")
    test.set_defaults(func=cmd_selftest)

    reach = sub.add_parser("reach", help="从真实开局前向计数可达状态（默认仅到 r6，防内存爆炸）")
    reach.add_argument("--rounds", type=int, default=6)
    reach.set_defaults(func=cmd_reach)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
