#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""① 混合策略分析：每个局面把"双方同时出牌"当作 3×3 零和矩阵博弈精确求解
（深度受限搜索 + 启发式叶子），自博弈观察均衡混合策略——量化"该多随机"。"""
import math
import random
from collections import Counter, defaultdict
from itertools import combinations

import game as gm
from game import COLORS, Config, eval_for, start, step, BIG


# ---------------------------------------------------------------- 3×3 矩阵博弈求解
SADDLE = [0, 0]          # [有纯鞍点的矩阵数, 已求解矩阵总数]


def _solve3(A, b):
    """解 3×3 线性方程组 Ax=b（高斯消元），奇异返回 None。"""
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(3):
            if r != col and M[r][col]:
                f = M[r][col] / M[col][col]
                for k in range(col, 4):
                    M[r][k] -= f * M[col][k]
    return [M[i][3] / M[i][i] for i in range(3)]


def solve_matrix_lp(M):
    """退化支撑时用线性规划求精确矩阵纳什（行 max / 列 min）。"""
    from scipy.optimize import linprog

    # 行玩家: max v，满足每列 v - Σ_i p_i M[i][j] <= 0。
    row = linprog([0.0, 0.0, 0.0, -1.0],
                  A_ub=[[-M[i][j] for i in range(3)] + [1.0] for j in range(3)],
                  b_ub=[0.0] * 3, A_eq=[[1.0, 1.0, 1.0, 0.0]], b_eq=[1.0],
                  bounds=[(0, None)] * 3 + [(None, None)], method="highs")
    if not row.success:
        raise RuntimeError(f"行玩家矩阵 LP 失败: {row.message}")
    # 列玩家: min v，满足每行 Σ_j M[i][j] q_j - v <= 0。
    col = linprog([0.0, 0.0, 0.0, 1.0],
                  A_ub=[list(M[i]) + [-1.0] for i in range(3)],
                  b_ub=[0.0] * 3, A_eq=[[1.0, 1.0, 1.0, 0.0]], b_eq=[1.0],
                  bounds=[(0, None)] * 3 + [(None, None)], method="highs")
    if not col.success:
        raise RuntimeError(f"列玩家矩阵 LP 失败: {col.message}")
    v = row.x[3]
    if abs(v - col.x[3]) > 1e-7:
        raise RuntimeError(f"双向矩阵 LP 价值不一致: {v} vs {col.x[3]}")
    return v, list(row.x[:3]), list(col.x[:3])


def solve_matrix(M, eps=1e-9):
    """行玩家最大化的 3×3 零和矩阵 → (value, p_row, p_col)。"""
    SADDLE[1] += 1
    # 1) 纯鞍点
    rmin = [min(row) for row in M]
    cmax = [max(M[i][j] for i in range(3)) for j in range(3)]
    vi = max(range(3), key=lambda i: rmin[i])
    vj = min(range(3), key=lambda j: cmax[j])
    if abs(rmin[vi] - cmax[vj]) < 1e-12:
        SADDLE[0] += 1
        p = [0.0] * 3; p[vi] = 1.0
        q = [0.0] * 3; q[vj] = 1.0
        return M[vi][vj], p, q
    # 2) 2×2 支撑枚举
    for ri, rj in combinations(range(3), 2):
        for ci, cj in combinations(range(3), 2):
            a, b2 = M[ri][ci], M[ri][cj]
            c, d = M[rj][ci], M[rj][cj]
            den = (a - b2) - (c - d)
            if abs(den) < eps:
                continue
            p1 = (d - c) / den
            den2 = (a - c) - (b2 - d)
            if abs(den2) < eps:
                continue
            q1 = (d - b2) / den2
            if not (eps < p1 < 1 - eps and eps < q1 < 1 - eps):
                continue
            p = [0.0] * 3; p[ri] = p1; p[rj] = 1 - p1
            q = [0.0] * 3; q[ci] = q1; q[cj] = 1 - q1
            v = sum(p[i] * M[i][ci] for i in range(3))
            if (all(sum(p[i] * M[i][j] for i in range(3)) >= v - 1e-7 for j in range(3))
                    and all(sum(M[i][j] * q[j] for j in range(3)) <= v + 1e-7 for i in range(3))):
                return v, p, q
    # 3) 3×3 全支撑
    A = [[M[0][1] - M[0][0], M[1][1] - M[1][0], M[2][1] - M[2][0]],
         [M[0][2] - M[0][0], M[1][2] - M[1][0], M[2][2] - M[2][0]],
         [1.0, 1.0, 1.0]]
    p = _solve3(A, [0.0, 0.0, 1.0])
    Bm = [[M[1][0] - M[0][0], M[1][1] - M[0][1], M[1][2] - M[0][2]],
          [M[2][0] - M[0][0], M[2][1] - M[0][1], M[2][2] - M[0][2]],
          [1.0, 1.0, 1.0]]
    q = _solve3(Bm, [0.0, 0.0, 1.0])
    if p and q and all(x > eps for x in p) and all(x > eps for x in q):
        v = sum(p[i] * M[i][0] for i in range(3))
        if (all(sum(p[i] * M[i][j] for i in range(3)) >= v - 1e-7 for j in range(3))
                and all(sum(M[i][j] * q[j] for j in range(3)) <= v + 1e-7 for i in range(3))):
            s = sum(p); p = [x / s for x in p]
            s = sum(q); q = [x / s for x in q]
            return v, p, q
    # 4) 退化支撑（如 2×3 / 3×2）：纯 max-min 不一定是均衡，用 LP 精确兜底
    return solve_matrix_lp(M)


# ---------------------------------------------------------------- 深度受限均衡
def nash_factory(depth_max, cfg, eval_fn=eval_for):
    """solve(x, y, d) → (x视角价值, x的均衡混合, y的均衡混合)。带记忆化。"""
    memo = {}

    def solve(x, y, d):
        if x.hp <= 0 or y.hp <= 0:
            if x.hp <= 0 and y.hp <= 0:
                v = 0.0 if x.hp == y.hp else (BIG if x.hp > y.hp else -BIG)
            else:
                v = -BIG if x.hp <= 0 else BIG
            return v, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]
        if d == 0:
            return eval_fn(x, y), [1 / 3] * 3, [1 / 3] * 3
        key = (x, y, d)
        r = memo.get(key)
        if r is None:
            M = [[solve(*step(x, y, cx, cy, cfg)[:2], d - 1)[0] for cy in COLORS]
                 for cx in COLORS]
            r = solve_matrix(M)
            memo[key] = r
        return r

    return solve


def sample(p, rng):
    p = [max(0.0, x) for x in p]
    r = rng.random() * sum(p)
    acc = 0.0
    for c, w in zip(COLORS, p):
        acc += w
        if r <= acc:
            return c
    return COLORS[-1]


def entropy(p):
    return -sum(x * math.log2(x) for x in p if x > 1e-12)


def judge(a, b):
    if a.hp <= 0 and b.hp <= 0:
        return 1 if a.hp > b.hp else (2 if b.hp > a.hp else 0)
    if a.hp <= 0:
        return 2
    if b.hp <= 0:
        return 1
    return 0


def self_play(solve, depth, cfg, rng, collect=None):
    """一局自博弈。collect 为要记录的回合集合。返回 (胜负, 记录, 总回合数)。"""
    a = b = start(cfg)
    log = []
    rd = 0
    while a.hp > 0 and b.hp > 0 and rd < cfg.max_rounds:
        rd += 1
        _, pa, qa = solve(a, b, depth)          # 一次求解给出双方均衡混合
        ca, cb = sample(pa, rng), sample(qa, rng)
        if collect is None or rd in collect:
            log.append((rd, pa, qa, ca, cb, a, b))
        a, b, _, _ = step(a, b, ca, cb, cfg)
    return judge(a, b), log, rd


def pct(p):
    return "/".join(f"{x:.0%}" for x in p)


def main():
    cfg = Config()
    solve = nash_factory(6, cfg)

    print("== ① 根局面的均衡混合策略（深度越大越可信；对称博弈价值应≈0）==")
    for depth in (3, 4, 5, 6):
        v, p, q = solve(start(cfg), start(cfg), depth)
        h = entropy(p)
        print(f"  深度{depth}: 出牌概率 R/G/B = {pct(p)} | 熵 {h:.2f} bit"
              f"（均匀猜拳 = {math.log2(3):.2f}）| 价值 {v:+.2f}")
    v, p, q = nash_factory(6, cfg, eval_fn=lambda a, b: float(a.hp - b.hp))(
        start(cfg), start(cfg), 6)
    print(f"  深度6·换纯血量差评估: R/G/B = {pct(p)} | 熵 {entropy(p):.2f} bit"
          f" | 价值 {v:+.2f}（检验结论是否依赖评估函数）")

    print("== ② 均衡自博弈（深度4）：确定性镜像线 ==")
    rng = random.Random(1)
    w, log, nrd = self_play(solve, 4, cfg, rng, collect=set(range(1, 9)))
    for rd, pa, qa, ca, cb, a, b in log:
        print(f"  r{rd:<2} A出{ca} B出{cb}（混合 {pct(pa)} / {pct(qa)}）"
              f" | hp {a.hp}/{b.hp}")
    print(f"  （共 {nrd} 回合，结果 {'平' if w == 0 else ('A' if w == 1 else 'B') + '胜'}）")
    outcomes = Counter()
    for g in range(40):
        w, _, _ = self_play(solve, 4, cfg, rng)
        outcomes[w] += 1
    print(f"  40局自博弈: A {outcomes[1]} / B {outcomes[2]} / 平 {outcomes[0]}"
          f"（均衡是同一确定性线 → 全平是预期）")

    print("== ③ 鞍点普查：需要混合策略的局面有多少？==")
    # (a) 迄今全部矩阵
    print(f"  迄今求解的所有当轮矩阵: {SADDLE[1]} 个，其中纯鞍点 {SADDLE[0]} 个"
          f"（{SADDLE[0] / SADDLE[1]:.1%}）")
    # (b) 随机对局可达局面：逐局面检查其当轮矩阵（子树深度3）
    solve3 = nash_factory(3, cfg)
    states = []
    for g in range(30):
        a = b = start(cfg)
        ra, rb = random.Random(g), random.Random(10_000 + g)
        for rd in range(60):
            if a.hp <= 0 or b.hp <= 0:
                break
            states.append((a, b))
            a, b, _, _ = step(a, b, ra.choice(COLORS), rb.choice(COLORS), cfg)
    uniq = list(dict.fromkeys(states))
    n_mixed = 0
    examples = []
    for x, y in uniq:
        M = [[solve3(*step(x, y, cx, cy, cfg)[:2], 2)[0] for cy in COLORS]
             for cx in COLORS]
        v, p, q = solve_matrix(M)
        if max(p) < 0.99 or max(q) < 0.99:
            n_mixed += 1
            if len(examples) < 4:
                examples.append((x, y, p, q, v))
    print(f"  随机对局可达的 {len(uniq)} 个局面（当轮矩阵，子树深度3）: "
          f"需要混合 {n_mixed} 个（{n_mixed / len(uniq):.1%}）")
    for x, y, p, q, v in examples:
        print(f"    例: hp{x.hp}/{y.hp} 攻{x.atk}/{y.atk} 防{x.dfn}/{y.dfn}"
              f" 队列{''.join(x.queue)}/{''.join(y.queue)}"
              f" → A混[{pct(p)}] B混[{pct(q)}] 价值{v:+.2f}")

    print("== ④ 解读 ==")
    print("  · 若所有局面都是纯鞍点：最优应对是确定性读牌，不需要掷骰子；")
    print("    相克网是『固定套路之间』的现象，自适应玩家可以脱困。")
    print("  · 若存在无鞍点局面：那些状态才是真正『该多随机』的地方。")
    print("  · 注意：结论受搜索深度(≤6)与启发式评估影响，完整 CFR 是下一步。")


if __name__ == "__main__":
    main()
