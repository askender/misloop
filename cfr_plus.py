#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vanilla CFR+（全遍历 + RM+ + 线性平均）：开局子博弈精确求解。

用法:
  python3 cfr_plus.py [迭代数=300] [轮数=5]

与 cfr.py（外部采样 MCCFR）的区别:
  - 每轮迭代完整枚举 3x3=9 个联合动作，零采样方差
  - RM+: 累积遗憾更新后截断负值
  - 线性平均: 平均策略按迭代序号加权
  → 利用度应以 O(1/T) 快速降到 ~0
"""
import math
import sys
from collections import defaultdict

import game as gm
from game import COLORS, Config, start, step

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
cfg = Config()

R_A = defaultdict(lambda: [0.0, 0.0, 0.0])    # A 累积遗憾 key=(sa,sb,rd)
R_B = defaultdict(lambda: [0.0, 0.0, 0.0])
S_A = defaultdict(lambda: [0.0, 0.0, 0.0])    # A 平均策略和（线性加权）
S_B = defaultdict(lambda: [0.0, 0.0, 0.0])


def leaf_u(sa, sb):
    """A 视角叶子价值：终局确切 ±1/0；未终局用评估函数截断 [-1,1]。"""
    if sa.hp <= 0 or sb.hp <= 0:
        if sa.hp <= 0 and sb.hp <= 0:
            return 0.0 if sa.hp == sb.hp else (1.0 if sa.hp > sb.hp else -1.0)
        return -1.0 if sa.hp <= 0 else 1.0
    return max(-1.0, min(1.0, gm.eval_for(sa, sb) / 50.0))


def rm(r):
    pos = [max(0.0, x) for x in r]
    s = sum(pos)
    return [x / s for x in pos] if s > 0 else [1 / 3] * 3


def cfr(sa, sb, rd, pa, pb, t):
    """pa/pb = 双方到达该状态的 reach。返回 A 视角效用。全遍历。"""
    if sa.hp <= 0 or sb.hp <= 0 or rd > ROUNDS:
        return leaf_u(sa, sb)
    IA = IB = (sa, sb, rd)
    sig_a, sig_b = rm(R_A[IA]), rm(R_B[IB])
    child = {}                                   # (i,j) → A 视角效用
    u_a = [0.0, 0.0, 0.0]
    for i, ca in enumerate(COLORS):
        for j, cb in enumerate(COLORS):
            v = cfr(*step(sa, sb, ca, cb, cfg)[:2], rd + 1,
                    pa * sig_a[i], pb * sig_b[j], t)
            child[(i, j)] = v
            u_a[i] += sig_b[j] * v               # B 采自己策略时 A 出 ca 的期望
    v_a = sum(sig_a[i] * u_a[i] for i in range(3))
    for i in range(3):                           # RM+: 截断负遗憾；反事实因子 = 对手 reach
        R_A[IA][i] = max(0.0, R_A[IA][i] + pb * (u_a[i] - v_a))
    for j in range(3):
        u_b_j = -sum(sig_a[i] * child[(i, j)] for i in range(3))   # 零和
        R_B[IB][j] = max(0.0, R_B[IB][j] + pa * (u_b_j - (-v_a)))
    S_A[IA] = [S_A[IA][i] + (t + 1) * pa * sig_a[i] for i in range(3)]
    S_B[IB] = [S_B[IB][j] + (t + 1) * pb * sig_b[j] for j in range(3)]
    return v_a


def avg_A(I):
    s = S_A.get(I)
    return [x / sum(s) for x in s] if s and sum(s) > 0 else [1 / 3] * 3


def avg_B(I):
    s = S_B.get(I)
    return [x / sum(s) for x in s] if s and sum(s) > 0 else [1 / 3] * 3


def entropy(p):
    return -sum(x * math.log2(x) for x in p if x > 1e-12)


def pct(p):
    return "/".join(f"{x:.0%}" for x in p)


def br(sa, sb, rd, me):
    """me 对「对手按平均策略出牌」的最优反制值（me 视角）。"""
    if sa.hp <= 0 or sb.hp <= 0 or rd > ROUNDS:
        u = leaf_u(sa, sb)
        return u if me == 0 else -u
    if me == 0:
        return max(sum(avg_B((sa, sb, rd))[j] *
                       br(*step(sa, sb, ca, cb, cfg)[:2], rd + 1, 1)
                       for j, cb in enumerate(COLORS))
                   for ca in COLORS)
    return -max(sum(avg_A((sa, sb, rd))[i] *
                    br(*step(sa, sb, ca, cb, cfg)[:2], rd + 1, 0)
                    for i, ca in enumerate(COLORS))
                for cb in COLORS)


def main():
    print(f"Vanilla CFR+：开局 {ROUNDS} 轮子博弈全遍历（RM+ + 线性平均），迭代 {ITERS}")
    st = start(cfg)
    IA = IB = (st, st, 1)
    for it in range(1, ITERS + 1):
        cfr(st, st, 1, 1.0, 1.0, it)
        if it in sorted({max(1, ITERS // 20), ITERS // 5, ITERS // 2, ITERS}):
            print(f"  iter {it:>5}: A开局 {pct(avg_A(IA))}  B开局 {pct(avg_B(IB))}"
                  f"  熵 {entropy(avg_A(IA)):.2f}/{entropy(avg_B(IB)):.2f} bit")
    pa, pb = avg_A(IA), avg_B(IB)
    print("== 开局平均混合策略（CFR+ 近似纳什） ==")
    print(f"  A: R/G/B = {pct(pa)}  熵 {entropy(pa):.2f} bit（均匀 = 1.58）")
    print(f"  B: R/G/B = {pct(pb)}  熵 {entropy(pb):.2f} bit")
    for rd in range(1, ROUNDS + 1):
        infos_a = [I for I in S_A if I[2] == rd and sum(S_A[I]) > 0]
        if not infos_a:
            continue
        tot = [0.0, 0.0, 0.0]
        for I in infos_a:
            s = S_A[I]
            tot = [tot[i] + s[i] for i in range(3)]
        w = sum(tot)
        print(f"  第{rd}回合 A 策略重心: R {tot[0]/w:.0%} / G {tot[1]/w:.0%} / B {tot[2]/w:.0%}"
              f"（{len(infos_a)} 个局面）")
    print("== 利用度检验（对平均策略的最优反制；→0 即均衡） ==")
    v_a = br(st, st, 1, 0)
    v_b = -br(st, st, 1, 1)
    print(f"  对 A 平均策略: {v_a:+.4f}   对 B 平均策略: {v_b:+.4f}   合计利用度: {v_a + v_b:+.4f}")
    print(f"  信息集总数: {len(S_A)}")


if __name__ == "__main__":
    main()
