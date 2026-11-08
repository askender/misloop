#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""外部采样 CFR：开局子博弈的近似纳什混合策略。

用法:
  python3 cfr.py [迭代数=6000] [子博弈轮数=6]

模型:
  - 同时出牌编码为 A 决策 → B 决策两个节点（B 的信息集不含 A 的动作）
  - 子博弈结束时未分胜负 → 叶子价值 = 评估函数截断到 [-1,1]
    （终局给确切 ±1/0；可把 leaf_u 换成 nash 深度解，更准但慢一个量级）
  - 交替遍历双方，遗憾匹配 + 平均策略累积（标准外部采样 MCCFR）
输出:
  - 开局双方平均混合策略与熵、收敛曲线、各回合策略重心
  - 利用度检验：对双方平均策略的"全知最优反制"值（上界，越接近 0 越接近均衡）
"""
import math
import random
import sys
from collections import defaultdict

import game as gm
import nash
from game import COLORS, Config, start, step

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
cfg = Config()
rng = random.Random(2026)

R_ = defaultdict(lambda: [0.0, 0.0, 0.0])    # 遗憾表 key=(sa,sb,rd,turn)
S_ = defaultdict(lambda: [0.0, 0.0, 0.0])    # 策略和


def rm(r):
    pos = [max(0.0, x) for x in r]
    s = sum(pos)
    return [x / s for x in pos] if s > 0 else [1 / 3] * 3


def leaf_u(sa, sb):
    """A 视角叶子价值：终局确切 ±1/0；未终局用评估函数截断 [-1,1]。"""
    if sa.hp <= 0 or sb.hp <= 0:
        if sa.hp <= 0 and sb.hp <= 0:
            return 0.0 if sa.hp == sb.hp else (1.0 if sa.hp > sb.hp else -1.0)
        return -1.0 if sa.hp <= 0 else 1.0
    return max(-1.0, min(1.0, gm.eval_for(sa, sb) / 50.0))


def traverse(sa, sb, rd, turn, reach, t, ca=None):
    """返回遍历者 t 视角的效用。ca = 先手方已选颜色（B 决策时不可见）。"""
    if sa.hp <= 0 or sb.hp <= 0 or rd > ROUNDS:
        u = leaf_u(sa, sb)
        return u if t == 0 else -u
    I = (sa, sb, rd, turn)
    sig = rm(R_[I])
    if turn == t:
        if turn == 0:
            vals = [traverse(sa, sb, rd, 1, reach * sig[k], t, ca=cx)
                    for k, cx in enumerate(COLORS)]
        else:
            vals = [traverse(*step(sa, sb, ca, cy, cfg)[:2], rd + 1, 0,
                             reach * sig[k], t) for k, cy in enumerate(COLORS)]
        v = sum(sig[k] * vals[k] for k in range(3))
        for k in range(3):
            R_[I][k] += vals[k] - v
        S_[I] = [S_[I][k] + reach * sig[k] for k in range(3)]
        return v
    k = rng.random()
    acc, pick = 0.0, 2
    for j in range(3):
        acc += sig[j]
        if k <= acc:
            pick = j
            break
    if turn == 0:
        return traverse(sa, sb, rd, 1, reach, t, ca=COLORS[pick])
    return traverse(*step(sa, sb, ca, COLORS[pick], cfg)[:2], rd + 1, 0, reach, t)


def avg(I):
    s = S_.get(I)
    if not s or sum(s) <= 0:
        return [1 / 3] * 3
    t = sum(s)
    return [x / t for x in s]


def entropy(p):
    return -sum(x * math.log2(x) for x in p if x > 1e-12)


def pct(p):
    return "/".join(f"{x:.0%}" for x in p)


def br(sa, sb, rd, turn, ca, me):
    """me 的最优反制值（me 视角）：知道对方的平均策略，但不知道当轮暗牌。"""
    if sa.hp <= 0 or sb.hp <= 0 or rd > ROUNDS:
        u = leaf_u(sa, sb)
        return u if me == 0 else -u
    if turn == me:
        if me == 0:
            return max(br(sa, sb, rd, 1, cx, me) for cx in COLORS)
        return max(br(*step(sa, sb, ca, cx, cfg)[:2], rd + 1, 0, None, me)
                   for cx in COLORS)
    sig = avg((sa, sb, rd, turn))
    if turn == 0:
        return sum(sig[k] * br(sa, sb, rd, 1, cy, me) for k, cy in enumerate(COLORS))
    return sum(sig[k] * br(*step(sa, sb, ca, cy, cfg)[:2], rd + 1, 0, None, me)
               for k, cy in enumerate(COLORS))


def main():
    print(f"外部采样 CFR：开局 {ROUNDS} 轮子博弈（cre={cfg.cre_start}, 上限{cfg.cap_cre}, 绿限定防御），叶子 = 评估函数截断")
    print(f"迭代 {ITERS} 次…")
    st = start(cfg)
    I_A = (st, st, 1, 0)
    I_B = (st, st, 1, 1)
    checkpoints = sorted({max(1, ITERS // 20), ITERS // 5, ITERS // 2, ITERS})
    for it in range(1, ITERS + 1):
        traverse(st, st, 1, 0, 1.0, (it - 1) % 2)
        if it in checkpoints:
            print(f"  iter {it:>6}: A开局 {pct(avg(I_A))}  B开局 {pct(avg(I_B))}"
                  f"  熵 {entropy(avg(I_A)):.2f}/{entropy(avg(I_B)):.2f} bit")

    pa, pb = avg(I_A), avg(I_B)
    print("== 开局平均混合策略（近似纳什） ==")
    print(f"  A: R/G/B = {pct(pa)}  熵 {entropy(pa):.2f} bit（均匀猜拳 = 1.58）")
    print(f"  B: R/G/B = {pct(pb)}  熵 {entropy(pb):.2f} bit")
    for rd in range(1, ROUNDS + 1):
        infos = [I for I in S_ if I[2] == rd and I[3] == 0 and sum(S_[I]) > 0]
        if not infos:
            continue
        tot = [0.0, 0.0, 0.0]
        for I in infos:
            s = S_[I]
            tot = [tot[i] + s[i] for i in range(3)]
        wsum = sum(tot)
        print(f"  第{rd}回合策略重心(按访问量加权): R {tot[0]/wsum:.0%} / G {tot[1]/wsum:.0%}"
              f" / B {tot[2]/wsum:.0%}（{len(infos)} 个局面）")
    print("== 利用度检验（最优反制值；越接近 0，平均策略越接近均衡） ==")
    v_a = br(st, st, 1, 0, None, 0)
    v_b = -br(st, st, 1, 0, None, 1)
    print(f"  对 A 平均策略: {v_a:+.3f}   对 B 平均策略: {v_b:+.3f}")
    print(f"  信息集总数: {len(S_)}")


if __name__ == "__main__":
    main()
