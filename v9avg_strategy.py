#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v9avg 的可解释语义策略（4 条规则，321/363 双座位全胜）。

这不是 v9avg 本身；它是从 v9avg 的 10,438 个真实状态中拟合出的
深度 4 / 8 叶决策树，去重后得到 4 条人类可读规则。

规则（按顺序，第一条命中即执行）：
  1. 第 1–2 回合（对手可见队列 ≤1 张）：出 G。
  2. 第 3–4 回合：对手可见队列里 R ≥3 张 → B；否则 → R。
  3. 第 5 回合起，对手可见队列全是 G：
       第 5–79 回合 → R；第 80 回合及以后 → B（安全上限边缘）。
  4. 第 5 回合起，对手队列不是全 G：
       自己队列从左数第 4 格是 G → R；否则 → G。
       （第 5 回合这一格是上一手；第 6 回合起是倒数第二手。）

性能：363 字符串双座位 321/363 全胜；对 BG/BR/dual BG 2-0；
      对 v8c/v7 为 1-1。v9avg 本体是 361/363。
"""
from __future__ import annotations
import game as gm


class V9SemanticStrategy:
    stochastic = False

    def act(self, my, opp, rd):
        oq = list(opp.queue)
        q = list(my.queue)
        # 规则 1：第 1–2 回合
        if len(oq) <= 1:
            return "G"
        # 规则 2：第 3–4 回合
        if rd <= 4:
            return "B" if oq.count("R") >= 3 else "R"
        # 规则 3：第 5 回合起，对手队列全是 G
        if oq.count("G") == 5:
            return "R" if rd <= 79 else "B"
        # 规则 4：对手队列不是全 G
        return "R" if (len(q) >= 4 and q[3] == "G") else "G"

    def reset(self, seed=0):
        pass

    def observe(self, opp_move, rd):
        pass


# 兼容旧名字
V9TreeStrategy = V9SemanticStrategy


if __name__ == "__main__":
    print("v9avg 4-rule semantic strategy: 321/363 full wins; v9avg 361/363")
