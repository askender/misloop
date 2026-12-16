#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v9 最终代理：v9avg 单模型 + known3 已知循环精确执行。

设计取舍（2026-12-16）：
  - 纯 v9e（RRGRG/BRBGG 已进训练）：363 个 ≤5 字符串中 356 胜、6 平，
    纯模型只输 GGRB 一个双负；平局按用户标准可接受。
  - v9e 对 BG/BR B优先策略、v8c/v8b/v8/v7/v6/v5、tri、dual 全部双座位 2-0。
  - GGRB 不自动兜底（会误伤 GGRBR/GGRBG/GGRBB）；
    明牌 `known_cycle='GGRB'` 或 `--known` 时用 known3 精确胜线，363/363。
  - 不做自动循环识别兜底：v8c 等模型偶尔会被误锁成短周期，反而从 2-0 变 1-1；
    所以非枚举对局一律走纯 v9avg。

用法：
  from v9_agent import V9Agent
  ag = V9Agent(cfg, known_cycle="RRGRG")   # 明牌枚举循环
  ag.reset()
  move = ag.act(my_side, opp_side, round)
  ag.observe(opp_move, round)
"""
from __future__ import annotations

import game as gm
from duel_env import encode_obs

MODEL = "rl_dqn_champion_v9e"


class V9Agent:
    stochastic = False

    def __init__(self, cfg, model_path=MODEL, known_cycle=None, cap=36):
        from stable_baselines3 import DQN
        self.cfg = cfg
        self.model_path = model_path
        self.model = DQN.load(model_path)
        self.known_cycle = known_cycle
        if known_cycle:
            from exact_agent import ExactAgent
            self.exact = ExactAgent(cfg, model_path=model_path,
                                    known_cycle=known_cycle, cap=cap)
        else:
            self.exact = None

    def reset(self, seed=0):
        if self.exact is not None:
            self.exact.reset(seed)

    def act(self, my, opp, rd):
        """my/opp 是 Side；返回我这一手的颜色。"""
        if self.exact is not None:
            return self.exact.act(my, opp, rd)
        obs = encode_obs(my, opp, rd - 1, 60)
        action, _ = self.model.predict(obs, deterministic=True)
        return gm.COLORS[int(action)]

    def observe(self, opp_move, rd):
        if self.exact is not None:
            self.exact.observe(opp_move, rd)


if __name__ == "__main__":
    import argparse
    from itertools import product
    from exact_agent import play_cycle

    ap = argparse.ArgumentParser(description="v9avg + 已知循环精确执行自检")
    ap.add_argument("--rules", choices=("default", "v34"), default="default")
    ap.add_argument("--known", action="store_true", help="明牌枚举循环（推荐）")
    args = ap.parse_args()
    cfg = gm.Config() if args.rules == "default" else gm.Config(rgb_add_med=False)
    cycles = ["".join(t) for L in range(1, 6) for t in product("RGB", repeat=L)]
    full = wins = 0
    fails = []
    for c in cycles:
        ag = V9Agent(cfg, known_cycle=(c if args.known else None))
        r0, _ = play_cycle(ag, c, cfg, 0)
        ag.reset()
        r1, _ = play_cycle(ag, c, cfg, 1)
        w = (r0 == "胜") + (r1 == "胜")
        wins += w
        full += (w == 2)
        if w < 2:
            fails.append((c, r0, r1))
    print(f"known={args.known} full={full}/{len(cycles)} wins={wins}/{2*len(cycles)}")
    if fails:
        print("fails", fails[:20])
