#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RL 漏洞审计①：全部长度 ≤5 的 363 个固定循环 vs 已训练 DQN。

每个循环先打一条确定性贪心轨迹，再打 N 局「贪心 + 每步 ε 随机」，
避免把确定性环境下的单次结果误写成 100 局统计。

用法:
  python3 rl_audit.py --games 20
  python3 rl_audit.py --models rl_dqn_mix --games 100 --top 30
"""
import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN

from duel_env import BlockDuelEnv

CYCLES = ["".join(p) for n in range(1, 6) for p in product("RGB", repeat=n)]


def play(model, seq, games, eps, seed0, rules="default"):
    env = BlockDuelEnv(opponent="cycle:" + seq, hp=20, seed=seed0, rules=rules)
    rng = np.random.default_rng(seed0 + 17)
    rec = [0, 0, 0]                          # RL 胜/平/负
    margins, returns = [], []
    for g in range(games):
        obs, _ = env.reset(seed=seed0 + g)
        done = False
        ret = 0.0
        while not done:
            if rng.random() < eps:
                action = int(rng.integers(3))
            else:
                action, _ = model.predict(obs, deterministic=True)
                action = int(action)
            obs, reward, terminated, truncated, info = env.step(action)
            ret += reward
            done = terminated or truncated
        result = info.get("result", "平")
        idx = 0 if result.startswith("胜") else (2 if result.startswith("负") else 1)
        rec[idx] += 1
        margins.append(info["hp_me"] - info["hp_opp"])
        returns.append(ret)
    return {"w": rec[0], "d": rec[1], "l": rec[2],
            "margin": round(float(np.mean(margins)), 3),
            "return": round(float(np.mean(returns)), 3)}


def audit(model_name, games, eps, seed0, rules="default"):
    model = DQN.load(model_name)
    rows = []
    t0 = time.time()
    for i, seq in enumerate(CYCLES, 1):
        greedy = play(model, seq, 1, 0.0, seed0, rules)
        sampled = play(model, seq, games, eps, seed0 + 1000, rules)
        rows.append({"seq": seq, "greedy": greedy, "sampled": sampled})
        if i % 50 == 0:
            print(f"  {model_name}: {i}/363, {time.time()-t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["sampled"]["w"] / games,
                             r["sampled"]["margin"], r["greedy"]["w"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["rl_dqn_smart", "rl_dqn_mix"])
    ap.add_argument("--games", type=int, default=20, help="每循环采样局数")
    ap.add_argument("--eps", type=float, default=0.05, help="采样时随机动作概率")
    ap.add_argument("--seed", type=int, default=30000)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--rules", choices=("default", "v34", "add_min", "add_med"),
                    default="default", help="规则变体（default=三异色叠加）")
    ap.add_argument("--out", default="logs/rl_cycle_audit.json")
    args = ap.parse_args()

    output = {"games": args.games, "eps": args.eps, "rules": args.rules, "models": {}}
    for name in args.models:
        rows = audit(name, args.games, args.eps, args.seed, args.rules)
        output["models"][name] = rows
        print(f"\n== {name}: 最难打的固定循环（按 RL 采样胜率升序）==")
        print(f"  {'循环':<7}{'贪心W-D-L':<12}{'采样W-D-L':<12}{'采样胜率':>9}{'HP差':>8}")
        for r in rows[:args.top]:
            g, s = r["greedy"], r["sampled"]
            print(f"  {r['seq']:<7}{g['w']}-{g['d']}-{g['l']:<7}"
                  f"{s['w']}-{s['d']}-{s['l']:<7}{s['w']/args.games:>8.0%}{s['margin']:>+8.2f}")
        for threshold in (0, 0.2, 0.5):
            n = sum(r["sampled"]["w"] / args.games <= threshold for r in rows)
            print(f"  RL 采样胜率 ≤{threshold:.0%} 的循环数: {n}/363")
        n_greedy_loss = sum(r["greedy"]["l"] == 1 for r in rows)
        print(f"  贪心单轨迹落败的循环数: {n_greedy_loss}/363")

    path = Path(args.out)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整结果: {path}")


if __name__ == "__main__":
    main()
