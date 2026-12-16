#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工具⑦ 强化学习（DQN, stable-baselines3）vs smartAI——标准 gymnasium 接口。

流程:
  1. 训练: DQN(MlpPolicy) 在 BlockDuelEnv 里对抗 smartAI（先知候选集=三王 +
     可达性执行器 + d2 保守搜索兜底——未锁定时它靠 d2 出牌，锁定时执行器接管）;
  2. 评估: 贪心策略 vs 对手全家桶（smartAI 两形态 / 纯 d2 / 三王 / v3.4 Top3 / 随机）,
     并与随机智能体基线对照。

用法:
  python3 train_rl.py                       # 训练 150k 步 + 全家桶评估
  python3 train_rl.py --steps 300000        # 更久
  python3 train_rl.py --load rl_dqn_smart   # 只跑评估（用已存模型）
  python3 train_rl.py --opponent cycle:BBGG # 换陪练
  python3 train_rl.py --opponent champion_v5 --out rl_dqn_champion_v5
  python3 train_rl.py --opponent champion_v5 --rules add_med --out rl_dqn_champion_v5_med
"""
import argparse
import time

import numpy as np

from duel_env import BlockDuelEnv

EVAL_OPPONENTS = ["smart", "smart_detect", "d2",
                  "cycle:BBGG", "cycle:RRG", "cycle:GGRR",
                  "cycle:BBRR", "cycle:BRRB", "random"]


class RandomAgent:
    """评估基线: 与 SB3 模型同接口的随机策略。"""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, deterministic=True):
        return int(self.rng.integers(3)), None


def play_games(model, opp_name, n_games=100, hp=20, seed0=10_000, greedy=True,
               rules="default"):
    """让 model 对 opp_name 打 n_games 局。返回 (战绩, 平均HP差, 平均回报)。"""
    env = BlockDuelEnv(opponent=opp_name, hp=hp, seed=seed0, rules=rules)
    stats = {"胜": 0, "平": 0, "负": 0}
    margins, rets = [], []
    for g in range(n_games):
        obs, _ = env.reset(seed=seed0 + g)
        done, ret = False, 0.0
        while not done:
            if greedy:
                action, _ = model.predict(obs, deterministic=True)
            else:
                action, _ = model.predict(obs, deterministic=False)
            obs, r, term, trunc, info = env.step(int(action))
            done = term or trunc
            ret += r
        res = info.get("result", "?")
        key = "胜" if res.startswith("胜") else ("负" if res.startswith("负") else "平")
        stats[key] += 1
        margins.append(info["hp_me"] - info["hp_opp"])
        rets.append(ret)
    return stats, float(np.mean(margins)), float(np.mean(rets))


def eval_table(model, n_games=100, label="", rules="default"):
    """每对手两组: 贪心（环境与策略皆确定 → 实为单一轨迹）+ 采样 ε=5%（真实分布）。"""
    print(f"\n== 评估{('（' + label + '）') if label else ''}: 贪心(单一轨迹) 与 采样ε=5%（各 {n_games} 局） ==")
    print(f"  {'对手':<14}{'模式':<10}{'胜':>5}{'平':>5}{'负':>5}   平均HP差  平均回报")
    for name in EVAL_OPPONENTS:
        for greedy, tag in ((True, "贪心"), (False, "采样")):
            stats, mg, ret = play_games(model, name, n_games, greedy=greedy, rules=rules)
            print(f"  {name:<14}{tag:<10}{stats['胜']:>5}{stats['平']:>5}{stats['负']:>5}"
                  f"   {mg:>+8.2f}  {ret:>+7.2f}")


def train(args):
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import EvalCallback

    env = BlockDuelEnv(opponent=args.opponent, hp=args.hp, seed=args.seed,
                       rules=args.rules)
    eval_env = BlockDuelEnv(opponent=args.opponent, hp=args.hp, seed=args.seed + 999,
                            rules=args.rules)

    if args.init:
        model = DQN.load(args.init, env=env)        # 保留网络权重，经验池重新积累
        model.learning_rate = args.lr
        model.lr_schedule = lambda _: args.lr
        print(f"从 {args.init}.zip 微调；新增训练 {args.steps} 步，lr={args.lr}")
    else:
        model = DQN(
            "MlpPolicy", env,
            learning_rate=args.lr,
            buffer_size=300_000,
            batch_size=256,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=1_000,
            exploration_fraction=0.25,
            exploration_final_eps=0.05,
            learning_starts=2_000,
            policy_kwargs=dict(net_arch=[128, 128]),
            seed=args.seed,
            verbose=0,
        )
    cb = EvalCallback(eval_env, n_eval_episodes=20, eval_freq=max(args.steps // 10, 2000),
                      deterministic=True, warn=False)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb, log_interval=20)
    print(f"训练完成: {args.steps} 步, 用时 {time.time()-t0:.0f}s")
    model.save(args.out)
    print(f"模型已存: {args.out}.zip")
    return model


def main():
    ap = argparse.ArgumentParser(
        description="方块对决 RL（DQN）vs smartAI——gymnasium 接口。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--opponent", default="smart",
                    help="陪练: smart / smart_detect / d2 / cycle:<seq> / random / mix / league(扩展克星池)")
    ap.add_argument("--steps", type=int, default=150_000, help="训练步数")
    ap.add_argument("--hp", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="rl_dqn_smart", help="模型保存名")
    ap.add_argument("--init", default="", help="从已有模型继续微调（与 --load 互斥）")
    ap.add_argument("--load", default="", help="跳过训练, 评估已存模型")
    ap.add_argument("--games", type=int, default=100, help="评估局数/对手")
    ap.add_argument("--rules", choices=("default", "v34", "add_min", "add_med"),
                    default="default", help="规则变体（default=三异色叠加）")
    ap.add_argument("--lr", type=float, default=3e-4, help="学习率；微调建议 1e-4")
    args = ap.parse_args()
    if args.init and args.load:
        ap.error("--init（继续训练）与 --load（只评估）不能同时使用")

    if args.load:
        from stable_baselines3 import DQN
        model = DQN.load(args.load)
        print(f"已加载模型 {args.load}.zip")
    else:
        model = train(args)

    eval_table(model, args.games, label="训练后贪心", rules=args.rules)

    # 随机基线对照
    print("\n== 对照: 随机智能体 ==")
    rng_model = RandomAgent(seed=7)
    for name in ("smart", "cycle:BBGG", "random"):
        stats, mg, ret = play_games(rng_model, name, min(args.games, 50),
                                    rules=args.rules)
        print(f"  {name:<14}{stats['胜']:>5}{stats['平']:>5}{stats['负']:>5}"
              f"   {mg:>+8.2f}  {ret:>+7.2f}")


if __name__ == "__main__":
    main()
