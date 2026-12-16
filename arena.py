#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""20 血完整游戏实战算法联赛：双色应变 / 模式识别 / 克制网 / smartAI / RL。

统一规则：v3.4 原规则（允许三连报废）、同时行动、双方 20hp、400 回合安全上限。
每个配对双座位；双方皆确定性的配对只打 2 局（重复不会改变结果），含随机 RL
的配对每座打 N 局。排名使用**每个对手配对等权的场均得分（胜1/平0.5/负0）**，
避免 RL 对局数较多而在总排名中占更高权重。

算法：
  dual_BG3          BG 双色 d3，无对手模式识别
  dual_GR4          GR 双色 d4，无对手模式识别（深度对照）
  detect_once_BG3   BG d3 + 循环识别 + 双色可达性执行器；锁定后永不解除
  detect_change_BG3 同上，但对手偏离立即解锁并重新识别
  counter_web20     BBRR 开局；识别对手后，若现任将被克，从克制表+Top20换克制者
  smart_full        原 smartAI：三色 d2 兜底 + 韵律识别/变更 + 三色可达性执行器
  tri_RGB4          全色（RGB）保守 max-min d4，无固定循环/无对手识别
  rl_smart          初代 smartAI 专项 DQN，贪心
  rl_mix            初代九对手混合 DQN，贪心
  rl_mix_ft         扩展池微调 DQN，贪心
  rl_league         当前固定循环全场最好的扩展池 DQN，贪心
  rl_league_eps     同一 DQN，每步 ε=5% 随机
  rl_champion       GR d4/BG d3 高权重针对训练 DQN，贪心
  rl_champion_eps   针对训练 DQN，每步 ε=5% 随机
  rl_champion_v2    再加入四个零胜循环的第二轮针对训练 DQN，贪心
  rl_champion_v2_eps 第二轮针对训练 DQN，每步 ε=5% 随机
  rl_champion_v3    全部历史RL检查点+新旧克星的第三轮联赛 DQN，贪心
  rl_champion_v3_eps 第三轮联赛 DQN，每步 ε=5% 随机
  rl_champion_v4    v3对手+v3检查点+指定循环加权的第四轮 DQN，贪心
  rl_champion_v4_eps 第四轮联赛 DQN，每步 ε=5% 随机
  rl_champion_v5    v4对手+v4检查点+RBRBB/GRRGR/BRRGR/tri:d3 的第五轮 DQN，贪心
  rl_champion_v5_eps 第五轮 DQN，每步 ε=5% 随机
  rl_champion_v5_med 第五轮 DQN 的 add_med 规则版本，贪心
  rl_champion_v6    v5对手+v4自对弈×6+v5检查点+tri d3/d4+双色交叉深度的第六轮 DQN
  rl_champion_v6_eps 第六轮 DQN，每步 ε=5% 随机
  rl_champion_v6_med 第六轮 DQN 的 add_med 规则版本，贪心
  rl_champion_v7    v6 精选池×4 + 全部 363 个 ≤5 循环广覆盖的第七轮 DQN
  rl_champion_v8    add_med 新默认：全弱点靶点 + v5/v6/v6_med/v7 自对弈 + 深度搜索代理
  rl_champion_v8b   v8 收尾微调：BGBRB/GBGRR/GRB/GGRRB 过采样 + v8 自对弈
  rl_champion_v8c   v8/v8b 合并收尾：两代弱点 + v6 加权
  rl_champion_v9avg v9+v9c 权重平均；纯模型 361/363 双座位全胜（仅 RRGRG/BRBGG）
  rl_champion_v9e   v9avg 微调；356 胜/6 平/仅 GGRB 双负（平局可接受标准）
  exact_v8c         v8c + 固定循环识别 + known3 精确胜负执行器（混合代理）

用法：
  python3 arena.py --games 20
  python3 arena.py --agents dual_BG3 detect_change_BG3 rl_league --games 5
  python3 arena.py --rules add_med --agents dual_BG3 dual_GR4 smart_full --games 1

规则变体（--rules）：
  default  新默认：三异色叠加（攻击 = 默认攻击 + 中位数(攻,防,创)）
  v34      历史 v3.4 原规则（三异色无特殊效果）
  add_min  三异色叠加 min 版
  add_med  同 default（显式指定）
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN

import game as gm
from duel_env import encode_obs
from endgame import terminal_value
from known3 import make_can
from smart_ai import SmartAIBot, SelfDualBot, detect, simulate
from exact_agent import ExactAgent


class DualAgent:
    stochastic = False

    def __init__(self, cfg, colors="BG", depth=3):
        self.core = SelfDualBot(cfg, colors=colors, depth=depth)

    def reset(self, seed=0):
        self.core.reset()

    def act(self, my, opp, rd):
        return self.core.act(my, opp, rd)[0]

    def observe(self, opp_move, rd):
        pass


class PatternDualAgent(DualAgent):
    """双色兜底 + 对手循环识别 + 双色可达性执行器。change=False 时锁定不解除。"""

    def __init__(self, cfg, colors="BG", depth=3, change=True):
        super().__init__(cfg, colors, depth)
        self.palette = "".join(c for c in gm.COLORS if c in set(colors))
        self.change = change
        self.h_opp = ""
        self.locked = None
        self.solvers = {}
        self.lock_count = self.unlock_count = 0
        self.solver_moves = self.fallback_moves = 0

    def reset(self, seed=0):
        super().reset(seed)
        self.h_opp = ""
        self.locked = None
        self.solvers = {}
        self.lock_count = self.unlock_count = 0
        self.solver_moves = self.fallback_moves = 0

    def stats(self):
        return {"locks": self.lock_count, "unlocks": self.unlock_count,
                "solver_moves": self.solver_moves, "fallback_moves": self.fallback_moves}

    def act(self, my, opp, rd):
        if self.locked:
            pred = self.locked[(rd - 1) % len(self.locked)]
            can = self.solvers.setdefault(
                self.locked, make_can(self.locked, self.core.cfg, actions=self.palette))
            for strict in (True, False):
                for cb in self.palette:
                    a2, b2, _, _ = gm.step(opp, my, pred, cb, self.core.cfg)
                    if can(a2, b2, rd, strict=strict):
                        self.solver_moves += 1
                        return cb
        self.fallback_moves += 1
        return super().act(my, opp, rd)

    def observe(self, opp_move, rd):
        self.h_opp += opp_move
        if self.locked and opp_move != self.locked[(rd - 1) % len(self.locked)]:
            if self.change:
                self.locked = None
                self.unlock_count += 1
            # once 版故意继续相信旧模式，用于隔离“变更发现”的价值。
        elif not self.locked:
            self.locked = detect(self.h_opp)
            if self.locked:
                self.lock_count += 1


class CounterWebAgent:
    """Top-N 固定循环 + 对手模式/变更发现 + 克制者的克制者（相位对齐模拟）。"""
    stochastic = False

    def __init__(self, cfg, topn=20):
        self.cfg = cfg
        meta = json.load(open("logs/meta_cycles_v34.json", encoding="utf-8"))
        self.pool = [r["seq"] for r in meta[:topn]]
        self.counters = json.load(open("counters.json", encoding="utf-8"))
        self.opening = self.pool[0]
        self.reset()

    def reset(self, seed=0):
        self.cur = self.opening
        self.cur_ph = 0
        self.locked = None
        self.h_opp = ""
        self.lock_count = self.unlock_count = self.switch_count = 0

    def stats(self):
        return {"locks": self.lock_count, "unlocks": self.unlock_count,
                "switches": self.switch_count, "current": self.cur}

    @staticmethod
    def _class(desc):
        return 2 if desc.startswith("胜") else (1 if desc.startswith("平") else 0)

    def act(self, my, opp, rd):
        if self.locked:
            candidates = [self.cur]
            if self.locked in self.counters:
                candidates.append(self.counters[self.locked])
            candidates += self.pool
            candidates = list(dict.fromkeys(candidates))
            scored = []
            for cd in candidates:
                for ph in range(len(cd)):
                    desc, margin = simulate(cd, self.locked, ph, opp, my, rd - 1, self.cfg)
                    scored.append((self._class(desc), margin, cd, ph))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            best = scored[0]
            cur = next(x for x in scored if x[2] == self.cur and x[3] == self.cur_ph)
            # 对手能压制现任（非必胜）才换；若当前仍胜则承诺不换。
            if cur[0] < 2:
                if (best[2], best[3]) != (self.cur, self.cur_ph):
                    self.switch_count += 1
                self.cur, self.cur_ph = best[2], best[3]
        return self.cur[(rd - 1 - self.cur_ph) % len(self.cur)]

    def observe(self, opp_move, rd):
        self.h_opp += opp_move
        if self.locked and opp_move != self.locked[(rd - 1) % len(self.locked)]:
            self.locked = None
            self.unlock_count += 1
        elif not self.locked:
            self.locked = detect(self.h_opp)
            if self.locked:
                self.lock_count += 1


class SmartAgent:
    stochastic = False

    def __init__(self, cfg):
        self.core = SmartAIBot(cfg, known=(), fallback="d2", solve=True)

    def reset(self, seed=0):
        self.core.reset()

    def act(self, my, opp, rd):
        return self.core.act(my, opp, rd)[0]

    def observe(self, opp_move, rd):
        self.core.observe(opp_move, rd)


class TriAgent:
    """全色（RGB）保守 max-min 应变；无固定循环、无对手识别。"""

    stochastic = False

    def __init__(self, cfg, depth=4):
        self.pol = gm.minimax_policy(depth, cfg)

    def reset(self, seed=0):
        pass

    def act(self, my, opp, rd):
        return self.pol(my, opp, rd)

    def observe(self, opp_move, rd):
        pass


class RLAgent:
    def __init__(self, model_path, eps=0.0):
        self.model = DQN.load(model_path)
        self.eps = eps
        self.stochastic = eps > 0
        self.rng = np.random.default_rng(0)

    def reset(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, my, opp, rd):
        if self.rng.random() < self.eps:
            return gm.COLORS[int(self.rng.integers(3))]
        obs = encode_obs(my, opp, rd - 1, 60)
        action, _ = self.model.predict(obs, deterministic=True)
        return gm.COLORS[int(action)]

    def observe(self, opp_move, rd):
        pass


def build_agents(cfg, names=None):
    builders = {
        "dual_BG3": lambda: DualAgent(cfg, "BG", 3),
        "dual_GR4": lambda: DualAgent(cfg, "GR", 4),
        "detect_once_BG3": lambda: PatternDualAgent(cfg, "BG", 3, change=False),
        "detect_change_BG3": lambda: PatternDualAgent(cfg, "BG", 3, change=True),
        "counter_web20": lambda: CounterWebAgent(cfg, 20),
        "smart_full": lambda: SmartAgent(cfg),
        "tri_RGB4": lambda: TriAgent(cfg, 4),
        "rl_smart": lambda: RLAgent("rl_dqn_smart", eps=0.0),
        "rl_mix": lambda: RLAgent("rl_dqn_mix", eps=0.0),
        "rl_mix_ft": lambda: RLAgent("rl_dqn_mix_ft", eps=0.0),
        "rl_league": lambda: RLAgent("rl_dqn_league", eps=0.0),
        "rl_league_eps": lambda: RLAgent("rl_dqn_league", eps=0.05),
        "rl_champion": lambda: RLAgent("rl_dqn_champion", eps=0.0),
        "rl_champion_eps": lambda: RLAgent("rl_dqn_champion", eps=0.05),
        "rl_champion_v2": lambda: RLAgent("rl_dqn_champion_v2", eps=0.0),
        "rl_champion_v2_eps": lambda: RLAgent("rl_dqn_champion_v2", eps=0.05),
        "rl_champion_v3": lambda: RLAgent("rl_dqn_champion_v3", eps=0.0),
        "rl_champion_v3_eps": lambda: RLAgent("rl_dqn_champion_v3", eps=0.05),
        "rl_champion_v4": lambda: RLAgent("rl_dqn_champion_v4", eps=0.0),
        "rl_champion_v4_eps": lambda: RLAgent("rl_dqn_champion_v4", eps=0.05),
        "rl_champion_v5": lambda: RLAgent("rl_dqn_champion_v5", eps=0.0),
        "rl_champion_v5_eps": lambda: RLAgent("rl_dqn_champion_v5", eps=0.05),
        "rl_champion_v5_med": lambda: RLAgent("rl_dqn_champion_v5_med", eps=0.0),
        "rl_champion_v6": lambda: RLAgent("rl_dqn_champion_v6", eps=0.0),
        "rl_champion_v6_eps": lambda: RLAgent("rl_dqn_champion_v6", eps=0.05),
        "rl_champion_v6_med": lambda: RLAgent("rl_dqn_champion_v6_med", eps=0.0),
        "rl_champion_v7": lambda: RLAgent("rl_dqn_champion_v7", eps=0.0),
        "rl_champion_v8": lambda: RLAgent("rl_dqn_champion_v8", eps=0.0),
        "rl_champion_v8_eps": lambda: RLAgent("rl_dqn_champion_v8", eps=0.05),
        "rl_champion_v8b": lambda: RLAgent("rl_dqn_champion_v8b", eps=0.0),
        "rl_champion_v8c": lambda: RLAgent("rl_dqn_champion_v8c", eps=0.0),
        "rl_champion_v9avg": lambda: RLAgent("rl_dqn_champion_v9avg", eps=0.0),
        "rl_champion_v9e": lambda: RLAgent("rl_dqn_champion_v9e", eps=0.0),
        "exact_v8c": lambda: ExactAgent(cfg),
    }
    if names is not None:
        unknown = set(names) - set(builders)
        if unknown:
            raise SystemExit(f"未知算法: {sorted(unknown)}；可选 {list(builders)}")
        builders = {n: builders[n] for n in names}
    return {n: f() for n, f in builders.items()}


def play_one(agent_a, agent_b, cfg, seed=0, max_rounds=400):
    agent_a.reset(seed)
    agent_b.reset(seed + 1_000_003)
    a = b = gm.start(cfg)
    seq_a, seq_b = [], []
    rd = 0
    while terminal_value(a, b) is None and rd < max_rounds:
        rd += 1
        ca = agent_a.act(a, b, rd)
        cb = agent_b.act(b, a, rd)
        assert ca in gm.COLORS and cb in gm.COLORS
        seq_a.append(ca)
        seq_b.append(cb)
        a, b, _, _ = gm.step(a, b, ca, cb, cfg)
        agent_a.observe(cb, rd)
        agent_b.observe(ca, rd)
    value = terminal_value(a, b)
    capped = value is None
    if value is None:
        value = 0.0
    return {"value_a": value, "rounds": rd, "hp_a": a.hp, "hp_b": b.hp,
            "margin_a": a.hp - b.hp, "seq_a": "".join(seq_a), "seq_b": "".join(seq_b),
            "capped": capped,
            "stats_a": getattr(agent_a, "stats", lambda: {})(),
            "stats_b": getattr(agent_b, "stats", lambda: {})()}


def tournament(agents, names, cfg, games, seed, max_rounds):
    results = {name: {"w": 0, "d": 0, "l": 0, "margins": [], "pair_scores": {}}
               for name in names}
    matches = []
    for i, na in enumerate(names):
        for nb in names[i + 1:]:
            a, b = agents[na], agents[nb]
            n_each = games if a.stochastic or b.stochastic else 1
            scores = []
            pair_records = []
            for seat in (0, 1):
                for g in range(n_each):
                    if seat == 0:
                        rec = play_one(a, b, cfg, seed + g * 17, max_rounds)
                        value = rec["value_a"]
                        margin = rec["margin_a"]
                    else:
                        rec = play_one(b, a, cfg, seed + g * 17 + 1, max_rounds)
                        value = -rec["value_a"]
                        margin = -rec["margin_a"]
                    scores.append((value + 1) / 2)       # A胜1 / 平0.5 / B胜0
                    if value > 0:
                        results[na]["w"] += 1; results[nb]["l"] += 1
                    elif value < 0:
                        results[na]["l"] += 1; results[nb]["w"] += 1
                    else:
                        results[na]["d"] += 1; results[nb]["d"] += 1
                    results[na]["margins"].append(margin)
                    results[nb]["margins"].append(-margin)
                    pair_records.append({"seat": seat, "game": g, **rec})
            score = float(np.mean(scores))
            results[na]["pair_scores"][nb] = score
            results[nb]["pair_scores"][na] = 1.0 - score
            matches.append({"a": na, "b": nb, "games_per_seat": n_each,
                            "score_a": score, "records": pair_records})
            print(f"{na:>18} vs {nb:<18}  场均得分 {score:.3f}  "
                  f"(每座 {n_each} 局)", flush=True)
    for name in names:
        r = results[name]
        r["rating"] = float(np.mean(list(r["pair_scores"].values()))) if r["pair_scores"] else 0.0
        r["avg_margin"] = float(np.mean(r["margins"])) if r["margins"] else 0.0
        del r["margins"]
    return {"games": games, "seed": seed, "max_rounds": max_rounds,
            "results": results, "matches": matches}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=20, help="含随机 RL 的配对每座局数")
    ap.add_argument("--seed", type=int, default=20261109)
    ap.add_argument("--max-rounds", type=int, default=400)
    ap.add_argument("--agents", nargs="+", default=None, help="只跑指定算法子集")
    ap.add_argument("--rules", choices=("default", "v34", "add_min", "add_med"),
                    default="default", help="规则变体（default=三异色叠加）")
    ap.add_argument("--out", default="logs/arena20_results.json")
    args = ap.parse_args()

    rules_cfg = {
        "default": {"rgb_add_med": True},   # 新默认玩法：三异色叠加（中位数）
        "v34": {"rgb_add_med": False},      # 历史 v3.4 原规则
        "add_min": {"rgb_add_med": False, "rgb_add_min": True},
        "add_med": {"rgb_add_med": True},
    }[args.rules]
    cfg = gm.Config(hp_start=20, **rules_cfg)
    agents = build_agents(cfg, args.agents)
    names = list(agents)
    t0 = time.time()
    output = tournament(agents, names, cfg, args.games, args.seed, args.max_rounds)

    print("\n== 总排名（配对等权；胜1/平0.5）==")
    print(f"  {'算法':<20}{'评分':>8}{'胜':>6}{'平':>6}{'负':>6}{'平均HP差':>10}")
    for name in sorted(names, key=lambda n: output["results"][n]["rating"], reverse=True):
        r = output["results"][name]
        print(f"  {name:<20}{r['rating']:>8.3f}{r['w']:>6}{r['d']:>6}{r['l']:>6}"
              f"{r['avg_margin']:>+10.2f}")
    path = Path(args.out)
    path.parent.mkdir(exist_ok=True)
    output["rules"] = args.rules
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整逐局结果: {path} | 总耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
