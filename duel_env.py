#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""方块对决 · Gymnasium 标准接口环境（v3.4 规则）。

单智能体视角：RL 智能体固定坐 **seat A**，对手（脚本策略）坐 seat B。
同时行动：对手先依据「上一回合结束后的状态 + 它自己的记忆」选牌（看不见
智能体本轮的牌），然后智能体的动作才被结算——严格同时手。

观测空间（49 维 float，双方信息按规则书全公开——队列是公开的）:
  [ 0:4]   己方 hp/20, 攻/10, 防/10, 创/10
  [ 4:24]  己方队列 5 格 × one-hot(空,R,G,B)（位置 0 = 最旧 = 最先弹出升级）
  [24:28]  对方 hp/20, 攻/10, 防/10, 创/10
  [28:48]  对方队列 5 格 × one-hot(空,R,G,B)
  [48]     回合数 / max_rounds
  → 覆盖用户要求的三要素: 属性值 + 当前序列 + 剩余血量

动作空间: Discrete(3)  0=红 R, 1=绿 G, 2=蓝 B

奖励:
  每回合 shaped: 0.05 × (我造成伤害 − 我受到伤害)
  终止: 胜 +1 / 负 −1 / 平 0（同时死亡按"生命更接近 0 者胜"判负/胜）
  截断: 达到 max_rounds 平局 → 0

对手:
  "smart"        smartAI（先知候选集=三王 + 可达性执行器 + d2 兜底）——最强陪练
  "smart_detect" smartAI 纯识别（无先知）
  "cycle:<seq>"  固定循环
  "random"       均匀随机
  "dual:BG:d3"   纯双色 max-min（自己的每个决策层限 BG，不读对手历史）
  "develop:BBGG:5:d3"
                 前 5 手按 BBGG 发育，之后切 BG 双色 max-min
  "mix"          原 9 对手池，每局随机抽一个
  "league"       28 对手对抗训练池（原池 + 已知固定循环/双色克星）
"""
import numpy as np
from itertools import product

try:
    import gymnasium as gym
    from gymnasium import spaces
    from gymnasium.utils import seeding
except ImportError:                            # 无 gymnasium 时保留同风格 API
    gym = None

import game as gm
from game import COLORS
from smart_ai import SmartAIBot, SelfDualBot

IDX = {c: i for i, c in enumerate(COLORS)}     # R→0, G→1, B→2
OBS_DIM = 4 + 20 + 4 + 20 + 1                  # 49


def encode_obs(agent, opp, rd, max_rounds):
    """seat A = agent, seat B = opp → 49 维 float32 观测。"""
    v = np.empty(OBS_DIM, dtype=np.float32)
    for off, (s, ) in ((0, (agent,)), (24, (opp,))):
        v[off + 0] = s.hp / 20.0
        v[off + 1] = s.atk / 10.0
        v[off + 2] = s.dfn / 10.0
        v[off + 3] = s.cre / 10.0
        q = np.zeros(20, dtype=np.float32)
        for i, c in enumerate(s.queue):        # 队列不足 5 时尾部为空
            q[i * 4 + IDX[c]] = 1.0
        v[off + 4:off + 24] = q
    v[48] = rd / float(max_rounds)
    return v


# ------------------------------------------------------------------ 对手策略
class RandomPolicy:
    """均匀随机（seat B）。"""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, a_state, b_state, rd):
        return str(COLORS[int(self.rng.integers(3))])

    def observe(self, agent_move, rd):
        pass


class FixedCyclePolicy:
    """固定循环（seat B）。"""

    def __init__(self, seq):
        assert all(c in COLORS for c in seq) and 1 <= len(seq) <= 20
        self.seq = seq

    def reset(self):
        pass

    def act(self, a_state, b_state, rd):
        return self.seq[(rd - 1) % len(self.seq)]

    def observe(self, agent_move, rd):
        pass


class TwoColorBPriorityPolicy:
    """双色 {B, X}：优先 B；若出 B 会让队列 B 数超过 3，则改出 X。

    X = G 或 R。计数按正式时序：队列满 5 先弹出最旧一张，再看剩余 B 数；
    剩余 B 数 >= 3 时，再入 B 会变成 4 张，所以改出 X。
    """

    def __init__(self, other):
        assert other in ("G", "R")
        self.other = other

    def reset(self):
        pass

    def act(self, a_state, b_state, rd):
        q = list(b_state.queue)
        if len(q) == 5:
            q.pop(0)
        return self.other if q.count("B") >= 3 else "B"

    def observe(self, agent_move, rd):
        pass


_MODEL_CACHE = {}


class RLModelPolicy:
    """历史 DQN 检查点作为 seat B 对手；观测始终以出牌者自己为 agent。"""

    def __init__(self, model_path):
        if model_path not in _MODEL_CACHE:
            from stable_baselines3 import DQN
            _MODEL_CACHE[model_path] = DQN.load(model_path)
        self.model = _MODEL_CACHE[model_path]

    def reset(self):
        pass

    def act(self, a_state, b_state, rd):
        obs = encode_obs(b_state, a_state, rd - 1, 60)
        action, _ = self.model.predict(obs, deterministic=True)
        return str(COLORS[int(action)])

    def observe(self, agent_move, rd):
        pass


class SmartAIPolicy:
    """smartAI（seat B）。known=先知候选集；fallback=未锁定兜底（cycle/d2）。"""

    def __init__(self, cfg, known=(), fallback="d2", verbose=False):
        self.bot = SmartAIBot(cfg, known=tuple(known), fallback=fallback,
                              verbose=verbose)

    def reset(self):
        self.bot.reset()

    def act(self, a_state, b_state, rd):
        return self.bot.act(b_state, a_state, rd)[0]     # bot=seat B

    def observe(self, agent_move, rd):
        self.bot.observe(agent_move, rd)


class SelfDualPolicy:
    """自身双色发展（seat B），不使用任何对手历史或循环识别。"""

    def __init__(self, cfg, colors="GR", depth=3, opening="", develop=0):
        self.bot = SelfDualBot(cfg, colors=colors, depth=depth,
                               opening=opening, develop=develop)

    def reset(self):
        self.bot.reset()

    def act(self, a_state, b_state, rd):
        return self.bot.act(b_state, a_state, rd)[0]

    def observe(self, agent_move, rd):
        pass


class TriPolicy:
    """全色（RGB）保守 max-min（seat B），无固定循环/无对手识别。"""

    def __init__(self, cfg, depth=3):
        self.pol = gm.minimax_policy(depth, cfg)

    def reset(self):
        pass

    def act(self, a_state, b_state, rd):
        return self.pol(b_state, a_state, rd)

    def observe(self, agent_move, rd):
        pass


def make_opponent(name, cfg, seed=None):
    """按名称构造 seat B 对手。"""
    if name == "random":
        return RandomPolicy(seed)
    if name == "bg_priority":
        return TwoColorBPriorityPolicy("G")
    if name == "br_priority":
        return TwoColorBPriorityPolicy("R")
    if name == "smart":
        return SmartAIPolicy(cfg, known=("BBGG", "RRG", "GGRR"), fallback="d2")
    if name == "smart_detect":
        return SmartAIPolicy(cfg, known=(), fallback="d2")
    if name == "d2":
        pol = SmartAIPolicy(cfg, known=(), fallback="d2")
        pol.bot.wake = 1 << 30                       # 永不启用智能层 → 纯 d2 搜索
        return pol
    if name.startswith("cycle:"):
        return FixedCyclePolicy(name[6:])
    if name.startswith("model:"):
        return RLModelPolicy(name[6:])
    if name.startswith("dual:"):
        # dual:GR:d3 —— 纯双色应变，无开局固定发育
        _, colors, depth = name.split(":")
        return SelfDualPolicy(cfg, colors=colors, depth=int(depth[1:]))
    if name.startswith("tri:"):
        # tri:d3 —— 全色（RGB）保守 max-min 应变
        depth = name.split(":")[1]
        return TriPolicy(cfg, depth=int(depth[1:]))
    if name.startswith("develop:"):
        # develop:BBGG:5:d3 —— 前 5 手强模式发育，之后双色应变
        _, opening, develop, depth = name.split(":")
        colors = "".join(c for c in COLORS if c in set(opening))
        return SelfDualPolicy(cfg, colors=colors, depth=int(depth[1:]),
                              opening=opening, develop=int(develop))
    raise ValueError(f"未知对手: {name}")


MIX_POOL = ["smart", "smart_detect", "d2",
            "cycle:BBGG", "cycle:RRG", "cycle:GGRR",
            "cycle:BBRR", "cycle:BRRB", "random"]

# 对抗训练扩展池：原 9 个 + §36 找出的代表性固定循环克星与双色应变克星。
# 每个对手仍按局等概率抽签；用于检验"把能赢 RL 的加进去"是否带来全场泛化。
LEAGUE_POOL = MIX_POOL + [
    "cycle:RRGR", "cycle:RRBB", "cycle:RRRRG", "cycle:RBBR",
    "cycle:GBBGB", "cycle:GGB", "cycle:RRGRG", "cycle:BGBGB",
    "cycle:GBRBB", "cycle:RRGGB", "cycle:BBRRB", "cycle:BRBGB",
    "dual:BG:d2", "dual:BG:d3", "dual:GR:d3", "dual:GR:d4", "dual:BR:d3",
    "develop:BBGG:5:d3", "develop:GBBGB:5:d3",
]

# 冠军针对池：GR d4 / BG d3 各出现 10 次（各 10/46≈21.7%，合计 43.5%），
# 其余 26 个联赛对手各占 1/46，检验"提高困难对手训练量"而非仅仅见过。
CHAMPION_POOL = LEAGUE_POOL + ["dual:GR:d4"] * 9 + ["dual:BG:d3"] * 9

# 第二轮针对池：保留上述全部对手，再加入 champion 的四个采样零胜循环。
# 总 50 份；GR d4/BG d3 各占 10/50=20%，新克星各占 1/50。
CHAMPION_V2_POOL = CHAMPION_POOL + [
    "cycle:GRRRG", "cycle:BGGBB", "cycle:BGBBG", "cycle:BRRBB",
]

HISTORICAL_RL = ["rl_dqn_smart", "rl_dqn_mix", "rl_dqn_mix_ft",
                 "rl_dqn_league", "rl_dqn_champion", "rl_dqn_champion_v2"]

# 历史检查点联赛：v2 全部对手 + v2 新克星 + 全部六个历史 RL。
# 再补两份 GR/BG，使目标权重各 12/64=18.75%，避免被新增对手过度稀释。
CHAMPION_V3_POOL = (CHAMPION_V2_POOL
                    + ["dual:GR:d4"] * 2 + ["dual:BG:d3"] * 2
                    + ["cycle:RRGG", "cycle:GGRGR", "cycle:RGGR", "cycle:RRGGR"]
                    + ["model:" + name for name in HISTORICAL_RL])

# v4：全部 v3 对手 + v3 检查点。作者指定的四个序列在 v3 已存在，
# 再追加表示其权重翻倍（1/64→2/69），而不是误报为首次出现。
CHAMPION_V4_POOL = CHAMPION_V3_POOL + [
    "model:rl_dqn_champion_v3",
    "cycle:RRGG", "cycle:GGRGR", "cycle:RGGR", "cycle:RRGGR",
]

# v5：v4 全部对手 + v4 检查点 + 当前已知新弱点/新形态。
# RBRBB 是 v4 的 100 局零胜循环，翻倍强调；GRRGR/BRRGR 是低胜率点；
# tri:d3 是首个“全色自适应”陪练（不是固定循环），防止只练固定套路。
CHAMPION_V5_POOL = CHAMPION_V4_POOL + [
    "model:rl_dqn_champion_v4",
    "cycle:RBRBB", "cycle:RBRBB",
    "cycle:GRRGR", "cycle:BRRGR",
    "tri:d3", "tri:d3",
]

# v6：针对“修一个出一个”做三件事——
#   ① v4 自对弈权重从 1 提到 6（v5 检查点也入池 2 份，保留血统自对弈）；
#   ② tri 自适应加到双深度（d3×4、d4×1），双色应变补交叉深度（GR d3 / BG d4）；
#   ③ 加入 v5 审计新暴露的弱点循环：RRBBB、BRBRB、GB(=GBGB)、BBBGG、RGRBR。
# 总 97 份；v4 自对弈 6/97≈6.2%，v5 2/97，tri 5/97，GR d4 12/97，BG d3 12/97。
CHAMPION_V6_POOL = CHAMPION_V5_POOL + [
    "model:rl_dqn_champion_v4", "model:rl_dqn_champion_v4",
    "model:rl_dqn_champion_v4", "model:rl_dqn_champion_v4",
    "model:rl_dqn_champion_v4",
    "model:rl_dqn_champion_v5", "model:rl_dqn_champion_v5",
    "tri:d3", "tri:d3", "tri:d4",
    "dual:GR:d3", "dual:GR:d3", "dual:BG:d4", "dual:BG:d4",
    "cycle:RRBBB", "cycle:RRBBB",
    "cycle:BRBRB", "cycle:BRBRB",
    "cycle:GB", "cycle:BBBGG", "cycle:RGRBR",
]

# v7“广覆盖”实验：精选池 ×4（保留难度权重）+ 全部 363 个 <=5 循环各一份。
# 目的不是再修某几个点，而是检验“均匀覆盖整个循环空间”能否抑制
# “修一个出一个”（v5 的 6 个弱点全修、新增 8 个、重叠 0）。总 751 份。
ALL_CYCLES = ["".join(t) for L in range(1, 6) for t in product("RGB", repeat=L)]
CHAMPION_V7_BROAD_POOL = CHAMPION_V6_POOL * 4 + ["cycle:" + c for c in ALL_CYCLES]

# v8：add_med 成为新默认后的“全弱点清零 + 压制历史强模型”池。
# 靶点 = v7 在 add_med 下的 4 个弱点 + v6_med 的 5 个弱点 + v7 在 v34 下的 4 个弱点
# （并集 10 个），每个 ×8；再加 v7/v6_med/v6/v5 高权重自对弈，以及 tri d3/d4、
# smart/d2 等深度搜索代理。基础仍是 v7 广覆盖池（751 份）。
V8_TARGET_CYCLES = ["RBBGB", "BRRB", "GRGRR", "RBRR", "GRR",
                    "RRBG", "RGGGR", "BGBR", "RBGGG", "BRRG"]
CHAMPION_V8_POOL = (CHAMPION_V7_BROAD_POOL
                    + ["model:rl_dqn_champion_v7"] * 8
                    + ["model:rl_dqn_champion_v6_med"] * 8
                    + ["model:rl_dqn_champion_v6"] * 4
                    + ["model:rl_dqn_champion_v5"] * 4
                    + ["tri:d3"] * 4
                    + ["tri:d4"] * 2
                    + ["smart"] * 4
                    + ["smart_detect"] * 4
                    + ["d2"] * 4
                    + ["cycle:" + c for c in V8_TARGET_CYCLES] * 8)

# v8b：v8 收尾微调。v8 已清零全部 10 个已知靶点，但新出现 BGBRB(0-1-19)、
# GBGRR(2-1-17) 两个真实弱点；这里对它们 ×16、次弱点 GRB/GGRRB ×8，
# 并保留 v8 自对弈与原广覆盖池，避免再次“修一个出一个”。
CHAMPION_V8B_POOL = (CHAMPION_V8_POOL
                     + ["cycle:BGBRB"] * 16
                     + ["cycle:GBGRR"] * 16
                     + ["cycle:GRB"] * 8
                     + ["cycle:GGRRB"] * 8
                     + ["model:rl_dqn_champion_v8"] * 8
                     + ["model:rl_dqn_champion_v7"] * 4
                     + ["model:rl_dqn_champion_v6_med"] * 4)

# v8c：v8 与 v8b 的合并收尾。v8 胜 v6 但有 BGBRB；v8b 修 BGBRB 却输 v6
# 且新增 BBGBR/RRGGG/BRBG/GBRBB。这里从 v8 出发，同时高权重覆盖两代弱点，
# 并把 v6 加权（×8）以避免再次丢掉对 v6 的压制。
V8C_TARGET_CYCLES = ["BGBRB", "GBGRR", "BBGBR", "RRGGG",
                     "BRBG", "GBRBB", "GRB", "GGRRB"]
CHAMPION_V8C_POOL = (CHAMPION_V8_POOL
                     + ["cycle:" + c for c in V8C_TARGET_CYCLES] * 8
                     + ["model:rl_dqn_champion_v8"] * 4
                     + ["model:rl_dqn_champion_v8b"] * 4
                     + ["model:rl_dqn_champion_v6"] * 8)

# v9：以 v8c 为底，专门补“所有 ≤5 字符串循环 + 双色 B 优先策略”。
# 基础 V8C_POOL 已含全部 363 个 cycle: 字符串；这里再做三件事：
#   ① BG/BR 两种 B 优先策略各 ×96（合计约 14% 抽样权重）；
#   ② 5 个稳定克星周期（BG/BGBG/BRBGB/GBGBB/GGBR）各 ×32；
#   ③ v8c/v8/v8b/v6 高权重自对弈，避免只修新弱点而丢掉旧对手。
V9_TARGET_CYCLES = ["BG", "BGBG", "BRBGB", "GBGBB", "GGBR"]
CHAMPION_V9_POOL = (CHAMPION_V8C_POOL
                    + ["bg_priority"] * 96
                    + ["br_priority"] * 96
                    + ["cycle:" + c for c in V9_TARGET_CYCLES] * 32
                    + ["model:rl_dqn_champion_v8c"] * 32
                    + ["model:rl_dqn_champion_v8"] * 8
                    + ["model:rl_dqn_champion_v8b"] * 8
                    + ["model:rl_dqn_champion_v6"] * 8)

# v9b：v9 首轮审计残余。除 4 个双负循环外，G 家族/GGRR 是 100 回合平局
# （v9 不愿主动进攻），dual:BG:d3 双座位输。这里专打这 10 个字符串 + dual BG，
# 同时保留 BG/BR 优先策略与 v8c/v8/v8b 权重，避免修一个丢一个。
V9B_TARGET_CYCLES = ["RGBBR", "RBBRB", "BGRGG", "BBBRG",
                     "G", "GG", "GGG", "GGGG", "GGGGG", "GGRR"]
CHAMPION_V9B_POOL = (CHAMPION_V9_POOL
                     + ["cycle:" + c for c in V9B_TARGET_CYCLES] * 64
                     + ["dual:BG:d3"] * 64
                     + ["dual:BG:d4"] * 32
                     + ["bg_priority"] * 64
                     + ["br_priority"] * 64
                     + ["model:rl_dqn_champion_v9"] * 32
                     + ["model:rl_dqn_champion_v8c"] * 32
                     + ["model:rl_dqn_champion_v8"] * 16
                     + ["model:rl_dqn_champion_v8b"] * 16)

# v9c：v9b 过拟合后的平衡修复。全 363 循环再各 ×4 重放，弱目标只 ×32，
# 并用 1e-4 低学习率从 v9 微调，尽量只改弱目标而不丢已有 349 个胜局。
V9C_TARGET_CYCLES = V9B_TARGET_CYCLES + ["BBGG"]
CHAMPION_V9C_POOL = (CHAMPION_V9_POOL
                     + ["cycle:" + c for c in ALL_CYCLES] * 4
                     + ["cycle:" + c for c in V9C_TARGET_CYCLES] * 32
                     + ["dual:BG:d3"] * 64
                     + ["dual:BG:d4"] * 32
                     + ["bg_priority"] * 64
                     + ["br_priority"] * 64
                     + ["model:rl_dqn_champion_v9"] * 64
                     + ["model:rl_dqn_champion_v8c"] * 32
                     + ["model:rl_dqn_champion_v8"] * 16
                     + ["model:rl_dqn_champion_v8b"] * 16)

# v9d：v9c 残余（B家族/RBB/RRBB 平局，GGRB/RRGRG/RBRBB 双负，v7 双负）。
# 全 363 再 ×8 重放 + 弱目标 ×64 + v7 ×64；5e-5 小步，尽量不破坏已有胜局。
V9D_TARGET_CYCLES = ["GGRB", "RRGRG", "RBRBB",
                     "B", "BB", "BBB", "BBBB", "BBBBB", "RBB", "RRBB"]
CHAMPION_V9D_POOL = (CHAMPION_V9C_POOL
                     + ["cycle:" + c for c in ALL_CYCLES] * 8
                     + ["cycle:" + c for c in V9D_TARGET_CYCLES] * 64
                     + ["model:rl_dqn_champion_v7"] * 64
                     + ["model:rl_dqn_champion_v9c"] * 64
                     + ["model:rl_dqn_champion_v8c"] * 32
                     + ["model:rl_dqn_champion_v8b"] * 16
                     + ["model:rl_dqn_champion_v8"] * 16
                     + ["bg_priority"] * 32
                     + ["br_priority"] * 32
                     + ["dual:BG:d3"] * 32)

# v9e：v9avg 仅剩 RRGRG/BRBGG 两个双负；极小步定向（20k, lr=1e-5）。
# 全 363 ×8 重放，目标 ×128，并保留 v7/v8c/BG/BR/dualBG。
V9E_TARGET_CYCLES = ["RRGRG", "BRBGG"]
CHAMPION_V9E_POOL = (CHAMPION_V9C_POOL
                     + ["cycle:" + c for c in ALL_CYCLES] * 8
                     + ["cycle:" + c for c in V9E_TARGET_CYCLES] * 128
                     + ["model:rl_dqn_champion_v9avg"] * 64
                     + ["model:rl_dqn_champion_v8c"] * 32
                     + ["model:rl_dqn_champion_v7"] * 64
                     + ["bg_priority"] * 32
                     + ["br_priority"] * 32
                     + ["dual:BG:d3"] * 32)

# v9f：v9e 只差 GGRB 一个双负；平局可接受，目标是 0 负。
# GGRB ×256，RRGRG/BRBGG 保留 ×64，v9e/v8c/v7/BG/BR/dualBG 重放。
V9F_TARGET_CYCLES = ["GGRB", "RRGRG", "BRBGG"]
CHAMPION_V9F_POOL = (CHAMPION_V9E_POOL
                     + ["cycle:GGRB"] * 256
                     + ["cycle:RRGRG"] * 64
                     + ["cycle:BRBGG"] * 64
                     + ["model:rl_dqn_champion_v9e"] * 64
                     + ["model:rl_dqn_champion_v9avg"] * 32
                     + ["model:rl_dqn_champion_v8c"] * 32
                     + ["model:rl_dqn_champion_v7"] * 64
                     + ["bg_priority"] * 32
                     + ["br_priority"] * 32
                     + ["dual:BG:d3"] * 32)

# v9g：v9e 只差 GGRB；更保守的 5k/lr=1e-6，GGRB ×1024，其他只做轻量重放。
V9G_TARGET_CYCLES = ["GGRB", "RRGRG", "BRBGG"]
CHAMPION_V9G_POOL = (CHAMPION_V9E_POOL
                     + ["cycle:GGRB"] * 1024
                     + ["cycle:RRGRG"] * 64
                     + ["cycle:BRBGG"] * 64
                     + ["model:rl_dqn_champion_v9e"] * 128)


def make_opponent_mixed(pool, cfg, rng):
    """混合陪练: 每局从池中随机抽一个对手（curriculum 用）。"""
    return make_opponent(str(pool[int(rng.integers(len(pool)))]), cfg)


# ------------------------------------------------------------------ 环境
class _BaseEnv:
    """gym 风格核心逻辑（gymnasium 存在与否皆可用）。"""

    def _setup(self, opponent="smart", hp=20, max_rounds=60,
               reward_shaping=0.05, seed=None, rules="default"):
        rules_kw = {
            "default": {"rgb_add_med": True},   # 新默认玩法：三异色叠加（中位数）
            "v34": {"rgb_add_med": False},      # 历史 v3.4 原规则
            "add_min": {"rgb_add_med": False, "rgb_add_min": True},
            "add_med": {"rgb_add_med": True},
        }[rules]
        self.cfg = gm.Config(hp_start=hp, **rules_kw)
        self.opponent_name = opponent
        self.max_rounds = max_rounds
        self.shaping = reward_shaping
        self._seed = seed
        if gym is not None:
            self.action_space = spaces.Discrete(3)
            self.observation_space = spaces.Box(
                low=np.full(OBS_DIM, -10.0, dtype=np.float32),
                high=np.full(OBS_DIM, 10.0, dtype=np.float32),
                dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    def _make_opp(self):
        if self.opponent_name == "mix":              # 原 9 对手混合池
            return make_opponent_mixed(MIX_POOL, self.cfg, self._rng)
        if self.opponent_name == "league":           # 加入已知克星的对抗训练池
            return make_opponent_mixed(LEAGUE_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion":         # GR d4/BG d3 高权重针对池
            return make_opponent_mixed(CHAMPION_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v2":      # 再加入四个新零胜循环
            return make_opponent_mixed(CHAMPION_V2_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v3":      # 历史 RL 检查点 + 新旧克星
            return make_opponent_mixed(CHAMPION_V3_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v4":      # v3 全部对手 + v3 + 指定循环加权
            return make_opponent_mixed(CHAMPION_V4_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v5":      # v4 全部对手 + v4 + 新弱点/三色自适应
            return make_opponent_mixed(CHAMPION_V5_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v6":      # v5 全部对手 + v4 自对弈加权 + 双深度应变
            return make_opponent_mixed(CHAMPION_V6_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v7":      # v6 精选池×4 + 全部 363 循环广覆盖
            return make_opponent_mixed(CHAMPION_V7_BROAD_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v8":      # add_med 新默认：全弱点靶点 + 历史强模型
            return make_opponent_mixed(CHAMPION_V8_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v8b":     # v8 收尾：BGBRB/GBGRR 等新弱点过采样
            return make_opponent_mixed(CHAMPION_V8B_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v8c":     # v8/v8b 合并收尾 + v6 加权
            return make_opponent_mixed(CHAMPION_V8C_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v9":      # v8c + 全 363 + BG/BR B优先策略
            return make_opponent_mixed(CHAMPION_V9_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v9b":     # v9 残余：G家族/GGRR/4双负 + dual BG
            return make_opponent_mixed(CHAMPION_V9B_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v9c":     # 平衡版：全 363 重放 + 弱目标适度加权
            return make_opponent_mixed(CHAMPION_V9C_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v9d":     # v9c 残余 + v7，全 363 再 ×8
            return make_opponent_mixed(CHAMPION_V9D_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v9e":     # v9avg 仅剩 RRGRG/BRBGG，极小步定向
            return make_opponent_mixed(CHAMPION_V9E_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v9f":     # v9e 只差 GGRB；目标 0 负
            return make_opponent_mixed(CHAMPION_V9F_POOL, self.cfg, self._rng)
        if self.opponent_name == "champion_v9g":     # 更保守：GGRB ×1024, 5k/lr=1e-6
            return make_opponent_mixed(CHAMPION_V9G_POOL, self.cfg, self._rng)
        return make_opponent(self.opponent_name, self.cfg,
                             None if self._seed is None else int(self._rng.integers(1 << 31)))

    def _reset_core(self):
        self.a = self.b = gm.start(self.cfg)
        self.rd = 0
        self.opp = self._make_opp()
        self.last_info = {}
        return encode_obs(self.a, self.b, 0, self.max_rounds)

    def _step_core(self, action):
        assert self.action_space.contains(action), f"非法动作 {action}"
        cb = self.opp.act(self.a, self.b, self.rd + 1)   # 对手先选（不见我的牌）
        ca = str(COLORS[action])
        a2, b2, da, db = gm.step(self.a, self.b, ca, cb, self.cfg)
        self.opp.observe(ca, self.rd + 1)                # 对手回合后观察我的牌
        self.a, self.b, self.rd = a2, b2, self.rd + 1

        terminated = self.a.hp <= 0 or self.b.hp <= 0
        truncated = (not terminated) and self.rd >= self.max_rounds
        reward = self.shaping * (da - db)                # 我=seat A
        info = {"round": self.rd, "my_move": ca, "opp_move": cb,
                "dmg_dealt": da, "dmg_taken": db,
                "hp_me": self.a.hp, "hp_opp": self.b.hp}
        if terminated:
            if self.a.hp <= 0 and self.b.hp <= 0:
                # 同时死亡: 生命更接近 0 者胜（hp 更大者）; 完全相等 = 平
                reward += 1.0 if self.a.hp > self.b.hp else \
                    (-1.0 if self.a.hp < self.b.hp else 0.0)
                info["result"] = "胜(同亡更近)" if self.a.hp > self.b.hp else \
                    ("负(同亡更近)" if self.a.hp < self.b.hp else "平(同亡)")
            elif self.b.hp <= 0:
                reward += 1.0
                info["result"] = "胜"
            else:
                reward -= 1.0
                info["result"] = "负"
        elif truncated:
            info["result"] = "平(耗尽)"
        self.last_info = info
        return encode_obs(self.a, self.b, self.rd, self.max_rounds), reward, \
            terminated, truncated, info

    def _render_ansi(self):
        return (f"r{self.rd:<3} 我 hp{self.a.hp:<3} 攻{self.a.atk} 防{self.a.dfn} "
                f"创{self.a.cre} 队{''.join(self.a.queue) or '—'}\n"
                f"      敌 hp{self.b.hp:<3} 攻{self.b.atk} 防{self.b.dfn} "
                f"创{self.b.cre} 队{''.join(self.b.queue) or '—'}"
                + (f"\n      上一回合: {self.last_info}" if self.last_info else ""))


if gym is not None:
    class BlockDuelEnv(gym.Env, _BaseEnv):
        """gymnasium.Env: 方块对决 v3.4（RL=seat A vs 脚本对手=seat B）。"""

        metadata = {"render_modes": ["ansi"], "render_fps": 4}

        def __init__(self, opponent="smart", hp=20, max_rounds=60,
                     reward_shaping=0.05, render_mode=None, seed=None,
                     rules="default"):
            super().__init__()
            self.render_mode = render_mode
            self._setup(opponent, hp, max_rounds, reward_shaping, seed, rules)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                self._seed = seed
                self._rng = np.random.default_rng(seed)
            obs = self._reset_core()
            return obs, {}

        def step(self, action):
            return self._step_core(int(action))

        def render(self):
            if self.render_mode == "ansi":
                print(self._render_ansi())
            return self._render_ansi()
else:
    class BlockDuelEnv(_BaseEnv):                  # 无 gymnasium 的同风格退化
        def __init__(self, opponent="smart", hp=20, max_rounds=60,
                     reward_shaping=0.05, render_mode=None, seed=None,
                     rules="default"):
            self._setup(opponent, hp, max_rounds, reward_shaping, seed, rules)

        def reset(self, seed=None, options=None):
            if seed is not None:
                self._seed = seed
                self._rng = np.random.default_rng(seed)
            return self._reset_core(), {}

        def step(self, action):
            return self._step_core(int(action))

        def render(self):
            return self._render_ansi()


if gym is not None:
    try:
        gym.register(id="BlockDuel-v0", entry_point=BlockDuelEnv)
    except Exception:
        pass                                        # 重复注册时忽略


if __name__ == "__main__":
    """冒烟测试: 随机智能体 vs 三种对手各 3 局。"""
    for name in ("cycle:BBGG", "smart_detect", "smart"):
        env = BlockDuelEnv(opponent=name, seed=7)
        tot = 0.0
        results = []
        for g in range(3):
            obs, _ = env.reset(seed=100 + g)
            done = False
            while not done:
                obs, r, term, trunc, info = env.step(int(env.action_space.sample()))
                done = term or trunc
            tot += r
            results.append(info.get("result", "?"))
        print(f"{name:>14}: 3 局回报合计 {tot:+.2f}  结果 {results}")
