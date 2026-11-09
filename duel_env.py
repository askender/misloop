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


def make_opponent(name, cfg, seed=None):
    """按名称构造 seat B 对手。"""
    if name == "random":
        return RandomPolicy(seed)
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
    if name.startswith("dual:"):
        # dual:GR:d3 —— 纯双色应变，无开局固定发育
        _, colors, depth = name.split(":")
        return SelfDualPolicy(cfg, colors=colors, depth=int(depth[1:]))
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


def make_opponent_mixed(pool, cfg, rng):
    """混合陪练: 每局从池中随机抽一个对手（curriculum 用）。"""
    return make_opponent(str(pool[int(rng.integers(len(pool)))]), cfg)


# ------------------------------------------------------------------ 环境
class _BaseEnv:
    """gym 风格核心逻辑（gymnasium 存在与否皆可用）。"""

    def _setup(self, opponent="smart", hp=20, max_rounds=60,
               reward_shaping=0.05, seed=None):
        self.cfg = gm.Config(hp_start=hp)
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
                     reward_shaping=0.05, render_mode=None, seed=None):
            super().__init__()
            self.render_mode = render_mode
            self._setup(opponent, hp, max_rounds, reward_shaping, seed)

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
                     reward_shaping=0.05, render_mode=None, seed=None):
            self._setup(opponent, hp, max_rounds, reward_shaping, seed)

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
