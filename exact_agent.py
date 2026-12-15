#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v8c + 固定循环识别 + known3 精确可达性执行器（混合代理）。

思路：
  - 默认用 rl_dqn_champion_v8c 贪心出牌（对自适应对手保持强度）；
  - 观察对手历史；若历史与某个长度 <=5 的周期一致（至少 2 个周期），锁定该循环；
  - 锁定后用 known3 的精确可达性求解器：只走“仍能严格胜/优质同亡”的应手；
  - 对手偏离锁定循环则解锁，回到 v8c；
  - 若锁定后当前状态已无胜线，回退 v8c。

用法:
  python3 exact_agent.py audit --rules default --games 1
  python3 exact_agent.py audit --detect-periods 1
"""
import argparse
import json
import time

import game as gm
import known3
from duel_env import encode_obs

MODEL = "rl_dqn_champion_v8c"
_MODEL_CACHE = {}


def _load_model(path):
    if path not in _MODEL_CACHE:
        from stable_baselines3 import DQN
        _MODEL_CACHE[path] = DQN.load(path)
    return _MODEL_CACHE[path]


def make_can_phase(k, start, cfg, actions=gm.COLORS, cap=36):
    """相位感知的精确可达性：k 是锁定窗口，start 是 k[0] 对应的回合号。
    can(sa, sb, rd) 假设 sa=对手、sb=我，状态已完成 rd 回合；
    下一回合 rn=rd+1 的对手出牌为 k[(rn-start)%L]。"""
    L = len(k)
    actions = tuple(c for c in ("G", "R", "B") if c in set(actions))
    memo = {}

    def can(sa, sb, rd, strict=True):
        if sa.hp <= 0 or sb.hp <= 0:
            if sa.hp <= 0 and sb.hp <= 0:
                return (not strict) and sb.hp > sa.hp
            return sb.hp > 0
        budget = cap - rd
        if budget <= 0:
            return False
        key = (sa, sb, budget, (rd - start) % L, strict)
        r = memo.get(key)
        if r is None:
            r = False
            rn = rd + 1
            ca = k[(rn - start) % L]
            for cb in actions:
                sa2, sb2, _, _ = gm.step(sa, sb, ca, cb, cfg)
                if can(sa2, sb2, rn, strict):
                    r = True
                    break
            memo[key] = r
        return r

    return can


class ExactAgent:
    stochastic = False

    def __init__(self, cfg, model_path=MODEL, cap=36, detect_periods=2, prelock=None,
                 known_cycle=None):
        self.model = _load_model(model_path)
        self.cfg = cfg
        self.cap = cap
        self.detect_periods = detect_periods
        self.prelock = prelock
        self.known_cycle = known_cycle
        self.reset()

    def reset(self, seed=0):
        self.h_opp = ""
        self.locked = None
        self.lock_start = 0
        self.can = None
        if self.known_cycle:
            self.locked = self.known_cycle
            self.lock_start = 1
            self.can = make_can_phase(self.locked, 1, self.cfg,
                                      actions=gm.COLORS, cap=self.cap)
        self.lock_count = 0
        self.unlock_count = 0
        self.exact_moves = 0
        self.fallback_moves = 0

    def observe(self, opp_move, rd):
        if self.known_cycle:
            return
        self.h_opp += opp_move
        h = self.h_opp
        # 已锁定时：只要对手这一手符合锁定相位，就保持锁定
        if self.locked is not None:
            L = len(self.locked)
            expected = self.locked[(len(h) - self.lock_start) % L]
            if h[-1] == expected:
                return
            self.locked = None
            self.can = None
            self.unlock_count += 1
        # 重新识别：要求至少 detect_periods 个完整周期
        for L in range(1, 6):
            if len(h) >= self.detect_periods * L and \
                    all(h[i] == h[i - L] for i in range(L, len(h))):
                self.locked = h[-L:]
                self.lock_start = len(h) - L + 1
                self.can = make_can_phase(self.locked, self.lock_start, self.cfg,
                                          actions=gm.COLORS, cap=self.cap)
                self.lock_count += 1
                return

    def _exact_move(self, my, opp, rd):
        L = len(self.locked)
        ca = self.locked[(rd - self.lock_start) % L]
        for strict in (True, False):
            for cb in gm.COLORS:
                opp2, my2, _, _ = gm.step(opp, my, ca, cb, self.cfg)
                if self.can(opp2, my2, rd, strict=strict):
                    return cb
        return None

    def act(self, my, opp, rd):
        if self.locked and self.can is not None:
            cb = self._exact_move(my, opp, rd)
            if cb is not None:
                self.exact_moves += 1
                return cb
        self.fallback_moves += 1
        if self.prelock:
            return self.prelock
        obs = encode_obs(my, opp, rd - 1, 60)
        action, _ = self.model.predict(obs, deterministic=True)
        return gm.COLORS[int(action)]


def play_cycle(agent, cycle, cfg, agent_seat=1, cap=100):
    """agent_seat=0: agent 坐 A；=1: agent 坐 B。返回 (agent 胜/平/负, 回合)。"""
    a = b = gm.start(cfg)
    rd = 0
    while a.hp > 0 and b.hp > 0 and rd < cap:
        rd += 1
        opp_move = cycle[(rd - 1) % len(cycle)]
        if agent_seat == 0:
            ca = agent.act(a, b, rd)
            cb = opp_move
        else:
            ca = opp_move
            cb = agent.act(b, a, rd)
        a, b, _, _ = gm.step(a, b, ca, cb, cfg)
        agent.observe(opp_move, rd)
    if a.hp <= 0 and b.hp <= 0:
        if a.hp == b.hp:
            return "平", rd
        # 同时死亡：HP 更接近 0 者胜
        if agent_seat == 0:
            return ("胜" if a.hp > b.hp else "负"), rd
        return ("胜" if b.hp > a.hp else "负"), rd
    if a.hp <= 0:
        return ("负" if agent_seat == 0 else "胜"), rd
    if b.hp <= 0:
        return ("胜" if agent_seat == 0 else "负"), rd
    return "平", rd


def audit(rules, detect_periods, cap, out, known_cycle=False):
    cfg = {"default": gm.Config(), "v34": gm.Config(rgb_add_med=False),
           "add_min": gm.Config(rgb_add_med=False, rgb_add_min=True)}[rules]
    from itertools import product
    cycles = ["".join(t) for L in range(1, 6) for t in product("RGB", repeat=L)]
    t0 = time.time()
    rows = []
    for c in cycles:
        agent = ExactAgent(cfg, cap=cap, detect_periods=detect_periods,
                           known_cycle=(c if known_cycle else None))
        r0, rd0 = play_cycle(agent, c, cfg, 0)
        agent.reset()
        r1, rd1 = play_cycle(agent, c, cfg, 1)
        rows.append({"cycle": c, "seatA": r0, "seatB": r1,
                     "wins": (r0 == "胜") + (r1 == "胜"),
                     "locks": agent.lock_count, "unlocks": agent.unlock_count,
                     "exact": agent.exact_moves, "fallback": agent.fallback_moves})
    wins = sum(x["wins"] for x in rows)
    full = sum(1 for x in rows if x["wins"] == 2)
    none = [x["cycle"] for x in rows if x["wins"] == 0]
    print(f"rules={rules} detect_periods={detect_periods} cycles={len(cycles)}")
    print(f"  双座位全胜: {full}/{len(cycles)}；总胜局 {wins}/{2*len(cycles)}")
    print(f"  至少一胜: {sum(1 for x in rows if x['wins']>=1)}/{len(cycles)}")
    print(f"  双座位全负: {len(none)} {none[:12]}")
    print(f"  耗时 {time.time()-t0:.1f}s")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"rules": rules, "detect_periods": detect_periods,
                       "cap": cap, "rows": rows}, f, ensure_ascii=False, indent=1)
        print(f"  已写入 {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--rules", choices=("default", "v34", "add_min"), default="default")
    a.add_argument("--detect-periods", type=int, default=2)
    a.add_argument("--cap", type=int, default=100)
    a.add_argument("--out", default="logs/exact_agent_audit.json")
    a.add_argument("--known-cycle", action="store_true", help="假设明牌：从第 1 回合就知道循环")
    args = ap.parse_args()
    if args.cmd == "audit":
        audit(args.rules, args.detect_periods, args.cap, args.out, args.known_cycle)


if __name__ == "__main__":
    main()
