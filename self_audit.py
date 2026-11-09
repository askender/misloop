#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RL 漏洞审计②：不读循环的「自身双色发展」smartAI vs DQN。

两类对手均不保存对手历史、不做循环识别：
  dual:GR:d3           当前公开状态上的纯双色 max-min（自己的每层都限两色）
  develop:BBGG:5:d3    前 5 手按强双色循环发育，之后切换纯双色 max-min

强模式池：v3.4 全场 363 个 ≤5 循环双座循环赛，取恰好双色的前 40 名；
排名缓存 logs/meta_cycles_v34.json，与 RL 模型无关，避免按被测对象挑池。

用法:
  python3 self_audit.py --games 20 --pool 40
  python3 self_audit.py --models rl_dqn_mix --games 100 --pool 10
"""
import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN

import game as gm
from duel_env import BlockDuelEnv

PATTERNS = ["".join(p) for n in range(1, 6) for p in product("RGB", repeat=n)]
META_CACHE = Path("logs/meta_cycles_v34.json")


def build_meta_ranking():
    """363 模式双座循环赛。返回按胜场排序的记录。"""
    if META_CACHE.exists():
        return json.loads(META_CACHE.read_text(encoding="utf-8"))
    cfg = gm.Config()
    rec = {p: [0, 0, 0] for p in PATTERNS}       # 胜/平/负
    t0 = time.time()
    for i, p in enumerate(PATTERNS):
        fp = gm.pattern(p)
        for q in PATTERNS[i + 1:]:
            fq = gm.pattern(q)
            r1, _ = gm.play_game(fp, fq, cfg, cap=60)
            r2, _ = gm.play_game(fq, fp, cfg, cap=60)
            pw = (r1 == 1) + (r2 == 2)
            qw = (r1 == 2) + (r2 == 1)
            draw = 2 - pw - qw
            rec[p][0] += pw; rec[p][1] += draw; rec[p][2] += qw
            rec[q][0] += qw; rec[q][1] += draw; rec[q][2] += pw
        if (i + 1) % 75 == 0:
            print(f"  meta 排名: {i+1}/363, {time.time()-t0:.0f}s", flush=True)
    rows = [{"seq": p, "w": r[0], "d": r[1], "l": r[2]} for p, r in rec.items()]
    rows.sort(key=lambda r: (-r["w"], r["l"], r["seq"]))
    META_CACHE.parent.mkdir(exist_ok=True)
    META_CACHE.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def dual_pool(n):
    rows = build_meta_ranking()
    return [r["seq"] for r in rows if len(set(r["seq"])) == 2][:n]


def play(model, opponent, games, eps, seed0):
    env = BlockDuelEnv(opponent=opponent, hp=20, seed=seed0)
    rng = np.random.default_rng(seed0 + 29)
    rec = [0, 0, 0]
    margins = []
    for g in range(games):
        obs, _ = env.reset(seed=seed0 + g)
        done = False
        while not done:
            if rng.random() < eps:
                action = int(rng.integers(3))
            else:
                action, _ = model.predict(obs, deterministic=True)
                action = int(action)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        result = info.get("result", "平")
        idx = 0 if result.startswith("胜") else (2 if result.startswith("负") else 1)
        rec[idx] += 1
        margins.append(info["hp_me"] - info["hp_opp"])
    return {"w": rec[0], "d": rec[1], "l": rec[2],
            "margin": round(float(np.mean(margins)), 3)}


def audit_model(name, opponents, games, eps, seed0, top):
    model = DQN.load(name)
    rows = []
    t0 = time.time()
    for i, opponent in enumerate(opponents, 1):
        greedy = play(model, opponent, 1, 0.0, seed0)
        sampled = play(model, opponent, games, eps, seed0 + 1000)
        rows.append({"opponent": opponent, "greedy": greedy, "sampled": sampled})
        if i % 10 == 0:
            print(f"  {name}: {i}/{len(opponents)}, {time.time()-t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["sampled"]["w"] / games, r["sampled"]["margin"]))
    print(f"\n== {name}: 自身双色发展对手（按 RL 采样胜率升序）==")
    print(f"  {'对手':<25}{'贪心W-D-L':<12}{'采样W-D-L':<12}{'RL胜率':>8}{'HP差':>8}")
    for r in rows[:top]:
        g, s = r["greedy"], r["sampled"]
        print(f"  {r['opponent']:<25}{g['w']}-{g['d']}-{g['l']:<7}"
              f"{s['w']}-{s['d']}-{s['l']:<7}{s['w']/games:>7.0%}{s['margin']:>+8.2f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["rl_dqn_smart", "rl_dqn_mix"])
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=50000)
    ap.add_argument("--pool", type=int, default=40, help="最强双色发育模式池大小")
    ap.add_argument("--develop", type=int, default=5, help="固定发育手数")
    ap.add_argument("--depth", type=int, default=3, help="发育后双色搜索深度")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default="logs/rl_self_dual_audit.json")
    args = ap.parse_args()

    pool = dual_pool(args.pool)
    print(f"强双色模式池（meta 前 {len(pool)}）: {' '.join(pool)}")
    pure = [f"dual:{pair}:d{d}" for pair in ("GR", "BG", "BR") for d in (2, 3, 4)]
    developed = [f"develop:{p}:{args.develop}:d{args.depth}" for p in pool]
    opponents = pure + developed
    output = {"games": args.games, "eps": args.eps, "pool": pool,
              "develop": args.develop, "depth": args.depth, "models": {}}
    for name in args.models:
        output["models"][name] = audit_model(name, opponents, args.games, args.eps,
                                             args.seed, args.top)
    path = Path(args.out)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整结果: {path}")


if __name__ == "__main__":
    main()
