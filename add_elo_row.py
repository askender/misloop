#!/usr/bin/env python3
"""把一个新对手（AZ 模型）对 351 个池内对手的战绩合并进已有矩阵，重新拟合 Bradley-Terry Elo。

用法：
  python add_elo_row.py --base logs/webai_round_robin_elo_2026-12-16.json \
      --row logs/az_elo_row.json --out logs/az_elo_full.json --label "AZ · 原版"
"""
import argparse
import json
import math

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--base", default="logs/webai_round_robin_elo_2026-12-16.json")
p.add_argument("--row", required=True)
p.add_argument("--out", default="logs/az_elo_full.json")
p.add_argument("--label", default="AZ · 原版")
p.add_argument("--iters", type=int, default=4000)
args = p.parse_args()

base = json.load(open(args.base))
ids = list(base["matrix"]["ids"])
games0 = np.asarray(base["matrix"]["games"], dtype=np.float64)
score0 = np.asarray(base["matrix"]["score"], dtype=np.float64)
n0 = len(ids)

row = json.load(open(args.row))["row"]
by_id = {r["id"]: r for r in row}
missing = [i for i in ids if i not in by_id]
if missing:
    raise SystemExit(f"缺少 {len(missing)} 个对手的战绩，例如 {missing[:5]}")

n = n0 + 1
games = np.zeros((n, n))
score = np.zeros((n, n))
games[:n0, :n0] = games0.reshape(n0, n0)
score[:n0, :n0] = score0.reshape(n0, n0)
for j, oid in enumerate(ids):
    r = by_id[oid]
    g, s = float(r["games"]), float(r["score"])
    games[n0, j] = g; score[n0, j] = s
    games[j, n0] = g; score[j, n0] = g - s

# 与 webai_tournament.js 的 eloFromScores 完全一致：MM/Zermelo + Gamma 先验
wins = score.sum(axis=1)
s = np.ones(n)
for it in range(args.iters):
    denom = 1.0 + np.sum(np.where(games > 0, games / (s[:, None] + s[None, :]), 0.0), axis=1)
    nxt = (wins + 0.5) / denom
    nxt *= n / nxt.sum()
    if np.max(np.abs(np.log(nxt) - np.log(s))) < 1e-10:
        s = nxt
        break
    s = nxt
theta = np.log(s) - np.log(s).mean()
elo = 1500 + 400 / math.log(10) * theta

full_ids = ids + ["az:model"]
rows = [{"id": full_ids[i], "elo": float(elo[i]), "games": int(games[i].sum())} for i in range(n)]
rows.sort(key=lambda r: -r["elo"])
rank = {r["id"]: k + 1 for k, r in enumerate(rows)}
my = next(r for r in rows if r["id"] == "az:model")

print(f"AZ 模型 Elo {my['elo']:.0f}（第 {rank['az:model']}/{n} 名，{my['games']} 局）")
print("\n前 15：")
for r in rows[:15]:
    print(f"  {rank[r['id']]:3d}. {r['elo']:6.0f}  {r['id']}")
print("\nAZ 附近的对手：")
k = rank["az:model"] - 1
for r in rows[max(0, k - 3):k + 4]:
    mark = " ←" if r["id"] == "az:model" else ""
    print(f"  {rank[r['id']]:3d}. {r['elo']:6.0f}  {r['id']}{mark}")

json.dump({"label": args.label, "ids": full_ids, "elo": elo.tolist(),
           "ranking": rows, "row": row, "sims": json.load(open(args.row)).get("sims")},
          open(args.out, "w"), ensure_ascii=False, indent=1)
print(f"\n写入 {args.out}")
