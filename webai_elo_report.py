#!/usr/bin/env python3
"""从循环赛原始矩阵生成 Elo 报告（Markdown + 控制台摘要）。

用法：
    python3 webai_elo_report.py logs/webai_round_robin_elo_2026-12-16.json
"""
import json
import sys
from collections import defaultdict

PATH = sys.argv[1] if len(sys.argv) > 1 else "logs/webai_round_robin_elo_2026-12-16.json"
DRAW_PATH = "logs/webai_cycles_draw_stats.json"
data = json.load(open(PATH))
try:
    draw_stats = json.load(open(DRAW_PATH))
except FileNotFoundError:
    draw_stats = None

ids = data["matrix"]["ids"]
n = len(ids)
games = data["matrix"]["games"]
score = data["matrix"]["score"]
ranking = data["ranking"]
cfg = data["config"]

idx = {x: i for i, x in enumerate(ids)}
by_id = {r["id"]: r for r in ranking}
web_ids = [x for x in ids if x.startswith("web:")]
cyc_ids = [x for x in ids if x.startswith("cyc:")]

SHORT = {
    "web:strong": "新手·4层", "web:rules": "规则", "web:adaptive": "自适应",
    "web:v9": "v9avg", "web:fool": "愚者", "web:nash": "纳什",
}
order = sorted(web_ids, key=lambda x: -by_id[x]["elo"])

lines = []
def out(s=""):
    lines.append(s)
    print(s)

def cell(i, j):
    g = games[i * n + j]
    s = score[i * n + j]
    return g, s

out("# 网页六档 AI × 全部 ≤5 循环：循环赛与 Elo 排名")
out()
out(f"- 日期：{data['date']}")
out(f"- 参赛者：**{n}** = {cfg['cycles']} 个固定循环（{cfg['cyclesFrom']}）+ {len(web_ids)} 个网页 AI")
out(f"- 引擎：{cfg['engine']}")
out(f"- 规则：{cfg['rules']}")
out(f"- 配对：{cfg['pairing']}；AI 相关配对每座位 {cfg['samplesPerSeat']} 局")
out(f"- Elo：{cfg['eloModel']}")
if draw_stats:
    out(f"- 循环之间的对局：{draw_stats['pairs']} 对 / {draw_stats['games']} 局，平局率 "
        f"{draw_stats['drawRate']*100:.1f}%，平均 {draw_stats['avgRounds']} 回合")
out()
out("> 说明：循环按最短周期去重（`BG`、`BGBG`、`BGBGBG` 走法完全相同）。"
    "El 数值只有相对意义，1500 是全场均值附近；由于参赛者高度非传递，"
    "它衡量的是“对整张赛程表的综合得分”，不是绝对棋力。")
out()

# ---------------- 1. 六档 AI ----------------
out("## 1. 六档网页 AI 的总榜位置")
out()
out("| 排名/总数 | 档位 | Elo | 总得分率 | 对 345 循环 | 对其它 5 个 AI |")
out("|---|---|---:|---:|---:|---:|")
for wid in order:
    r = by_id[wid]
    i = idx[wid]
    gc = sc = ga = sa = 0
    for cid in cyc_ids:
        j = idx[cid]
        g, s = cell(i, j)
        gc += g; sc += s
    for oid in web_ids:
        if oid == wid:
            continue
        j = idx[oid]
        g, s = cell(i, j)
        ga += g; sa += s
    out(f"| {r['rank']}/{n} | {r['label']} | {r['elo']} | {r['winRate']*100:.1f}% | "
        f"{sc/gc*100:.1f}% | {sa/ga*100:.1f}% |")
out()

# ---------------- 2. AI 头对头 ----------------
out("## 2. 六个 AI 之间（行 = 该 AI 双座位得分率，平局记 0.5）")
out()
out("| | " + " | ".join(SHORT[x] for x in order) + " |")
out("|---|" + "---:|" * len(order))
for a in order:
    cells = []
    for b in order:
        if a == b:
            cells.append("—")
            continue
        i, j = idx[a], idx[b]
        g, s = cell(i, j)
        cells.append(f"{s/g*100:.0f}%" if g else "—")
    out(f"| **{SHORT[a]}** | " + " | ".join(cells) + " |")
out()

# ---------------- 3. AI 对循环分档 ----------------
out("## 3. 循环对每个 AI 的战绩分档（每对 6 局：双座位 × 3 样本）")
out()
out("| 档位 | 6-0 全胜 | 5-1 / 4-2 | 3-3 均势 | 2-4 / 1-5 | 0-6 全负 |")
out("|---|---:|---:|---:|---:|---:|")
for wid in order:
    i = idx[wid]
    b = [0, 0, 0, 0, 0]
    for cid in cyc_ids:
        j = idx[cid]
        g, s = cell(i, j)
        if not g:
            continue
        rate = s / g
        if rate >= 1 - 1e-9:
            b[0] += 1
        elif rate > 0.5 + 1e-9:
            b[1] += 1
        elif abs(rate - 0.5) <= 1e-9:
            b[2] += 1
        elif rate > 0:
            b[3] += 1
        else:
            b[4] += 1
    out(f"| {SHORT[wid]} | " + " | ".join(str(x) for x in b) + " |")
out()

# ---------------- 4. 循环榜 ----------------
out("## 4. 循环榜")
out()
out("### 前 20")
out()
out("| 排名 | Elo | 循环 | 长度 | 总得分率 |")
out("|---|---:|---|---:|---:|")
shown = 0
for r in ranking:
    if not r["id"].startswith("cyc:"):
        continue
    out(f"| {r['rank']} | {r['elo']} | `{r['id'][4:]}` | {len(r['id']) - 4} | {r['winRate']*100:.1f}% |")
    shown += 1
    if shown == 20:
        break
out()
out("### 后 10")
out()
out("| 排名 | Elo | 循环 | 长度 | 总得分率 |")
out("|---|---:|---|---:|---:|")
for r in ranking[-10:]:
    cyc = r["id"][4:] if r["id"].startswith("cyc:") else r["id"]
    out(f"| {r['rank']} | {r['elo']} | `{cyc}` | {len(cyc)} | {r['winRate']*100:.1f}% |")
out()

# ---------------- 5. 长度分布 ----------------
out("## 5. 长度与 Elo")
out()
out("| 长度 | 个数 | Elo 中位数 | Elo 最高 | 最高者 |")
out("|---|---:|---:|---:|---|")
for L in range(1, 6):
    rows = [r for r in ranking if r["id"].startswith("cyc:") and len(r["id"]) - 4 == L]
    if not rows:
        continue
    elos = sorted(r["elo"] for r in rows)
    top = max(rows, key=lambda r: r["elo"])
    out(f"| {L} | {len(rows)} | {elos[len(elos)//2]} | {top['elo']} | `{top['id'][4:]}` |")
out()
elos = sorted(r["elo"] for r in ranking if r["id"].startswith("cyc:"))
def q(p):
    return elos[min(len(elos) - 1, int(len(elos) * p))]
out(f"循环 Elo：最低 {elos[0]}，P25 {q(.25)}，中位 {q(.5)}，P75 {q(.75)}，最高 {elos[-1]}。")
out()

# ---------------- 6. 只算 AI 的循环赛 ----------------
out("## 6. 六个 AI 的循环赛（只算 AI 之间，双座位 × 3 样本）")
out()
wins = defaultdict(float)
plays = defaultdict(int)
for a in web_ids:
    for b in web_ids:
        if a == b:
            continue
        i, j = idx[a], idx[b]
        g, s = cell(i, j)
        if not g:
            continue
        wins[a] += s
        plays[a] += g
tbl = sorted(web_ids, key=lambda x: -wins[x] / plays[x] if plays[x] else 0)
out("| 名次 | 档位 | 得分/局数 | 得分率 |")
out("|---|---|---:|---:|")
for k, wid in enumerate(tbl, 1):
    out(f"| {k} | {SHORT[wid]} | {wins[wid]:.1f}/{plays[wid]} | {wins[wid]/plays[wid]*100:.1f}% |")
out()

# ---------------- 7. 历史对照 ----------------
out("## 7. 与历史单循环审计对照")
out()
out("| 档位 | 历史结论 | 本次 0-6 的循环数 | 一致 |")
out("|---|---|---:|---|")
known = {
    "web:strong": ("10 个双负", 10),
    "web:rules": ("27 个双负", 27),
    "web:adaptive": ("0 个（GGBB/GGRR 已补开局书）", 0),
    "web:v9": ("RRGRG / BRBGG", 2),
    "web:fool": ("5 个双负", 5),
    "web:nash": ("旧 Python 探针称 13.8%，非网页实现", None),
}
for wid in order:
    i = idx[wid]
    zero = 0
    for cid in cyc_ids:
        j = idx[cid]
        g, s = cell(i, j)
        if g and s == 0:
            zero += 1
    hist, expect = known[wid]
    if expect is None:
        agree = "旧数据不代表网页版"
    else:
        agree = "✓" if zero == expect else f"✗（预期 {expect}）"
    out(f"| {SHORT[wid]} | {hist} | {zero} | {agree} |")
out()

with open("docs/网页六AI与345循环-Elo排名.md", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n写入 docs/网页六AI与345循环-Elo排名.md")
