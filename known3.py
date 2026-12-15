#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工具⑥ 先知反制窗口分析：已知对手是「三王」之一，从第1-2回合就开始灵活反制行不行？

与 smart_ai.py（识别延迟 r5-6 → 全败）不同，这里假设**开局就知道对手是三王之一**。
由于三王开场色互不相同（B/R/G），看完第 1 手即可锁定对手是谁——检测延迟归零。

分析全部用**精确可达性求解**（对手固定循环 = 确定性，"还能不能赢"是纯可达性问题，
无评估函数、无搜索深度截断，直接算到终局）：

  Q0 对照   对单王全知全灵活（第 1 手起就可针对）→ 可达胜？（约束 C 的可达性验证）
  Q1 盲 r1  三王共用第 1 手 x（此时还不知道对手是谁），看完第 1 手锁定王 →
            之后全灵活。存在同时覆盖三王的 x 吗？——用户问题的精确答案
  Q2 窗口   每王允许前 d 手完全自由（d=0..3）仍可达胜的最大 d —— 自由重规划下的真实反制窗口
  Q3 对照   查表刚性克制序列（counters.json）延迟 d 回合执行（枚举全部相位偏移）还能胜吗？
            —— 窗口关闭是"刚性序列"的问题还是"局面"本身的问题

用法:
  python3 known3.py                        # 三王 = BBGG RRG GGRR（§34 实测三王）
  python3 known3.py BBRR BBGG BRRB         # 自选组合集合（如 v3.4 Top3）
"""
import json
import sys
import time
from itertools import product

import game as gm
from game import COLORS

CAP = 36          # 可达性搜索回合上限（对王实战通常 ≤25 回合终局）


def make_can(k, cfg, actions=COLORS):
    """返回 can(sa, sb, rd, strict)：我=坐B，对手按固定循环 k（坐A）。
    can = 从「已进行 rd 回合」的状态出发，CAP 回合内能否达成：
      strict=True  → 严格胜（对手死、我活）
      strict=False → 胜或优质同亡（双方死但我 hp 更接近 0）
    memo 以 (状态, 剩余预算, 相位, 档位) 为键，跨前缀共享。
    actions 可限制我方颜色（如双色应变），对手始终按已知循环。"""
    L = len(k)
    actions = tuple(c for c in ("G", "R", "B") if c in set(actions))
    if not actions:
        raise ValueError("至少保留一种我方动作")
    memo = {}
    calls = [0]

    def can(sa, sb, rd, strict=True):
        calls[0] += 1
        if sa.hp <= 0 or sb.hp <= 0:
            if sa.hp <= 0 and sb.hp <= 0:
                return (not strict) and sb.hp > sa.hp
            return sb.hp > 0
        budget = CAP - rd
        if budget <= 0:
            return False
        key = (sa, sb, budget, rd % L, strict)
        r = memo.get(key)
        if r is None:
            r = False
            rn = rd + 1
            ca = k[(rn - 1) % L]
            for cb in actions:                       # 先试防守色，更快找到可行线
                a2, b2, _, _ = gm.step(sa, sb, ca, cb, cfg)
                if can(a2, b2, rn, strict):
                    r = True
                    break
            memo[key] = r
        return r

    can.calls = calls
    return can


def advance(k, prefix, cfg):
    """从全新开局双方各走 prefix（我=prefix，对手=k 循环）。返回 (a, b, rd)。"""
    a = b = gm.start(cfg)
    for rd, cb in enumerate(prefix, 1):
        a, b, _, _ = gm.step(a, b, k[(rd - 1) % len(k)], cb, cfg)
    return a, b, len(prefix)


def extract_line(can, k, sa, sb, rd, cfg):
    """沿 can 记忆表走出一条可达胜的线。返回 (我的出牌序列, 终局a, 终局b)。"""
    a, b = sa, sb
    seq = []
    while a.hp > 0 and b.hp > 0 and rd < CAP:
        rn = rd + 1
        ca = k[(rn - 1) % len(k)]
        for cb in COLORS:
            a2, b2, _, _ = gm.step(a, b, ca, cb, cfg)
            if can(a2, b2, rn) or can(a2, b2, rn, strict=False):
                seq.append(cb)
                a, b = a2, b2
                rd = rn
                break
        else:
            break
    return seq, a, b


def cls_of(sa, sb):
    """结局类别：2 严格胜 / 1 平或同亡优 / 0 负。我=坐B。"""
    if sb.hp <= 0 and sa.hp <= 0:
        return 2 if sb.hp > sa.hp else (1 if sb.hp == sa.hp else 0)
    if sb.hp <= 0:
        return 0
    if sa.hp <= 0:
        return 2
    return 1


def sim_rigid(k, cnt, j, d, prefix, cfg, cap=CAP + 20):
    """刚性反制：前 d 手出 prefix，第 r>d 手出 cnt[(j+r-1-d) % len(cnt)]。我=坐B。"""
    a = b = gm.start(cfg)
    L = len(cnt)
    rd = 0
    while a.hp > 0 and b.hp > 0 and rd < cap:
        rd += 1
        ca = k[(rd - 1) % len(k)]
        cb = prefix[rd - 1] if rd <= d else cnt[(j + rd - 1 - d) % L]
        a, b, _, _ = gm.step(a, b, ca, cb, cfg)
    return cls_of(a, b)


def wintag(c):
    return {2: "胜", 1: "平", 0: "负"}[c]


def analyze(kings, cfg):
    counters = json.load(open("counters.json"))
    heads = [k[0] for k in kings]
    distinct = len(set(heads)) == len(kings)
    clist = ", ".join(str(k) + "→" + str(counters.get(k, "?")) for k in kings)
    print("已知对手 ∈ { " + ", ".join(kings) + " }（查表克制: " + clist + "）")
    print(f"开场色: {', '.join(heads)}"
          + ("　→ 互不相同，看完第 1 手即可锁定对手" if distinct
             else "　→ 有重复，第 1 手不足以锁定"))
    print(f"可达性求解：精确到终局，回合上限 CAP={CAP}\n")

    # ── 每王：Q0 / Q1 列 / Q2 窗口 / Q3 刚性 ──
    per_king = {}
    for k in kings:
        can = make_can(k, cfg)
        t0 = time.time()
        fresh_ok = can(gm.start(cfg), gm.start(cfg), 0)
        fresh_calls = can.calls[0]
        row = {"fresh": fresh_ok, "d1": {}, "d2": 0, "d3": 0, "dmax": 0, "rigid": {}}

        # Q0 胜线示例
        line = line_end = ""
        if fresh_ok:
            seq, ea, eb = extract_line(can, k, gm.start(cfg), gm.start(cfg), 0, cfg)
            line, line_end = "".join(seq), f"{eb.hp}/{ea.hp}（{len(seq)} 回合）"

        # Q1: d=1 各盲手 x
        for x in COLORS:
            a1, b1, _ = advance(k, x, cfg)
            row["d1"][x] = can(a1, b1, 1)

        # Q2: 窗口扫描 d=0..8（前 d 手完全乱出，还有多少 prefix 可达胜）
        sweep = []
        dmax = 0
        for d in range(0, 9):
            wins = tot = 0
            for p in product(COLORS, repeat=d):
                a2, b2, rd2 = advance(k, "".join(p), cfg)
                tot += 1
                if can(a2, b2, rd2):
                    wins += 1
            sweep.append((d, wins, tot))
            if wins:
                dmax = d
            if wins == 0:
                break
        row["sweep"] = sweep
        row["dmax"] = dmax

        # Q3: 刚性查表线的延迟容限
        cnt = counters.get(k)
        if cnt:
            for d in range(0, 4):
                best = 0
                for p in product(COLORS, repeat=d):
                    for j in range(len(cnt)):
                        c = sim_rigid(k, cnt, j, d, "".join(p), cfg)
                        best = max(best, c)
                row["rigid"][d] = best
                if best < 2 and d >= 1:
                    break

        per_king[k] = row
        print("── 王 " + k + "（查表克制 " + str(cnt) + "）──")
        print("  Q0 全知从 r1 可达胜: " + ("✓" if fresh_ok else "✗")
              + "   胜线示例: " + (line or "—") + " → 终局 hp 我/对 " + (line_end or "—")
              + "   [节点 " + str(fresh_calls) + ", " + str(round(time.time() - t0, 1)) + "s]")
        d1s = "  ".join("r1出" + x + ":" + ("✓" if row["d1"][x] else "✗") for x in COLORS)
        print("  Q1 盲 r1 后仍可达胜: " + d1s)
        sw = "  ".join(f"d{d}:{w}/{t}" for d, w, t in row["sweep"])
        print("  Q2 自由窗口扫描（前 d 手乱出仍可达胜的前缀数）: " + sw)
        if cnt:
            rg = "  ".join("d" + str(d) + ":" + wintag(v) for d, v in row["rigid"].items())
            print("  Q3 刚性查表线延迟: " + rg)
        print()

    # ── Q1 汇总：是否存在覆盖全体的盲 r1 手 ──
    print("== Q1 汇总：盲 r1 出 x → 看第 1 手锁定 → 之后全灵活 ==")
    print("  " + " " * 6 + "".join(k.rjust(8) for k in kings) + "   覆盖")
    cover_all = []
    for x in COLORS:
        marks = [per_king[k]["d1"][x] for k in kings]
        cover = all(marks)
        if cover:
            cover_all.append(x)
        print("  r1出" + x.ljust(3) + "".join(("✓" if m else "✗").rjust(8) for m in marks)
              + "   " + ("← 可行" if cover else ""))
    if cover_all:
        print("\n  ✅ 存在盲 r1 手 " + "/".join(cover_all)
              + "：先知 + 第1-2回合灵活反制 = 可行")
    else:
        print("\n  ❌ 没有任何盲 r1 手能同时覆盖 " + ", ".join(kings)
              + "——先知也救不回来，反制窗口在 r1 之前就已分化")
    return per_king, cover_all


def main():
    kings = sys.argv[1:] or ["BBGG", "RRG", "GGRR"]
    for k in kings:
        k = k.strip().upper()
        assert k and all(c in "RGB" for c in k), f"序列无效: {k}"
    cfg = gm.Config()
    analyze(kings, cfg)


if __name__ == "__main__":
    main()
