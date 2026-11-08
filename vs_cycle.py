#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工具② 挑战固定循环：你提供对手的固定循环序列，你作为另一方输入决策对战。

用法:
  python3 vs_cycle.py <对手序列> [血量=20]

例:
  python3 vs_cycle.py BBGG          # 挑战全场王 BBGG
  python3 vs_cycle.py GGRR 30       # 血量30 挑战 GGRR

你坐 A 位，每回合输入 R/G/B（Q 退出）。对手按你给的循环序列出牌。
规则: v3.4
"""
import sys

import game as gm

COLORS = ("R", "G", "B")


def parse_seq(s, tag):
    s = s.strip().upper()
    if not s or len(s) > 20 or any(ch not in COLORS for ch in s):
        raise SystemExit(f"序列{tag}无效：{s!r}（需为 R/G/B 组成的 1~20 长度字符串）")
    return s


def pre_round(a, ca, cfg):
    if len(a.queue) == 5:
        a = gm.replace(gm._upgraded(a, a.queue[0], cfg), queue=a.queue[1:])
    return gm.replace(a, queue=a.queue + (ca,))


def show(a, b):
    print(f"    你  : hp={a.hp:<3} 攻{a.atk} 防{a.dfn} 创{a.cre} 队列{''.join(a.queue) or '—'}")
    print(f"    对手: hp={b.hp:<3} 攻{b.atk} 防{b.dfn} 创{b.cre} 队列{''.join(b.queue) or '—'}")


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    opp_seq = parse_seq(args[0], "对手")
    hp = int(args[1]) if len(args) > 1 else 20
    cfg = gm.Config(hp_start=hp)
    opp = gm.pattern(opp_seq)
    print(f"对手固定循环 = {opp_seq}（血量 {hp}，规则 v3.4）。你坐 A 位，Q 可随时退出。")

    a = b = gm.start(cfg)
    rd = 0
    your_moves = []
    while a.hp > 0 and b.hp > 0 and rd < 300:
        rd += 1
        print(f"\n—— 第 {rd} 回合 ——")
        show(a, b)
        try:
            s = input("  你出牌 (R/G/B，Q退出): ").strip().upper()
        except EOFError:
            print("\n输入结束，比赛终止。")
            return
        if s == "Q":
            print("你选择了退出。")
            return
        if s not in COLORS:
            print("  无效输入，请输入 R/G/B")
            rd -= 1
            continue
        your_moves.append(s)
        ca = s
        cb = opp(b, a, rd)
        aa = pre_round(a, ca, cfg)
        bb = pre_round(b, cb, cfg)
        ao, ado, ap = gm._outputs(aa, cfg)
        bo, bdo, bp = gm._outputs(bb, cfg)
        a, b, da, db = gm.step(a, b, ca, cb, cfg)
        print(f"  揭晓: 你出{ca}({ao}/{ado}{'触' if ap else ''})  "
              f"对手出{cb}({bo}/{bdo}{'触' if bp else ''})"
              f" | 伤 你→对手 {da} , 对手→你 {db} | hp {a.hp}/{b.hp}")

    if a.hp <= 0 and b.hp <= 0:
        res = "平局（双方同时倒下）" if a.hp == b.hp else \
              ("你 获胜（双方倒下，你的 HP 更接近 0）" if a.hp > b.hp else "对手 获胜（同亡但对手更接近 0）")
    elif a.hp <= 0:
        res = "对手 获胜"
    elif b.hp <= 0:
        res = "你 获胜！"
    else:
        res = "平局（回合耗尽）"
    print(f"\n== 终局 == {res}（共 {rd} 回合）")
    print(f"你的出牌序列: {''.join(your_moves) or '—'}")


if __name__ == "__main__":
    main()
