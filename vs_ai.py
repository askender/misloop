#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工具③ 挑战最强AI：AI 使用当前规则下的最强战略（全色保守搜索），你输入决策对战。

用法:
  python3 vs_ai.py [AI深度=4] [血量=20]

例:
  python3 vs_ai.py            # AI 4 层搜索（每手约 0.1~0.3 秒）
  python3 vs_ai.py 5 30       # AI 5 层（更强更慢）、血量 30

AI 的"最强战略"= 全色（R/G/B）多层保守搜索（max-min），即 §31 中
不限制颜色集的应变者——对未知对手最稳健的形态。
你坐 A 位，每回合输入 R/G/B（Q 退出）。
"""
import sys

import game as gm

COLORS = ("R", "G", "B")


def pre_round(a, ca, cfg):
    if len(a.queue) == 5:
        a = gm.replace(gm._upgraded(a, a.queue[0], cfg), queue=a.queue[1:])
    return gm.replace(a, queue=a.queue + (ca,))


def show(a, b):
    print(f"    你 : hp={a.hp:<3} 攻{a.atk} 防{a.dfn} 创{a.cre} 队列{''.join(a.queue) or '—'}")
    print(f"    AI : hp={b.hp:<3} 攻{b.atk} 防{b.dfn} 创{b.cre} 队列{''.join(b.queue) or '—'}")


def main():
    args = sys.argv[1:]
    depth = int(args[0]) if len(args) > 0 else 4
    hp = int(args[1]) if len(args) > 1 else 20
    cfg = gm.Config(hp_start=hp)
    ai = gm.minimax_policy(depth, cfg)
    print(f"AI = 全色保守搜索（深度 {depth}，最强战略），血量 {hp}，规则 v3.4。你坐 A 位，Q 可随时退出。")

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
        print("  （AI 计算中…）")
        cb = ai(b, a, rd)
        aa = pre_round(a, ca, cfg)
        bb = pre_round(b, cb, cfg)
        ao, ado, ap = gm._outputs(aa, cfg)
        bo, bdo, bp = gm._outputs(bb, cfg)
        a, b, da, db = gm.step(a, b, ca, cb, cfg)
        print(f"  揭晓: 你出{ca}({ao}/{ado}{'触' if ap else ''})  "
              f"AI出{cb}({bo}/{bdo}{'触' if bp else ''})"
              f" | 伤 你→AI {da} , AI→你 {db} | hp {a.hp}/{b.hp}")

    if a.hp <= 0 and b.hp <= 0:
        res = "平局（双方同时倒下）" if a.hp == b.hp else \
              ("你 获胜（双方倒下，你的 HP 更接近 0）" if a.hp > b.hp else "AI 获胜（同亡但 AI 更接近 0）")
    elif a.hp <= 0:
        res = "AI 获胜"
    elif b.hp <= 0:
        res = "你 获胜！"
    else:
        res = "平局（回合耗尽）"
    print(f"\n== 终局 == {res}（共 {rd} 回合）")
    print(f"你的出牌序列: {''.join(your_moves) or '—'}")


if __name__ == "__main__":
    main()
