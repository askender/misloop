#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工具④ 固定循环 vs AI：你提供固定循环序列，AI（全色多层保守搜索）应变对战，逐回合观战。

用法:
  python3 cycle_vs_ai.py <固定循环序列> [AI深度=4] [血量=20] [固定方座位=A|B]

例:
  python3 cycle_vs_ai.py GGRR           # GGRR（坐A） vs AI（坐B）
  python3 cycle_vs_ai.py BBGG 4 30 B    # BBGG 坐 B 位，AI 坐 A 位，血量 30

规则: v3.4。AI = 全色多层保守搜索（当前规则下的最强应变形态）。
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


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    seq = parse_seq(args[0], "固定循环")
    depth = int(args[1]) if len(args) > 1 else 4
    hp = int(args[2]) if len(args) > 2 else 20
    fixed_seat = (args[3].upper() if len(args) > 3 else "A")
    if fixed_seat not in ("A", "B"):
        raise SystemExit("座位参数需为 A 或 B")
    cfg = gm.Config(hp_start=hp)
    fixed = gm.pattern(seq)
    ai = gm.minimax_policy(depth, cfg)
    fixed_at_a = (fixed_seat == "A")
    print(f"固定循环={seq}（坐{fixed_seat}位）  AI=全色保守搜索d{depth}（坐{'B' if fixed_at_a else 'A'}位）"
          f"  血量={hp}  规则=v3.4")

    a = b = gm.start(cfg)
    rd = 0
    ai_moves = []
    while a.hp > 0 and b.hp > 0 and rd < 300:
        rd += 1
        if fixed_at_a:
            ca = fixed(a, b, rd)
            cb = ai(b, a, rd)
            ai_moves.append(cb)
            aa = pre_round(a, ca, cfg)
            bb = pre_round(b, cb, cfg)
        else:
            ca = ai(a, b, rd)
            cb = fixed(b, a, rd)
            ai_moves.append(ca)
            aa = pre_round(a, ca, cfg)
            bb = pre_round(b, cb, cfg)
        ao, ado, ap = gm._outputs(aa, cfg)
        bo, bdo, bp = gm._outputs(bb, cfg)
        a, b, da, db = gm.step(a, b, ca, cb, cfg)
        na, nb = (seq, "AI") if fixed_at_a else ("AI", seq)
        print(f"  r{rd:<2} {na}出{ca}({ao}/{ado}{'触' if ap else ''}) "
              f"{nb}出{cb}({bo}/{bdo}{'触' if bp else ''})"
              f" | 伤 {na}→{nb} {da} , {nb}→{na} {db} | hp {a.hp}/{b.hp}")
        print(f"       队列 A={''.join(aa.queue)}  B={''.join(bb.queue)}"
              f"  属性 攻{a.atk}防{a.dfn}创{a.cre} / 攻{b.atk}防{b.dfn}创{b.cre}")

    # 结果（按固定循环的视角）
    f_hp = a.hp if fixed_at_a else b.hp
    ai_hp = b.hp if fixed_at_a else a.hp
    if f_hp <= 0 and ai_hp <= 0:
        res = f"平局（同亡 {f_hp}/{ai_hp}）" if f_hp == ai_hp else \
              (f"固定循环 {seq} 胜（同亡更接近 0）" if f_hp > ai_hp else "AI 胜（同亡更接近 0）")
    elif f_hp <= 0:
        res = "AI 获胜"
    elif ai_hp <= 0:
        res = f"固定循环 {seq} 获胜"
    else:
        res = "平局（回合耗尽）"
    print(f"\n== 终局 == {res}（共 {rd} 回合）")
    print(f"AI 的出牌序列: {''.join(ai_moves) or '—'}")


if __name__ == "__main__":
    main()
