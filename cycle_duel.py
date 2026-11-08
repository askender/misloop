#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工具① 双循环对决：两组固定循环序列逐回合对战，展示每回合情况与最终结果。

用法:
  python3 cycle_duel.py <序列A> <序列B> [血量=20] [局数=1]

例:
  python3 cycle_duel.py BBGG RRGG
  python3 cycle_duel.py GGRR BBRR 30 2    # 血量30、打2局（自动互换座位）

规则: v3.4（cre=4 + 上限10 + 双绿反击=dfn+1 + 双红=2×atk+1 + 三连报废 + 绿限定防御 + 三蓝收紧）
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
    """复现 step 的出牌阶段：弹出升级 + 入队，返回推牌后状态（用于展示当轮输出）。"""
    if len(a.queue) == 5:
        a = gm.replace(gm._upgraded(a, a.queue[0], cfg), queue=a.queue[1:])
    return gm.replace(a, queue=a.queue + (ca,))


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        print(__doc__)
        return
    seqA = parse_seq(args[0], "A")
    seqB = parse_seq(args[1], "B")
    hp = int(args[2]) if len(args) > 2 else 20
    games = int(args[3]) if len(args) > 3 else 1
    print(f"序列A={seqA}  序列B={seqB}  血量={hp}  局数={games}  规则=v3.4")
    cfg = gm.Config(hp_start=hp)

    tally = {seqA: [0, 0, 0], seqB: [0, 0, 0]}   # 各自 胜/平/负（按序列名计）
    for g in range(games):
        swap = (g % 2 == 1)                      # 第 2 局起互换座位
        seq_at_a = seqB if swap else seqA
        seq_at_b = seqA if swap else seqB
        pA, pB = gm.pattern(seq_at_a), gm.pattern(seq_at_b)
        a = b = gm.start(cfg)
        rd = 0
        print(f"\n—— 第 {g+1} 局：A位={seq_at_a}  B位={seq_at_b} ——")
        while a.hp > 0 and b.hp > 0 and rd < 300:
            rd += 1
            ca, cb = pA(a, b, rd), pB(b, a, rd)
            aa = pre_round(a, ca, cfg)
            bb = pre_round(b, cb, cfg)
            ao, ado, ap = gm._outputs(aa, cfg)
            bo, bdo, bp = gm._outputs(bb, cfg)
            a, b, da, db = gm.step(a, b, ca, cb, cfg)
            print(f"  r{rd:<2} A出{ca}({ao}/{ado}{'触' if ap else ''}) "
                  f"B出{cb}({bo}/{bdo}{'触' if bp else ''})"
                  f" | 伤 A→B {da} , B→A {db} | hp {a.hp}/{b.hp}")
            print(f"       队列 A={''.join(aa.queue)}  B={''.join(bb.queue)}"
                  f"  属性 攻{a.atk}防{a.dfn}创{a.cre} / 攻{b.atk}防{b.dfn}创{b.cre}")
        # 胜负（按座位 → 映射回序列名）
        if a.hp <= 0 and b.hp <= 0:
            wseat = "A" if a.hp > b.hp else ("B" if b.hp > a.hp else None)
        elif a.hp <= 0:
            wseat = "B"
        elif b.hp <= 0:
            wseat = "A"
        else:
            wseat = None
        wname = {("A", False): seqA, ("B", False): seqB,
                 ("A", True): seqB, ("B", True): seqA}.get((wseat, swap)) if wseat else None
        res = f"平局" if wseat is None else f"{wname} 获胜"
        print(f"  ★ 第 {g+1} 局结果: {res}（{rd} 回合，终局 hp {a.hp}/{b.hp}）")
        if wname:
            tally[wname][0] += 1
        for nm in (seqA, seqB):
            if nm != wname:
                pass
        # 平局两家都记平；负者记负
        for nm in (seqA, seqB):
            if wname is None:
                tally[nm][1] += 1
            elif nm != wname:
                tally[nm][2] += 1

    print("\n== 总计 ==")
    for nm in (seqA, seqB):
        w, d, l = tally[nm]
        print(f"  {nm}: {w}胜 {d}平 {l}负")


if __name__ == "__main__":
    main()
