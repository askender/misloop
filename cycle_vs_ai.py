#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工具④ 固定循环 vs AI：你提供固定循环序列，AI（多层保守搜索）应变对战。

规则: v3.4（cre=4 + 上限10 + 双绿反击=dfn+1 + 双红=2×atk+1 + 三连报废 + 绿限定防御 + 三蓝收紧）

AI 决策原则——**只在必要时才随机**：
  1. 存在唯一最优动作 → 确定性出牌（不随机）；
  2. 多个动作价值完全并列 → 在并列者中随机（零成本的不确定性）；
  3. 已锁定必胜（视野内强制取胜）→ 在"保持必胜"的动作中随机（防被读出获胜线）；
  4. 已锁定必败 → 自由随机（无损探索，也许对手失误）。

例:
  python3 cycle_vs_ai.py BBGG                # 挑战全场王 BBGG
  python3 cycle_vs_ai.py GGRR -d 5           # AI 5 层搜索
  python3 cycle_vs_ai.py RGG -n 8 --seed 3   # 打 8 局（并列/已定局处 AI 会随机变化）
"""
import argparse
import json
import random
import sys

import game as gm

COLORS = ("R", "G", "B")


def parse_seq(s):
    s = s.strip().upper()
    if not s or len(s) > 20 or any(ch not in COLORS for ch in s):
        raise SystemExit(f"序列无效：{s!r}（需为 R/G/B 组成的 1~20 长度字符串）")
    return s


def main():
    ap = argparse.ArgumentParser(
        description="工具④ 固定循环 vs AI（v3.4 规则）——你提供固定循环序列，AI 多层保守搜索应变。",
        epilog="AI 决策原则：只在必要时随机（动作并列 / 已锁定必胜或必败），其余确定性最优。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("seq", help="固定循环序列（R/G/B 组成，如 BBGG）")
    ap.add_argument("-d", "--depth", type=int, default=4, help="AI 搜索深度")
    ap.add_argument("--hp", type=int, default=20, help="双方血量")
    ap.add_argument("-n", "--games", type=int, default=1, help="对战场次")
    ap.add_argument("-s", "--seat", choices=["A", "B"], default="A",
                    help="固定循环的座位（AI 坐另一侧）")
    ap.add_argument("--seed", type=int, default=None, help="随机种子（可复现）")
    ap.add_argument("-q", "--quiet", action="store_true", help="只显示结果，不逐回合展示")
    ap.add_argument("--exploit", action="store_true",
                    help="AI 查表模式：读取克制序列表（counters.json），对任意 ≤5 固定循环执行双座 2-0 必胜克制")
    args = ap.parse_args()

    seq = parse_seq(args.seq)
    rng = random.Random(args.seed)

    counters = None
    if args.exploit:
        try:
            with open("counters.json") as f:
                counters = json.load(f)
        except FileNotFoundError:
            raise SystemExit("未找到 counters.json——先用生成脚本构建，或去掉 --exploit 用搜索模式")
        if seq not in counters:
            raise SystemExit(f"{seq} 不在克制表中（表覆盖 ≤5 周期套路）——请用 ≤5 的序列")

    cfg = gm.Config(hp_start=args.hp)
    fixed = gm.pattern(seq)
    fixed_at_a = (args.seat == "A")
    ai_at_a = not fixed_at_a
    ai_tag = ("AI(查表克制)" if args.exploit else
              f"AI(d{args.depth}{',±' + str(args.tol) if args.tol else ''}{',ε' + str(args.eps) if args.eps else ''})")
    print(f"固定循环={seq}（坐{args.seat}位）  {ai_tag}（坐{'B' if fixed_at_a else 'A'}位）  血量={args.hp}  规则=v3.4")

    memo = {}

    def val(sa, sb, rd, d):
        """AI 视角的 max-min 价值（AI 取 max，对手取 min）。"""
        if sa.hp <= 0 or sb.hp <= 0:
            ai_hp, opp_hp = (sa.hp, sb.hp) if ai_at_a else (sb.hp, sa.hp)
            if ai_hp <= 0 and opp_hp <= 0:
                return 0.0 if ai_hp == opp_hp else (gm.BIG if ai_hp > opp_hp else -gm.BIG)
            return gm.BIG if opp_hp <= 0 else -gm.BIG
        if d == 0:
            e = gm.eval_for(sa, sb)
            return e if ai_at_a else -e
        key = (sa, sb, rd, d)
        v = memo.get(key)
        if v is None:
            best = None
            for ca_ai in COLORS:
                worst = None
                for cb_op in COLORS:
                    if ai_at_a:
                        sa2, sb2, *_ = gm.step(sa, sb, ca_ai, cb_op, cfg)
                    else:
                        sa2, sb2, *_ = gm.step(sa, sb, cb_op, ca_ai, cfg)
                    u = val(sa2, sb2, rd + 1, d - 1)
                    worst = u if worst is None else min(worst, u)
                best = worst if best is None else max(best, worst)
            memo[key] = best
            v = best
        return v

    def ai_move(sa, sb, rd):
        """AI 的一手：查表模式执行克制序列；否则原则化 max-min 搜索。"""
        if counters is not None:
            cs = counters[seq]
            return cs[(rd - 1) % len(cs)]
        vals = {}
        for cx in COLORS:
            worst = None
            for cy in COLORS:
                if ai_at_a:
                    sa2, sb2, *_ = gm.step(sa, sb, cx, cy, cfg)
                else:
                    sa2, sb2, *_ = gm.step(sa, sb, cy, cx, cfg)
                u = val(sa2, sb2, rd + 1, args.depth - 1)
                worst = u if worst is None else min(worst, u)
            vals[cx] = worst
        mx = max(vals.values())
        if mx >= gm.BIG / 2:                                  # ③ 已锁定必胜
            pool = [c for c, v in vals.items() if v >= gm.BIG / 2]
        elif mx <= -gm.BIG / 2:                               # ④ 已锁定必败
            pool = list(COLORS)
        else:                                                 # ①② 常规局面
            pool = [c for c, v in vals.items() if v == mx]    # 只在精确并列时随机
        return rng.choice(pool)

    def pre(s, c):
        if len(s.queue) == 5:
            s = gm.replace(gm._upgraded(s, s.queue[0], cfg), queue=s.queue[1:])
        return gm.replace(s, queue=s.queue + (c,))

    tally = {"固定": [0, 0, 0], "AI": [0, 0, 0]}
    margins = []
    rand_moments = 0
    for g in range(1, args.games + 1):
        a = b = gm.start(cfg)
        rd = 0
        seq_ai, seq_fx = [], []
        if not args.quiet:
            print(f"\n—— 第 {g}/{args.games} 局 ——")
        while a.hp > 0 and b.hp > 0 and rd < 150:
            rd += 1
            if fixed_at_a:
                ca = fixed(a, b, rd)
                cb = ai_move(b, a, rd)
            else:
                ca = ai_move(a, b, rd)
                cb = fixed(b, a, rd)
            seq_ai.append(cb if fixed_at_a else ca)
            seq_fx.append(ca if fixed_at_a else cb)
            aa = pre(a, ca)
            bb = pre(b, cb)
            ao, ado, ap = gm._outputs(aa, cfg)
            bo, bdo, bp = gm._outputs(bb, cfg)
            a, b, da, db = gm.step(a, b, ca, cb, cfg)
            if not args.quiet:
                na, nb = (seq, ai_tag) if fixed_at_a else (ai_tag, seq)
                ma, mb = ("触" if ap else "", "触" if bp else "")
                print(f"  r{rd:<2} {na}出{ca}({ao}/{ado}{ma}) {nb}出{cb}({bo}/{bdo}{mb})"
                      f" | 伤 {da}/{db} | hp {a.hp}/{b.hp}")
                print(f"       队列 A={''.join(aa.queue)}  B={''.join(bb.queue)}")
        f_hp = a.hp if fixed_at_a else b.hp
        ai_hp = b.hp if fixed_at_a else a.hp
        if f_hp <= 0 and ai_hp <= 0:
            res = f"平局（同亡 {f_hp}/{ai_hp}）" if f_hp == ai_hp else \
                  (f"固定循环 {seq} 胜（同亡更接近 0）" if f_hp > ai_hp else "AI 胜（同亡更接近 0）")
        elif f_hp <= 0:
            res = "AI 胜"
        elif ai_hp <= 0:
            res = f"固定循环 {seq} 胜"
        else:
            res = "平局（回合耗尽）"
        if "AI 胜" in res:
            tally["AI"][0] += 1; tally["固定"][2] += 1
        elif "固定循环" in res:
            tally["固定"][0] += 1; tally["AI"][2] += 1
        else:
            tally["固定"][1] += 1; tally["AI"][1] += 1
        margins.append(ai_hp - f_hp)
        if not args.quiet:
            print(f"  ★ 第 {g} 局: {res}（{rd} 回合）| AI 出牌: {''.join(seq_ai)}")

    print(f"\n== 总计 {args.games} 局 ==")
    print(f"  固定循环 {seq}: {tally['固定'][0]}胜 {tally['固定'][1]}平 {tally['固定'][2]}负")
    print(f"  {ai_tag}: {tally['AI'][0]}胜 {tally['AI'][1]}平 {tally['AI'][2]}负")
    if margins:
        print(f"  终局 HP 差（AI − 固定）: min {min(margins):+d} / max {max(margins):+d}")


if __name__ == "__main__":
    main()
