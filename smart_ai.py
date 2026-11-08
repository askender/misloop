#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工具⑤ 最强智能模式：韵律识别 → 相位一致克制模拟 → 最优执行。

用法:
  python3 smart_ai.py <对手固定循环序列> [血量=20] [--start=序列] [--wake=回合数]

设计:
  1. 前期按 --start 出牌；对手历史足够 → 识别最小周期韵律（纯观察）；
  2. 锁定后：候选（表中克制者 + 强候选池）按**与执行一致的相位**从当前状态
     精确模拟到终局，选实际 HP 差最优者执行——无评估、无截断；
  3. 承诺机制：现任候选结局类别不劣于最优 → 不换（防相位震荡）；
     换候选时自动选安全相位（首手不与最近历史构成三连）；
  4. 对手偏离预测 → 解锁回退。
"""
import argparse
import json

import game as gm
from game import COLORS

CANDIDATE_POOL = ["RGG", "GGR", "BBGG", "RRGG", "GGRR", "RRG", "BBRR", "RGB"]


def detect(h):
    for L in range(1, 7):
        if len(h) < L + 2:
            continue
        c = h[:L]
        if h == (c * (len(h) // L + 2))[:len(h)]:
            return c
    return None


def simulate(my_c, opp_c, ph_m, sa, sb, rd0, cfg, cap=150):
    """我按 my_c（相位 ph_m：第 r 轮出 my_c[(r-1-ph_m) % L]），
    对手按 opp_c（相位 0：第 r 轮出 opp_c[(r-1) % L]），
    从 (sa, sb, rd0) 精确模拟到终局。我方 = seat B。返回 (结果串, HP差)。"""
    x, y = sa, sb
    rd = rd0
    while x.hp > 0 and y.hp > 0 and rd < cap:
        rd += 1
        ca = opp_c[(rd - 1) % len(opp_c)]
        cb = my_c[(rd - 1 - ph_m) % len(my_c)]
        x, y, _, _ = gm.step(x, y, ca, cb, cfg)
    m = y.hp - x.hp
    if x.hp <= 0 and y.hp <= 0:
        tag = "胜(同亡更近)" if m > 0 else ("平(同亡同远)" if m == 0 else "负(同亡更远)")
        return f"{tag} HP{y.hp}/{x.hp}", m
    if y.hp <= 0: return (f"负 HP{y.hp}/{x.hp}", m)
    if x.hp <= 0: return (f"胜 HP{y.hp}/{x.hp}", m)
    return (f"平(耗尽) HP{y.hp}/{x.hp}", m)


def parse_seq(s):
    s = s.strip().upper()
    if not s or len(s) > 20 or any(ch not in COLORS for ch in s):
        raise SystemExit(f"序列无效：{s!r}（需为 R/G/B 组成的 1~20 长度字符串）")
    return s


def pre(s, c, cfg):
    if len(s.queue) == 5:
        s = gm.replace(gm._upgraded(s, s.queue[0], cfg), queue=s.queue[1:])
    return gm.replace(s, queue=s.queue + (c,))


def main():
    ap = argparse.ArgumentParser(
        description="工具⑤ 最强智能模式（v3.4 规则）——韵律识别 + 相位一致克制模拟 + 最优执行。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("seq", help="对手固定循环序列（R/G/B 组成，如 BBGG）")
    ap.add_argument("--hp", type=int, default=20, help="双方血量")
    ap.add_argument("--start", default="RGG", help="智能接管前的开局循环")
    ap.add_argument("--wake", type=int, default=1, help="智能模式（识别+模拟）的起始回合")
    ap.add_argument("-q", "--quiet", action="store_true", help="不逐回合展示")
    args = ap.parse_args()

    opp_seq = parse_seq(args.seq)
    cfg = gm.Config(hp_start=args.hp)
    opp = gm.pattern(opp_seq)
    try:
        with open("counters.json") as f:
            counters = json.load(f)
    except FileNotFoundError:
        counters = {}

    a = b = gm.start(cfg)
    h_opp = ""
    locked = None
    cur_cand = None
    cand_ph = 0                 # cur_cand 的相位（第 r 轮出 cur_cand[(r-1-cand_ph) % L]）
    rd = 0
    my_seq = []
    sims_used = 0

    print(f"对手固定循环 = {opp_seq}（AI 仅凭观察识别，不读此输入）  血量={args.hp}  规则=v3.4"
          f"  开局={args.start}  醒悟轮={args.wake}")

    while a.hp > 0 and b.hp > 0 and rd < 150:
        rd += 1
        # ── ① 选我的出牌 ──
        exec_info = ""
        if rd >= args.wake and locked:
            # 候选：现任（连续相位）+ 表中克制者 + 强候选池（新候选取安全相位）
            cands = []                        # (名字, 相位)
            if cur_cand:
                cands.append((cur_cand, cand_ph))
            pool = ([counters[locked]] if locked in counters else []) + CANDIDATE_POOL
            for cd in pool:
                if cd == cur_cand:
                    continue
                # 安全相位：第 rd 手不与最近历史构成三连
                ph = rd
                for off in range(len(cd)):
                    m0 = cd[(rd - 1 - (rd - off)) % len(cd)]   # = cd[off]
                    last2 = h_opp[-2:] if len(h_opp) >= 2 else ""
                    if not (len(last2) == 2 and last2[0] == last2[1] == m0):
                        ph = rd - off
                        break
                cands.append((cd, ph))
            # 模拟选优：结局类别 → HP 差
            scored = []
            for nm, ph in cands:
                desc, m = simulate(nm, locked, ph, a, b, rd, cfg)
                sims_used += 1
                ocls = 2 if desc.startswith("胜") else (1 if desc.startswith("平") else 0)
                scored.append((ocls, m, nm, ph, desc))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            best = scored[0]
            cur_entry = next((s for s in scored if s[2] == cur_cand), None)
            # 承诺机制：现任候选的结局类别不劣于最优 → 不换
            if cur_cand is None or cur_entry is None or cur_entry[0] < best[0]:
                if cur_cand is not None:
                    print(f"  ↻ r{rd}: 切换候选 {cur_cand}(ph{cand_ph}) → {best[2]}(ph{best[1]})"
                          f"（结局类别升级）")
                cur_cand = best[2]
                cand_ph = best[1]
            my_c = cur_cand[(rd - 1 - cand_ph) % len(cur_cand)]
            cur_sim = next((s for s in scored if s[2] == cur_cand), None)
            exec_info = f"  [执行:{cur_cand} 预测:{cur_sim[4]} 差{cur_sim[1]:+d}]"
        else:
            my_c = args.start[(rd - 1) % len(args.start)]

        # ── ② 出牌与结算 ──
        ca = opp_seq[(rd - 1) % len(opp_seq)]     # 对手（坐 A）
        cb = my_c                                  # 我（坐 B）
        aa = pre(a, ca, cfg)
        bb = pre(b, cb, cfg)
        ao, ado, ap = gm._outputs(aa, cfg)
        bo, bdo, bp = gm._outputs(bb, cfg)
        a, b, da, db = gm.step(a, b, ca, cb, cfg)

        # ── ③ 观察：记录 + 锁定/偏离检测 ──
        h_opp += ca
        pred = locked[(rd - 1) % len(locked)] if locked else None
        if locked and ca != pred:
            print(f"  ⚠ r{rd}: 对手偏离预测（预测{pred} 实际{ca}）——对手也在应变，解锁回退")
            locked = None
        elif not locked:
            c = detect(h_opp)
            if c:
                locked = c
                print(f"  🎯 r{rd}: 韵律锁定 = {c}（{len(h_opp)} 手观察推断；"
                      f"真实 = {opp_seq} {'✓' if c == opp_seq else '✗'}）"
                      f" | 表中克制者 = {counters.get(c, '—')}")

        if not args.quiet:
            print(f"  r{rd:<2} 对手出{ca}({ao}/{ado}{'触' if ap else ''}) "
                  f"AI出{cb}({bo}/{bdo}{'触' if bp else ''})"
                  f" | 伤 对→AI {da} , AI→对 {db} | hp {a.hp}/{b.hp}"
                  + exec_info)

    # ── 终局 ──
    my_hp = b.hp
    o_hp = a.hp
    if my_hp <= 0 and o_hp <= 0:
        res = f"平局（同亡 {my_hp}/{o_hp}）" if my_hp == o_hp else \
              ("智能AI 胜（同亡更接近 0）" if my_hp > o_hp else "对手 胜（同亡更接近 0）")
    elif my_hp <= 0:
        res = "对手 获胜"
    elif o_hp <= 0:
        res = "智能AI 获胜！"
    else:
        res = "平局（回合耗尽）"
    print(f"\n== 终局 == {res}（共 {rd} 回合）| 终局 hp 我{my_hp}/对{o_hp}")
    print(f"识别的韵律: {locked or '（未锁定）'} | 真实: {opp_seq}"
          f" | 检测{'正确' if locked == opp_seq else '—'}")
    print(f"我的出牌序列: {''.join(my_seq) or '—'}")
    print(f"模拟选优次数: {sims_used}")


if __name__ == "__main__":
    main()
