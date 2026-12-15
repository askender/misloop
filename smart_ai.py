#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工具⑤ 最强智能模式 v2：韵律识别/先知候选集 → 锁定 → 可达性精确执行器。

用法:
  python3 smart_ai.py <对手固定循环序列> [--hp=20] [--start=序列] [--wake=回合数]
                      [--known=候选1,候选2,...] [--no-solve] [--fallback=d2] [-q]

v2 关键升级（known3.py 分析的落地，§34 结论已修正）:
  · 旧版对三王全败的真正原因不是"反制窗口=开局"（可达性分析证明：前 8 手乱出
    仍普遍有胜线），而是①相位安全检查误用对手历史（bug）②无执行非周期胜线的能力。
  · 锁定后使用**可达性精确执行器**：对手=确定性固定循环 → "从当前状态还能不
    能赢"可精确计算到终局（无评估函数、无搜索截断）。每回合选一个"仍可达胜"的
    落子；无可胜线时保"同亡更近"；再不行回退候选模拟机制。
  · --known 先知候选集：观察历史与某候选一致且唯一 → 立即锁定。三王开场色互异
    （B/R/G）→ r1 观察即锁定，检测延迟归零——"从第 1-2 回合就开始灵活反制"。
  · 决策核心封装为 SmartAIBot 类（CLI 与 gym 环境共用）；对非固定循环对手，
    未锁定时的兜底可选 --fallback=d2（两层保守搜索）而非呆板开局循环。

示例:
  python3 smart_ai.py BBGG --known BBGG,RRG,GGRR   # 先知+灵活反制（用户场景）
  python3 smart_ai.py BBGG                          # 纯识别（r5-6 锁定）也能赢
  python3 smart_ai.py RGG --no-solve                # 旧候选机制对照
"""
import argparse
import json

import game as gm
from game import COLORS
from known3 import make_can

CANDIDATE_POOL = ["RGG", "GGR", "BBGG", "RRGG", "GGRR", "RRG", "BBRR", "RGB"]


def detect(h):
    for L in range(1, 7):
        if len(h) < L + 2:
            continue
        c = h[:L]
        if h == (c * (len(h) // L + 2))[:len(h)]:
            return c
    return None


def matches_cycle(cyc, hist):
    """观察历史 hist 是否与循环 cyc 的重复前缀完全一致。"""
    rep = (cyc * (len(hist) // len(cyc) + 1))[:len(hist)]
    return hist == rep


def paranoid_d2(opp_side, my_side, rd, cfg, depth=2):
    """我=seat B 的 max-min 保守搜索（每层=一个同时行动回合）。
    评估 gm.eval_for 是 seat A 视角 → 我取负。确定性（并列取先者）。"""
    def val(a, b, d):
        if a.hp <= 0 or b.hp <= 0:
            if a.hp <= 0 and b.hp <= 0:
                return 0.0 if a.hp == b.hp else (gm.BIG if b.hp > a.hp else -gm.BIG)
            return gm.BIG if a.hp <= 0 else -gm.BIG
        if d == 0:
            return -gm.eval_for(a, b)
        best = None
        for cb in COLORS:                       # 我的下一手
            worst = None
            for ca in COLORS:                   # 对手的应对（取对我最坏）
                a2, b2, *_ = gm.step(a, b, ca, cb, cfg)
                u = val(a2, b2, d - 1)
                worst = u if worst is None else min(worst, u)
            best = worst if best is None else max(best, worst)
        return best

    best_c, best_v = None, None
    for cb in COLORS:
        worst = None
        for ca in COLORS:
            a2, b2, *_ = gm.step(opp_side, my_side, ca, cb, cfg)
            u = val(a2, b2, depth - 1)
            worst = u if worst is None else min(worst, u)
        if best_v is None or worst > best_v:
            best_v, best_c = worst, cb
    return best_c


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


class SmartAIBot:
    """smartAI 决策核心。**固定坐 seat B**（gm.step 的第二参数），CLI 与 gym 环境共用。

    记忆: h_opp（对手出牌历史）→ 锁定（先知候选集 / 韵律检测）→ 执行器。
    每次 act() 不知道对手本轮出什么（同时行动），回合结束后 observe() 喂入实际出牌。"""

    def __init__(self, cfg, known=(), start="RGG", solve=True, fallback="cycle",
                 wake=1, verbose=False):
        self.cfg = cfg
        self.known = tuple(known)
        self.start = start
        self.solve = solve
        self.fallback = fallback            # "cycle": 开局循环 | "d2": 两层保守搜索
        self.wake = wake
        self.verbose = verbose
        try:
            with open("counters.json") as f:
                self.counters = json.load(f)
        except FileNotFoundError:
            self.counters = {}
        self.reset()

    def reset(self):
        self.h_opp = ""
        self.my_hist = ""
        self.locked = None
        self.cur_cand = None
        self.cand_ph = 0
        self.solvers = {}                   # 锁定序列 → 可达性求解器（memo 跨回合复用）
        self.sims_used = 0

    @property
    def solve_nodes(self):
        return sum(s.calls[0] for s in self.solvers.values())

    def observe(self, opp_move, rd):
        """回合 rd 结束后：喂入对手刚出的实际牌，做偏离解锁与锁定。"""
        self.h_opp += opp_move
        if self.locked and opp_move != self.locked[(rd - 1) % len(self.locked)]:
            if self.verbose:
                print(f"  ⚠ r{rd}: 对手偏离预测（预测{self.locked[(rd - 1) % len(self.locked)]}"
                      f" 实际{opp_move}）——对手也在应变，解锁回退")
            self.locked = None
            self.cur_cand = None
        elif not self.locked:
            if self.known:
                cons = [h for h in self.known if matches_cycle(h, self.h_opp)]
                if len(cons) == 1:
                    self.locked = cons[0]
                    if self.verbose:
                        print(f"  🎯 r{rd}: 先知锁定 = {self.locked}（候选集 {len(self.known)} 个，"
                              f"{rd} 手观察后唯一一致）")
            else:
                c = detect(self.h_opp)
                if c:
                    self.locked = c
                    if self.verbose:
                        print(f"  🎯 r{rd}: 韵律锁定 = {c}（{len(self.h_opp)} 手观察推断）"
                              f" | 表中克制者 = {self.counters.get(c, '—')}")

    def act(self, my_side, opp_side, rd):
        """我=seat B。选本轮出牌（同时行动，不见对手本轮之牌）。返回 (color, info)。"""
        exec_info = ""
        my_c = None
        if rd >= self.wake and self.locked:
            pred_o = self.locked[(rd - 1) % len(self.locked)]
            if self.solve:
                can = self.solvers.setdefault(self.locked, make_can(self.locked, self.cfg))
                for cb in ("G", "R", "B"):
                    a2, b2, _, _ = gm.step(opp_side, my_side, pred_o, cb, self.cfg)
                    if can(a2, b2, rd):
                        my_c, exec_info = cb, f"  [可达胜执行器→{cb}]"
                        break
                if my_c is None:
                    for cb in ("G", "R", "B"):
                        a2, b2, _, _ = gm.step(opp_side, my_side, pred_o, cb, self.cfg)
                        if can(a2, b2, rd, strict=False):
                            my_c, exec_info = cb, f"  [无可胜线→保同亡优→{cb}]"
                            break
            if my_c is None:
                my_c, exec_info = self._legacy_candidate(my_side, opp_side, rd)
        if my_c is None:                      # 未锁定 / wake 之前 → 兜底
            if self.fallback == "d2":
                my_c, exec_info = paranoid_d2(opp_side, my_side, rd, self.cfg), "  [兜底:d2搜索]"
            else:
                my_c = self.start[(rd - 1) % len(self.start)]
        self.my_hist += my_c
        return my_c, exec_info

    def _legacy_candidate(self, my_side, opp_side, rd):
        """旧候选机制（回退 / --no-solve）：现任（连续相位）+ 表中克制者 + 强候选池。"""
        cands = []                            # (名字, 相位)
        if self.cur_cand:
            cands.append((self.cur_cand, self.cand_ph))
        pool = ([self.counters[self.locked]] if self.locked in self.counters else []) \
            + CANDIDATE_POOL
        for cd in pool:
            if cd == self.cur_cand:
                continue
            # 安全相位：我第 rd 手不与我自己的最近两手构成三连
            ph = rd
            for off in range(len(cd)):
                m0 = cd[(rd - 1 - (rd - off)) % len(cd)]
                last2 = self.my_hist[-2:] if len(self.my_hist) >= 2 else ""
                if not (len(last2) == 2 and last2[0] == last2[1] == m0):
                    ph = rd - off
                    break
            cands.append((cd, ph))
        scored = []
        for nm, ph in cands:
            desc, m = simulate(nm, self.locked, ph, opp_side, my_side, rd - 1, self.cfg)
            self.sims_used += 1
            ocls = 2 if desc.startswith("胜") else (1 if desc.startswith("平") else 0)
            scored.append((ocls, m, nm, ph, desc))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best = scored[0]
        cur_entry = next((s for s in scored if s[2] == self.cur_cand), None)
        # 承诺机制：现任候选的结局类别不劣于最优 → 不换
        if self.cur_cand is None or cur_entry is None or cur_entry[0] < best[0]:
            if self.cur_cand is not None and self.verbose:
                print(f"  ↻ r{rd}: 切换候选 {self.cur_cand}(ph{self.cand_ph}) → "
                      f"{best[2]}(ph{best[1]})（结局类别升级）")
            self.cur_cand = best[2]
            self.cand_ph = best[1]
        my_c = self.cur_cand[(rd - 1 - self.cand_ph) % len(self.cur_cand)]
        cur_sim = next((s for s in scored if s[2] == self.cur_cand), None)
        return my_c, f"  [执行:{self.cur_cand} 预测:{cur_sim[4]} 差{cur_sim[1]:+d}]"


class SelfDualBot:
    """不读对手循环的自身双色发展 bot，固定坐 seat B。

    opening/develop: 前 develop 手按强双色循环发育（只走前缀，不重复到 develop
    之外）；之后每个决策层都只能用 colors 中的两色做 max-min 应变，对手三色全开。
    没有对手历史、韵律识别、先知候选集或可达性执行器——只利用当前公开状态。
    """

    def __init__(self, cfg, colors="GR", depth=3, opening="", develop=0):
        colors = "".join(c for c in COLORS if c in set(colors))
        if len(colors) != 2:
            raise ValueError(f"SelfDualBot 需要恰好两种颜色: {colors!r}")
        if opening and any(c not in colors for c in opening):
            raise ValueError(f"开局 {opening!r} 与双色集 {colors!r} 不一致")
        if develop and not opening:
            raise ValueError("develop>0 时必须提供 opening")
        if depth < 1 or develop < 0:
            raise ValueError("需要 depth>=1 且 develop>=0")
        self.cfg = cfg
        self.colors = colors
        self.depth = depth
        self.opening = opening
        self.develop = develop
        self.reset()

    def reset(self):
        # 价值缓存只依赖公开 Side/深度/配置，可跨局复用；限制内存而不改变决策。
        if not hasattr(self, "memo") or len(self.memo) > 1_000_000:
            self.memo = {}
        self.my_hist = ""

    def _value(self, me, opp, d):
        if me.hp <= 0 or opp.hp <= 0:
            if me.hp <= 0 and opp.hp <= 0:
                return 0.0 if me.hp == opp.hp else (gm.BIG if me.hp > opp.hp else -gm.BIG)
            return -gm.BIG if me.hp <= 0 else gm.BIG
        if d == 0:
            return gm.eval_for(me, opp)
        key = (me, opp, d)
        v = self.memo.get(key)
        if v is None:
            v = max(min(self._value(*gm.step(me, opp, cx, cy, self.cfg)[:2], d - 1)
                        for cy in COLORS)
                    for cx in self.colors)
            self.memo[key] = v
        return v

    def act(self, my_side, opp_side, rd):
        if self.opening and rd <= self.develop:
            cb = self.opening[(rd - 1) % len(self.opening)]
            info = f"  [自身发育:{self.opening} {rd}/{self.develop}]"
        else:
            best_c, best_v = None, None
            for cb in self.colors:
                worst = min(self._value(*gm.step(my_side, opp_side, cb, ca, self.cfg)[:2],
                                        self.depth - 1)
                            for ca in COLORS)
                if best_v is None or worst > best_v:
                    best_c, best_v = cb, worst
            cb = best_c
            info = f"  [双色{self.colors} d{self.depth}应变→{cb}]"
        self.my_hist += cb
        return cb, info


def main():
    ap = argparse.ArgumentParser(
        description="工具⑤ 最强智能模式 v2（v3.4 规则）——韵律识别/先知候选集 + 可达性精确执行器。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("seq", help="对手固定循环序列（R/G/B 组成，如 BBGG）")
    ap.add_argument("--hp", type=int, default=20, help="双方血量")
    ap.add_argument("--start", default="RGG", help="智能接管前的开局循环（盲出手）")
    ap.add_argument("--wake", type=int, default=1, help="智能模式（识别/执行）的起始回合")
    ap.add_argument("--known", default="",
                    help="先知候选集（逗号分隔，如 BBGG,RRG,GGRR）：观察与某候选一致且唯一即锁定")
    ap.add_argument("--no-solve", action="store_true",
                    help="禁用可达性执行器，回退旧候选模拟机制（对照用）")
    ap.add_argument("--fallback", choices=["cycle", "d2"], default="cycle",
                    help="未锁定时的兜底策略")
    ap.add_argument("-q", "--quiet", action="store_true", help="不逐回合展示")
    args = ap.parse_args()

    opp_seq = parse_seq(args.seq)
    known = [parse_seq(s) for s in args.known.split(",") if s.strip()] if args.known else []
    cfg = gm.Config(hp_start=args.hp)
    bot = SmartAIBot(cfg, known=known, start=args.start, solve=not args.no_solve,
                     fallback=args.fallback, wake=args.wake, verbose=not args.quiet)

    a = b = gm.start(cfg)
    rd = 0
    known_txt = "  先知候选集={" + ",".join(known) + "}" if known else ""
    print(f"对手固定循环 = {opp_seq}（AI 凭观察/先知候选集判断）"
          f"  血量={args.hp}  规则=v3.4  开局={args.start}  醒悟轮={args.wake}"
          f"  执行器={'关' if args.no_solve else '可达性精确求解'}"
          f"  兜底={args.fallback}{known_txt}")

    while a.hp > 0 and b.hp > 0 and rd < 150:
        rd += 1
        # ── ① 双方选牌（同时行动：AI 不见对手本轮之牌）──
        ca = opp_seq[(rd - 1) % len(opp_seq)]     # 对手（坐 A）
        cb, exec_info = bot.act(b, a, rd)         # AI（坐 B）

        # ── ② 结算 ──
        aa = pre(a, ca, cfg)
        bb = pre(b, cb, cfg)
        ao, ado, ap_ = gm._outputs(aa, cfg)
        bo, bdo, bp = gm._outputs(bb, cfg)
        a, b, da, db = gm.step(a, b, ca, cb, cfg)

        # ── ③ 观察 ──
        bot.observe(ca, rd)

        if not args.quiet:
            print(f"  r{rd:<2} 对手出{ca}({ao}/{ado}{'触' if ap_ else ''}) "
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
    print(f"识别的韵律: {bot.locked or '（未锁定）'} | 真实: {opp_seq}"
          f" | 检测{'正确' if bot.locked == opp_seq else '—'}")
    print(f"我的出牌序列: {bot.my_hist or '—'}")
    print(f"可达性求解节点: {bot.solve_nodes} | 旧机制模拟次数: {bot.sims_used}")


if __name__ == "__main__":
    main()
