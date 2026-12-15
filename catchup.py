#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""追赶实验：落后方固定套路 N 回合后切换为双色/三色应变，测恢复率。

设定：领先方全程按固定循环 O 出牌；落后方先按固定循环 L 打 N-1 回合，第 N
回合起切换为“受限颜色集的保守 max-min 应变”（每个决策层只准用自己颜色集的
两色或三色；对手按全色最坏情况）。统计恢复胜率，用来回答“早期被克制后还能
不能翻盘”。

模式:
  conservative  保守 max-min（主指标；每层限色、对手全色）
  exploit       已知对手循环 O 的短视最优应手（启发式，不是可靠上限）

规则变体:
  default       v3.4 原规则
  add_min       三异色叠加: 攻击 = 默认攻击 + min(攻,防,创)
  add_med       三异色叠加: 攻击 = 默认攻击 + 中位数(攻,防,创)

用法:
  python3 catchup.py --rules default
  python3 catchup.py --rules add_med --depth 4
  python3 catchup.py --rules add_min --mode both --out logs/catchup_add_min.json

输出: 控制台汇总 + JSON（含逐条记录与基线复核）。
"""
import argparse
import json
import time
from pathlib import Path

import game as gm
import smart_ai as sa

# 内置对局 (领先固定循环 O, 落后方初始固定循环 L)；基线均为 O 双座位全胜。
DEFAULT_MATCHUPS = [
    ("BBRR", "RRG"), ("BBGG", "RRG"), ("BBGG", "GGRR"),
    ("RRGG", "RRG"), ("BBGG", "BRBGB"), ("BBRR", "BRBGB"),
    ("GGRR", "BBRR"), ("RRG", "GGRR"),
]
DEFAULT_WAKES = [1, 4, 6, 8]
ADAPTERS = ("GR", "BG", "BR", "RGB")

RULES = {
    "default": {"rgb_add_med": True},   # 新默认玩法：三异色叠加（中位数）
    "v34": {"rgb_add_med": False},      # 历史 v3.4 原规则
    "add_min": {"rgb_add_med": False, "rgb_add_min": True},
    "add_med": {"rgb_add_med": True},
}


def config_for(rules):
    return gm.Config(**RULES[rules])


def class_of(initial_seq, adapter):
    """same_pair = 留在原色对；other_pair = 换双色对；three_color = 转三色。"""
    if adapter == "RGB":
        return "three_color"
    return "same_pair" if set(adapter) == set(initial_seq) else "other_pair"


class Exploit:
    """已知对手固定循环时的短视最优应手（depth 层前瞻，叶子用 eval_for）。"""

    def __init__(self, opp_seq, actions, depth, cfg):
        self.opp = opp_seq
        self.acts = tuple(actions)
        self.depth = depth
        self.cfg = cfg
        self.L = len(opp_seq)

    def _val(self, my, opp, rd, d):
        if my.hp <= 0 or opp.hp <= 0:
            if my.hp <= 0 and opp.hp <= 0:
                return 0.0 if my.hp == opp.hp else (
                    gm.BIG if my.hp > opp.hp else -gm.BIG)
            return -gm.BIG if my.hp <= 0 else gm.BIG
        if d == 0:
            return gm.eval_for(my, opp)
        cy = self.opp[(rd - 1) % self.L]
        return max(self._val(*gm.step(my, opp, cx, cy, self.cfg)[:2], rd + 1, d - 1)
                   for cx in self.acts)

    def act(self, my, opp, rd):
        cy = self.opp[(rd - 1) % self.L]
        best, bv = None, None
        for cx in self.acts:
            v = self._val(*gm.step(my, opp, cx, cy, self.cfg)[:2], rd + 1, self.depth - 1)
            if bv is None or v > bv:
                best, bv = cx, v
        return best


def make_adaptive(colors, depth, cfg):
    """返回一个 (my, opp, rd) -> color 的自适应策略。"""
    if colors == "RGB":
        bot = gm.minimax_policy(depth, cfg)
        return lambda my, opp, rd: bot(my, opp, rd)
    bot = sa.SelfDualBot(cfg, colors=colors, depth=depth)
    return lambda my, opp, rd: bot.act(my, opp, rd)[0]


def make_switch(initial_seq, adapter, wake):
    """前 wake-1 回合按 initial_seq；第 wake 回合起交给 adapter。"""
    fixed = gm.pattern(initial_seq)
    return lambda my, opp, rd: fixed(my, opp, rd) if rd < wake else adapter(my, opp, rd)


def run_variant(rules, modes, matchups, wakes, depth, exploit_depth, cap):
    cfg = config_for(rules)
    records = []
    baseline = {}

    for O, L in matchups:
        # 基线：落后方不切换，验证“被克制”定义
        wins = 0
        for seat in (0, 1):
            if seat == 0:
                r, _ = gm.play_game(gm.pattern(O), gm.pattern(L), cfg, cap=cap)
                wins += int(r == 2)
            else:
                r, _ = gm.play_game(gm.pattern(L), gm.pattern(O), cfg, cap=cap)
                wins += int(r == 1)
        baseline[f"{O} vs {L}"] = wins

        for mode in modes:
            for wake in wakes:
                for S in ADAPTERS:
                    if mode == "conservative":
                        adapter = make_adaptive(S, depth, cfg)
                    else:
                        adapter = Exploit(O, S, exploit_depth, cfg).act
                    policy = make_switch(L, adapter, wake)
                    for seat in (0, 1):
                        if seat == 0:
                            r, _ = gm.play_game(gm.pattern(O), policy, cfg, cap=cap)
                            win, draw = int(r == 2), int(r == 0)
                        else:
                            r, _ = gm.play_game(policy, gm.pattern(O), cfg, cap=cap)
                            win, draw = int(r == 1), int(r == 0)
                        records.append({
                            "O": O, "L": L, "mode": mode, "wake": wake,
                            "adapter": S, "cls": class_of(L, S), "seat": seat,
                            "win": win, "draw": draw,
                        })
    return cfg, records, baseline


def agg(records, pred):
    sel = [x for x in records if pred(x)]
    n = len(sel)
    w = sum(x["win"] for x in sel)
    d = sum(x["draw"] for x in sel)
    return {"wins": w, "draws": d, "games": n,
            "win_rate": round(w / n, 3) if n else None,
            "nonloss_rate": round((w + d) / n, 3) if n else None}


def summarize(records, baseline):
    modes = sorted({x["mode"] for x in records})
    wakes = sorted({x["wake"] for x in records})
    cons = [x for x in records if x["mode"] == "conservative"]
    out = {
        "baseline_lagger_wins": baseline,
        "overall": agg(records, lambda x: True),
        "by_mode": {m: agg(records, lambda x, m=m: x["mode"] == m) for m in modes},
        "cons_overall": agg(cons, lambda x: True),
        "cons_by_kind": {
            "two_color": agg(cons, lambda x: x["adapter"] != "RGB"),
            "three_color": agg(cons, lambda x: x["adapter"] == "RGB"),
        },
        "cons_by_class": {c: agg(cons, lambda x, c=c: x["cls"] == c)
                          for c in ("same_pair", "other_pair", "three_color")},
        "cons_by_wake": {str(N): agg(cons, lambda x, N=N: x["wake"] == N) for N in wakes},
        "cons_by_matchup": {
            f"{O} vs {L}": agg(cons, lambda x, O=O, L=L: x["O"] == O and x["L"] == L)
            for O, L in {(x["O"], x["L"]) for x in cons}
        },
    }
    return out


def print_summary(res):
    print("\n== 基线复核（落后方不切换的胜局数，应为 0）==")
    for k, v in res["baseline_lagger_wins"].items():
        print(f"  {k:<26} {v}")
    print("\n== 保守应变总表（胜率 / 不败率）==")
    print(f"  {'范围':<18}{'胜率':>8}{'不败率':>9}")
    for name, x in (("全部", res["cons_overall"]),
                    ("双色调整", res["cons_by_kind"]["two_color"]),
                    ("三色调整", res["cons_by_kind"]["three_color"]),
                    ("同色对调整", res["cons_by_class"]["same_pair"]),
                    ("换色对调整", res["cons_by_class"]["other_pair"]),
                    ("三色（按类）", res["cons_by_class"]["three_color"])):
        print(f"  {name:<18}{x['win_rate']:>8.1%}{x['nonloss_rate']:>9.1%}")
    print("\n== 觉醒时机 ==")
    for N, x in res["cons_by_wake"].items():
        print(f"  N={N:<2} 胜率 {x['win_rate']:.1%} / 不败 {x['nonloss_rate']:.1%}")
    print("\n== 分对局（保守，三色与双色合并）==")
    for k, x in res["cons_by_matchup"].items():
        print(f"  {k:<22} 胜率 {x['win_rate']:.1%} / 不败 {x['nonloss_rate']:.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", choices=sorted(RULES), default="default",
                    help="规则变体")
    ap.add_argument("--mode", choices=("conservative", "exploit", "both"),
                    default="conservative", help="应变模式")
    ap.add_argument("--depth", type=int, default=4, help="保守应变深度")
    ap.add_argument("--exploit-depth", type=int, default=3, help="exploit 前瞻深度")
    ap.add_argument("--wakes", nargs="+", type=int, default=DEFAULT_WAKES,
                    help="觉醒回合列表")
    ap.add_argument("--matchups", nargs="+", default=None,
                    help="自定义对局，格式 O:L，如 BBRR:RRG；默认内置 8 局")
    ap.add_argument("--cap", type=int, default=100, help="回合安全上限（耗尽记平）")
    ap.add_argument("--out", default=None, help="JSON 输出路径")
    args = ap.parse_args()

    modes = ("conservative", "exploit") if args.mode == "both" else (args.mode,)
    if args.matchups:
        matchups = []
        for item in args.matchups:
            if ":" not in item:
                raise SystemExit(f"对局格式应为 O:L，收到 {item!r}")
            o, l = item.split(":", 1)
            matchups.append((o.upper(), l.upper()))
    else:
        matchups = DEFAULT_MATCHUPS

    t0 = time.time()
    cfg, records, baseline = run_variant(
        args.rules, modes, matchups, args.wakes, args.depth,
        args.exploit_depth, args.cap)
    res = summarize(records, baseline)
    res.update({
        "rules": args.rules,
        "modes": list(modes),
        "depth": args.depth,
        "exploit_depth": args.exploit_depth,
        "wakes": args.wakes,
        "cap": args.cap,
        "time_s": round(time.time() - t0, 1),
        "records": records,
    })

    print_summary(res)
    out = args.out or f"logs/catchup_{args.rules}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"\n已写入 {out}（{len(records)} 局，{res['time_s']}s）")


if __name__ == "__main__":
    main()
