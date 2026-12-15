#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方块对决 v1.1 —— 规则模拟 + 策略探索
（v1.1：连击全部改为“仅当轮输出效果”，属性只靠弹出升级+1；恰好3蓝；新增三连同色封锁）

规则书见 RULES.md；剩余歧义点的默认选择见其 §6，均可在 Config 中切换。

运行:  python3 game.py
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace
from itertools import product

R, G, B = "R", "G", "B"
COLORS = (R, G, B)
ATTR = {R: "atk", G: "dfn", B: "cre"}
BIG = 10 ** 6
RES = {1: "胜", 2: "负", 0: "平"}


# ------------------------------------------------------------------ 规则开关
@dataclass(frozen=True)
class Config:
    attack_model: str = "color"     # color=按色行动(打绿/蓝当轮不攻击) | always=每轮都以攻击力为基础
    defense_green_only: bool = True # True=只有打绿才有防御(作者确认); False=防御常驻(旧默认)
    blue_at_least3: bool = False    # False: 恰好3个蓝(已确认); True: ≥3
    blue_need_full5: bool = True    # True: 三蓝须满5格窗口(作者确认); False: 早期按已有格数
    blue_need_current: bool = True  # v3.1-lite: 仅当本轮打出蓝色才可触发三蓝攻击（作者确认）
    blue_need_3colors: bool = False # v3.1-lite 默认关闭（全四条件版会歼灭蓝主色，见 RULES.md §19）
    upgrade_delta: int = 1          # 弹出旧色: 对应属性 +delta（属性唯一成长途径）
    clamp_damage: bool = True       # 伤害 = max(0, 对方输出攻击-己方输出防御)
    max_rounds: int = 400
    cre_start: int = 4              # v3.4: 创意力初始值（v3.3 为 3；rr_bonus 后 cre=4 为三色最均衡点）
    blue_pierce: bool = False       # v2实验: 三蓝攻击是否无视防御（穿透）
    hp_start: int = 20              # v2实验: 初始生命
    cap_atk: int = 10               # 属性上限（作者设定，一般达不到）
    cap_dfn: int = 10
    cap_cre: int = 10
    cre_upgrade_every: int = 1      # 创意力升级所需蓝色弹出数（2 = 每2个蓝弹出才+1）
    gg_bonus_k: int = 1             # v3: 双绿当轮攻击 = 防御力 + k（v2 为 0）
    gg_plus_atk: bool = False       # 方向A变体: 双绿当轮攻击 = 防御力 + 攻击力
    blue_fire_defense: bool = False # 蓝加强候选: 三蓝触发回合保留防御 = 防御力
    rgb_min_attack: bool = False    # 追赶规则: 最近三块为三异色 → 攻击 = min(攻,防,创)
    rgb_max_mode: bool = False      # 诊断对照: 三异色 → 攻击 = max(攻,防,创)
    rgb_median_mode: bool = False   # 追赶规则v2: 三异色 → 攻击 = 中位数(攻,防,创)
    rgb_add_min: bool = False       # 三异色叠加: 攻击 = 默认攻击 + min(攻,防,创)（无限制）
    rgb_add_med: bool = True        # 三异色叠加: 攻击 = 默认攻击 + 中位数(攻,防,创)（当前默认）
    blue_cooldown: int = 0          # 蓝削弱: 三蓝触发后 K 回合内不再触发（0 = 关）
    rr_bonus: int = 1               # v3.3: 双红当轮攻击 = 2×攻 + rr_bonus（v3.2 为 0）
    gg_sum_mode: bool = False       # 方向A变体: 双绿当轮攻击 = 防御力+攻击力+创意力


# ------------------------------------------------------------------ 状态
@dataclass(frozen=True)
class Side:
    hp: int
    atk: int
    dfn: int
    cre: int
    queue: tuple                    # (最旧, ..., 最新)，长度 ≤ 5
    cre_pend: int = 0               # 创意升级累积计数（cre_upgrade_every > 1 时使用）
    bcool: int = 0                  # 三蓝触发冷却剩余回合数（blue_cooldown > 0 时使用）

def start(cfg: Config | None = None) -> Side:
    c = cfg or Config()
    return Side(hp=c.hp_start, atk=1, dfn=1, cre=c.cre_start, queue=())

START = start()                     # 兼容旧脚本：创意力=2 的基线起始态


def _upgraded(s: Side, c: str, cfg: Config) -> Side:
    k = ATTR[c]
    if k == "cre" and cfg.cre_upgrade_every > 1:
        # 创意力：累积 N 个蓝色弹出才 +1（红绿不受影响）
        if s.cre >= cfg.cap_cre:
            return s
        pend = s.cre_pend + 1
        if pend < cfg.cre_upgrade_every:
            return replace(s, cre_pend=pend)
        return replace(s, cre=min(cfg.cap_cre, s.cre + cfg.upgrade_delta),
                       cre_pend=pend - cfg.cre_upgrade_every)
    cap = cfg.cap_atk if k == "atk" else (cfg.cap_dfn if k == "dfn" else cfg.cap_cre)
    v = min(cap, getattr(s, k) + cfg.upgrade_delta)
    return replace(s, **{k: v})


def _outputs(s: Side, cfg: Config):
    """打完本轮颜色后，计算 (当轮输出攻击, 当轮输出防御, 是否穿透)。不修改任何属性。"""
    q = s.queue
    c = q[-1]
    if len(q) >= 3 and q[-3] == q[-2] == q[-1]:
        # 三连同色封锁（作者确认）：本轮完全无效——无攻击、无防御、无连击
        return 0, 0, False
    pair = len(q) >= 2 and q[-2] == q[-1]
    nb = q.count(B)
    full = len(q) == 5 if cfg.blue_need_full5 else True
    blue_ok = full and (nb >= 3 if cfg.blue_at_least3 else nb == 3) \
        and "BBB" not in "".join(q)
    if cfg.blue_cooldown > 0 and s.bcool > 0:
        blue_ok = False                                     # 冷却中不可触发
    if cfg.blue_need_current and c != B:
        blue_ok = False                                     # 仅本轮为蓝才触发（作者确认）
    if cfg.blue_need_3colors and not ("R" in q and "G" in q and "B" in q):
        blue_ok = False                                     # 5窗须含三色（作者确认）
    d_out = s.dfn * 2 if (pair and c == G) else s.dfn         # 双绿: 当轮防御翻倍
    if c != G and cfg.defense_green_only:
        d_out = 0                                             # 打红/蓝当轮无防御（作者确认）
    d_out_base = d_out                                        # 三异色“替换”档下恢复默认防御

    # 先算默认攻击输出（不含三异色修正）
    pierce = False
    if pair and c == R:
        a_out = s.atk * 2 + cfg.rr_bonus                      # 双红: 当轮攻击翻倍(+红加强)
    elif pair and c == G:
        if cfg.gg_sum_mode:
            a_out = s.dfn + s.atk + s.cre                     # 三属性求和反击
        elif cfg.gg_plus_atk:
            a_out = s.dfn + s.atk                             # 防御力 + 攻击力
        else:
            a_out = s.dfn + cfg.gg_bonus_k                    # 防御力 + k
    elif blue_ok:
        a_out = s.cre                                         # 三蓝: 当轮攻击=创意力
        pierce = True
        if cfg.blue_fire_defense:
            d_out = max(d_out, s.dfn)                         # 蓝加强候选: 触发回合保留防御
    elif c == R:
        a_out = s.atk                                         # 单红: 普通攻击
    else:
        a_out = s.atk if cfg.attack_model == "always" else 0  # 单绿/单蓝: 不攻击(默认)

    # 三异色修正：最近三块恰为 R/G/B 各一张（顺序不限）。
    # 双红/双绿要求最近两张同色，结构上不可能与三异色同时触发；唯一重叠是三蓝。
    # 多开关同时开启时的优先级与旧实现一致，新增的叠加档排在最后。
    if len(q) >= 3 and len({q[-3], q[-2], q[-1]}) == 3 and \
            (cfg.rgb_min_attack or cfg.rgb_max_mode or cfg.rgb_median_mode
             or cfg.rgb_add_min or cfg.rgb_add_med):
        st3 = sorted((s.atk, s.dfn, s.cre))
        if cfg.rgb_min_attack:
            a_out = st3[0]                                    # 追赶规则: min（替换）
            pierce = False
            d_out = d_out_base
        elif cfg.rgb_max_mode:
            a_out = st3[2]                                    # 诊断对照: max（替换）
            pierce = False
            d_out = d_out_base
        elif cfg.rgb_median_mode:
            a_out = st3[1]                                    # 追赶规则v2: 中位数（替换）
            pierce = False
            d_out = d_out_base
        elif cfg.rgb_add_min:
            a_out = a_out + st3[0]                            # 叠加: 默认攻击 + min
        else:                                                 # cfg.rgb_add_med
            a_out = a_out + st3[1]                            # 叠加: 默认攻击 + 中位数
    return a_out, d_out, pierce


def step(a: Side, b: Side, ca: str, cb: str, cfg: Config):
    """一回合。返回 (新a, 新b, a造成的伤害, b造成的伤害)。"""
    if len(a.queue) == 5:                       # 先升级（第6个出现时弹出最旧 +1）
        a = replace(_upgraded(a, a.queue[0], cfg), queue=a.queue[1:])
    if len(b.queue) == 5:
        b = replace(_upgraded(b, b.queue[0], cfg), queue=b.queue[1:])
    a = replace(a, queue=a.queue + (ca,))
    b = replace(b, queue=b.queue + (cb,))
    a_out, a_def, a_pierce = _outputs(a, cfg)
    b_out, b_def, b_pierce = _outputs(b, cfg)

    def _dmg(out, pierce, d_out):
        if pierce and cfg.blue_pierce:
            return out                            # 三蓝穿透: 无视对方防御
        return max(0, out - d_out) if cfg.clamp_damage else out - d_out

    da = _dmg(a_out, a_pierce, b_def)             # a 对 b 的伤害
    db = _dmg(b_out, b_pierce, a_def)             # b 对 a 的伤害
    # 三蓝触发冷却更新：触发 → 进入冷却；否则递减
    na_cool = cfg.blue_cooldown if a_pierce else max(0, a.bcool - 1)
    nb_cool = cfg.blue_cooldown if b_pierce else max(0, b.bcool - 1)
    a = replace(a, bcool=na_cool)
    b = replace(b, bcool=nb_cool)
    return replace(a, hp=a.hp - db), replace(b, hp=b.hp - da), da, db


def play_game(pa, pb, cfg=Config(), record=False, cap=None):
    """完整对局。返回 (1=A胜 / 2=B胜 / 0=平, log)。"""
    a = b = start(cfg)
    log = []
    for rd in range(1, (cap or cfg.max_rounds) + 1):
        ca, cb = pa(a, b, rd), pb(b, a, rd)
        a, b, da, db = step(a, b, ca, cb, cfg)
        if record:
            log.append((rd, ca, cb, da, db, a, b))
        if a.hp <= 0 or b.hp <= 0:
            break
    if a.hp <= 0 or b.hp <= 0:
        if a.hp <= 0 and b.hp <= 0:
            w = 1 if a.hp > b.hp else (2 if b.hp > a.hp else 0)
        else:
            w = 2 if a.hp <= 0 else 1
    else:
        w = 0
    return w, log


def side_str(s: Side) -> str:
    return (f"hp={s.hp:<3} 攻={s.atk:<3} 防={s.dfn:<3} "
            f"创={s.cre:<3} 队列={''.join(s.queue) or '—'}")


# ------------------------------------------------------------------ 策略
def pattern(seq: str):
    """固定周期出牌。"""
    s = tuple(seq)
    return lambda my, opp, rd: s[(rd - 1) % len(s)]


def random_policy(seed=0):
    rng = random.Random(seed)
    return lambda my, opp, rd: rng.choice(COLORS)


def eval_for(a: Side, b: Side) -> float:
    """a 视角的局面评估。"""
    return (10.0 * (a.hp - b.hp)
            + (a.atk - b.dfn) - (b.atk - a.dfn)
            + 0.3 * (a.dfn - b.dfn)
            + 0.2 * (a.cre - b.cre))


def greedy_policy(cfg: Config, actions=None):
    """1 步贪心：假设对手任意应对，取最坏情况下评估最好的出牌。actions 可限制己方选择。"""
    acts = tuple(actions) if actions else COLORS

    def pol(my, opp, rd):
        best, bv = None, None
        for cx in acts:
            v = min(eval_for(*step(my, opp, cx, cy, cfg)[:2]) for cy in COLORS)
            if bv is None or v > bv:
                best, bv = cx, v
        return best
    return pol


def minimax_policy(depth=4, cfg=Config(), actions=None):
    """同时出牌的保守搜索：V(s)=max_cx min_cy V(child)，叶子用 eval_for。
    actions 可限制己方根节点的选择（用于模拟"只会两种颜色"的应变者）。"""
    acts = tuple(actions) if actions else COLORS
    memo = {}

    def value(x: Side, y: Side, d: int) -> float:     # 恒为 x 的视角
        if x.hp <= 0 or y.hp <= 0:
            if x.hp <= 0 and y.hp <= 0:
                if x.hp > y.hp:
                    return BIG
                if y.hp > x.hp:
                    return -BIG
                return 0.0
            return -BIG if x.hp <= 0 else BIG
        if d == 0:
            return eval_for(x, y)
        key = (x, y, d)
        v = memo.get(key)
        if v is None:
            v = max(min(value(*step(x, y, cx, cy, cfg)[:2], d - 1)
                        for cy in COLORS)
                    for cx in COLORS)
            memo[key] = v
        return v

    def pol(my, opp, rd):
        best, bv = None, None
        for cx in acts:
            worst = min(value(*step(my, opp, cx, cy, cfg)[:2], depth - 1)
                        for cy in COLORS)
            if bv is None or worst > bv:
                best, bv = cx, worst
        return best

    return pol


# ------------------------------------------------------------------ 对赛工具
def pair_result(name_a, pol_a, name_b, pol_b, cfg):
    """A/B 各坐一次主位。返回 (a胜, 平, b胜)。随机策略按名字特判多打几局。"""
    wa = wb = d = 0
    n = 10 if ("随机" in (name_a, name_b)) else 2
    for i in range(n):
        pa = random_policy(1000 + i) if name_a == "随机" else pol_a
        pb = random_policy(2000 + i) if name_b == "随机" else pol_b
        r, _ = play_game(pa, pb, cfg)
        wa, wb, d = (wa + 1, wb, d) if r == 1 else (wa, wb + 1, d) if r == 2 else (wa, wb, d + 1)
        pa = random_policy(3000 + i) if name_b == "随机" else pol_b
        pb = random_policy(4000 + i) if name_a == "随机" else pol_a
        r, _ = play_game(pa, pb, cfg)
        wa, wb, d = (wa, wb + 1, d) if r == 1 else (wa + 1, wb, d) if r == 2 else (wa, wb, d + 1)
    return wa, d, wb


def round_robin(pols: dict, cfg, title=""):
    rec = {n: [0, 0, 0] for n in pols}          # 胜 平 负
    names = list(pols)
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            wa, d, wb = pair_result(n1, pols[n1], n2, pols[n2], cfg)
            rec[n1][0] += wa; rec[n1][1] += d; rec[n1][2] += wb
            rec[n2][0] += wb; rec[n2][1] += d; rec[n2][2] += wa
    print(title or "循环赛")
    print(f"  {'策略':<10}{'胜':>4}{'平':>4}{'负':>4}{'净胜':>6}")
    for n in sorted(names, key=lambda x: rec[x][0] - rec[x][2], reverse=True):
        w, d2, l = rec[n]
        print(f"  {n:<10}{w:>4}{d2:>4}{l:>4}{w - l:>+6}")
    return rec


# ------------------------------------------------------------------ 实验
def demo(cfg):
    print("=" * 76)
    print("① 点名对局：蓝红节奏(A: BR) vs 红红绿(B: RRG) —— 逐回合（默认：按色行动）")
    w, log = play_game(pattern("BR"), pattern("RRG"), cfg, record=True)
    for rd, ca, cb, da, db, a, b in log:
        ao, ado, ap = _outputs(a, cfg)
        bo, bdo, bp = _outputs(b, cfg)
        print(f"  r{rd:<2} A出{ca}(攻{ao}/防{ado}{'穿' if ap else ''})"
              f" B出{cb}(攻{bo}/防{bdo}{'穿' if bp else ''})"
              f" | 伤害 A→B {da}, B→A {db} | A hp{a.hp} B hp{b.hp}"
              f" | A[攻{a.atk}防{a.dfn}创{a.cre}] B[攻{b.atk}防{b.dfn}创{b.cre}]")
    print(f"  结果: {'平局' if w == 0 else ('A(蓝红)' if w == 1 else 'B(红红绿)') + '方胜'}"
          f"，共 {len(log)} 回合")


def head_to_head(cfg):
    print("=" * 76)
    print("② 点名对局汇总（两个座位 + 两种攻击模型）")
    for model in ("color", "always"):
        c = replace(cfg, attack_model=model)
        mname = "按色行动" if model == "color" else "每轮基础攻击"
        for n1, p1, n2, p2 in (("蓝红BR", pattern("BR"), "红红绿", pattern("RRG")),):
            r1, log1 = play_game(p1, p2, c, record=True)
            r2, log2 = play_game(p2, p1, c, record=True)
            print(f"  [{mname}] 蓝红BR vs 红红绿: "
                  f"BR坐A位{RES[r1]}(用{len(log1)}回合) / "
                  f"BR坐B位{RES[{1: 2, 2: 1}.get(r2, 0)]}(用{len(log2)}回合)")


def sweep(cfg, model, max_len=4, cap=60, top=6):
    """周期策略海选：所有长度 ≤4 的周期出牌两两对战。"""
    c = replace(cfg, attack_model=model)
    mname = "按色行动" if model == "color" else "每轮基础攻击"
    print(f"  --- 攻击模型: {mname} ---")
    pats = ["".join(t) for L in range(1, max_len + 1) for t in product(COLORS, repeat=L)]
    rec = {p: [0, 0, 0] for p in pats}
    for i, p1 in enumerate(pats):
        f1 = pattern(p1)
        for p2 in pats[i + 1:]:
            f2 = pattern(p2)
            for fa, fb, na, nb in ((f1, f2, p1, p2), (f2, f1, p2, p1)):
                r, _ = play_game(fa, fb, c, cap=cap)
                if r == 1:
                    rec[na][0] += 1; rec[nb][2] += 1
                elif r == 2:
                    rec[na][2] += 1; rec[nb][0] += 1
                else:
                    rec[na][1] += 1; rec[nb][1] += 1
    order = sorted(pats, key=lambda p: (rec[p][0] - rec[p][2], rec[p][0]), reverse=True)
    print(f"  {'策略':<8}{'胜':>4}{'平':>4}{'负':>4}")
    for p in order[:top]:
        w, d2, l = rec[p]
        print(f"  {p:<8}{w:>4}{d2:>4}{l:>4}")
    for p in ("BR", "RRG"):
        rank = order.index(p) + 1
        w, d2, l = rec[p]
        print(f"  点名 '{p}': 第 {rank}/{len(pats)} 名（{w}胜 {d2}平 {l}负）")


def fixed_policies(cfg):
    return {
        "纯红": pattern("R"),
        "纯绿": pattern("G"),
        "纯蓝": pattern("B"),
        "蓝红BR": pattern("BR"),
        "红红绿": pattern("RRG"),
        "三红一绿": pattern("RRRG"),
        "红绿交替": pattern("RG"),
        "双红双绿": pattern("RRGG"),
        "蓝海无三连": pattern("BBRBB"),
        "贪心1步": greedy_policy(cfg),
        "随机": None,
    }


def minimax_section(cfg):
    print("=" * 76)
    print("⑤ 4层保守搜索智能体（默认：按色行动）")
    mm = minimax_policy(4, cfg)
    pols = fixed_policies(cfg)
    for n in ("纯红", "纯绿", "纯蓝", "蓝红BR", "红红绿", "三红一绿", "贪心1步"):
        r, log = play_game(mm, pols[n], cfg, record=True)
        r2, log2 = play_game(pols[n], mm, cfg, record=True)
        open_a = "".join(x[1] for x in log[:8])
        open_b = "".join(x[2] for x in log2[:8])
        print(f"  vs {n:<6}: A位{RES[r]} B位{RES[{1: 2, 2: 1}.get(r2, 0)]}"
              f" | 搜索的开局: {open_a} / {open_b}")
    wa, d, wb = pair_result("搜索", mm, "随机", None, cfg)
    print(f"  vs 随机(10局): {wa}胜 {d}平 {wb}负")
    r, log = play_game(mm, mm, cfg, record=True)
    mv = "".join(x[1] for x in log[:14])
    print(f"  vs 自己: {RES[r]}（共{len(log)}回合）| 前14手: {mv}{'…' if len(log) > 14 else ''}")


def main():
    cfg = Config()
    demo(cfg)
    head_to_head(cfg)
    print("=" * 76)
    print("③ 周期策略海选（长度≤4，120 个，回合上限60）")
    sweep(cfg, "color")
    sweep(cfg, "always")
    print("=" * 76)
    print("④ 固定策略 + 搜索智能体 循环赛（默认：按色行动）")
    pols = fixed_policies(cfg)
    pols["搜索4层"] = minimax_policy(4, cfg)
    round_robin(pols, cfg)
    minimax_section(cfg)


if __name__ == "__main__":
    main()
