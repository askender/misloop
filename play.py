#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 实战工具：终端对战 + 记录 + 复盘。

用法:
  python3 play.py pvp              双人热座（输入不回显，双方出完同时揭晓）
  python3 play.py pve [easy|hard]  人 vs AI（hard 为 4 层保守搜索，每手约 1~3 秒）
  python3 play.py ave              AI vs AI 观战
  python3 play.py replay <log.json> 复盘一局记录

对局记录保存到 logs/ 目录（JSON），可用 replay 复盘。
"""
import getpass
import json
import os
import sys
import time

import game as gm
from game import COLORS, Config, start, step


def ask_color(name, hidden):
    while True:
        try:
            if hidden:
                s = getpass.getpass(f"  {name} 出牌 (R/G/B，输入不回显): ").strip().upper()
            else:
                s = input(f"  {name} 出牌 (R/G/B): ").strip().upper()
        except EOFError:
            print()
            raise SystemExit
        if s in COLORS:
            return s
        print("    无效输入，请输入 R/G/B")


def show(a, b):
    print(f"    A: hp={a.hp:<3} 攻{a.atk} 防{a.dfn} 创{a.cre} 队列{''.join(a.queue) or '—'}")
    print(f"    B: hp={b.hp:<3} 攻{b.atk} 防{b.dfn} 创{b.cre} 队列{''.join(b.queue) or '—'}")


def result_text(a, b):
    if a.hp <= 0 and b.hp <= 0:
        if a.hp > b.hp:
            return "A 胜（双方倒下，A 的 HP 更接近 0）"
        if b.hp > a.hp:
            return "B 胜（双方倒下，B 的 HP 更接近 0）"
        return "平局（双方同时倒下且 HP 相同）"
    if a.hp <= 0:
        return "B 胜"
    if b.hp <= 0:
        return "A 胜"
    return "平局（回合耗尽）"


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pvp"
    cfg = Config()
    a = b = start(cfg)
    rounds = []
    hidden_a = hidden_b = False
    name_a, name_b = "玩家A", "玩家B"

    if mode == "pvp":
        hidden_a = hidden_b = True
    elif mode == "pve":
        diff = sys.argv[2] if len(sys.argv) > 2 else "hard"
        name_a = "你"
        name_b = f"AI({diff})"
        hidden_a = True
        pa = "human"
        pb = gm.greedy_policy(cfg) if diff == "easy" else gm.minimax_policy(4, cfg)
    elif mode == "ave":
        name_a, name_b = "AI(hard)", "AI(greedy)"
        pa, pb = gm.minimax_policy(4, cfg), gm.greedy_policy(cfg)
    elif mode == "replay":
        if len(sys.argv) < 3:
            print("用法: python3 play.py replay <log.json>")
            return
        with open(sys.argv[2]) as f:
            data = json.load(f)
        print(f"复盘 {sys.argv[2]}：{data['name_a']} vs {data['name_b']}  cfg={data['config']}")
        for r in data["rounds"]:
            print(f"  r{r['rd']:>2}: A出{r['ca']} B出{r['cb']} | 伤 A→B {r['da']}, B→A {r['db']}"
                  f" | hp {r['hp_a']}/{r['hp_b']}"
                  f" | A[攻{r['atk_a']}防{r['dfn_a']}创{r['cre_a']}] B[攻{r['atk_b']}防{r['dfn_b']}创{r['cre_b']}]")
        print(f"  结果: {data['result']}")
        return
    else:
        print(__doc__)
        return

    pa = "human" if "你" == name_a or mode == "pvp" else pa
    pb = "human" if mode == "pvp" else pb
    rd = 0
    while a.hp > 0 and b.hp > 0 and rd < cfg.max_rounds:
        rd += 1
        print(f"—— 第 {rd} 回合 ——")
        show(a, b)
        ca = ask_color(name_a, hidden_a) if pa == "human" else pa(a, b, rd)
        cb = ask_color(name_b, hidden_b) if pb == "human" else pb(b, a, rd)
        a, b, da, db = step(a, b, ca, cb, cfg)
        print(f"  揭晓: A出{ca}  B出{cb}  |  伤害 A→B {da} , B→A {db}")
        show(a, b)
        rounds.append({"rd": rd, "ca": ca, "cb": cb, "da": da, "db": db,
                       "hp_a": a.hp, "hp_b": b.hp,
                       "atk_a": a.atk, "dfn_a": a.dfn, "cre_a": a.cre,
                       "atk_b": b.atk, "dfn_b": b.dfn, "cre_b": b.cre,
                       "queue_a": "".join(a.queue), "queue_b": "".join(b.queue)})

    res = result_text(a, b)
    print(f"== 终局 ==  {res}（共 {rd} 回合）")

    os.makedirs("logs", exist_ok=True)
    path = f"logs/game_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(path, "w") as f:
        json.dump({"name_a": name_a, "name_b": name_b, "config": cfg.__dict__,
                   "result": res, "rounds": rounds}, f, ensure_ascii=False, indent=1)
    print(f"记录已保存: {path}（复盘: python3 play.py replay {path}）")


if __name__ == "__main__":
    main()
