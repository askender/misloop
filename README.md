# 意识迷途 · 方块对决 (misloop)

同时暗牌的 3×3 颜色对决：20 点生命，双方每回合同时出 R/G/B 中的一张，
靠属性升级、连击、三蓝与三异色推进。规则 v3.4 + 三异色叠加。

- **在线试玩**：<https://misloop.askender.xyz/>
- **可玩网页（单文件，离线可用）**：`docs/意识迷途-可玩版.html`
- **规则书**：`docs/意识迷途-规则书.md`（玩家向）｜`RULES.md`（完整设计/实验日志）

## 这个仓库里有什么

| 目录 / 文件 | 内容 |
|---|---|
| `game.py` | 核心引擎（默认 add_med） |
| `duel_env.py` / `train_rl.py` / `arena.py` | gymnasium 环境、DQN 训练、实战联赛 |
| `rl_audit.py` / `reach_audit.py` / `known3.py` | 363 个 ≤5 固定循环的审计与精确求解 |
| `endgame.py` / `infinite_endgame.py` / `rational_full.py` | 有限/无限时域残局、双色子博弈、矩阵不动点 |
| `amu_*.js` / `train_amu_*.py` | αμ 矩阵搜索、策略/价值蒸馏、平衡联赛、纯原版 AlphaZero（Node + PyTorch） |
| `webai_tournament.js` / `webai_elo_report.py` | 网页 6 档 AI × 345 个循环的全循环赛与 Elo |
| `docs/` | 规则书、可玩网页、各阶段实验报告 |
| `logs/` | 审计与联赛的原始结果（大数据集不入库，脚本可复现） |

## 快速开始

```bash
# 规则书所述的对局审计（363 个固定循环）
python3 rl_audit.py --models rl_dqn_champion_v9e --games 20

# 网页 AI 与循环的 Elo（Node）
node webai_tournament.js --workers 8 --samples 3 --out logs/webai_round_robin_elo.json

# αμ 搜索 / 双头网络 / 纯原版 AlphaZero
node amu_league.js --mode ladder --net amu_dual_s14.json --brain phase4 --games 20
node amu_az.js --mode audit --net amu_az_it3.json --sims 64
```

RL 训练需要 Python 3.12 与固定版本依赖，见 `AGENTS.md` §3。

## 最近的三个结果

| 版本 | 363 循环 | 网页六档 AI |
|---|---:|---|
| 双头网络 + 相位切换（`amu_dual_s14.json`） | 348/363 | 五档 40-0、纳什 75% |
| 99 维历史特征版（`amu_h99_v1.json`） | 344/363 | 五档 40-0、纳什 78% |
| 纯原版 AlphaZero（`amu_az_it3.json`） | 331/363 | 4/6，Elo 2308（第 5/352） |

细节见 `docs/amu-单一模型-平衡联赛.md`、`docs/amu-99维历史特征.md`、`docs/amu-纯原版AlphaZero.md`。
