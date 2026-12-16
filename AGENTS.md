# 方块对决（Block Duel）· 研究与开发指南

本文件供后续 agent 接续使用。**先读 `CURRENT_STATUS.md`**，不要从对话或上千行日志重新推断项目状态。

## 1. 文档阅读顺序

1. `CURRENT_STATUS.md`：当前模型、最新结果、未提交状态、待办与常见误判。
2. `规则书.md`：面向玩家的 v3.4 规则，64 行，最可靠的自然语言入口。
3. `RULES.md`：完整设计/实验日志；当前到 §45。需要细节时按节查阅：
   - §34.1：已知固定循环的可达性反制；
   - §36–37：RL 漏洞与对抗训练；
   - §38：有限时域残局与规模；
   - §39：无限时域 SCC 求解；
   - §40：双色完整游戏算法；
   - §41–45：实战联赛与 RL v1–v4 迭代。
4. `logs/`：原始对局、审计、训练和模型验证结果。报告结论前优先核对原始 JSON。

## 2. 规则硬约束（不要误改）

当前默认玩法为 **v3.4 + 三异色叠加（add_med）**：HP20、攻击/防御初始 1、创意初始 4、属性上限 10、队列 5 格。

- 所有连击只影响当轮；红/蓝回合不设防，只有绿回合有防御。
- RR：攻击 `2*atk+1`；GG：攻击 `dfn+1`、防御 `2*dfn`。
- 三蓝：满 5 窗、恰好 3 蓝、本轮出 B 才触发，攻击为创意力；无穿透。
- **三异色（add_med，当前默认）**：最近三张恰为 R/G/B 各一（顺序不限）时，当轮攻击 = 默认攻击 + 中位数(攻,防,创)，无上限；默认攻击按当轮颜色正常结算（含三蓝）。历史 v3.4 对比用 `rgb_add_med=False` / `--rules v34`。
- 连续第三张同色：本轮完全报废（A=0、D=0、无连击），但出牌仍入队、弹出仍升级。
- **残局禁三连只是分析变体；完整游戏必须允许三连报废。**
- 同时死亡时 HP 更接近 0 者胜；完全相同才平。
- 竞技场 400 回合只是计算安全上限，耗尽记平；不能称为同亡或实际终局。

## 3. Python / RL 环境

默认 `python3` 最近切换为 3.14，**没有 stable-baselines3**。纯引擎工具可运行；加载/训练 RL 时必须使用原来的 3.12 依赖环境。

本地 uv 已缓存确切版本，无需联网：

```bash
/Users/askender/.local/bin/uv run --offline --python 3.12 \
  --with stable-baselines3==2.6.1a1 \
  --with torch==2.14.1 \
  --with gymnasium==1.0.0 \
  python <脚本和参数>
```

所有近期 RL 训练均使用 DQN、MlpPolicy 128×128、seed=1（v1–v5 150k steps；v6/v7 400k；v8 从 v7 权重微调 300k）。不要在新 Python 下随意升级依赖后继续比较历史结果。

## 4. 当前最重要的文件

| 文件 | 用途 |
|---|---|
| `game.py` | 核心引擎（默认 add_med） |
| `duel_env.py` | gymnasium 环境、脚本/历史 RL 对手池（v4–v9）+ BG/BR B优先策略 |
| `train_rl.py` | DQN 训练、微调、评估 |
| `arena.py` | 20 血双座位实战联赛（支持 --rules / exact_v8c） |
| `rl_audit.py` | 363 个 ≤5 固定循环审计 |
| `catchup.py` | 追赶实验：落后方觉醒后的双色/三色恢复率 |
| `adaptive_duel.py` | 双边自适应色集循环赛 |
| `reach_audit.py` | 363 固定循环精确可达性审计（明牌自适应能否必胜） |
| `exact_agent.py` | v8c + 固定循环识别 + `known3` 精确胜负执行器（混合代理） |
| `self_audit.py` | 双色发展与双色应变审计 |
| `smart_ai.py` | SmartAIBot、SelfDualBot、相位模拟 |
| `known3.py` | 固定循环可达性求解；支持限制我方颜色 |
| `nash.py` | 3×3 矩阵纳什；退化支撑由 LP 精确兜底 |
| `endgame.py` | **有限时域**残局求解与规模实验 |
| `infinite_endgame.py` | **无限时域**完整状态图 + SCC + 矩阵不动点 |
| `rational_full.py` | 固定双色子博弈 + 色对选择元博弈 |
| `rl_dqn_champion_v9e.zip` | v9 最终单模型（平局可接受标准）：356 胜/6 平/仅 GGRB 双负；+GGRB 精确线 0 负；对 BG/BR/v8c/v7 等 2-0 |
| `rl_dqn_champion_v9avg.zip` | 上一版单模型：361/363 双座位全胜，但输 RRGRG/BRBGG；保留对比 |
| `v9_agent.py` | v9e + known3 已知循环精确执行；明牌 363/363（726/726） |
| `rl_dqn_champion_v8c.zip` | 上一代 add_med 最强纯 RL；保留作历史对比 |
| `logs/rl_cycle_v8c_add_med.json` | v8c 363 循环审计 |
| `logs/exact_agent_audit_known.json` | 混合代理明牌 363/363 审计 |

历史 RL：`rl_dqn_smart / mix / mix_ft / league / champion / champion_v2 / champion_v3 / champion_v4`。模型是静态检查点，训练新版时不要覆盖旧文件。

## 5. 常用命令

```bash
# 全历史算法联赛（需要 RL 环境；改成 uv 命令前缀）
python arena.py --games 20 --out logs/arena20_with_champion_v4.json

# 363 固定循环审计
python rl_audit.py --models rl_dqn_champion_v4 --games 20

# 训练 v4 所用的池（已训练完成，不要无理由重跑）
python train_rl.py --steps 150000 --opponent champion_v4 \
  --out rl_dqn_champion_v4 --games 20 --seed 1

# 无限时域残局示例
python3 infinite_endgame.py solve \
  --a 3,10,10,10,GBR --b 2,10,10,10,RBG

# 求解器自检
python3 infinite_endgame.py selftest
python3 rational_full.py selftest
python3 endgame.py selftest
```

## 6. 实验与报告纪律

- **双座位验证**，注意 judge 的座位和 HP 方向；历史发生过座位判反与伤害标签交换。
- 确定性配对双座位各 1 局即可；含随机 RL 的配对每座 20 局，关键结论再用 100 局和第二种子复核。
- 联赛评分是每个对手配对等权，胜 1/平 0.5；**联赛第一不等于头对头无敌**。
- “采样零胜”是特定 ε/种子下的审计指标，不等于证明绝对克制；100 局低胜率也要报告。
- 不把固定循环泛化等同于任意长循环/自由应变泛化。
- 不把有限深度 max-min、SelfDualBot 或 DQN 称为博弈论理性基线。
- `endgame.py` 的“剩余回合”只属于有限时域变体；无限版本不将该维度放入状态。
- 无限求解只有**完整图 + SCC/不动点收敛**才输出；资源中止或不收敛必须说“未解”。
- `SelfDualBot` 跨局缓存只改变性能，回归确认不改变决策。
- `nash.py` 旧退化支撑 bug 已用 LP 修复；旧 §8 精确比例需重跑，不要引用为最终值。
- smartAI 旧候选模拟当前回合 off-by-one 已修；修改模拟时检查 `rd0=rd-1`。
- 提交 git 只在用户明确要求时执行。**当前大量最新成果尚未提交，见 `CURRENT_STATUS.md`。**

## 7. 接续时的默认下一步

1. 先读 `CURRENT_STATUS.md` 的“待办/边界”。
2. 不重复训练 v1–v4；模型和原始结果均在仓库工作区。
3. 若用户要求下一版 RL，保留历史检查点并新增当前真实克星，不要误把已修复序列当成新漏洞。
4. 若用户要求提交，先检查 `git status`、运行最小回归，再把代码、模型、文档和对应 logs 一起提交。
