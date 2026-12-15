# 方块对决 · 当前状态（compact 交接）

> 更新：2026-12-15。先读本文件，再按 `AGENTS.md` 的指南操作。

## 0. 2026-12-15 最新变更（优先阅读）

- **默认规则已切换为 add_med**（三异色：最近三张 R/G/B 各一 → 当轮攻击 = 默认攻击 + 中位数(攻,防,创)）。`game.Config.rgb_add_med=True`；历史 v3.4 用 `--rules v34` / `rgb_add_med=False`。
- **新最强模型：`rl_dqn_champion_v8c`（add_med）**：
  - add_med 联赛 **18-0**（胜 v5 / v6 / v6_med / v7 / v8 / v8b / tri_RGB4 / dual_BG3 / dual_GR4）；
  - 对 smart_full / counter_web20 / detect_change_BG3 各 **2-0**；
  - 363 审计：得分 **95.39%**，**零胜 0**，≤20% **5** 个（BG、BGBG、GGBR、BRBGB、GBGBB，均 4/20）；**全部 16 个历史靶点已清零**（15–20/20）。
- **固定循环弱点已用混合代理消除**：`exact_agent.py`（`exact_v8c`）= v8c 回退 + 循环识别 + `known3` 精确胜负执行器。
  - **明牌/已知循环：363/363 双座位全胜（726/726 局）**；
  - 未知循环自动识别（2 个周期后锁定）：360/363 双座位全胜（720/726），残余 BRBRB、BRBGB、BGBGB 三个 5 循环（识别延迟导致）；
  - 竞技场 add_med：与 v8c 同为 0.944（16-2-0），对 smart_full / counter_web20 / detect_change_BG3 均 2-0。
  - 结论：**“固定循环只能靠另一个固定循环赢”不成立**；明牌条件下自适应精确执行可全胜，未知循环下也仅剩识别延迟造成的 3 个 5 循环。
- 其他新模型：`rl_dqn_champion_v8`（add_med，96.11%，但 BGBRB 0-19）、`v8b`（零胜 0，但输 v6）、`v7`（v34 循环冠军 95.03%）。
- 新工具：`catchup.py`（追赶实验）、`adaptive_duel.py`（双边自适应）、`reach_audit.py`（363 可达性审计）、`exact_agent.py`（混合精确代理）。
- 尚未提交。

> 以下 §1–§8 为 2026-11-09 交接内容，保留作历史；最新结论以 §0 为准。

## 1. Git / 工作区状态（重要）

- 最近提交：`bee45b6`（§36–37，RL 漏洞与 28 对手扩展池）。
- **此后大量成果尚未提交**，包括 RULES.md §38–45、精确残局求解器、实战联赛、RL v1–v4 和对应 logs。
- 已修改：`RULES.md`、`duel_env.py`、`known3.py`、`nash.py`、`smart_ai.py`。
- 新文件：`AGENTS.md`、`CURRENT_STATUS.md`、`arena.py`、`endgame.py`、`infinite_endgame.py`、`rational_full.py`、`rl_dqn_champion*.zip`、大量 `logs/*`。
- 用户刚要求记录以便 compact；**没有要求本次提交**。不要擅自 commit；下次用户明确要求提交时一起检查并提交。

## 2. 当前综合最强模型：RL v4

文件：`rl_dqn_champion_v4.zip`。

训练池 `CHAMPION_V4_POOL` 共 69 份：

- v3 的全部 64 份对手；
- v3 自身检查点；
- 再加 `RRGG / GGRGR / RGGR / RRGGR`。这四个在 v3 已有，本次是**权重翻倍**，不是首次加入。

训练：DQN 128×128、150k steps、seed=1、1,050s。默认 Python 依赖曾切换，已用本地 uv 恢复原 SB3 2.6.1a1 / torch 2.14.1 / gymnasium 1.0.0。

### v4 已验证结果

- 对 **GR d4、BG d3：双座位 2-0**。
- 双杀 v3/v2/v1 等多数历史模型，但**旧 `rl_league` 仍 2-0 击败 v4**，两局均为旧 RL 1 HP、v4 −8，非判定侥幸。
- 指定四序列 100 局：RRGG 90胜1平9负、GGRGR 96胜4负、RGGR 87胜13负、RRGGR 91胜3平6负。
- v3 的 BRBRB 已修复为 75胜2平23负。

### 固定循环指标（目前最佳平均分）

| 指标 | v3 | v4 |
|---|---:|---:|
| 363 循环平均得分率 | 90.39% | **92.44%** |
| 采样零胜循环 | 1（BRBRB） | **1（RBRBB）** |
| 胜率≤20%循环 | 11 | 11 |
| 胜率≤50%循环 | 25 | **15** |
| 贪心落败循环 | 14 | **11** |

100 局残余漏洞：RBRBB 10胜4平86负、GRRGR 15胜、BRRGR 11胜。**v4 并非无循环克星。**

### 完整历史联赛（两轮均第一）

| 算法 | 种子1评分 | 种子2评分 |
|---|---:|---:|
| **rl_champion_v4** | **0.860** | **0.858** |
| rl_champion_v3 | 0.794 | 0.803 |
| rl_champion_v3_eps | 0.722 | 0.758 |
| rl_champion_v4_eps | 0.703 | 0.772 |
| rl_league | 0.694 | 0.685 |
| rl_champion_v2 | 0.669 | 0.682 |

原始结果：`logs/arena20_with_champion_v4.json`、`arena20_with_champion_v4_seed2.json`；审计：`logs/rl_cycle_champion_v4_audit.json`、`rl_cycle_champion_v4_confirm.json`。

## 3. RL 迭代简表

| 模型 | 池 | 关键内容 | 363平均得分率/结果 |
|---|---|---|---|
| `rl_dqn_league` | `LEAGUE_POOL` 28份 | 9原对手+固定/双色克星 | 90.9%；仍能头对头击败 v4 |
| `rl_dqn_champion` (v1) | `CHAMPION_POOL` 46份 | GR/BG各约21.7% | 89.60%；双杀GR/BG |
| `rl_dqn_champion_v2` | `CHAMPION_V2_POOL` 50份 | +GRRRG/BGGBB/BGBBG/BRRBB | 89.97%；四旧点修复，出现RRGG等 |
| `rl_dqn_champion_v3` | `CHAMPION_V3_POOL` 64份 | +全部六个历史RL+RRGG/GGRGR/RGGR/RRGGR | 90.39%；双杀全部历史RL，BRBRB为零胜点 |
| `rl_dqn_champion_v4` | `CHAMPION_V4_POOL` 69份 | +v3检查点+四序列再加权 | **92.44%**；两轮综合第一，RBRBB为零胜点 |

关键经验：

- **池大小已在交接时按代码复核为 28 / 46 / 50 / 64 / 69**；早期对话中曾误写为 28 / 48 / 52 / 66 / 67，文档与注释均已修正，训练行为和实验结果不受影响。
- “放进训练池”不等于“学会”；提高困难对手权重才使 v1 双杀 GR/BG。
- 历史 RL 检查点自对弈（v3）提升显著。
- 每轮都出现“旧克星修复、新相位/频率变种成为新克星”，不能用有限池证明终点。
- 联赛综合第一与头对头被克长期共存。

## 4. 实战算法与联赛（`arena.py`）

已实现并验证：

- `dual_BG3` / `dual_GR4`：无对手识别双色应变；
- `detect_once_BG3`：识别后不解除；
- `detect_change_BG3`：偏离即解锁重识别；
- `counter_web20`：BBRR开局，克制表+Top20相位对齐换招；
- `smart_full`：三色d2+识别/变更+可达性执行器；
- 全部历史RL及多个ε版本。

最初8算法联赛（未加入新版RL）GR d4两轮评分均0.857第一，但被 BG d3双杀，存在：
`BG3 > GR4 > RL/smart > BG3` 非传递环。

识别统计：once锁47次不解；change锁/解锁各84次。变更检测能避免灾难，但原始 BG d3 仍双杀两个识别版——自由对手前短周期误锁可能弊大于利。`counter_web20` 可双杀 smart_full，但整体靠后。

`smart_full` vs 旧 RL 贪心的两场是**400回合耗尽平**，HP 6:15 / 15:6，不是同亡。

## 5. 精确求解器状态（不要与实战RL混淆）

### `endgame.py`：有限时域

- 状态含剩余回合；3×3矩阵纳什、精确终局、记忆化与座位对称。
- 微型库：2,080种子→232,998矩阵状态，27.9s，gzip 722KB；混合1.56%。
- 完整全组合库不可行：hp20/属性10/队列5/400回合上界约339PB。
- 真实开局r1–r6可达状态恰为9^r，无合并。

### `infinite_endgame.py`：无限时域

- 不含剩余回合；禁三连为默认可选变体，`--allow-triple`可回原规则。
- 完整状态图、终局三汇点、SCC无环反推、有环矩阵不动点；不收敛/超资源则明确未解。
- 示例 A=`3,10,10,10,GBR`，B=`2,10,10,10,RBG`：3,766状态，A值+0.2360679775，A混R38.197/G61.803，B混R61.803/G38.197。
- 独立全图迭代差3.36e-11；5,000局模拟均值+0.2388，与理论一致。

### `rational_full.py`：固定双色完整游戏

- 色对GR/GB/RB固定整局，九个子博弈+色对选择元博弈。
- **1血完整双层解已出**：纯GR为色对鞍点，GR镜像开局纯G。
- 20血三个双色镜像均超过500k状态，**20血完整精确均衡未解出**。

## 6. 已修复的重要技术问题

- `nash.py`：旧支撑枚举在退化矩阵上可能把非均衡当纯max-min；随机20,000矩阵发现49例。现由LP精确兜底，20,000/20,000价值与纳什不等式通过。旧§8比例需重跑。
- `smart_ai.py`：旧候选模拟当前回合off-by-one已修，候选模拟从`rd-1`开始。
- `known3.py make_can`：支持`actions=`限制我方颜色。
- `SelfDualBot`：价值缓存跨局复用（百万项上限），只提速，回归决策不变。
- `RLModelPolicy`：历史RL作为gym对手，已验证与竞技场同模型seat B动作一致。
- 旧§34“反制窗口=开局”已被可达性分析推翻；窗口常贯穿全局，真正瓶颈曾是执行器/相位bug。

## 7. 当前待办 / 边界

1. 不需要重跑或重训v1–v4，模型和结果均在工作区。
2. v4仍有：
   - 旧`rl_league`头对头克星；
   - `RBRBB / GRRGR / BRRGR`等固定循环弱点。
3. 若用户要求v5：默认保留全部历史检查点并加入v4及**当前真实新克星**；先确认用户是否也把旧RL自身加权，不要误将已修复序列当成新漏洞。
4. 若要证明“无循环克星”，至少重扫≤5、加长循环、独立应变best-response；不能只看训练池内战绩。
5. 20血全色精确均衡仍未解；不要把有限深度、双色限制或DQN联赛第一称为理性最优。
6. 用户若要求提交：先运行最小回归，再将代码、模型、文档和对应logs一起提交；当前未提交内容很多。

## 8. 最小验证命令

RL命令前加`AGENTS.md`中的uv前缀：

```bash
python -m py_compile duel_env.py arena.py train_rl.py smart_ai.py known3.py
python arena.py --agents dual_BG3 dual_GR4 rl_champion_v4 --games 1 \
  --out logs/handoff_smoke.json
python rl_audit.py --models rl_dqn_champion_v4 --games 20
```

纯求解器：

```bash
python3 infinite_endgame.py selftest
python3 rational_full.py selftest
python3 endgame.py selftest
```
