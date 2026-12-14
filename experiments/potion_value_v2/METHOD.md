# 动态药水价值模型的训练与复现

[实验结果](README.md) · [模型参数](model/model.json) · [训练记录](model/fit.json) · [单场实测](example.json) · [掉落池](pool.json)

## 实验范围

故障机器人 A10，配套 v0.111.0 模拟器、格式 19、冻结的 `student_e_v165018.pt`，整局模式贪心选动作。使用原生 `UsePotion` 候选，目标由原策略在该瓶的合法目标中选择。新流程没有卡牌 ID 映射、类比牌前向计算、混合分数或旧版省血模型。沿用 v1 的权重加载、模拟器客户端、日志读写和同槽屏蔽函数，旧实验仍可单独复现。没有更新 PPO 权重或修改默认游戏策略。

[场景入口](../../engine/Sts2SimServe/ObsPort/PotionScenes.cs)在模拟器生成的地图上，沿父节点补足历史和遭遇游标，进入指定幕和房间。路径上的其他房间没有实际游玩。[分组代码](../../tools/potion_scenes.py)给每一阶段设置两套冰雷牌组变体，初始遗物为破损核心。每个种子指定 30、45、60、75 HP 之一，基础掉率为 20%、40%、60%、80% 之一。A10 两个槽位，第二槽为空或有自动触发的瓶中精灵。满槽和持有精灵在此设计下同时出现，无法从组间比较单独识别槽位效应。

| 集合 | 每个场景每种主动药 | 每个场景 | 总局面数 |
| --- | ---: | ---: | ---: |
| [训练](train.jsonl.gz) | 8 | 64 | 576 |
| [验证](valid.jsonl.gz) | 2 | 16 | 144 |
| [测试](test.jsonl.gz) | 4 | 32 | 288 |

种子前缀分别为 PVT、PVV、PVE。同一种子各分支永远在同一集合。第一战的主动药为格挡、火焰、爆炸安瓿、能量、迅捷、力量、集中、敏捷各一种。每个场景每种药的测试量只有 4，不能据此判断某一瓶的最优策略。

## 干预与训练

1. 每场最多干预一次。通常从首个合法时点开始。格挡药水等到原策略准备结束回合，能量药水等到剩余能量不超过 1 或准备结束回合。两者最晚在第二回合开始判断。如果原模型更早决定喝药，则直接在该步判断。
2. 保存状态后，U 立即喝，D 本步暂缓且下一步起解禁，B 整场保留。三个分支都交由同一个冻结策略续打。B 不移除药水，瓶中精灵自动触发不受干预。如果 D 后续没有喝药，B 复用完全相同的结算。
3. 战斗结束后，失败的资源分记 0，胜利取剩余生命加上尚在的精灵每瓶 22 HP。22 是 75 最大生命乘 30% 后取整的近似估值。训练两个回归目标 `U − B` 和 `D − B`。目标不含当前主动药的残值，以免循环计价。
4. [模型](../../python/sts2rl/potion_dynamic.py)用一套双输出岭回归在九组间共享数据。110 维输入包括截距、血量、满槽、第二 Boss 标志、具体幕与房间组合、药水种类及交互项。每个输出有 110 个权重。用[训练脚本](../../tools/potion_fit_v2.py)在验证集比较六个正则强度，选 RMSE 最低的 32，截距不正则化。输入不含种子、实际敌人未来动作、抽牌顺序、结算或实际掉落。预测下一场使用该瓶的额外价值时取两个条件均值和零的最大值，上限 75 HP。它估计一次后续战斗中的可用价值。
5. 对每个测试局面单独生成两个重采样未来，编号为 `1000003 × (步数 + 1) + 0,1`。每个未来内三支共享起点。当前公开状态必须与存档一致。两个未来使用同一套编号，可能产生相同结果。用于正式结算的原始未来独立保存，决策函数只接收场景、当前动作和推演结果。三种带筛选的策略先比模拟胜场数，平手再比胜场资源分之和。U 必须严格胜过 D 和 B，否则只暂缓一步。B 始终只作比较。

## 补药与跨战结算

定义下一战的库存价值为每瓶预测价值的和。胜利后获得一份普通药水奖励的概率为基础值，精英战再加 12.5 个百分点，结果限制在 0 到 1。第三幕两场 Boss 均无常规奖励。按[模拟器掉率](https://github.com/iRyougi/sts2-sim/blob/f65056f92e670daee99a1d60f37d507f4ba7563f/src/Sts2Sim.Core/Odds/PotionRewardOdds.cs)和[药水工厂](https://github.com/iRyougi/sts2-sim/blob/f65056f92e670daee99a1d60f37d507f4ba7563f/src/Sts2Sim.Core/Factories/PotionFactory.cs)的规则，普通、罕见、稀有按 65%、25%、10% 分配，再在对应稀有度中均分。模型使用模拟器提供的全解锁掉落池。八种药以外的主动药用八种类型的平均特征估计，未训练专属价格。被动精灵总是留在栏中直至自动触发。新精灵优先领，其他满槽情况只在新药估值严格更高时替换最低价的非精灵药。

设 `V(I)` 为库存价值，`R(I,j)` 为处理新药 j 后的库存，`p` 为有效掉率，`q(j)` 为药水种类的条件概率。按各分支结算血量和精灵是否还在估计价值。决策时分别计算

```text
W(I) = (1 − p) × V(I) + p × Σ q(j) × V(R(I,j))
用掉药水 b 的机会成本 = W(I) − W(I 去掉 b)
胜利时的分数 = 进入下一战时的生命 + W(I)
```

有空位且两边都能带走同一份奖励时，补药部分会相消。满槽按替换后的净变化计价。末场库存价值为零。首、二幕 Boss 获胜后按 A10 恢复缺失生命的 80% 并向下取整。每个分支得分使用该分支自己的战后血量。示例与 CSV 中的 `price` 使用相同的起始血量作对照，只用于解释价格。

[续战评测](../../tools/potion_eval_v2.py)先冻结各策略选择，再读取真实分支结果。独立种子 `R + 原种子` 调用模拟器的 `RewardsSet.GenerateFor`，在各策略间共享一次奖励抽样，失败时忽略。只处理药水奖励，不叠加期望值。普通战接同幕精英，精英接同幕 Boss，前两幕 Boss 接下一幕普通战。第三幕首个 Boss 接同局第二个 Boss，第二个 Boss 获胜即结束。除双 Boss 保留种子外，续战种子为 `N + 原种子`。所有策略共用相同战后领取规则、下一阶段预设牌组和原 PPO 续战策略。带入的是结算生命、库存和更新后的掉率，不是完整的连续爬塔存档。跳过商店、营火、卡牌奖励、遗物变化和路线选择。未模拟白兽雕像、添水等特殊遗物或战外主动喝药规则。

## 文件与校验

- 三个数据集均为 gzip JSON Lines。每行的 `case` 为实验设置，`point` 为干预前的动作前缀与候选，`actual` 为同一原始未来的 U/D/B，`probes` 只在测试中保存独立推演，`reward` 为假设获胜时的潜在奖励。不能用 `actual` 或 `reward` 选择动作。
- [逐场结算](outcomes.jsonl.gz)保存四个模式的分数、动作、补药和下一战结果。[配对表](paired.csv)的 `now` 表示立即使用，`used` 包含暂缓后仍使用，`last_hp` 计入失败为 0 和末场直接结束。[汇总](summary.json)按幕和房间分组。置信区间在幕、房间和药水三者的组合内按配对种子重抽 10,000 次。区间仅描述本次固定模型和实验条件。
- [校验和](SHA256SUMS)覆盖数据、模型与评测结果。在此目录运行 `sha256sum -c SHA256SUMS`。以下命令从仓库根目录执行，环境为 Python 3.12、NumPy 2.3.5、PyTorch 2.8.0 CPU，模拟需要 .NET 9。

### 复核发布结果和重训

```bash
EXP=experiments/potion_value_v2
python tools/potion_fit_v2.py --data "$EXP" --out out/retrained-v2
python tools/potion_report_v2.py --run "$EXP"
```

报告程序重新计算所有动作和奖励选择，并写回 `summary.json` 与 `paired.csv`。不同数值库的末位小数可能不同。

### 模拟器、在线单例与全量复现

按[模拟器准备步骤](../../zh/药水卡牌化小批次.md#复现)克隆配套的 f65056f 版本、应用补丁、构建当前研究分支的带观测模拟器并下载公开权重。只需执行到权重校验。旧版实验命令无需运行。

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BASE=out/student_e_v165018.pt
POTION_CKPT="$BASE" python tools/test_potion_v2.py -v
python tools/potion_play_v2.py --ckpt "$BASE" --full --act 2 --room elite \
  --potion BLOCK_POTION --hp 45 --odds 0.4

RUN=out/potion-v2
python tools/potion_collect_v2.py --ckpt "$BASE" --out "$RUN" --split train --repeats 8
python tools/potion_collect_v2.py --ckpt "$BASE" --out "$RUN" --split valid --repeats 2
python tools/potion_fit_v2.py --data "$RUN" --out "$RUN/model"
python tools/potion_collect_v2.py --ckpt "$BASE" --out "$RUN" --split test --repeats 4 --worlds 2
python tools/potion_eval_v2.py --ckpt "$BASE" --run "$RUN"
python tools/potion_report_v2.py --run "$RUN"
```

使用新输出目录。采集与续战默认四进程，支持 `--workers`。中途暂停可使用同一命令续跑。改动模拟器或采样代码后请另用目录。在线单例支持 `--mode baseline|fixed3|no_refill|dynamic`，第三幕第二个 Boss 使用 `--act 3 --room boss --second`。
