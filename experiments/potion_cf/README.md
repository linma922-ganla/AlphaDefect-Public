# 同局用药与保留的 A10 配对训练

**这轮没有改善用药判断或整局通关率。** 新模型单独保存，原版 PPO 和 [V4](../potion_v4/README.md) 权重、默认策略都未更换。

[训练好的价值网络](fit/model.json) · [训练与留出指标](fit/metrics.json) · [整局对照](paired.json) · [配对数据及整局记录](runs.zip)

## 单瓶对照

从故障机器人 A10 的冻结 PPO 轨迹中，每幕最多取一个决策。按种子提前确定起始楼层和槽位抽样序号，取该楼层起首次能用药的战斗决策，保留全部此前动作。三个分支从同一种子、同一动作前缀出发，使用同一初始随机流。之后的动作差异可能改变随机数消耗。

- use 立即喝选定槽位的药，目标由 PPO 评分决定，此后恢复 PPO。
- hold 本战禁用和禁止丢弃该槽位的指定药，其他药水照常可用，战后解除限制。
- ppo 完全沿用原策略。若干预不会改变任何动作，直接复用已跑到终局的 PPO 记录，避免重复加权。

三个分支都以整局胜负为标签。当前战斗结束时提取 83 维非特权特征，若当场整局结束则直接用 0 或 1。每个种子在训练中等权。损失由去重状态的胜负交叉熵、两倍的配对差值均方误差与 L2 正则组成。差值目标为用药分支胜负减去保留分支胜负。同批数据另训练只用胜负交叉熵和相同正则的对照。

训练抽取 48 个 CFT 种子，44 个提供 104 个完整配对，覆盖 39 种药、210 个去重的非终局状态。CFT000006 有两个分支在第 37 层达到 6,000 步上限，两组均排除。13 对仅用药通关，9 对仅保留通关，其余 82 对同胜同败。按种子四折验证时配对模型方向正确 11/22。独立 CFX 的 16 个种子提供 41 对，覆盖 23 种药，未排除样本。4 对仅用药通关，10 对仅保留通关，其余 27 对同胜同败。

| 留出集 | 收益差 RMSE，越小越好 | 在胜负不同的 14 对中判断正确 |
|---|---:|---:|
| 配对损失 | 0.6018 | 3，另有 1 对预测平局 |
| 相同数据去掉差值损失 | 0.5883 | 5 |
| 旧 V4 | 0.5956 | 3 |
| 固定胜率 | 0.5843 | 0，全部预测平局 |

所有留出对的两侧均需网络预测。每对只观察一条共享起点的未来，单对胜负差噪声很大。同一局中多个决策的结果相关，不能作独立整局计数。旧 V4 训练状态中固定其他变量减少一瓶药，1,011 次对照有 943 次新模型给出更高胜率，旧版为 832 次。这是模型敏感性检查，不能据此认定实际喝掉一瓶就会提高胜率。

## 在线整局验证

另用 V4E000008 至 V4E000015 这 8 个种子。两轮重跑的原版轨迹汇总完全一致，两个搜索版本共用 V4 搜索逻辑，每个选项各 2 组随机未来。只换战后价值网络，整局评估没有超时或回退。测试使用仓库 Rust 整局引擎和格式 10 观测，存在与正式游戏的差异。

| 策略 | 通关 | 通关种子 | 主动用药总数 | 平均结束层 |
|---|---:|---|---:|---:|
| 原版 PPO | 1/8 | V4E000014 | 72 | 38.88 |
| 旧 V4 | 1/8 | V4E000009 | 107 | 39.38 |
| 配对训练版 | 1/8 | V4E000010 | 112 | 41.38 |

新模型在 103 次规划里选了 69 次立即用药、29 次原 PPO 和 5 次保护槽位。旧 V4 在 100 次规划里分别选了 59、37、4 次。不同策略到达的局面也不同，不能把频次当成固定状态下的因果效应。当前结果不足以支持替换原策略。

## 复现

按 [V4 说明](../potion_v4/README.md) 配置模拟器和权重。在仓库根目录用新目录运行以下 PowerShell 命令。也可将 runs.zip 解压至新的工作目录，直接使用其中的 cftrain、cftest 训练，并用 cfbase、cfnew 生成报告。训练过程不读取留出样本更新权重，本次在评估前冻结的模型与带留出报告重训的模型逐字节一致。

~~~powershell
$dir = '../work/cf-repro'
$old = 'experiments/potion_v4/fit/model.json'
python tools/potion_collect_cf.py --ckpt $env:POTION_CKPT --split train --runs 48 --workers 6 --out $dir/cftrain
python tools/potion_collect_cf.py --ckpt $env:POTION_CKPT --split test --runs 16 --workers 5 --out $dir/cftest
python tools/potion_fit_cf.py --data $dir/cftrain --out $dir/fit --test $dir/cftest --baseline $old
python tools/potion_run_v4.py --ckpt $env:POTION_CKPT --model $old --offset 8 --runs 8 --worlds 2 --workers 2 --out $dir/cfbase
python tools/potion_run_v4.py --ckpt $env:POTION_CKPT --model $dir/fit/model.json --offset 8 --runs 8 --worlds 2 --workers 4 --out $dir/cfnew
python tools/potion_report_cf.py --old $dir/cfbase --new $dir/cfnew --baseline $old --model $dir/fit/model.json --worlds 2 --out $dir/paired.json --stock-reference experiments/potion_v4/train.zip
~~~
