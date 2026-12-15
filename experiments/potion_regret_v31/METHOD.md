# 如何核对药水遗憾估计

## 本轮要回答的问题

给定同一个战斗开局，如果只改变某一瓶药的使用许可，预计能获得多少收益？选择全留药要承担多少遗憾？增加推演次数能否降低这些估计的误差？评估以故障机器人 A10 的受控首战及最多一场续战为限，覆盖 2 至 4 槽。与此前 V3 一样，首战模拟按许可组合和低成本用药规则打完。基准只评估开局组合，未用整局通关率或后续动态策略的胜率替代估计精度。

## 采样与信息隔离

- 每个新起点使用 RG 前缀，训练、验证和此前测试均未使用。主动药按实际槽位联合枚举，同名分开，空槽和精灵固定为零。所有候选共享一次推演的初始可见状态和随机条件。超过步数上限则整组重采样。
- 在 8 组计划推演中，前 2 组对应旧版，前 4 组用于观察趋势，全部 8 组对应新版。推演后用同一个冻结的 [V3 价值模型](../potion_value_v3/model/model.json) 计算续战效用。各组合先对效用取平均，再取最大值。线上择时和重算同样使用新的默认预算。传入 `--worlds 2` 可以复现原预算。
- 对每个局面另外重设 4 组随机未来。每一组都将全部组合打完，实际结算掉落并让冻结的 PPO 打下一战，期间不调用待测的续战估值来预测终点。第三幕第一位 Boss 后保留当前路线的第二位 Boss。其他续战另取种子。真实参照结果只进入评分端，不参与选药。模拟器重设随机流有局限，部分新召唤怪物的行为可能仍与原局有关。
- 存活效用为 1 + 剩余 HP / 300，死亡为 0。用 4 组参照的平均值近似每个计划的期望效用。仍有抽样噪声，尤其当续战胜负偶尔翻转时。最大值运算还会放大噪声。误差不能换算为通关率差。

## 逐项指标

每个起点等权。先在起点内对组合或每对仅相差一位的方案取均方误差，再在起点间平均并开方。比较同一批起点的两个预算，分幕、房间按起点配对重抽 10,000 次。区间不含重新训练、换角色、换牌组或增加参照样本引起的波动。

| 输出字段 | 含义 |
| --- | --- |
| regret_rmse | 主指标。每个组合的遗憾为最佳平均效用减本组合平均效用，与独立参照比较 |
| hold_rmse | 全部留药这个组合的遗憾误差 |
| delta_rmse | 固定其他药时，单槽使用减保留的有符号效用差误差 |
| slot_regret_rmse | 将单槽差值分成用与不用两个非负遗憾，两个方向等权 |
| slot_agreement | 参照差非零时，是否同意使用该瓶。预测平手选择保留。先按起点计算，再平均有方向信息的起点 |
| chosen_loss | 根据估计选出的计划在参照上的平均遗憾。越小越好 |
| optimal | 所选计划在参照上最优或并列最优的起点占比 |
| paired_se | 线上计划/择时日志中的配对标准误，按同一随机未来内的差值计算，仅反映模拟采样波动。单个未来时为 null。候选由同一批推演选出，该量不是选择校正后的置信区间，不能覆盖模型偏差 |

## 模型复核

[重新拟合记录](refit_comparison.json)保留了训练集 4 折按起点分组的 18 种组合。训练数据不变，尝试按折外组合遗憾 RMSE 选择正则和配对损失权重。续战已终止的分支不参与这一拟合诊断。折外 RMSE 从 0.2437 降至 0.2399，但在原验证集上从 0.1931 升至 0.2190。新种子基准沿用原模型，不启用这组候选权重。

## 复现

从仓库根目录使用 [V3 环境](../potion_value_v3/METHOD.md)。对已有数据重算指标无需启动模拟器。输出路径应为新目录。

~~~powershell
$exp = 'experiments/potion_regret_v31'
python tools/potion_regret_report.py --data "$exp/benchmark.jsonl.gz" --out out/rg-report
python tools/potion_fit_regret.py --out out/rg-refit

# 下面的命令需要设置 STS2SIM_DLL 和 POTION_CKPT
python tools/potion_regret_collect.py --ckpt $env:POTION_CKPT --out out/rg-data --rounds 8 --workers 4 --draws 8 --references 4
python tools/potion_regret_report.py --data out/rg-data/pilot.jsonl.gz --out out/rg-replay
python tools/potion_play_v3.py --ckpt $env:POTION_CKPT --seed RGDEMO --belt --potions BLOCK_POTION - FAIRY_IN_A_BOTTLE FIRE_POTION
$env:POTION_SIM_TEST='1'
python -m unittest discover -s tools -p 'test_potion*.py'
~~~

[四槽实例](example.json)中第 3 槽（从 0 开始）的火焰药水估计收益差为 −0.00864，配对标准误为 0.00931。第 0 槽格挡药的差为 −0.02781，标准误为 0.00904。两个判断都倾向留药，前者的信号更弱。
