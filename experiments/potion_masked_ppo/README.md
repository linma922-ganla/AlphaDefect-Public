# PPO 加反遗憾槽位授权

masked_ppo 与 ppo 在同一起点重新模拟。前者沿用 V3.1 的 8 组配对推演和最多两次重新规划。首战按原始 PPO 分数在普通动作和获授权的用药动作中选择，排除丢药，所有药都可延后或不喝。每次偏离原 PPO 首选的动作都核实为未授权的用药。后续至多再打一场，统一交给原 PPO。dynamic 和 cards 沿用 [三组测试](../potion_three_way/README.md)，逐局核对了场景、掉落、原版结果和开局计划。

| 样本 | 策略 | 首战胜 | 首战耗药 | 含续战耗药 | 终点存活 | 终点平均 HP |
|---|---|---:|---:|---:|---:|---:|
| 正式 72 | ppo | 66 | 65 | 106 | 62 | 24.47 |
| | masked_ppo | 66 | 43 | 96 | 61 | 24.50 |
| | dynamic | 66 | 51 | 102 | 61 | 24.42 |
| | cards | 67 | 74 | 118 | 60 | 24.53 |
| 组合 72 | ppo | 72 | 10 | 79 | 72 | 18.74 |
| | masked_ppo | 72 | 7 | 79 | 72 | 19.17 |
| | dynamic | 72 | 17 | 84 | 72 | 19.03 |
| | cards | 72 | 30 | 95 | 72 | 19.86 |

正式组 24 局至少拦下一次 PPO 首选。V3E00007 拦下敏捷后多存活一局，V3E00016 拦下敏捷和 V3E00024 拦下第二瓶集中后各少存活一局。仅三局翻转，无法判定稳定胜率差异。组合组仅 4 局发生拦截。

逐局表的 plans 记录动作步和授权位串，blocked_step_slot 记录拦截步和槽号，masked_actions 记录实际用药的槽号、药名、步数和目标。last 是终点，没有续战时与 first 相同。死亡 HP 计零。

按 [V3 说明](../potion_value_v3/METHOD.md) 配置环境后，在仓库根目录运行，使用新输出目录。

~~~powershell
python tools/potion_eval_v3.py --masked-ppo --rounds 8 --workers 7 --ckpt $env:POTION_CKPT --model experiments/potion_value_v3/model/model.json --out ../work/masked31
python tools/potion_eval_v3.py --masked-ppo --matrix --rounds 1 --workers 7 --ckpt $env:POTION_CKPT --model experiments/potion_value_v3/model/model.json --out ../work/maskedmatrix31
~~~
