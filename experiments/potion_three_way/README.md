# 三组用药配对评估

每个起点共享战斗、奖励和冻结的 PPO。ppo 直接选原动作。dynamic 和 cards 共用 V3.1 开局计划，8 组推演，最多重新规划两次。获授权的力量、敏捷、集中优先立即喝。其余五类在 dynamic 中使用原有贪心择时，在 cards 中每步用 PotionCards 的 85% 卡牌和 15% 原动作混合评分，与最佳普通动作竞争，可连续喝也可保留。第一阶段推演规则保持不变。首战后至多再打一场，续战统一用原 PPO。死亡计 0 HP。

| 样本 | 策略 | 首战胜 | 首战用药 | 首战平均 HP | 终点存活 | 终点平均 HP |
|---|---|---:|---:|---:|---:|---:|
| 原测试 72 局 | ppo | 66 | 65 | 31.00 | 62 | 24.47 |
| | dynamic | 66 | 51 | 30.40 | 61 | 24.42 |
| | cards | 67 | 74 | 32.08 | 60 | 24.53 |
| 组合 72 局 | ppo | 72 | 10 | 27.92 | 72 | 18.74 |
| | dynamic | 72 | 17 | 27.99 | 72 | 19.03 |
| | cards | 72 | 30 | 28.83 | 72 | 19.86 |

原测试覆盖三幕、普通战、精英、首领及 2 至 4 槽。两种反遗憾方案有 38 局进入第二类择时，32 局用药记录不同。终点存活仅 V3E00017 出现分歧，贪心存活。组合测试固定第一幕普通战、30 HP、两槽，每种单瓶和有序双瓶各一个独立种子，不能据此判断单种药优劣。

按 [V3 环境说明](../potion_value_v3/METHOD.md) 准备模拟器和权重，在仓库根目录运行以下 PowerShell 命令，输出目录须为新目录。

~~~powershell
python tools/potion_eval_v3.py --three-way --rounds 8 --workers 5 --ckpt $env:POTION_CKPT --model experiments/potion_value_v3/model/model.json --out ../work/three31
python tools/potion_eval_v3.py --three-way --matrix --rounds 1 --workers 2 --ckpt $env:POTION_CKPT --model experiments/potion_value_v3/model/model.json --out ../work/matrix31
~~~

本目录的 *_paired.csv 为逐局汇总，动作字段依次为槽位、药名、动作步、目标。*_turns.csv 通过回放核对首战结算后导出，在每条动作最前面增加回合号。槽位和动作步从 0 开始。last 为终点，未进入续战时沿用首战结果。
