# V4 反事实战斗推演和 A10 整局胜率预测

**这次小规模测试没有观察到通关率提升。** 8 个相同种子各从开局走到整局终点，只有 V4E000003 改变胜负，原版通关，V4 败在第 46 层。暂时保留原 PPO 默认策略。

| 策略 | 整局通关 | 主动用药总数 | 平均结束层 |
|---|---:|---:|---:|
| 冻结 PPO | 1/8 | 75 | 38.50 |
| PPO + V4 | 0/8 | 107 | 39.38 |

[逐局记录](test) 包含所有选项的预测值、相对最佳选项的遗憾、胜出选项相对原版的配对标准误以及实际用药序列。训练和测试均为故障机器人 A10。测试种子 V4E000000 至 V4E000007 与训练种子独立，没有排除测试局。

## 方法

- 每场战斗首次能主动喝药时规划一次。保留原 PPO 分支，对当时可用的物理槽位枚举整场保留组合，其余槽位交给 PPO。另加入每个槽立刻使用一次的备选，目标按 PPO 评分选择，随后回到 PPO。没有穷举所有使用顺序。未改变局外策略。
- 独立进程重放已发生动作，为各方案配对重采样战斗及奖励随机流。校验公开局面，忽略进程计数及不可见抽牌堆内未被候选引用的顺序，保留每张牌全部公开属性。推演至战斗结束，整局结束时按真实胜负计 1 或 0，否则由网络预测剩余通关概率。选择均值最高者，原版并列最优时保留原版。
- 本次每个选项使用 2 组随机未来，命令默认 8 组。95 次规划中 67 次选择立即使用，20 次选择原 PPO，8 次选择保护部分或全部槽位，没有回退。保护计划可能没有实际改变动作。
- 使用仓库 Rust 整局模拟器，在 Windows 本机缺少原游戏程序集。Rust 使用观测格式 10，按相同二进制布局解码，后续版本字段补零。搜索分支会重洗抽牌堆，Rust 对已知置顶和置底的处理存在局限。结果仅用于验证流程，与原版游戏或此前的两战实验不可直接比较。

## 训练和风险

[训练数据](train.zip) 包含 V4T000000 至 V4T000063。V4T000039 在第 36 层商店达到 6,000 步上限，复跑也未结束，单列为 invalid。其余 63 局有 12 局通关，生成 1,062 个战后状态，每个状态使用该整局的终局标签。训练按状态等权，按整局划分四折。未改动 PPO 权重。

[模型](fit/model.json) 采用线性项加 8 个隐藏单元的 tanh 网络，使用血量、层数、金币、牌组规模和升级比例、遗物数量、药水槽及各类库存等 83 维特征。不输入奖励候选、掉落率、种子或隐藏牌序。仅基于原 PPO 对局拟合，不能从持药相关性确定喝药的因果收益。

| [折外指标](fit/metrics.json)，越低越好 | V4 | 各训练折常数基线 |
|---|---:|---:|
| Brier | 0.1855 | 0.1814 |
| 对数损失 | 0.5625 | 0.5493 |

在训练状态中，对每种已有药水分别减少一瓶，同时减少库存总数，保持其余特征不变。1,011 个对照中有 832 个预测值升高，平均变化为 +1.35 个百分点。这是模型敏感性检查，实际消耗药水不会只改变库存。下一步应优先收集同一局面用药与保留后实际打完 A10 的配对标签。

## 复现

从仓库根目录运行，使用全新的输出目录。需要 Python 3.12 和项目依赖、公开的 student_e_v165018.pt 及 Rust 工具链。本次使用本机 stable 工具链。

~~~powershell
cargo +stable build --manifest-path rust-engine/Cargo.toml --locked --release -p sts2-serve --target-dir ../work/v4build --jobs 2
$env:STS2_RUST_BIN=(Resolve-Path ../work/v4build/release/sts2-serve.exe).Path
$env:POTION_CKPT=(Resolve-Path ../work/student_e_v165018.pt).Path
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
python tools/potion_run_v4.py --ckpt $env:POTION_CKPT --runs 64 --workers 5 --out ../work/v4train-new
python tools/potion_fit_v4.py --data ../work/v4train-new --out ../work/v4fit-new
python tools/potion_run_v4.py --ckpt $env:POTION_CKPT --model ../work/v4fit-new/model.json --runs 8 --worlds 2 --workers 4 --out ../work/v4test-new
python tools/potion_report_v4.py --model ../work/v4fit-new/model.json --test ../work/v4test-new --train ../work/v4train-new
~~~

也可将 train.zip 解压至训练输入目录，跳过采集。已验证从压缩包重新拟合所得 model.json 与 metrics.json 逐字节一致。
