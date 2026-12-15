# 1,024 个新种子的整局复测方案

目标是检验在故障机器人 A10 的新种子上，V4 和 ABC 的最终通关率能否稳定高于原版 PPO。保持原版权重、估值模型和对战预算冻结。固定预算，结果不用于调参、选取种子或提前停止。

- 使用 V4E000208 至 V4E001231，共 1,024 个连续种子。与前两轮 V4E 测试及 V4T 训练分开。每个种子运行原版 PPO、V4、ABC。分批只用于统计，同一策略全程使用同一配置。
- V4 为原有反事实搜索。ABC 同时启用分阶段奖励、三头预测、换幕回血估值。沿用上轮权重，所有搜索组每个选项使用 2 条配对随机未来，单次战斗推演上限 600 步，整局上限 6,000 步。相同动作前缀的推演终点可复用，各组独立打分。原版直接使用 PPO。
- 主分析限定各策略全部结算的种子，以同一个种子为配对单位。分别对V4、ABC 与 PPO 做双侧精确 McNemar 检验，两项检验使用 Holm 校正，家族错误率 5%。用按种子配对重采样 20,000 次的百分位法报告各差值的 95% 区间。区间不做多重校正。
- 按事先固定的顺序划分八批，每批 128 个种子。报告每批、前后两半以及每次去掉一批后的通关率差。将“有稳定提升”限定为整体通关率差为正、对 PPO 的校正 p < 0.05、前半与后半均领先、删去任一批后均仍领先、仅要求该策略与 PPO 均结算时也领先。分批只检查方向，不要求每个小批都达到显著。稳定性判据用于本轮操作性判断，不能保证换版本或换角色后仍成立。
- 另报 ABC 与 V4 直接配对的结果，作为次要分析。还记录通过第一幕、通过第二幕、平均结束层、前 16 层及全程主动用药次数、推演回退和异常次数，均不用于替换主要终点。
- 任何组未结算时保留种子和错误信息，不另补种子。除主分析外，报告两组都结算时的配对结果、每组已确认通关数占全部尝试的比例、将未知结果向两端分配后的胜率差上下界。上下界只衡量未结算造成的影响。对结论会受缺失影响的情况另行标注。

## 复现

在仓库根目录运行，参考[上一轮环境](../potion_v42/README.md)准备 Python 3.12、公版 `student_e_v165018.pt` 和 Rust 工具链。以环境变量 `POTION_CKPT` 指定权重文件。沿用已发布的 V4 单头及 BC 三头权重。ABC 使用 BC 的三头输出按 0.05、0.10、0.85 加权。配置清单中保留全套旧模型的校验值，实际只运行 `arms` 所列的三组。

~~~bash
export PYTHONPATH="$PWD/python:$PWD/tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export STS2_RUST_BIN="$PWD/rust-engine/target/release/sts2-serve"
CARGO_PROFILE_RELEASE_LTO=false cargo +1.99.1 build --locked --release --manifest-path rust-engine/Cargo.toml -p sts2-serve
D=../work/confirm-1024
python tools/potion_act_batch.py --ckpt "$POTION_CKPT" --out "$D/batch" --arms ppo v4 ABC --runs 1024 --offset 208 --workers 4 --worlds 2
python tools/potion_stability.py --data "$D/batch" --out "$D/report"
python -m unittest discover -s tools -p 'test_potion_stability.py'
~~~

运行中断后，保持参数、权重和引擎不变，重跑第一条 Python 命令即可跳过已写完的种子。不同构建环境可能造成个别轨迹差异。分析脚本检查权重和种子范围，并在摘要中记录引擎文件是否与先前的 Linux 构建一致。
