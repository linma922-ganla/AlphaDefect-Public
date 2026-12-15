# 多槽药水实验的复现方法

## 版本和范围

基于药水研究分支 51552ef，故障机器人 A10，v0.111.0 模拟器，观测格式 19，冻结 student_e_v165018.pt。只在受控场景中干预第一场战斗，保留原始 PPO 的出牌策略。战后按同一规则补药，按 V2 的路线进入下一战，下一战全部交还给原 PPO。首战失败和第三幕第二个 Boss 打完即停止。续战重建受控牌组，保留剩余血量、药水顺序、容量、腰带和更新后的掉落率，空位向末尾集中。测试不含完整地图、商店和营火。

## 两层决策

1. 读当前观测的药水容量和每个药水 token 的物理槽号。从左到右记录 0、1 等槽位。0 表示保留，1 表示授权使用。空槽和自动触发的瓶中精灵固定为 0，同名药各占一位。有 k 瓶主动药就比较 2^k 种组合。每个组合在同一组重新采样的未来上用冻结 PPO 打完本战，主动用药由低成本规则控制。先在每个组合内平均效用，再选择最高者，平手优先少用。全留药也参与比较。记录组合遗憾 max(Q) − Q(mask)，并固定其余位获得每槽的用药和留药遗憾。这是反事实差值，没有累计正遗憾匹配迭代。
2. 力量、敏捷和集中药水授权后优先在可用时喝。格挡药水等到准备结束回合且存在预计掉血，能量药水等到剩余能量不超过 1 或准备结束回合，迅捷药水要求仍有能量。火焰药水和爆炸安瓿从第一个合法窗口起比较。择时在同一批独立推演中比较每个候选目标与当前不喝的最高分普通动作，后续均用低成本规则。最高分相同则等。每瓶在每个回合、每次主动用药后的新状态最多评估一次。动态版在换回合或喝药后最多额外重算两次组合。1 不强制战斗结束前消耗，执行记录单独存储。

实验中每次比较需要两个有效随机未来。存档后重设未知未来，核对可见观测和候选动作，计算后恢复原始状态。独立推演超过 360 步则整组作废，最多补三组，保留重采样编号。实际对局超限则报错。模拟器的战斗中新召唤怪物随机流仍可能与原始种子相关，详见 Session.Reseed 的注释。该方法不读取真实胜负挑选动作，也不保证全局最佳时机。

## 训练目标

训练和验证集按整局种子分开。枚举每个授权组合后记录首战结果，结算共同的战后奖励，继续到指定终点。终点效用为失败 0，存活 1 + 剩余 HP / 300。模型值是这个效用的估计值，可能大于 1，不能直接当胜率。第一战已死亡或处于最终战时直接计算，其他情况用岭回归预测。输入包括房间、牌组变体、换幕后的生命、药型计数以及沿用 V2 库存估值和掉落池得到的补药期望。真实奖励只在结算时揭示。多槽沿用 V2 两槽估值作为先验，满槽判断按实际容量重算。

各起点等权，损失为终点效用均方误差加同一起点各组合间效用差的均方误差。验证集在六个正则强度中选取，拟合过程不读取测试集。动态计划的即时估值与真实下一战结果有误差，尤其只采两组未来时，不宜从单个估计遗憾推断真实胜率。

## 复现

在仓库根目录准备 [V2 的依赖](../../zh/药水卡牌化小批次.md#复现)，使用本分支的 engine/Sts2SimServe 构建 WithObs 服务。需要应用 17 个补丁的 sts2-sim f65056f、.NET 9 和校验过的 student_e_v165018.pt。无需启动 Steam。本次使用 Windows 原生 Python 3.12.9、NumPy、PyTorch 2.6.0 CPU 推理。以下为 PowerShell 示例，改用本地文件路径和新的输出目录。

~~~powershell
$env:STS2SIM_DLL = (Resolve-Path ../work/sim-v3/Sts2SimServe.dll).Path
$env:POTION_CKPT = (Resolve-Path ../work/student_e_v165018.pt).Path
$env:PYTHONUTF8 = '1'
$env:POTION_SIM_TEST = '1'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$dir = 'out/potion-v3'
$exp = 'experiments/potion_value_v3'

# 只用已发布数据重训并核对已有评估，不需要模拟器
python tools/potion_fit_v3.py --data $exp --out out/v3-refit
python tools/potion_report_v3.py --run $exp

# 四槽单例，第二槽为空
python tools/potion_play_v3.py --ckpt $env:POTION_CKPT --belt --potions BLOCK_POTION - FAIRY_IN_A_BOTTLE FIRE_POTION

# 从模拟器重新采集、训练和评测
python tools/potion_collect_v3.py --ckpt $env:POTION_CKPT --split train --rounds 16 --out $dir --workers 4
python tools/potion_collect_v3.py --ckpt $env:POTION_CKPT --split valid --rounds 4 --out $dir --workers 4
python tools/potion_fit_v3.py --data $dir --out "$dir/model"
python tools/potion_eval_v3.py --ckpt $env:POTION_CKPT --model "$dir/model/model.json" --rounds 8 --out $dir --workers 4 --worlds 2 --replans 2
python tools/potion_report_v3.py --run $dir --csv "$dir/paired.csv"
python -m unittest discover -s tools -p 'test_potion*.py'
~~~

每轮包含三幕各自的普通战、精英战和 Boss 战。单例可用 --capacity 指定测试容量，--belt 实际获取 PotionBelt，--potions 以单个减号表示空位。容量覆盖 1 至 9 槽，组合枚举随主动药数量指数增长。PhialHolster 和 AlchemicalCoffer 授予的额外药水没有在受控场景里随机生成。主要实验使用 2、3、4 槽。3 槽为手动设置容量，4 槽为实际触发腰带。只支持以上八种主动药和瓶中精灵作为首战输入。
