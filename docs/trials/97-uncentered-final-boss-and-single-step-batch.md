# 97 终局 Boss 未中心化标签与 32k 单步串行估值

## 时间与来源

2026-11-25，工单 03–04 验收复核。[工单 03](../../.scratch/asymmetric-gae-upgrade/issues/03-privileged-critic-and-two-chain-gae.md)、[工单 04](../../.scratch/asymmetric-gae-upgrade/issues/04-ppo-32k-batch-entropy-and-ema.md)

## 动机

初版 A10 终局胜负方案中，非最终战末步使用同地图背景下的局外价值差 $\Delta V = V_{\text{out}}(\text{出场}) - V_{\text{out}}(\text{入场})$，而第三幕二号 Boss 因通关后没有后续地图节点，直接将战斗末步目标设为真实胜负 `1.0 / 0.0`。同时，32,768 决策 PPO 批次初版采用整批梯度累积为单次优化步（`ppo_epochs=1`、`updates=1`），复用旧 1k 批学习率（`head_lr=3e-6`、`backbone_lr=1e-6`）与固定 `ema_decay=0.999`，并由单个 `AlphaEngine` 串行逐场执行 `LoadMap` 边界估值。

## 做法

1. 对原生第三幕双 Boss 存档抽样续打（`fresh=3/6/13`），检查首战失败、次战失败与双战连胜三条轨迹的战斗末步标签（`signed-win-resource-difference-v2`）。
2. 在 CUDA 上运行六角色 A10 原生 32k 诊断（采集 33,572 决策、抽样 32,768 不同决策），分别计时采样与定价加更新阶段。

## 结果

1. 双 Boss 存档实测标签中，首战失败标签为 `-0.901685`，而进入二号 Boss 后次战战死与获胜的末步标签分别为 `0.0` 与 `1.0`（首战无损过关标签约为 `-2.89e-05`）。[原生双 Boss 记录](../../.scratch/asymmetric-gae-upgrade/results/a10-terminal-win-targets.json)
2. 32k 诊断运行 `sampling_seconds=143.40s`，`pricing_and_update_seconds=142.80s`，整轮仅执行 `updates=1` 次参数更新；10 轮累计仅 10 步，按 `decay=0.999` 计算 EMA 权重仍有 $0.999^{10}=99.0\%$ 停留在蒸馏起点。[32k 原生诊断](../../.scratch/asymmetric-gae-upgrade/results/a10-32768-native-gpu.json)

## 原因分析

1. **零点语义冲突**：共享战斗价值头在全幕所有非最终战上学习的是相对入场期望终局回报的边际变化 $\Delta V \in [-2, +2]$，其中 `0.0` 代表无损维持当前通关期望；二号 Boss 战死赋予 `0.0` 使“终局战死”与“普通战满血无损获胜”共用同一目标值，且当入场胜率高于 50%（$V_{\text{out}}>0$）时压缩了获胜与战死的真实价值差。宿主在 `BeforeCombatStart` 已保存二号 Boss 战前地图快照，完全可读取 $V_{\text{out}}(\text{入场})$。
2. **步数与学习率失配**：32,768 决策合并为 1 步使 10 轮总优化步数退化为 10 步；`value_head.*` 被并入 `head_lr=3e-6`，在联合 PPO 中无法跟上策略分布变化，且 `0.999` 衰减在百步量级训练中几乎冻结了 EMA。
3. **串行估值与频繁重启宿主**：`AlphaEngine.value_map` 与整局共享 `RUNS_PER_PROCESS=16` 计数，每读取 8 场存活战斗就重启一次 .NET 进程，叠加单线程串行 IPC 与 `batch=1~2` 零碎 GPU 前向，使边界定价耗时与整轮采样相当。

## 结论与后续

1. 升级价值目标契约为 `signed-win-resource-difference-v3`：所有战斗（含第三幕二号 Boss）统一记录战前地图边界，末步目标统一为 $V_{\text{endpoint}} - V_{\text{out}}(\text{入场})$（非最终战存活取 $V_{\text{out}}(\text{出场})$，二号 Boss 获胜取 $+1$，任何战斗死亡取 $-1$）。
2. `FightTargets` 改为多引擎线程池并行读取地图帧、`VALUE_MAPS_PER_PROCESS=256` 独立计数复用宿主，并按 `256` 帧分批执行 GPU 局外估值。
3. `TrainConfig` 引入 `ppo_step_size=4096`、`ppo_epochs=2`（每轮 16 步）、独立 `critic_lr=1e-4`（排除特权类别嵌入的权重衰减）以及匹配的 `ema_decay=0.99`。

## 教训

共享价值头跨战斗阶段共用同一输出标量时，所有终局与非终局端点的零点与量纲必须严格对齐为同一期望回报差；扩大收集批量时必须同步核算每轮优化步数、EMA 半衰期以及辅助估值器每轮的进程重启次数。
