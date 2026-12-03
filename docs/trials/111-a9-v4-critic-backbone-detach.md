# 111 A9 五角色 v4 切断价值/辅助头回传主干梯度（critic_backbone_grad_scale=0.0）导致全角色退化

## 时间与来源

- 时间：2026-12-03
- 来源：提交 `5b15016` 后的运行 `runs/a10-v7-redesign/rl-a9-five-v4`（R001–R034），配对评估 `runs/a10-v7-redesign/eval-a9/rl-a9-five-v4-r0034-raw/report.json`。

## 动机

在 R22 完整 8,192 步梯度分解探针中，15M 共享 Muon 主干上 `aux_combat`（0.2503）+ `outside_val`（0.2018）+ `combat_val`（0.0381）的合梯度模长（0.3700）为策略梯度（0.2812）的 `1.32×` 且两者近乎正交（`cos=+0.0295`）。为验证是否因价值与辅助回归稀释了 Muon 主干上的策略更新，在 `configs/rtxpro6000-a9-v4.json` 中设置 `critic_backbone_grad_scale=0.0`（`_replay_scores` 处对价值输入 `detach()`），让主干 100% 仅受策略梯度驱动，价值头与 `aux_combat` 依靠自身 4.65M 参数独立更新。

## 做法

- 起点：`checkpoints/a10-v7-redesign/rl-a9-five-v1/current`（R385，5 角色 A9 FP32 greedy 37.6%）。
- 关键参数（`configs/rtxpro6000-a9-v4.json`）：`critic_backbone_grad_scale=0.0`、`ppo_batch_size=65536`（全量对齐利用 ~85k 决策/轮）、`ppo_step_size=8192`、`critic_lr=5e-5`、`max_grad_norm=2.5`、`outside_pg_scale=2.0`、`combat_entropy=0.0003`、`outside_entropy=0.001`。
- 训练 34 轮（总决策量等效 `v2` 的 ~88 轮）后，在同 500 局 `dev-seeds.json` 上以 FP32 greedy 评估并与起点 R385 配对比较。

## 结果

- 训练期指标看似健康：`outside EV` 稳在 `0.57–0.62`、`combat EV` 稳在 `0.76–0.78`，`practice_wins` 降至 `44–48/64`，R28–R33 采样胜率一度升至 `34.0%`。
- **固定 500 局 FP32 greedy 配对评估（R34 vs 起点 R385）却出现 5 角色全线退化**：

| 角色（各 100 局） | R385（起点） | `v4` R34 | 差值 | 配对胜负（新胜/新负） |
| --- | :---: | :---: | :---: | :---: |
| Ironclad | 43% | 37% | -6pp | +12 / -18 |
| Silent | 30% | 28% | -2pp | +13 / -15 |
| Defect | 48% | 45% | -3pp | +15 / -18 |
| Regent | 40% | 33% | -7pp | +10 / -17 |
| Necrobinder | 27% | 23% | -4pp | +10 / -14 |
| **5 角色合计（500 局）** | **37.6%** | **33.2%** | **-4.4pp** | **+60 / -82（净 -22，p = 0.078）** |

- 各幕通过率：Act1 `84.6% → 83.8%`（-0.8pp）、Act2 `61.4% → 59.0%`（-2.4pp）、Act3 `37.6% → 33.2%`（-4.4pp）。

## 原因分析

1. **价值与 `aux_combat` 回传是共享主干的表征正则锚点**：切断 `value` 与 95% 准确率的 `aux_combat` 梯度后，15M 共享 Muon 主干失去稠密状态估值监督，仅由低信噪比策略梯度（`OUTSIDE` 跨轮余弦仅 `+0.053`）驱动正交更新，导致全局状态表征快速漂移，在最依赖全局强度的 Act3 终局 5 角色一致掉点（对照组 `v2` 保持完整回传跑 92 轮仍稳在 36.4%）。
2. **采样胜率与 greedy 评估可发生背离**：30 分钟窗口采样胜率（34.0%）掩盖了 greedy 策略的退化（-4.4pp）。

## 结论与后续

- 放弃在 A9 精调中设为 `critic_backbone_grad_scale=0.0`，将 `configs/rtxpro6000-a9-v5.json` 恢复为 `critic_backbone_grad_scale=1.0`（保留 `TrainConfig.critic_backbone_grad_scale` 开关接口以备未来消融，默认 `1.0` 不变）。
- 保留同期验证有效的 `(act, kind)` 分层练习校准、全量对齐决策利用与推理侧 `torch.compile`。

## 教训

1. **共享主干上的价值/辅助监督梯度并非纯粹“干扰”**，在低信噪比 RL 后期反而承担了稳住主干表征的锚定作用；直接完全 `detach()` 会加速主干漂移。
2. **不能仅凭短期采样胜率判断策略进步**，任何架构或损失改动都必须以固定 500 局配对 greedy 评估为准。
