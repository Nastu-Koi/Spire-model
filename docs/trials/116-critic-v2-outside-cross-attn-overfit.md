# PhaseCritic v2（局外 1.5M 公开交叉注意力 + 剥离战斗未来房间）在留出集上严重过拟合与掉点

## 时间与来源

2026-12-04，提交 `e7587af` 后的 Stage 4 `warmup-value` 门禁实测与同批 160 局留出对照（`.scratch/a9-route1-route2-overhaul/spec.md`）。

## 动机

前期审计显示原版 `PhaseCritic` 存在两个问题：`V_outside` 仅读 `hidden[:, 0]` 且 Act 1 留出 EV 低（`+0.010`），战斗特权输入含 `94.5%`（`168` 条）未来房间队列，且 `practice.entry_values()` 在 `private=None` 时跳过交叉注意力塔导致 `V_combat` 跌至 `R² = -0.245`。因此尝试新增 `critic_version=2`：为 `V_outside` 增加 4 查询 384 宽 `_CriticCrossBlock` 公开交叉注意力读出（`~1.5M` 参数），同时在战斗特权塔中屏蔽 168 条未来房间、前置 2 个 `combat_queries` 并开启训练期 `15%` 特权 dropout。

## 做法

1. **从零重训 `critic_version=2`**：以 `rl-a9-five-v6/round-0051` 为冻结策略起点，运行 `warmup-value --critic-version 2 --reset-critic --phase terminal --target-decisions 131072 --runs-per-wave 32 --held-runs 32`（320 训练局 / 151,143 决策 + 160 独立留出局）。
2. **同批 160 局留出直接对照**：
   - 基线：原版 `round-0051` `v1` Critic（历经 ~436 轮训练，未重置）直接在 160 局留出集评估；
   - 热启动 `Combat v2`：保留 `round-0051` 的 `V_outside` 与所有共享权重，仅按 `critic_version=2`（屏蔽 168 条未来房间 + `combat_queries` + `15%` dropout）在 320 训练局上拟合战斗分支（`lr=1e-4, batch_size=256`）并在同一 160 局留出集评估（含 `private=None`）。

## 结果

同一 160 局独立留出集（13,877 局外决策 + 62,597 战斗决策）实测：

| 方案 | 留出 `outside_ev` | 留出 `combat_ev` | `NO_PRIV` `combat_ev` | 留出 `aux_combat` |
| --- | --- | --- | --- | --- |
| **原版 `round-0051` `v1`（基线）** | **`+0.12354`** | **`+0.46614`** | `+0.306`（R51 抽样） | **`acc=95.72%, mae=0.1041`** |
| 从零重训 `v2`（含 `_OutsidePublicReadout`） | **`-0.17679`**（`train_mse=0.625, val_mse=1.340`，1 epoch 即崩） | `+0.03697` | — | `acc=94.31%, mae=0.1286` |
| 保留 R51 `V_outside` + 热启动 `Combat v2`（去房间） | `+0.12346` | **`+0.27252`**（`-0.194`！） | `+0.27234` | `acc=94.80%, mae=0.1078` |

## 原因分析

1. **`_OutsidePublicReadout` 公开指纹背诵（同试错 103 的公开版）**：320 局仅提供 `320` 个独立 `±1` 终局标签，同一局 ~87 个局外帧共享几乎相同的公开卡组与遗物序列。`1.5M` 参数的全序列交叉注意力头每局分到 ~4,700 个参数，不到 1 个 epoch（193 步）就把公开卡组/遗物指纹当 Run ID 背诵，导致留出 EV 暴跌至 `-0.177`。
2. **剥离未来房间 + 单轮重训损失跨幕进度上下文与 436 轮积累**：原版 `v1` 在 ~8 万局上形成的 `combat` 塔不仅利用了未来房间队列隐含的幕/残局进度上下文，而且显著强于仅在 320 局上拟合的新塔（`+0.466` vs `+0.273`）。
3. **修复 `practice.entry_values()` 无需重置 Critic**：此前在未改权重的 `v1` 上已实测，仅在 `practice.entry_values()` 的公开入场帧传入 1 个零信息常量锚点 `[[258, 1, 1, 1]]` 激活原版 `self.tower` 读取 `aux_p_win`，即可将 Boss/精英生存预测 AUC 从 `0.8539` 提至 **`0.9172`**（精英 **`0.9615`**），同时 `100%` 保留 436 轮原版 `v1` Critic 权重。

## 结论与后续

完整回滚 `critic_version=2`、`_OutsidePublicReadout` 与 `combat_queries` 代码，保留 436 轮原版 `PhaseCritic`；改为在 `practice.entry_values()` 中新增受 `TrainConfig.practice_use_aux=true` 控制的单常量锚点 `aux_p_win` 读出，并与已验证有效的 `act_stratified_gae=true`、五角色均衡/分角色校准练习及大批量 `v9` 配置组合进入受控实训。

## 教训

- 凡新增高容量 `V_outside` 架构，必须按**独立局数**（而非帧数）衡量参数/样本比，且必须先过独立留出 EV 门禁再进 PPO；绝不要轻易重置历经数百轮训练的现成 Critic。
- 屏蔽或删减原版特权字段前必须做同留出集热启动对照，不能只凭结构直觉假设多余字段无用。
