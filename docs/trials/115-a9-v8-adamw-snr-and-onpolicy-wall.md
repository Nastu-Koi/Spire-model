# A9 五角色 v8（AdamW + 切断局外价值主干梯度 + 优势截断）与严格 on-policy SNR 天花板

## 时间与来源

2026-12-04，全链路诊断（`.scratch/a9-full-pipeline-audit/`，Probe 1–7B 与受控实验 `rl-a9-five-v9-exp`），基于提交 `218ac13` 与 `feed00d`。

## 动机

基线 `rl-a9-five-v6`（Muon，51 轮）爬升缓慢（`+2.5pp / 50 轮`，`round-0051` 500 局 FP32 greedy `38.6%`：Ironclad `51%`、Defect `48%`、Regent `36%`、Silent `30%`、Necrobinder `28%`）。离线探针 `Probe 3B` 与 `Experiment B` 在 `round-0051` 检查点上测得 `Muon(NS)` 相对 `AdamW` 将步进信噪比压低 `5.9×–7.5×`，且 `outside_val` 对 15M 主干回传负信噪比梯度、`practice` 对弱角色（Necrobinder `8.5%`）严重饥饿。遂构造 `configs/rtxpro6000-a9-v8.json` 做 25 轮受控实训验证。

## 做法

从 `checkpoints/a10-v7-redesign/rl-a9-five-v6/round-0051` 启动纯同步 `rl-a9-five-v9-exp`（25 轮，`--fight-groups 160`、`--workers 64`、`--runs-per-character 320`），采用：
- `optimizer="adamw"`、`backbone_lr=1.2e-5`、`head_lr=embedding_lr=2.4e-5`、`critic_lr=4e-5`、`ema_decay=0.995`（经 R1–R2 校准，规避初版 `3e-5` 单步过冲与 `ppo_step_size=32768` 对齐丢样）
- `ppo_step_size=16384`（每 epoch 6 步，`99.4%` 样本利用率）
- `outside_value_backbone_grad_scale=0.0`（保留 `combat` 价值头与 `aux_combat` 回传主干梯度）
- `advantage_clip=3.0`、`outside_pg_scale=2.5`、`other_temperature=1.0`、`combat_entropy=0.0003`、`outside_entropy=0.001`
- `practice.choose_starts` 按角色均分普通练习名额（`32×5=160`）

完成后在固定 500 局开发集 `runs/a10-v7-redesign/rl-a9-five-v1/dev-seeds.json` 上以 FP32 greedy 评估 `raw` 与 `ema`，并与 `rl-a9-five-v6-r0051-raw` 逐种子配对；随后运行 `Probe 6 / 6B`（特权塔消融）与 `Probe 7 / 7B`（严格 on-policy 95 vs 95 局信噪比复验）。

## 结果

- **训练稳定性（25 轮全程）**：零早停（`0/25`），R03–R25 稳定在 `approx_kl=[0.0004–0.0010, 0.0016–0.0026]`、`combat_ent=0.422–0.437`、`outside_ent` 由 `0.171` 缓降至 `0.153–0.157`；R17–R24 采样胜率均值 `39.67%`（较 R01–R08 的 `35.72%` 上升 `+3.95pp`）。跨轮参数方向一致性（`R0→R10` vs `R10→R25`）较 `v6` 翻倍：主干 `+0.0237 → +0.0446`、`outside_head` `+0.0189 → +0.0449`、`critic_outside` 振荡消除（`-0.1243 → -0.0040`）。
- **固定 500 局 FP32 greedy 配对评估（相对 R51 `raw` `38.6%` / `ema` `35.0%`）**：
  - `R25 raw`：**`36.8%`**（`-1.8pp`，`+64 / -73`）：Ironclad `51→44`、Defect `48→42`、Regent `36→34`、Silent `30→35`（`+5pp`，Act 2 `56→64`）、Necrobinder `28→29`。
  - `R25 ema`：**`38.8%`**（`+0.2pp` vs R51 `raw`，`+66 / -65`，`p=1.000`；较 R51 `ema` `+3.8pp`）：Ironclad `51→49`、Silent `30→32`、Defect `48→47`、Regent `36→39`、Necrobinder `28→27`。全 5 角色 `mean_floor` 均上升，Act 1 通关 `410→418 (+8)`、Act 2 通关 `294→304 (+10)`、到达 Floor 48 `264→278 (+14)`，但 Act 3 Boss 战死同步增至 `84`（基线 `71`，`+13`；配对 `WIN→A3_boss: 38` vs `A3_boss→WIN: 31`）。
- **严格 on-policy 复验（`Probe 7B`，`round-0051` 权重评估其亲采波 `rl-a9-five-v8/round-0001/runs-000`，`mean|lp-old|=0.0042`，95 局 vs 95 局）**：
  - `combat_pg`：`BB cos=-0.0800`、`CBTHD cos=-0.0095`（`adv_clip=3.0` 后 `BB -0.0321`、`CBTHD +0.0149`）
  - `outside_pg`：`BB cos=-0.0180`、`OUTHD cos=-0.0011`
  - `combat_val` `BB +0.0266`、`outside_val` `BB -0.0307`、**`aux_combat` `BB +0.4103`**
  - `combat_ent` `+0.9933`、`outside_ent` `+0.8871`
  - `Muon(NS)` vs `AdamW` 在严格 on-policy 总梯度上均被噪声淹没（`raw=-0.0491`, `muon_NS=-0.0075`, `adamw=-0.0179`）。

## 原因分析

1. **修正前期离线探针偏差**：`Probe 3B` / `Experiment B` 误用更新后的 `round-0051` 检查点评估 `round-0051` 轨迹（后验 `ratio` 泄露了 `θ_51 − θ_50` 步进方向），人为制造了 `SV[0:4]` 中 `+0.56` 的伪信噪比与 `7.5×` 优化器差距；在严格 `θ == θ_old` 的 `Probe 7B` 上，95 局独立随机种子下真实策略梯度信噪比 **`≤ 0.015`**（`98.5%+` 为未来种子随机性方差）。
2. **成熟策略上的模型无关单局 PPO 信息天花板**：在 `38.6%`（已历经 ~436 轮 RL）上，`190` 局/轮（每角色仅 38 局）的单轨迹回报方差远大于剩余策略改进梯度；仅靠切换优化器（Muon→AdamW）可以压低噪声振荡、抬升 EMA 与前两幕稳健性，但无法突破单轮有效样本量的信噪比上限。
3. **同期定位到三条叠加结构缺陷**：
   - `gae.normalize()` 跨幕共用单一标准差，使 Act 3 专项练习（`std=2.501`）的梯度权重达到 Act 1 常规战斗（`0.517`）的 **`4.8×`**，Act 3 局外（`1.501`）为 Act 1 构筑（`0.703`）的 **`2.14×`**；`Probe 7` 实测分幕归一化可将 `outside_head` 动作排序 SNR 从 `-0.0278` 翻正至 `+0.0456`。
   - `critic.py:160` 在 `private=None` 时直接跳过整个 2 层公开序列交叉注意力塔，导致 `practice.entry_values()` 在公开入场帧上 `V_combat` 跌至 `R² = -0.245 / -0.726`（仅补 1 个常量 dummy token 激活交叉注意力即可恢复至 `R² = +0.581`、且 `aux_p_win` 的 Boss/Elite 生存预测 AUC 由 `0.8539` 升至 **`0.9172`**，精英达 **`0.9615`**）。
   - `practice.calibrate()` 混角色校准导致铁甲练习实际胜率高达 `87.5%`（偏易）而静默/死灵为 `53.1%`，且精英仅占练习局数的 `6.9%`（远低于其 `23%` 的致死占比）。

## 结论与后续

- `v8` 方案将训练稳定性、`ema`（`35.0% → 38.8%`）与前两幕爬楼率明显改善，但**未能显著突破 `38.6%` 基线**，不宣称为突破性胜率方案；保留 `outside_value_backbone_grad_scale`、`advantage_clip`、角色均衡练习与 `rtxpro6000-a9-v8.json` 供后续组合实验，同时先修复 `practice.calibrate()` 角色分层。
- 突破 `40% → 50%+` 需要解决 `SNR ≤ 0.02` 的根源：要么扩大每轮独立样本量（如 4×A100 累积 `4×` 批量 `262k` 决策 + 分幕归一化 + 修复 `no_priv` 交叉注意力），要么引入搜索/前瞻策略改进算子（见 [109](109-retire-combat-solver-to-rust.md) 的 Rust 模拟器搜索蒸馏）与公开交叉注意力 `V_outside`。

## 教训

- 测量离线梯度信噪比（half-split cosine）必须严格校验 **`mean|lp - old_log_prob| ≈ 0`**（`θ == θ_old`），绝不能用更新后的 `round-NNNN` 检查点评估同一轮 `round-NNNN` 的分片，否则 `ratio` 会泄露该轮更新方向造成虚假高 SNR。
- 采样胜率提升（`35.7% → 39.7%`）与前两幕通关率上升不能替代 500 局 FP32 greedy 配对终局胜率；当单轮严格 on-policy PG SNR `≤ 0.02` 时，调优化器只能稳态减振，无法替代方差削减（大批量/分幕归一）或更强策略改进算子（搜索/蒸馏）。
