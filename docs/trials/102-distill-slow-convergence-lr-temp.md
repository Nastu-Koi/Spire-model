# 102 蒸馏收敛偏慢：低 AdamW 学习率、T=1.0 高温采样与 1024 批量叠加

## 时间与来源

2026-11-27，提交 `0ba3c15` 后的首次全流程架构升级蒸馏运行 `runs/a10-v7-redesign/distill`（R01–R23）。

## 动机

在 8×384 v7 主干、ELMo 跨层读出（`multi_layer_readout=true`）与双阶段决策头（`split_phase_heads=true`）的新架构上，通过 `--policy-only` 蒸馏从随机初始化快速追平 5 角色冻结教师（历史经验约 20 轮接近教师胜率）。

## 做法

使用以下配置与命令从零蒸馏 5 角色冻结教师（A10，64 workers，每轮 960 局，R02 起一半教师轨、一半学生轨）：

- 模型与训练 profile：`configs/rtxpro6000.json`（`8×384`、`logical_batch_size=1024`、`combat_temperature=1.0`、`other_temperature=1.0`、`max_grad_norm=1.0`）
- 蒸馏学习率：`configs/learning-rates-bc.json`（旧值：`muon=0.001`、`embedding=0.001`、`head=3e-5`、`backbone=1e-5`）
- 启动命令：
  ```bash
  PYTHONPATH=. python -m main --device cuda distill \
    --policy-only --teacher-transport parallel --ascension 10 \
    --teachers ../Spire-teacher-frozen --profile configs/rtxpro6000.json \
    --learning-rates configs/learning-rates-bc.json \
    --output runs/a10-v7-redesign/distill --checkpoints checkpoints/a10-v7-redesign/distill \
    --seed-root a10-v7-redesign-distill --rounds 30 --workers 64
  ```

## 结果

在 `runs/a10-v7-redesign/distill`（提交 `0ba3c15`）上连续运行 23 轮（5,256 updates）后，收敛远慢于历史预期：

- **Held-out KL 与一致率**：R01 `KL=0.3975 / agr=66.95%`（281 updates）→ R10 `0.1724 / 81.68%`（2,204 updates）→ R20 `0.1167 / 85.51%`（4,535 updates）→ R23 `0.1112 / 85.79%`（5,256 updates）；每轮 `gradient_clip_fraction` 长期维持在 `0.962–1.000`。
- **R20 学生贪心评测（288 局）与教师配对基线（240 局）对比**：
  - 5 角色配对胜率：学生 **`7/240 (2.9%)`** vs 教师 **`37/240 (15.4%)`**（总 6 角色 `7/288 = 2.43%`）。
  - 分角色胜率（各 48 局）：Defect `4/48 (8.3%)` vs `17/48 (35.4%)`；Silent `1/48 (2.1%)` vs `9/48 (18.8%)`；Ironclad `2/48 (4.2%)` vs `4/48 (8.3%)`；Necrobinder `0/48` vs `4/48 (8.3%)`；Regent `0/48` vs `3/48 (6.2%)`；零样本 Fool `0/48`。
- **训练波轨迹覆盖（R23，960 局，`T=1.0`）**：总胜率仅 **`27/960 (2.8%)`**，平均每局 **`260.1` 步**（战斗 `198.0` + 局外 `62.0`）；而贪心教师基线平均每局 **`393` 步**（Defect `503.9`、Silent `464.4`）。
- **权重位移检查（`checkpoints/a10-v7-redesign/distill/round-0023/weights.pt`，5,256 updates）**：
  - `combat_readout`：`[0.0017, -0.0004, -0.0046, 3.0009]`（初值 `[0, 0, 0, 3.0]`，几乎未动）；
  - `outside_readout`：`[0.0024, 0.0020, 0.0003, 2.9981]`（同样仅移动约 `0.002`）；
  - `readout_norms.{0..3}.weight` 仍在 `0.9997–1.0002`；`query/key/outside_query/outside_key` 的 RMS 停留在 `0.0294–0.0295`，`encoder.projection.weight` 为 `0.0416`。

## 原因分析

1. **AdamW 学习率严重偏低，冻住了非 Muon 关键层**：`main/network/optim.py` 将 Transformer 矩阵归入 `muon`（`1e-3`），而 `query/key/outside_query/outside_key` 归入 `head`（`3e-5`，小 33 倍），`encoder.projection`、`encoder.field_query` 以及新引入的 `combat_readout / outside_readout / readout_norms` 全部落入 `backbone`（`1e-5`，小 100 倍）。开启 `split_phase_heads=true` 后局外头每步仅收到约 25% 的样本梯度，再叠加 `gradient_clip_fraction ≈ 1.0`，导致决策头、跨层读出和输入投影几乎无法有效移动；同时 `embedding=0.001` 也较早期 v3（`0.01`）低一个数量级。
2. **蒸馏采样沿用了 RL 的 `T=1.0 / 1.0` 高温**：commit `d206cf3` 将 `configs/rtxpro6000.json` 的采样温度由 `combat=0.3, other=0.7` 改为 `1.0 / 1.0` 以服务 RL 探索，但蒸馏直接复用了该 profile。在 `T=1.0` 下连教师轨迹也大量早死于 Act 1/2，导致 Act 3 与 Boss 战的高楼层状态严重缺失，学生评测一进入后期即因分布偏移崩盘。
3. **`logical_batch_size` 翻倍导致每轮更新步数减半**：由旧配置 `512` 增至 `1024` 后，每轮仅约 `230` 个 updates，20 轮累计仅 `4,535` updates（约为 512 批量的一半），在低 AdamW 学习率下进一步拉长了收敛轮数。

## 结论与后续

未丢弃已有进度；在 R23（`updates=5256`, `KL=0.1112`）基础上保留权重与优化器状态，从 R24 起无缝切换两项设置：

1. 上调 `configs/learning-rates-bc.json` 的 AdamW 组：`muon=0.001`、`embedding=0.003`、`backbone=0.0003`（30×）、`head=0.0003`（10×）；
2. 启动蒸馏时加入 `--greedy-teacher-from-round 24`，使教师轨切回贪心以补齐 Act 3 / Boss 后期状态覆盖（同时不改动 `rtxpro6000.json` 以兼容已有 `distill.json` 身份校验）。

## 教训

- **新增可学习模块必须显式核对优化器分组与有效学习率**：凡不在 Muon 白名单内的参数都会落入 `backbone` 兜底组；引入跨层读出、分阶段头或投影层后，必须在训练前数轮检查参数位移，避免被 `1e-5` 隐性冻结。
- **蒸馏采样温度与 RL 探索温度必须解耦**：RL 需要 `T=1.0` 维持探索，但离线/DAgger 蒸馏需要低温或贪心教师来覆盖后期高楼层与 Boss 状态；修改共享 profile 的温度时，要检查对蒸馏采样的副作用。
- **放大 `logical_batch_size` 后须同步校核更新步数与学习率**：批大小翻倍会使单轮更新步数减半，应在早中期（如 R05/R10）核查 `gradient_clip_fraction`、关键层位移与训练波平均步数/胜率，而非只看单一全局 KL。
