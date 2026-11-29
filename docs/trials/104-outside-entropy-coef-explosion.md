# 104 局外熵正则系数过载（outside_entropy=0.05）导致策略退化

## 时间与来源

- 时间：2026-11-28
- 来源：分支 `main`，A0 纯终局 RL 目录 `runs/a10-v7-redesign/rl-a0-terminal`（跑至 R39 叫停）与 A10 稠密 RL 目录 `runs/a10-v7-redesign/rl-phase1`（R01–R112）；配置文件 `configs/rtxpro6000.json`、`configs/rtxpro6000-a0.json`；默认参数定义于 `main/network/config.py:220-221`。

## 动机

在从 `round-0040` 蒸馏起点转入 A0 六角色纯终局 `±1` 双链 PPO（`combat_temperature=0.6, other_temperature=0.7`）以冷启动愚者并保持原五角色时，预期原五角色 A0 采样胜率应稳中有升、愚者由 `~4%` 逐步爬升。

## 做法

使用 `configs/rtxpro6000-a0.json`（未显式设置 `combat_entropy` / `outside_entropy`，沿用 `TrainConfig` 默认值 `combat_entropy=0.01, outside_entropy=0.05`），从 `runs/a10-v7-redesign/warmup-a0-terminal/calibrated` 启动 A0 六角色纯终局 `±1` RL。

## 结果

| 运行与轮次 | `combat_ent` | `outside_ent` | `outEV` / `comEV` | 采样胜率 |
| --- | --- | --- | --- | --- |
| A0 纯终局 R01 | `0.775` | **`0.300`** | `0.633 / 0.575` | 原五 `67.5%`，愚者 `3.8%` (R01–05) |
| A0 纯终局 R10 | `0.775` | **`0.408`** | `0.666 / 0.697` | 原五 `62.5%` |
| A0 纯终局 R20 | `0.880` | **`0.706`** | `0.615 / 0.804` | 原五 `57.5%` |
| A0 纯终局 R39 | `0.891` | **`0.975`** | `0.570 / 0.821` | 原五 **`35.0%`**（Defect `88.8%→45.0%`），愚者 `0.0%` |
| A10 稠密 R01 → R50 → R112 | `0.710 → 0.517 → 0.597` | **`0.256 → 0.687 → 0.792`** | `0.228 → 0.665` | A10 5c greedy `11.25% → 3.8%` |

## 原因分析

1. `TrainConfig` 默认 `outside_entropy=0.05`（及 `combat_entropy=0.01`）原本为 `--fresh-dense` 从零随机初始化防塌缩设计，对已蒸馏好的策略（局外熵仅 `0.25–0.30`）高出 1–2 个数量级。
2. 局外决策只占 32k 批次约 18%，且同一局 ~50 个局外步共享单个终局结果，策略梯度信噪比低；而 `-0.05 * H(π)` 对每帧施加同向推平力，完全碾压局外策略梯度，在 39 轮内将局外熵推高 3.25× 至 `0.975`（接近均匀随机选牌、购物与走图），并连带拖垮上一轮 A10 稠密 RL 的局外构筑。

## 结论与后续

- 放弃 `runs/a10-v7-redesign/rl-a0-terminal`（已于 R39 停止）。
- 在 `configs/rtxpro6000-a0.json` 与 `configs/rtxpro6000.json` 中显式下调熵系数为 `combat_entropy=0.001, outside_entropy=0.001`。
- 复用已预热的 `runs/a10-v7-redesign/warmup-a0-terminal/calibrated`，以新目录 `runs/a10-v7-redesign/rl-a0-terminal-v2` 重启 A0 六角色纯终局 `±1` RL。

## 教训

- 从蒸馏检查点启动 RL 时，必须在 profile JSON 中显式控制 `combat_entropy` / `outside_entropy`，并持续监控 `entropy_by_phase`：一旦 `outside` 熵相对起点单调上漂，说明熵正则已压过局外策略梯度。
