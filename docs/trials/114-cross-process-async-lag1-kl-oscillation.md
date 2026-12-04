# 114 跨进程异步 PPO（async_max_lag=1）引发延迟摆 KL 振荡与战斗熵膨胀

## 时间与来源

- 时间：2026-12-04
- 来源：提交 `8f4fc3d` 后的本地运行 `runs/a10-v7-redesign/rl-a9-five-v7`（R001–R139），对照纯同步基线 `runs/a10-v7-redesign/rl-a9-five-v6`（R001–R051）。

## 动机

在完成 `obs-cache` 紧凑二进制旁路（本地单卡单轮 `248.9s → 202.3s`、Epoch 1 等待 `20.5s → 3.3s`）后，为进一步重叠采样与训练而不触发试错 [112](112-same-process-async-prefetch-dynamo-gil.md) 的同进程 GIL / Dynamo `grad_mode` / CUDA 图冲突，实现了跨进程 Actor-Learner 异步管线（`main/async_ppo.py`），通过 `/dev/shm` 原子总线将 Actor（`inference=True`，保留 `SamplingGraphs` CUDA 图）与 Learner 置于两个独立 OS 进程，并设 `--async-max-lag 1` 限制最大 1 轮策略滞后。

## 做法

- 起点：`checkpoints/a10-v7-redesign/rl-a9-five-v6/round-0051`（A9 五角色 FP32 greedy `38.6%`，`combat_ent=0.439`）。
- 配置：`configs/rtxpro6000-a9-v7.json`（与 `v6` 超参一致，仅 `logical_batch_size / microbatch_size` 由 `1024 → 2048`、`ppo_step_size=8192` 不变，`muon_momentum=0.95`，`combat_entropy=0.0003`，`outside_entropy=0.001`）。
- 启动命令：
  ```bash
  /home/nastukoi/miniconda3/envs/sts2/bin/python -m main --device cuda iterate \
    --output runs/a10-v7-redesign/rl-a9-five-v7 \
    --checkpoints checkpoints/a10-v7-redesign/rl-a9-five-v7 \
    --checkpoint checkpoints/a10-v7-redesign/rl-a9-five-v6/round-0051 \
    --config configs/rtxpro6000-a9-v7.json \
    --characters Ironclad Silent Defect Regent Necrobinder --ascension 9 \
    --seed-root a10-v7-redesign-rl-a9-five-v7 \
    --dev-seeds runs/a10-v7-redesign/rl-a9-five-v1/dev-seeds.json \
    --workers 64 --async-actor-gpus 0 --async-learner-gpus 0 --async-max-lag 1 --forever
  ```

## 结果

- **吞吐达预期**：本地单卡 RTX PRO 6000 稳态单轮有效耗时由同步 `obs-cache` 的 `202.3s` 降至 `136.7–158.6s`（有效吞吐 `657–704 dec/s`），连续运行 139 轮无崩溃。
- **但策略质量明显退化，出现严重 KL 振荡、高频早停与单调熵膨胀**：

| 运行 / 区间 | 5 角色采样胜率 | `kl0`（均 / 峰） | `kl1` 均值 | KL 早停（>0.03） | 战斗熵 `ent_c` |
| --- | :---: | :---: | :---: | :---: | :---: |
| 对照 `v6` 同步 R01–R10 | 34.2% | 0.0035 / 0.0108 | 0.0079 | 0 / 10 | 0.435 |
| 对照 `v6` 同步 R41–R50 | **36.7%** | 0.0024 / 0.0032 | 0.0069 | **0 / 51（全程）** | **0.434** |
| `v7` 异步 R01–R10 | 36.5% | 0.0154 / 0.0301 | 0.0123 | 1 / 10 | 0.458 |
| `v7` 异步 R11–R20 | 35.4% | 0.1069 / **0.2433** | 0.1069 | **10 / 10** | 0.485 |
| `v7` 异步 R21–R40 | **28.9%–31.3%** | 0.073–0.102 / 0.2019 | 0.073–0.102 | **20 / 20** | 0.529 → 0.545 |
| `v7` 异步 R41–R100 | 31.6%–35.9% | 0.015–0.028 / 0.0605 | 0.010–0.019 | 13 / 60 | 0.556 → 0.615 |
| `v7` 异步 R101–R139 | **29.5%–33.1%** | 0.017–0.055 / 0.1863 | 0.008–0.050 | 19 / 39（全程 **53 / 139**） | 0.631 → **0.694** |

- 在 CUDA 上单独核验 `SamplingGraphs` 原地 `load_state_dict` 重载与 eager 推理最大差仅 `9.5e-7`，`obs-cache` 重放误差 `< 6e-6`，排除权重重载与缓存编码 bug。

## 原因分析

1. **单边 PPO 裁剪在 `lag=1` 下产生延迟回复力，与 `muon_momentum=0.95` 形成自激振荡**：几乎所有未早停轮次均呈现 `kl[0] > kl[1]`（如 R58 `[0.0282, 0.0072]`、R67 `[0.0253, 0.0070]`、R93 `[0.0289, 0.0090]`），表明 Epoch 1 正将参数 `θ_{k-1}` 反向拉回 1 轮前采样策略 `θ_{k-2}`。根源在于 `main/learn/clipped.py` 的标准单边目标 `min(rA, clip(r)A)` 对 `r > 1.2, A < 0`（或 `r < 0.8, A > 0`）不裁剪且按放大后的 `r` 回拉；在 1 轮延迟叠加 `muon_momentum=0.95` 惯性下形成锯齿摆动，频繁冲破 `0.030` 早停线（峰值 `0.2433`）。
2. **未截断负优势推力系统性拉平战斗策略**：大量 `r > 1.2, A < 0` 样本持续压低高置信动作概率，使战斗熵 `ent_c` 从 `0.439` 单调涨至 `0.694`（+58%），复现类似 [110](110-a9-v5-high-entropy-collapse.md) 的策略随机化退化，采样胜率跌至 `30–32%`。

## 结论与后续

- 停止 `rl-a9-five-v7`，不将其检查点作为后续起点；从完好的 `rl-a9-five-v6/round-0051` 重启纯同步 `lag=0` + `obs-cache` 训练 `rl-a9-five-v8`。
- `main/async_ppo.py` 代码暂保留为显式命令行开关（默认关闭，仅传 `--async-actor-gpus / --async-learner-gpus` 时触发），在补齐 off-policy 稳定机制（如双边 `ratio` 上界 / Dual-Clip 或 V-trace 并完成配对验证）前不再用于主线训练。

## 教训

1. **标准单边裁剪 PPO + 高动量 Muon（`0.95`）不能直接承受 `lag=1` 离策略滞后**：即使 3 轮短测中 `kl ≈ 0.010–0.012` 尚未触发早停，连续 10 轮以上即会经延迟反馈放大成自激振荡与单调熵崩。
2. **判断异步管线是否可用不能只看前 3 轮吞吐与单轮 EV**，必须盯 `kl[0] > kl[1]` 倒挂、早停率以及 20–50 轮内的熵漂移曲线。
