# 112 同进程多线程异步预采（async_collection=true）引发 Dynamo grad_mode 重编译退化与 GPU/GIL 争抢

## 时间与来源

- 时间：2026-12-03
- 来源：提交 `650233d` 后的 3 轮端到端 A9 压测 `.scratch/throughput-refactor/e2e-v7-runs`（R1–R2，起点 `rl-a9-five-v6/round-0051`，配置 `configs/rtxpro6000-a9-v7.json`）。

## 动机

单轮训练中 PPO Epoch 2 仅使用 GPU（CPU 16 核与 ~45 GiB RAM 闲置）。在 `main/ppo.py` 中通过 `TrainConfig.async_collection=true` 维护独立推理副本 `_CollectionActor`（禁用采样 CUDA 图录制以避免并发流冲突），在 Epoch 1 结束释放加载器后于后台线程和独立 CUDA stream 上预采下一轮首波 `runs-000`，以期将 Epoch 2 的 ~30s 隐藏在下一轮采样中。

## 做法

- 起点：`checkpoints/a10-v7-redesign/rl-a9-five-v6/round-0051`。
- 命令：`python -m main --device cuda iterate --config configs/rtxpro6000-a9-v7.json --characters Ironclad Silent Defect Regent Necrobinder --ascension 9 --runs-per-character 320 --workers 64 --window-shards 8 --fight-groups 64 --iterations 3`。
- 对比基线：阶段 01 单独实测 `v7`（2048 微批）热态 Epoch 2 为 `30.38s`（`2,966.5 dec/s`），`v6` R51 两波合计 `network_layers=5.5s`、`network_encoder=31.3s`。

## 结果

| 指标 | 无并发实测参考 | `async_collection=true` R2（热态） | 变化 |
| --- | :---: | :---: | :---: |
| 表面重叠 `prefetch_overlap_seconds` | `0.0s` | `77.9s` | — |
| PPO Epoch 2 耗时 | `30.4s` | **`80.3s`** | **+49.9s（慢 2.64×）** |
| 首波 `runs-000` 采样总耗时（87k dec） | `~105s` | **`150.7s`** | **+45s** |
| 采样 `network_layers`（8 层全局） | `5.5s`（CUDA Graph） | **`24.67s`**（无图 + 回退 eager） | **+19.2s（慢 4.5×）** |
| 采样 `network_encoder` | `31.3s` | **`54.31s`** | **+23.0s** |
| 峰值显存 | `40.4 GiB` | `58.6 GiB` | +18.2 GiB |
| R2 端到端有效吞吐 | `~360–400 dec/s` | `316.5 dec/s`（`258.9s`） | **净亏** |

同时运行日志触发 PyTorch Dynamo 告警并耗尽 `recompile_limit (8)`：
`torch._dynamo hit config.recompile_limit (8): function '_global_layers' ... last reason: 2/7: GLOBAL_STATE changed: grad_mode`

## 原因分析

1. **同进程 `torch.compile` 遭遇全局 `grad_mode` 翻转**：主线程训练（`grad_mode=True`）与后台线程采样（`inference_mode` / `grad_mode=False`）在同一 Python 进程中并发进入 `torch.compile` 包装的函数，导致 Dynamo 的全局 `grad_mode` 守卫频繁失效并撞爆 `recompile_limit=8`，将 `_global_layers` 等热路径打回 Eager 模式执行。
2. **被迫关闭采样 CUDA 图**：CUDA Graph 捕获不允许并发流工作，`_CollectionActor` 关闭图录制后 8 层全局层耗时从 `5.5s` 退化到 `24.7s`。
3. **Python GIL 与单卡 SM 争抢**：训练 Epoch 2、后台采集主循环、后台异步解包线程三方争抢同一把 GIL，同时单张 RTX PRO 6000 上 2048 微批训练已接近满载，插跑推理造成双向拖慢（两边合计多亏 ~95s，超过表面重叠的 77.9s）。

## 结论与后续

- 将 `configs/rtxpro6000-a9-v7.json` 的 `async_collection` 恢复为 `false`（保留 `TrainConfig.async_collection` 接口与单测，默认 `false`），恢复采样 CUDA 图与无冲突的 `30.4s` Epoch 2。
- 优先推进无并发冲突的确定性大头提速：采样预编码 `Observation` 旁路缓存直喂 Epoch 1（消除 65s 重复解析）以及 `observation()` 热点缓存（`compress_map` / `fields` / `turn_preview`）；若后续仍需采样-训练重叠，必须改为**独立 OS 进程**以彻底隔离 GIL 与 Dynamo 全局状态。

## 教训

1. **同一 Python 进程内严禁并发混跑带 `torch.compile` 的训练（`grad_mode=True`）与推理（`grad_mode=False`）线程**，否则会触发 Dynamo `GLOBAL_STATE changed: grad_mode` 打爆重编译上限并退回 Eager。
2. **并发重叠必须看净墙钟而非表面 overlap 秒数**：表面重叠 78s 但双边合计拖慢 95s 即为负优化。
