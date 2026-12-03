# 113 采样旁路 pickle 缓存 Python Observation（replay-cache）导致体积膨胀 4.3 GiB 与加载反慢

## 时间与来源

- 时间：2026-12-03
- 来源：提交 `4f13a39`、`628984b` 后的 2 轮端到端 A9 压测 `.scratch/throughput-refactor/e2e-v7-rc-runs`（R1–R2，起点 `rl-a9-five-v6/round-0051`，配置 `configs/rtxpro6000-a9-v7.json`），对照组为无缓存的 `.scratch/throughput-refactor/e2e-v7-clean-runs`。

## 动机

干净版 `v7` R2 中 Epoch 1 耗时 `83.4s`（`wait=22.6s`），而纯 GPU Epoch 2 仅需 `31.5s`。单窗剖面显示 90k 决策在 Epoch 1 重新执行 `gunzip + orjson.loads`（93 CPU·s）与 `observation()`（178 CPU·s）共占加载器 71% CPU 工作量。因此尝试在采样 worker 中将已算好的 `Observation`（剥去 `_source`）连同 `mask/label/drawn/privileged_row` 按局 `pickle.dumps` 写入临时旁路文件 `replay-cache/<shard>.rc`，供 Epoch 1 直接反序列化跳过 JSON 解压与 `observation()`。

## 做法

- 新增 `main/data/replay_cache.py`，在 `main/play/sampling.py` / `rollout.py` / `groups.py` 旁路写入无压缩 pickle 缓存，在 `main/learn/loader.py` / `main/network/policy.py` 命中缓存直接进入 `collate()`，每轮 `fit_epochs` 结束后删除 `replay-cache/`。
- 在同配置 `configs/rtxpro6000-a9-v7.json`（`async_collection=false`）下跑 2 轮真实 A9 五角色压测对比 R2 热态耗时与内存。

## 结果

| 指标（R2 热态，90,112 训练决策） | 对照组（无 `replay-cache`） | 开启 `replay-cache` | 变化 |
| --- | :---: | :---: | :---: |
| `runs-000` 目录总磁盘占用 | `~180 MiB` | **`4.3 GiB`** | **×24 膨胀** |
| Epoch 1 期间主机 `MemAvailable` 最低点 | `26 GiB` | **`11 GiB`** | **多占 ~15 GiB RAM** |
| PPO Epoch 1 总耗时（`wait_seconds`） | `83.4s`（`22.6s`） | **`101.1s`**（`32.5s`） | **+17.7s（反慢）** |
| PPO Epoch 2 总耗时 | `31.5s` | `39.7s` | +8.2s |
| 单轮端到端总耗时（有效吞吐） | **`269.7s`（`334.1 dec/s`）** | `299.4s`（`301.0 dec/s`） | **+29.7s（反降 10%）** |

## 原因分析

1. **按局 pickle 破坏进程内跨帧引用共享**：内存中的 `Observation.tokens`（大量 `Field`）与 `Observation.effects`（完整规则树 `Effect`）原本通过 `entity_fields`、`rules.program` 与 `maps` 的进程内缓存跨帧共享同一对象引用。按每局独立 `pickle.dumps` 后，原本只有几千份的对象在 90,000 帧里被重复展开拷贝了 90,000 份，导致单波旁路文件膨胀至 **`4.3 GiB`**。
2. **反序列化数千万 Python 小对象的 CPU 与内存代价高于重算**：4 个 feeder 进程 `pickle.load` 4.3 GiB 千万级 Python dataclass 实例，触发剧烈堆内存扩张（额外吃掉 15 GiB RAM，迫使系统换页）和 GC/fork 拷贝压力，反而比直接读 ~150 MiB `.jsonl.gz` 并在各进程内命中共享缓存更慢。

## 结论与后续

- 完整回滚 `4f13a39` 与 `628984b`，移除 `main/data/replay_cache.py` 及相关旁路读写代码，恢复干净最优基线（`269.7s` / `334.1 dec/s`，`MemAvailable = 26 GiB`）。
- 若后续仍要做零重算训练直传，**严禁序列化 Python `Observation`/`Field`/`Effect` 对象图**，必须使用跨帧去重后的紧凑扁平整数/浮点数组（类似 `wire.pack` 的 3 个一维 numpy 数组，90k 帧控制在 ~200 MiB 以内）。

## 教训

1. **不要直接 pickle 含大量共享引用的 Python 复杂对象图来做跨进程/磁盘缓存**——失去引用共享后体积会放大 20× 以上，反序列化内存与耗时全面倒挂。
2. 任何缓存提速必须同时验收**真实全量磁盘体积、内存余量与端到端 R2 墙钟**，不能只看小样本单测。
