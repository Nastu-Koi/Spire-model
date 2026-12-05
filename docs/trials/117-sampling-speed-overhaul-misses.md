# 117 采样提速专项中证伪与回退的做法（全双工多引擎、高并发超配、递归冻结缓存键与训练锁页环阻塞）

## 时间与来源

- 时间：2026-12-05
- 来源：本地工单 `.scratch/sampling-speed-overhaul/spec.md`；基线权重 `checkpoints/a10-v7-redesign/rl-a9-five-v11/round-0071`（A9 五角色，WSL2 + AMD Ryzen 9 9950X 16 核/32 线程 + RTX PRO 6000 Blackwell）。

## 动机

在通过纯 GPU 理论上限压测确认 `choose()`（稳态 10% 新 token）可达 `5,831–19,720 dec/s`（远高于基线采样 `745–795 dec/s`）后，针对 Collector 单线程壁与 Worker 16 核 CPU 壁并行开展系统化优化；其中若干备选方案在实测中出现负收益或训练退化，予以回退并记录。

## 做法

1. **单进程全双工多引擎（`4 engines/process`）**：在 `Samplers` 的 `_Waiting` 中拆分发送与专用 `recv_loop` 线程并加序列号标签（消除历史工单 42 的同步队头阻塞），在 `w=64/p=16` 与 `w=96/p=24` 上测试减少进程数与管道数。
2. **提高并发进程数（`w=72/80/96/128`, `p==w`）**：在 Collector 加速至 `11–15 ms/pass` 后，尝试增大并发引擎数拉高单批决策数，并搭配 Collector `torch.set_num_threads(1)` 与 Worker `os.nice(10)`。
3. **Worker `entity_key` 递归元组冻结 + 延后清缓存（`release_every=4`）**：在 `fields.py` 用 Python 递归 `_freeze_value()` 替代 `repr(entity)` 避免 `TypeError` 异常，并将整局波每局释放缓存放宽至每 4 局释放一次。
4. **通用 `_HostPinnedRing` 覆盖训练大微批（`MAX_NUMEL=4,194,304`, `MAX_SLOTS=16`）**：在 `encoding/batch.py` 的 `_move()` 中对所有 `≤ 4M` 元素 CPU 张量启用 16 槽锁页环。

## 结果

在固定 125 局热态五角色基准（65 局预热 + 125 局实测，`round-0071` 权重）与真实 380 局 + 640 战斗组 `iterate` 轮次上实测：

1. **全双工多引擎（`4 engines/process`）**：
   - `w=64 p=64` 单引擎单进程：`991.3 dec/s`（`dec/pass=17.61`, `cpu=70.5%`）
   - `w=64 p=16` 全双工 4 引擎：`672.1 dec/s`（`-32.2%`，`dec/pass=9.30`, `cpu=53.1%`）
   - `w=96 p=24` 全双工 4 引擎：`764.6 dec/s`（`dec/pass=13.53`）
2. **高并发单引擎超配（`w > 64`）**：
   - 阶段一后：`w=64` `1,059.8 dec/s`（`.NET engine=5.86 ms/dec`）→ `w=80` `1,017.3 dec/s`（`engine=9.08 ms/dec`）→ `w=96` `911.6 dec/s`（`engine=14.60 ms/dec`）→ `w=128` `787.5 dec/s`。
   - 阶段五（Worker 纯 Python 减负 38%）后单峰更清晰：`w=48` `1,114.7` → `w=56` `1,200.4` → `w=64` `1,218.2` → `w=72` `1,176.9 dec/s`。
3. **`_freeze_value` + `release_every=4`**：
   - 对比前版 `w=64`（`1,059.8 dec/s`, `observation=5.02 ms/dec`, `memAvail=31.9G`），改动后反降至 `971.4 dec/s`（`-8.3%`），`observation` 恶化至 `7.14 ms/dec`，`memAvail` 骤降 8.4 GB 至 `23.5G`。回滚该三项仅保留 `frames.py`/`scalar_field` 后立刻升至 `1,081.3 dec/s`、`memAvail=32.6G`。
4. **通用 `_HostPinnedRing` 影响训练**：
   - 真实 `iterate` R02 中 `ppo_epochs` 从基线 `R71` `[91.6s, 76.7s]` 恶化至 `[107.6s, 90.9s]`（`ep1 +14.2s`），且首次进入非 `inference_mode` 复用时触发 `Inplace update to inference tensor outside InferenceMode`。限定 `torch.is_inference_mode_enabled()` 且 `numel <= 65536` 并在 `inference_mode(False)` 下分配后，冷启动 R03 `ppo_epochs=[135.1s, 85.1s]` 与基线冷启动 `v11 R01/R03` `[128.6–129.5s, 84.6–85.3s]` 对齐。

## 原因分析

1. 即使消除 IPC 队头阻塞，4 个引擎线程仍竞争同一 Python 解释器 GIL（`observation`/`cleaning`/`wire_packing`/`handing_over` 占 Worker CPU 约 60%），单引擎步耗时翻倍导致 `dec/pass` 腰斩。
2. 16 物理核（32 SMT 线程）在 `w=64`（64 Python + 64 .NET = 128 进程）时物理核已满载；超过 64 进程不增加物理算力，反而加剧 .NET GC 与 L3 缓存争抢，使单步引擎耗时从 `5.8ms` 涨至 `14.6ms`。
3. Python 递归构造嵌套元组慢于 C 实现的 `repr()` 且对象数暴涨，叠加 `release_every=4` 导致长波中内存未及时回收、触发全堆 GC 停顿。
4. 训练单个微批含 >25 个张量，超出 16 槽锁页环容量，导致每微批中途调用 `cand_ev.synchronize()` 阻塞整条 GPU 训练流水线。

## 结论与后续

以上 4 项负收益做法均已回退或限定作用域。主线保留并落地：跨进程 `SharedBank` 静态前缀缓存、`SamplingGraphs` 全路径与 `choose_table` 融合 Mega-Graph、CPU 组装零核 `wire.unpack`、连续 1D 真异步 `_readback_pool`、零 `poll` 单引擎排空、Collector `torch.set_num_threads(1)`，以及 Worker 侧 `frames.py`/`entity_fields`/`encode_private`/`step_meta` 优化；在保持 `w=64` 不变下，真实 A9 五角色整轮采集由 `295.6–310.3s`（`666–745 dec/s`）提速至 `212.3–218.7s`（`968–1,034 dec/s`，`runs-000` 达 `1,124 dec/s`、`practice` 达 `842 dec/s`）。

## 教训

- WSL2 下任何非连续二维切片的 `host.copy_(cuda_tensor, non_blocking=True)` 都会退化为全 GPU 同步（重队列下 `21.9ms` vs 连续 1D 视图 `0.188ms`），必须保证源与目标均连续。
- 16 核单机上多进程采样存在明确的双壁（Collector 发射壁 + Worker 16 核 CPU 壁），单靠堆并发数无法绕过物理核上限；且任何用于推理的共享缓冲环必须严格隔离训练路径与 `inference_mode` 张量生命周期。
