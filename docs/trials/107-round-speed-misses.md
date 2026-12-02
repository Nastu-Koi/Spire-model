# 五角色 A9 每轮提速里没收益的做法

- **时间**：2026-11-30
- **来源**：`.scratch/speed-bottleneck/spec.md`（瓶颈分解见同目录 `findings.md`）；探针原始输出在 `.scratch/speed-bottleneck/*.json`、`*.log`；探针脚本 `probe_{loader,collector,sampling,gae,practice,compile}.py`，都经 `run_guarded.sh` 运行
- **状态**：部分有效。采用的做法：加载器的 feeder 解码与打包重叠、尾批单独成进程；采样价值头不再向设备询问有没有战斗行；GAE 读图引擎在解码前后台启动、逐分片读图；练习入场估值每块一个加载进程；`field_tensors` 用 numpy 一次写入；forkserver 进程池的工人只用 1 个 intra-op 线程（现状见 [learn](../implementation/learn.md)、[play](../implementation/play.md)、[encoding](../implementation/encoding.md)）。采用后，r15 离线复测：加载器 `stream()` 55.1／57.0 → 30.9／31.9 s，GAE 定价 20.1／21.3 → 11.7–13.1 s，练习规划 8.3／8.5 → 4.1／4.3 s（热态）；逻辑批组成、优势与目标、规划出的入场点都与改前逐位相同。本文记的是其余没有收益的尝试。

## 动机

`runs/a10-v7-redesign/rl-a9-five-v1`（结构 7，8×384，64 引擎，每轮 95 局 + 64 场练习，批 32,768，2 个 epoch）每轮约 184 s：整局采样 66.9 s、第 1 个 epoch 62.1 s、GAE 20.7 s、第 2 个 epoch 19.9 s、练习规划 9.1 s、练习采样 5.8 s。用户要求按瓶颈清单逐项验证、修改、复测。约束：不改 `loader_feeders` 与 `window_shards`（改了无法续跑），加载器逻辑批组成、GAE 优势、练习规划都必须与改前相同。

## 做法

- 加载器：`probe_loader.py` 在 r15 上只跑 `stream()`（不接 GPU），按同一种子比 32 个逻辑批的 (run, index) 集合与逐批张量摘要。
- 采集器：`probe_collector.py` 固定 600 遍只测采集器；`probe_sampling.py`／`run_warm.sh` 在同一个池里跑两波 64 引擎整局采样，取第二波（热引擎）5–45 s 稳态的决策/秒。
- GAE：`probe_gae.py` 在 r15（runs-000 + practice）上复算，拦下 `advantage.write` 取摘要；扫解码进程数与读图引擎数。
- 练习规划：`probe_practice.py` 做 `recent_entries` → `entry_values` → `choose_starts`，对入场与估值取摘要。
- dynamo 重编上限：`probe_compile.py default|raised` 在内存里跑 r15 的两个 epoch。

## 结果

| 尝试 | 结果 | 结论 |
| --- | --- | --- |
| `torch._dynamo` 重编上限从 8 调到 64（训练第 1 轮日志里 `_global_layers` 撞上 8 个变体） | 第 2 个 epoch 20.74 对 20.65 s；只有 1 个变体落到 eager | 不改 |
| 加载器打包进程降优先级（`PACKER_NICE`） | 无收益 | 已撤 |
| 加载器同时打包的窗口数 `PACKING_WINDOWS=1` | `stream()` 37.2／38.8／37.1 s，对 `=2` 的 34.1 s；`=2` 的 MemAvailable 低点 31 G，比 `=1` 少约 4 G | 取 2 |
| 去掉价值头的 `in_combat.any()` 设备同步，改由线包的主机标志判断 | 只测采集器 946–1146 → 1161–1393 决策/秒（+15%），输出 `torch.equal`；热引擎一波 765.5 → 763.1／783.0，不变 | 保留（采集器自身变快），但不提升一波的吞吐 |
| `batch._move`、`wire._joined` 复用锁页暂存缓冲 | 估算每遍省约 0.12 ms，约 1% | 未实现 |
| 采集器先答完上一遍再发下一遍 | 751 决策/秒 | 否决 |
| 采样进程 nice 5 | 790.9 决策/秒 | 否决，在跑间差内 |
| 采集进程独占物理核 0（逻辑 CPU 0、1） | 290 决策/秒：采集进程连同它的 torch 线程挤在 2 个逻辑核上 | 否决 |
| 采集进程 torch 线程 1 对 4 | 835 对 820 决策/秒 | 不改，在跑间差内 |
| GAE 解码进程／读图引擎数扫描 | 8/8：14.4／14.7 s；8/16：14.3／14.4；20/16：13.9／13.5；16/24：14.5／15.0；16/16：13.6／12.6／12.8。MemAvailable 降幅：改前约 7 G，8/8 约 5 G，16/16 约 10 G | 取 16/16；GAE 不是一轮的内存低点（40 G 对加载器 31 G） |
| 练习入场加载进程上限 16（尚未改 `field_tensors`） | 8.9／7.1／7.5 s；上限 24（r15 为 17 个进程）连同 `field_tensors` 改法 8.3／6.2／6.4 s | 取 24 |
| 练习加载结果改用 `torch.save` 字节传回，避开共享内存拷贝 | 约省 0.5 s | 未采用：根因是工人线程池争核，改 1 个线程后不需要 |
| microbatch 改 16-aligned 细粒度 + 32 样本跨桶切分（r385 16 逻辑批 GPU 复测） | `pairs` 1.989x → 1.266x，但 microbatch 55 → 100，热态 GPU 反由 4.54 s 退化到 5.97 s | 已撤：RTX PRO 6000 受 kernel launch 调度而非 FLOPs 限制；改为仅去 `action_pad` 虚胖（51 micros，`pairs` 1.618x，4.39 s） |

## 原因分析

- **采样一波受采样进程的 CPU 限制，不受采集器限制**：采样进程每个决策自己的 CPU 约 28 ms（observation 5.8、preparing 6.6、引擎 6.1、清洗 2.6、wire 2.1、解析 1.3 ms），64 个进程把 16 个物理核用满。采集器在一波里每遍 24.6 ms，只测采集器时约 13 ms，多出的部分是争核。采集器变快只让每遍带的决策变少，吞吐不动；调优先级、换线程数、改发送顺序都是在分同一份 CPU。
- **独占核反而更慢**：采集进程不只一个线程，钉到 2 个逻辑核上，它自己的 torch 线程互相抢。
- **加载器的剩余关键路径**：三窗口 feeder 顺序解码，`orjson.loads` 占解码 81%（约 1.5 ms／项）。打包已和解码重叠，打包进程的优先级不在关键路径上。
- **GAE 进程数**：解码与读图重叠后，读图引擎在争核下每次读约 48 ms（单独约 20 ms），加引擎只加争用；解码进程加到 20 与 16 差别在跑间差内，内存却多。
- **`torch.save` 那 0.5 s 的来源**：从 forkserver fork 的进程默认每核一个 intra-op 线程（16 个），十几个工人同时 `clone`／`share_memory_` 结果张量时线程池互相争核。微基准：每进程 40 个张量共 8 MB，单进程 13 ms，17 个进程同时 2.85 s；`file_system` 与 `file_descriptor` 一样慢，普通 `clone()` 也 2.7 s，原始 /dev/shm 写与匿名内存都不慢。字节传输绕开了张量拷贝，所以快；把线程设为 1 才是对因的修法，它同时让 GAE 与加载器变快。

## 结论与后续

- 上表做法的代码都已撤回或没写进仓库；采用的做法写进了 learn、play、encoding 的实现文档。
- 采样侧的下一个杠杆是采样进程每个决策的 CPU（observation 与 preparing 共约 12 ms），不是采集器；练习规划剩下的约 3 s 也是同一类观测解析。
- GAE 读图可借用采样池闲着的 64 个引擎，要跨 play／learn 改接口，未做；常驻读图引擎属以内存换时间，不做。

## 教训

- 先确认一波被谁限制再改：只测采集器的 +15% 在整波里一点都没体现。整机 CPU 饱和时，以热引擎稳态吞吐为准，跑间差约 ±3%。
- 多进程拷贝张量慢时先看每个进程的 intra-op 线程数。forkserver 子进程不继承调用方的 `torch.set_num_threads`，要在池的 `initializer` 里设。
