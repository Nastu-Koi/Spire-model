# 隔离 Rust 张量编码内核与路线三物理天花板评估

- **时间**：2026-12-02
- **来源**：`.scratch/rust-encoding-experiment/spec.md`、`main` 提交 `f0a35ac`
- **状态**：未接入主线（保持原生 `AlphaEngine` + 单一 Python 编码路径）

## 动机

评估是否值得将 `Spire-simulator`（Rust 独立模拟器）与 `Spire-model/main/encoding/`（6,261 行 Python 编码）及 `spire_sim/`（1,469 行 Python 观测拼装）整体下沉到 Rust 进程内直出张量，以换取采样吞吐大幅提升。

## 做法

1. 在隔离目录 `.scratch/rust-encoding-experiment/spire_fast_enc/` 使用本地离线 `rustc 1.99.1` 编译 `cdylib` 动态库 `libspire_fast_enc.so`（不引入外部依赖），实现 `fields_of` + `scalar_field` + `attributes` + `vocabulary.encode` + `field_tensors` 并零拷贝输出至 `torch.from_numpy`。
2. 在 R385 真实分片的 500 帧（51,357 个实体）上与 `f0a35ac` 后的 Python 路径做逐位一致性（`torch.equal`）与耗时对比。
3. 在 RTX PRO 6000 上对 `f0a35ac` 后的原生 64 引擎 A9 采样运行 `probe_sampling.py`（95 局、43,323 决策），结合 `107-round-speed-misses.md` 的纯采集器上限核算路线三全量落地的物理天花板。

## 结果

| 项目 | 实测结果 |
| --- | --- |
| Rust `cdylib` 逐位一致性（500 帧 / 51,357 实体） | `mismatches = 0`（100% `torch.equal`） |
| `fields_of + field_tensors` 耗时对比 | Python 冷态 `0.352 ms/frame`，Python 热态（`FieldRow` 缓存）**`0.191 ms/frame`**，Rust `cdylib`（JSON → 张量，无跨帧缓存）`0.439 ms/frame`（慢 `2.3×`） |
| `f0a35ac` 后 64 引擎 A9 采样（`sampling-f0a35ac.json`） | `observation` `6.72 → 4.00 ms`（-40.5%），`preparing` `8.09 → 4.61 ms`（-43.0%），30–45 s 热态稳态达 **`992.7` 决策/秒** |
| 单采集器自身上限（见 `107` 与 `sampling-f0a35ac.json`） | `choosing_seconds` 占 `40.16 s`、`unpacking_seconds` 占 `12.69 s`，纯采集器上限为 **`1,161–1,393` 决策/秒** |

## 原因分析

1. 经过 `f0a35ac` 的 `FieldRow` 预编码缓存优化后，热态 Python 编码几乎只剩数组切片拷贝；只要跨 FFI 边界还经过 JSON 解析，Rust 反而慢于热态 Python。
2. 64 引擎热采样在 `f0a35ac` 后已达 `~993` 决策/秒，逼近单采集器 GPU 前向极限（`1,161–1,393` 决策/秒）。即使把 64 个采样进程（引擎 + 7,700 行编码）全部压到 `0 ms`，单波热采样也仅能从 `~48 s` 压到 `~32–36 s`（每轮省 ~12–16 s），叠加更新侧 2 个 epoch 的纯 GPU 时间（~38–40 s），整轮仅再快约 `18%`，远非 2–3×。
3. 独立 Rust 模拟器本身存在长尾结算偏差风险（如 R1/R2 实采曾暴露未映射状态与分支回归），叠加 Python/Rust 双份编码同步维护成本，极易引入静默的训练-推理不一致。

## 结论与后续

不投入路线三全量重写，保持原生 `AlphaEngine` 与单一 Python 编码路径，隔离实验保留在 `.scratch/rust-encoding-experiment/`（不入库）。

## 教训

- 做跨语言重写前，先用已优化后的热态单帧与整波采集器上限做 Amdahl 核算；上游优化已经把采样推近单 GPU 采集器极限时，重写 CPU 侧收益会急剧递减。
