# 100 局部共享编码器放进 BF16 自动混合精度

## 时间与来源

2026-11-25，v0.114.0 全链路吞吐优化实测。

## 动机

64 进程热态采样中 `network_encoder` 占 GPU 采集线程前向耗时的约 51%，尝试让 `SharedEncoder` 在 `encoder_precision="inherit"` 下继承 CUDA BF16 autocast（仅保留 `numeric_features` 与 `EncoderTables` 存储为 FP32），以降低采样与训练前反向耗时。

## 做法

在 `main/network/model.py` 中移除 `PolicyNetwork.hidden` / `_entities` 对 `encoder.encode(batch)` 的 `autocast(enabled=False)` 屏障，仅将 `_field_input` 保留在 FP32，并在 `index_copy_` / `index_add` 处按目标张量精度转换。在 RTX PRO 6000 Blackwell 上使用同一命令对照测试：

```bash
PYTHONPATH=. python .scratch/asymmetric-gae-upgrade/profile_training.py /tmp/spire-perf-opt4 --waves 3 --size 4096
```

## 结果

| 指标 | FP32 `SharedEncoder`（对照） | BF16 `SharedEncoder`（实验） |
| --- | ---: | ---: |
| 热波 `runs-001` 采样吞吐 | 729.8 决策/秒（`network_encoder` 0.476 ms/决策） | 559.7 决策/秒（`network_encoder` 0.646 ms/决策） |
| 热波 `runs-002` 采样吞吐 | 711.0 决策/秒（`network_encoder` 0.499 ms/决策） | 665.2 决策/秒（`network_encoder` 0.541 ms/决策） |
| PPO `epoch_2` 纯 GPU 更新（4,096 决策） | 2.05s（13 微批） | 3.89s（32 微批，含小粒度打包影响） |

## 原因分析

`SharedEncoder` 局部宽度为 `192`、每次采样的新增实体/规则分组很小，属于小算子发射受限而非张量核计算受限。`EncoderTables` 与 Triton 数值展开核均为 FP32，开启编码器 BF16 autocast 反而为每个小分组引入额外的 `FP32 ↔ BF16` 转换核，拖慢了采样与训练。

## 结论与后续

已完全回退该改动，`PolicyNetwork.hidden` 与 `_entities` 维持 `SharedEncoder` 在 FP32 下执行；全局 8×384 主干继续使用 BF16。

## 教训

对 `local_size=192` 的小宽度局部编码器，混合精度转换开销高于算子提速；采样和训练提速应继续聚焦于减少重复编码（跨波 `EncoderTables` 复用）、压低加载器打包延迟与跨轮保活引擎。
