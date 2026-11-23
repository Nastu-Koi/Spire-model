# 结构 7 在 64 个并发引擎中捕获 CUDA 图

## 时间与来源

2026-11-23，游戏构建 24724944，RTX PRO 6000 Blackwell。[整局决策模型工单](../../.scratch/public-decision-architecture/spec.md)

## 动机

小批量采样能重放整段全局主干。训练默认有 64 个并发引擎，需要核对高并发时能否摊薄图捕获和填充的成本。

## 做法

五角色进阶 9 的 40 份第三幕存档，每份续玩 12 次。每组 480 次续局，独立启动 64 个引擎，使用同一份结构 7 随机权重，以 BF16 随机采样。测试普通前向、小批图和扩大分桶三种配置。小批图最多 16 行，第三次出现时捕获。扩大分桶可到 64 行，8 行以上向 4 的倍数补齐，最多 524,288 个注意力位置对，第六次出现时捕获。每种图均限 12 张。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python .scratch/public-decision-architecture/bench/native.py /tmp/v7-eager.json --engines 64 --repeats 12 --eager
python .scratch/public-decision-architecture/bench/native.py /tmp/v7-small.json --engines 64 --repeats 12 --force-graphs
python .scratch/public-decision-architecture/bench/native.py /tmp/v7-wide.json --engines 64 --repeats 12 --large-bucket-probe
```

## 结果

| 运行顺序 | 配置 | 决策数 | 秒数 | 决策/秒 | 重放 |
|---:|---|---:|---:|---:|---:|
| 1 | 普通 | 10,682 | 26.437 | 404.048 | 0 |
| 2 | 小批图 | 10,844 | 28.680 | 378.103 | 91 |
| 3 | 扩大分桶 | 10,089 | 25.914 | 389.333 | 196 |
| 4 | 小批图 | 10,368 | 27.119 | 382.310 | 46 |
| 5 | 普通 | 10,346 | 29.523 | 350.433 | 0 |

## 原因分析

第一组普通前向平均每批 23.791 帧。小批图只覆盖少量前向。扩大分桶增加了重放次数，吞吐仍落在普通前向两轮的波动范围内。随机续局的动作数和批次到达顺序也有差异。[逐组原始结果](../../.scratch/public-decision-architecture/verification.md)

## 结论与后续

扩大分桶只保存在探针中。并行续局超过 16 时默认走普通前向，小并发保留已验证的整段图重放。

## 教训

决定自动捕获策略时，需要在实际并发度下同时测量重放次数和原生续局吞吐。
