# 结构 7 的 GPU 实体引用累加

## 时间与来源

2026-11-23，游戏构建 24724944，RTX PRO 6000 Blackwell。[整局决策模型工单](../../.scratch/public-decision-architecture/spec.md)

## 动机

同一帧在同一权重下重复打分，应能区分编码自身的波动和 CUDA 图引入的差异。

## 做法

最初使用 CUDA 的 `index_add` 汇入同一实体的多条引用。固定 28 个战斗或局外决策，保持缓存命中和输入尺寸一致，重复九次。分别固定主干输入、固定各层关系偏置、启用 PyTorch 确定性算法，比较所有合法动作的对数概率。[重复对照](../../.scratch/public-decision-architecture/bench/repeat-probe.py)

## 结果

主干输入 FP32 的最大差分别是 7.15e−7 和 5.96e−7，16 层关系偏置相同。单独固定偏置时，战斗和局外的 BF16 前向对数概率仍可分别相差 0.00298 和 0.00340。固定主干输入时，两者均逐值相同。原先的固定批次对照在没有捕获图的 28 行里也出现首选不一致。[当时的各批结果](../../.scratch/public-decision-architecture/bench/earlier-fixed-frames.json)

## 原因分析

多个引用指向同一实体时，浮点原子加法的次序可变。局部 FP32 结果在 BF16 舍入边界两侧时，后续各层会放大差别。

## 结论与后续

结构 7 的 CUDA 路径改为按目标稳定排序和分段求和，重放与普通前向共用。最终四种批量、两个场景的全部合法动作对数概率逐值相同。[最终各批结果](../../.scratch/public-decision-architecture/bench/fixed-frames.json)

## 教训

核对计算图时需要加入同形状的普通前向重复对照，再分别检查局部输入和全局层。
