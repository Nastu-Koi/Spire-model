# 98 为每个战斗候选结算到回合末

## 时间与来源

2026-11-25，六角色 A10 公开输入调整。[工单 02](../../.scratch/asymmetric-gae-upgrade/issues/02-deterministic-preview-and-wide-shallow-model.md)

## 动机

用同一组生命指标帮助策略比较出牌、喝药、选牌与立即结束回合。

## 做法

为每个候选应用该动作，再展开当前回合余下的自动效果、敌方行动与自动战后回血。已知随机效果按公开概率加权，牌序只部分已知时对每步可行牌等权。六角色各取四个工程种子，把同一批公开帧分别交给原版和直接效果编码器。计时只覆盖 Python CPU，完整观测抽取其中 100 帧。以下命令在工单目录运行，`PYTHONPATH` 指向仓库根目录。

```bash
python measure_preview_cost.py --frames results/a10-preview-paired-frames.json.gz \
  --previous-kernel results/a10-per-candidate-kernel.py.gz --out results/a10-direct-preview-cpu.json
```

## 结果

原版在 646 帧的 2,798 个非结束候选中给出 1,941 个回合末 HP，296 帧有两个以上不同的候选均值。新旧编码器对全部 646 帧的当前局面给出相同结果。预览内核中位数从 0.1104 ms 降到 0.0481 ms，P95 从 0.2056 ms 降到 0.067 ms。完整观测编码中位数从 1.1012 ms 降到 1.0019 ms。回合末预测对通关率的影响未测量。[候选覆盖记录](../../.scratch/asymmetric-gae-upgrade/results/a10-preview-cpu-cost.json) [配对 CPU 计时](../../.scratch/asymmetric-gae-upgrade/results/a10-direct-preview-cpu.json)

## 原因分析

每个候选都触发一次后续事件推演。对会抽牌或再选牌的动作，成本还随可达分支增加。可选的后续决策也要求编码器提前约定一个选择基线。

## 结论与后续

已删除手动动作触发的回合末推演。当前局面保留一次生命范围，候选提供当前可见的直接后果。玩家作出选择后，在新决策帧计算新的生命范围。

## 教训

分别计时预览内核和完整观测编码，并在同一批帧核对保留字段。内核耗时变化不能直接当作整局采样吞吐变化。
