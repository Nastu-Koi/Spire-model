# 110 A9 五角色 v5 照搬 AlphaDefect 高熵系数（0.01 / 0.05）再次触发熵爆炸

## 时间与来源

- 时间：2026-12-03
- 来源：提交 `fe4189c` 后的运行 `runs/a10-v7-redesign/rl-a9-five-v5`（R001–R102），对照历史试错 [104](104-outside-entropy-coef-explosion.md)。

## 动机

在 `rl-a9-five-v2`（92 轮）与 `rl-a9-five-v4`（33 轮）中，使用 `combat_entropy=0.0003`、`outside_entropy=0.001` 时局外熵维持在 `0.16–0.17` 附近缓慢收窄，梯度分解测得熵项梯度模长仅 `0.0005`（远小于策略梯度）。参考 `AlphaDefect-Public`（Ironclad A10 68.4% 线上配置）使用 `combat_entropy=0.01`、`outside_entropy=0.05` 与 `T=1.0/1.0` 将局外熵维持在 `0.3–0.4` 的经验，尝试在 `configs/rtxpro6000-a9-v5.json` 中直接对齐该组高熵系数与温度。

## 做法

- 起点：`checkpoints/a10-v7-redesign/rl-a9-five-v1/current`（R385，5 角色 A9 FP32 greedy 37.6%）。
- 关键参数（`configs/rtxpro6000-a9-v5.json`）：
  - `combat_entropy=0.01`、`outside_entropy=0.05`
  - `combat_temperature=1.0`、`other_temperature=1.0`
  - `outside_pg_scale=1.0`、`ema_decay=0.999`、`critic_backbone_grad_scale=0.0`
  - `muon_lr=7.5e-5`、`head_lr=3.75e-5`、`backbone_lr=3.75e-5`、`critic_lr=5e-5`
  - `ppo_batch_size=65536`（全量对齐利用 ~85k 决策/轮）、`ppo_step_size=16384`、`max_grad_norm=2.5`
- 启动命令：
  ```bash
  PYTHONPATH=. /home/nastukoi/miniconda3/envs/sts2/bin/python -m main --device cuda iterate \
    --checkpoint checkpoints/a10-v7-redesign/rl-a9-five-v1/current \
    --config configs/rtxpro6000-a9-v5.json --ascension 9 \
    --characters Ironclad Silent Defect Regent Necrobinder \
    --output runs/a10-v7-redesign/rl-a9-five-v5 \
    --checkpoints checkpoints/a10-v7-redesign/rl-a9-five-v5 \
    --seed-root a10-v7-redesign-rl-a9-five-v5 \
    --dev-seeds runs/a10-v7-redesign/rl-a9-five-v1/dev-seeds.json \
    --workers 64 --forever
  ```

## 结果

`rl-a9-five-v5` 在夜间连续运行 102 轮后出现单调熵爆炸与采样胜率雪崩（R102 叫停）：

| 轮次区间 | 5 角色采样胜率（`T=1.0`） | `combat_ent` | `outside_ent` | `approx_kl` (E1) |
| --- | :---: | :---: | :---: | :---: |
| R001–R010 | 30.2%（574 / 1,900） | 0.451 | 0.185 | 0.0008 |
| R011–R020 | 28.8%（548 / 1,900） | 0.488 | 0.207 | 0.0006 |
| R021–R030 | 29.3%（556 / 1,900） | 0.532 | 0.246 | 0.0006 |
| R031–R040 | 27.6%（525 / 1,900） | 0.554 | 0.280 | 0.0005 |
| R041–R050 | 27.5%（522 / 1,900） | 0.603 | 0.352 | 0.0005 |
| R051–R060 | 22.5%（427 / 1,900） | 0.652 | 0.485 | 0.0005 |
| R061–R070 | 16.1%（306 / 1,900） | 0.707 | 0.650 | 0.0006 |
| R071–R080 | 12.6%（239 / 1,900） | 0.743 | 0.721 | 0.0004 |
| R081–R090 | 9.5%（180 / 1,900） | 0.755 | 0.742 | 0.0004 |
| R091–R100 | 11.4%（216 / 1,900） | 0.758 | 0.741 | 0.0005 |
| R101–R102 | 10.5%（50 / 475） | 0.756 | 0.773 | 0.0005 |

- 末期（R96–R102）各角色采样胜率全线塌陷：Defect 18.2%、Silent 12.6%、Ironclad 10.5%、Regent 9.8%、Necrobinder 7.7%。
- 同期验证了推理侧独立 `torch.compile(dynamic=True)` + `2 ms` 凑批有效：R2 稳态采样 `runs-000` 由 `69.5s / 605 dps` 提速至 `57.5s / 761 dps`（`choosing` 由 `43.7s` 降至 `28.7s`），该工程改动保留。

## 原因分析

1. **跨轮策略梯度抵消 vs 熵梯度确定性累加**：在本仓库 5 角色共享 v7 架构与大批量更新（`ppo_step_size=16384`，`approx_kl ≈ 0.0005`）下，跨轮策略梯度噪声较大（此前实测 `OUTSIDE` 同角色跨轮余弦仅 `+0.053`），多轮间大量相互抵消；而 `-c · H` 的熵梯度在每一步都是严格同向的确定性推力（持续压平分布）。
2. **与 AlphaDefect 的不可直接照搬性**：AlphaDefect 为单角色独立网络，且其单步有效 KL（`0.002–0.006`）为本运行的 4–10 倍，策略梯度足以与 `0.01 / 0.05` 的熵推力抗衡；在本仓库中 `0.01 / 0.05` 过大了约 1 个数量级，导致 R50 后 `outside_ent > 0.35`、`combat_ent > 0.60` 触发不可逆的策略随机化雪崩。

## 结论与后续

- 叫停 `rl-a9-five-v5`（R102），保留推理侧 `torch.compile` 与凑批优化。
- 将 `configs/rtxpro6000-a9-v5.json` 的熵系数恢复为原设定 `combat_entropy=0.0003`、`outside_entropy=0.001`。

## 教训

1. **不同代码基/不同优化器与 KL 量级下，严禁直接照搬外部项目的熵正则系数**；即便在 [104](104-outside-entropy-coef-explosion.md) 的 A0 阶段已验证 `0.01 / 0.05` 会引发熵爆炸，切换到 A9 大批量 + `critic_backbone_grad_scale=0.0` 后依然成立。
2. **熵系数调整必须小步试探或配目标熵上限保护**：观测到单调熵爬升（如连续 20 轮 `outside_ent` 上涨且采样胜率同步下滑）时应尽早止损，不应放任跨夜跑到 `0.7+`。
