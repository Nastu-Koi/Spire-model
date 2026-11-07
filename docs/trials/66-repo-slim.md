# 仓库精简：只留 ppo-one 主线

- **时间**：2026-11-07
- **来源**：`.scratch/repo-slim/spec.md`；删除提交 `9315b46`（前一提交 `c102430` 补了试错 59–64）。删除前的代码可以用 `git show 59757ff:<路径>` 查看。
- **状态**：代码已删除。只保留 ppo-one 主线：一个 450M 网络、全角色整局 PPO、价值网络基线、局外轮与战斗轮交替，蒸馏起点也保留。`combat_solver_cli/`、`spire_codex_data/` 与 Steam 接管保持原样，仍然可用（用户 11-07 定）。

## 动机

探索阶段在 `main/` 里留下了大量默认关闭的功能。`iterate` 的设置有八十多个字段，正在跑的 ppo-one 只用到其中二十个左右。主线的驱动和价值网络还放在 `.scratch` 的脚本里，靠猴子补丁接上 `main/`。

导入图分不出哪些是主线：`main/iterate.py` 与 `main/cli.py` 在模块顶层导入了全部实验模块。所以只能按实际运行到的分支来判断。用户 11-07 要求只保留当前主线，其余功能删除，并写入试错记录。

## 做法

1. 先补试错记录（59–64），再删代码；删完补上 67（成长奖励），并把与 43 重号的 Steam 录制改为 65。
2. 主线并入 `main/`：
   - `ppo_run.py` 与 `ppo_pretrain.py` 合成 `main/iterate.py` 与 `main/learn/value.py`（命令 `iterate`、`value-pretrain`）；
   - 蒸馏脚本并入 `main/distill.py`；
   - 按敌血定价的死亡价并入 `costs.ByEnemies`；
   - 评估改用 `evaluate`，只写每局摘要；
   - 人类战斗基准的表格并入 `fight-eval`（输出 `report-human.md`）。
3. 删除的功能与对应的试错：

| 功能 | 删除的代码（举要） | 试错 |
| --- | --- | --- |
| 幕组 GRPO：按幕切段、组基线、岭回归、熵护栏（`--min-entropy`），以及 `sample_groups`、`resume_jobs` | `play/groups.py` 的大部分、`learn/groups.py`、`learn/features.py`、`segments.returns`／`fit` | [21](21-seed-group-baseline.md)、[22](22-two-level-chain.md)、[23](23-natural-fork-tree.md)、[25](25-full-lr-grpo.md)、[32](32-v12-v16-plateau.md)、[64](64-two-network-ppo.md) |
| 波份额与来源份额、混合批（逐轮战斗示范、示范的 NLL） | `learn/mixed.py`、`learn/combat_demos.py`、`demos/rounds.py`、`play/demo_picks.py`、`batches.stream_shares` | [26](26-equal-wave-shares.md)、[61](61-round-combat-demos.md)、[62](62-source-shares.md) |
| 稠密奖励、剩血奖励、成长奖励 | `learn/dense.py`、`segments.dense_returns`、`costs.Growing`、`fights` 的成长记账 | [40](40-habit-bias.md)、[59](59-dense-rewards.md)、[67](67-growth-bonus.md) |
| 局外探索与先验提议（采样的 PRIOR 通道）、探索步按得分学 | `RolloutRunner.explore_*`、`Choice.explored`、`Decisions.explore`、`clipped` 的 explored 分支 | [33](33-potion-exploration.md)、[36](36-explored-dual-clip.md)、[60](60-outside-exploration.md) |
| 回溯分叉、按名次分叉、决策级 Q、入场池、开方缩放、战斗 KL 与多遍 | `play/fight_groups.py` 的分叉部分、`learn/fight_groups.py` 的分叉诊断、`Decisions.rank`、`Choice.forked` | [41](41-died-segment-hindsight.md)、[48](48-fight-sqrt-scale.md)、[49](49-fight-volume-turn-forks.md)、[52](52-q-forks-training.md)、[57](57-arms-vs-points-offline.md) |
| 药价拟合与药价点 | `learn/potion_prices.py`、`play/potion_value.py` | [58](58-fight-price-gradient-agreement.md)、[63](63-fitted-potion-prices.md) |
| 两个网络的整局 PPO（局外网络与战斗网络） | `.scratch` 的 `ppo_run.py`、`hybrid_eval.py` | [64](64-two-network-ppo.md) |
| BC 与示范导入：`bootstrap`、`heldout-nll`、`reindex`、`import-independent`，以及按种子的留出切分 | `main/demos/`、`Learner.bootstrap`、`shards` 的 held-out、`load_runs`、`audit_files`、`index.rebuild_index` | [05](05-replay-restoration.md)、[09](09-bc-balanced-resampling.md)、[10](10-bc-lr-precision.md)、[17](17-bc-a10-stage.md) |
| 自动领取空闲奖励（`claim_rewards`），只为对齐示范的奖励界面 | `control.free_reward`、`RolloutRunner.claim_rewards` | [08](08-fixed-reward-crystal-rules.md) |
| 命令 `init`、`parameters`、`smoke`、`infer`、`inspect` | `commands.py` 对应的函数 | — |

## 结果

- `main/`（不含测试）净少约 4,250 行，测试净少约 5,550 行。
- 命令只剩 `iterate`、`value-pretrain`、`distill`、`evaluate`、`compare`、`fight-set`、`fight-eval`、`fight-compare`、`play-steam`。
- `pytest -m 'not engine and not cuda'` 全量 431 项通过（17 项跳过）。
- 真引擎冒烟跑通：预训练轮 → 价值网络预训练 → 局外轮 → 战斗轮 → 评估 → 两个战斗基准。

正在跑的 ppo-one 输出目录（`state.json`、价值网络文件）可以由新驱动接着跑：

- `FORMAT`、步骤名、轮次摘要的格式都没变。
- 原设置里 `explore_prior` 是 1e-9，实际从不触发，删掉它不改变行为。
- 采样时不受限、不分叉的决策照旧用 `torch.multinomial` 抽取，随机数的消耗也不变。

## 原因分析

删掉的功能有两类：

- 一类是试过没带来提升，见上表各自的试错；
- 另一类只在已被取代的路线上用到，比如幕组、两个网络、BC 起步。

这些功能留着并不免费：设置字段、互斥检查和分支让主线代码难读，而这些组合也从没在有效配置里跑过。

## 结论与后续

- 主线代码只有一条路径。
- 被删功能的做法与数字都在本目录的对应试错里。
- 以后要从现有策略蒸馏新结构，用 `python -m main distill`。

## 教训

主线脚本不要长期放在 `.scratch` 里，靠猴子补丁接到 `main/`：一旦它成了实际在跑的路线，就应当并入 `main/`，同时删掉被它取代的路径。
