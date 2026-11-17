# Spire Model

基于玩家公开信息，为《杀戮尖塔 2》训练覆盖整局的策略，最终目标是**五角色 A10 整局通关率**，当前在故障机器人 A9 验证方法；最终接管 Steam 游戏。当前适配游戏 **0.111.0**。

一个网络（当前 20M，450M 暂搁置）做局外与战斗的全部决策，用整局 PPO 训练。当前用合并轮（`--joint`）：每轮先打整局并记入场存档，再从存档挑战斗组续打，一次更新同时学局外与战斗决策；局外用 GAE、价值网络作基线，战斗按战况代价、逐决策回报。

| 文档 | 内容 |
| --- | --- |
| [docs/architecture.md](architecture.md) | 系统设计：模块与边界、数据流、输入、网络、训练、评估 |
| [docs/implementation/](../../implementation) | 各模块怎么实现、为什么、已知的坑 |
| [docs/trials/](../route.md) | 路线总览与每项试错的详细分析 |
| [CONTEXT.md](CONTEXT.md) | 术语 |
| 本文 | 安装与命令 |

试过而放弃的做法与路线的演变见 [docs/trials/](../route.md)。任务与验收在本地 `.scratch/`（不入库）。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `main/env/` | 引擎协议、控制分工、奖励、入场存档、种子、公开历史契约（[env](../../implementation/env.md)） |
| `main/encoding/` | 公开观察、规则文本、冻结词表、批打包（[encoding](encoding.md)） |
| `main/data/` | 分片与索引、对局校验、样本权重（[data](data.md)） |
| `main/network/` | 网络、优化器、检查点、选择与重放（[network](network.md)） |
| `main/play/` | 对局循环、多进程采样、整局轮、战斗组、战斗评估集、评估报告（[play](play.md)） |
| `main/learn/`、`main/iterate.py`、`main/distill.py` | 数据供给、训练器、价值网络与 GAE、裁剪目标、战斗代价与战斗组优势、训练驱动、蒸馏（[learn](learn.md)） |
| `main/steam/` | 实机接管（[steam](../../implementation/steam.md)） |
| `spire_codex_data/` | 公开对局下载、来源审计、摘要锚点、入场存档的战斗求解；独立工具，训练不读它的产出（[demos](../../implementation/demos.md)） |
| `combat_solver_cli/` | CombatSolver worker 与客户端（[solver](../../implementation/solver.md)） |
| `public_history/` | 无头与 Steam 共用的公开历史状态机（[env](../../implementation/env.md#公开历史c)） |
| `steam_takeover/` | Steam Mod：实机接管的控制桥接（[steam](../../implementation/steam.md)） |
| `sts2-cli/` | 基于 [wuhao21/sts2-cli](https://github.com/wuhao21/sts2-cli) 的无头引擎 |
| `configs/` | 网络与训练的 profile：20M（`rtxpro6000.json`）、200M（`rtxpro6000-200m.json`）、450M（`rtxpro6000-450m.json`），`-t07` 是局外温度 0.7 的同款；迭代用的小学习率 `learning-rates-grpo.json`（`-x2` 为两倍） |

源码、测试夹具、配置与文档入库；`data/`、`runs/`、`checkpoints/`、`build/` 和第三方 DLL 不入库。以下命令都在仓库根目录运行；`--device` 是 `python -m main` 的参数，要写在子命令前（默认 `cpu`）。

## 安装

需要 Steam 版游戏、.NET 9 SDK 和 Python 3.11：

```bash
conda env create -f environment.yml
conda activate sts2
pip install -e '.[test]'
```

构建无头引擎（把游戏程序集复制到 `sts2-cli/lib` 并修改该副本）：

```bash
export GAME_DIR="$HOME/.local/share/Steam/steamapps/common/Slay the Spire 2"
bash sts2-cli/setup.sh "$GAME_DIR"
```

求解器依赖按 [solver](../../implementation/solver.md#配置) 配置；Steam Mod 按 [steam](../../implementation/steam.md) 从游戏原始程序集单独构建。

## 测试

```bash
python -m pytest -q -m 'not engine and not cuda'
COMBAT_SOLVER_CONFIG=combat_solver_cli/lib/config.json python -m pytest -q -m engine
python -m pytest sts2-cli/tests -q
```

`-m engine` 与 `sts2-cli/tests` 需要已配置的原生依赖；`test_native_potion_costs.py` 需要支持药水价格的求解器构建（见 [solver](../../implementation/solver.md#已知的坑)）。修改 `sts2-cli` 时另须遵守其 `CLAUDE.md` 的完整对局回归。测试通过不代表训练效果已验证。

## 训练

起点是一个已有的检查点（主线用蒸馏出的 450M 学生，见[蒸馏](#蒸馏)）。一次运行分三步，都用同一个 `--output` 与 `--seed-root`：

```bash
# 1. 预训练轮：起点策略打 4 轮整局（每角色 192 局，A9），不更新
python -m main --device cuda iterate --checkpoint <起点检查点> --config configs/rtxpro6000-450m-t07.json \
  --learning-rates configs/learning-rates-grpo.json \
  --output runs/<运行> --seed-root <种子根> --iterations 4 --warmup 4
# 2. 价值网络在这 4 轮上预训练（最后 1 轮留出）；没过门槛时以 3 退出
python -m main --device cuda value-pretrain --output runs/<运行> --checkpoint <起点检查点> \
  --config configs/rtxpro6000-450m-t07.json --rounds 4 --held-out 1
# 3. 局外轮与战斗轮交替：同第 1 步的命令，把 --iterations 加大（一个循环 15 + 5 轮）
python -m main --device cuda iterate --checkpoint <起点检查点> --config configs/rtxpro6000-450m-t07.json \
  --learning-rates configs/learning-rates-grpo.json \
  --output runs/<运行> --seed-root <种子根> --iterations 24 --warmup 4
```

- 断点续跑：重跑同一条命令即可（`--iterations` 可加大）。`--checkpoint` 与 `--seed-root` 是运行身份（记在输出目录的 `iterate.json`），不能换；其余参数可以改，从剩下的步骤生效。同一输出目录不能同时被两个进程写。
- 一轮的种类由轮号定：前 `--warmup` 轮（默认 4）是预训练轮；之后每个循环 `--outside-rounds` 轮局外轮（默认 15）接 `--fight-rounds` 轮战斗轮（默认 5），给了 `--joint` 时每轮都是合并轮。交替时每逢轮的种类变化（以及运行的第一次更新），更新前自动清掉 Muon 的动量。第 1 步的 `--iterations` 要等于 `--warmup`，预训练轮之后的第一轮要求价值网络已经存在；预训练轮的数据在第一个局外轮的清理里删掉。
- 局外轮：每角色 `--runs-per-character` 局（默认 192，`--characters` 限定角色，默认五个），全部在 `--ascension`（默认 9）上打；局外按温度抽、战斗 greedy；GAE 的 λ 是 `--lam`（0.99）；一遍裁剪目标（`--clip` 0.2，`--kl` 0.1）。循环里最后一个局外轮另记每场战斗的入场存档。
- 战斗轮：从那些入场存档挑 `--fight-groups` 场（默认 600，普通、精英、Boss 2:4:5），每场续打 8 条（Boss 16 条）到战斗结束；代价按固定药价与按敌血的死亡价，`--potion-prices <价表>` 把药价换成拟合时写下的价表（如 ppo-1 第 7 循环的平滑价 `runs/rl-20261023/train/ppo-1/fit-prices/cycle-7/prices.json`，合并轮同样适用）；优势默认按逐决策回报，`--no-fight-reward-to-go` 改为段回报减组均值；更新的 KL 系数是 `--fight-kl`，默认 0。
- 合并轮（`--joint`）：一轮先打整局（同局外轮）并记下每场战斗的入场存档，再从本轮的入场存档挑 `--fight-groups` 场战斗组续打（同战斗轮），然后一遍更新同时学局外与战斗决策：局外决策的 KL 系数是 `--kl`，战斗决策的是 `--fight-kl`（不给时等于 `--kl`）；最后拟合价值网络。加 `--no-fight-gradient` 时战斗组照常续打与计价，但战斗决策不按优势更新，只用 `--fight-kl` 的 KL 留在采样时的分布上（只学局外、同时不让战斗打法被带走）。`--outside-rounds` 与 `--fight-rounds` 不起作用；每 `--archive-every` 轮（默认 5）留一个归档。每轮配 200 场战斗组时，局外与战斗数据的比例与 3 + 1、15 + 5 的交替相同。
- 批内权重：`--phase-weights group`（默认）让每个（角色，阶段）组在一波里份额相同，`even` 让每条决策权重相同；对局外与战斗两波都生效。
- 学习率：`--learning-rates <json>` 给这次运行自己的四组学习率，不给时沿用检查点的。`--batch`（默认 1024）是一个优化器步的宏动作数，必须是 profile 逻辑批的整数倍。`--config` 只换采样温度，其余训练设置必须与检查点一致。
- 价值网络：`--value-vocabulary <检查点>` 让它用那个检查点的词表与尺寸读帧（例如接着另一次运行的版本 3 价值网络），`--value-config <profile>` 是它的训练 profile（不给时同 `--config`）；两者在 `iterate` 与 `value-pretrain` 里要给得一样。`value-pretrain --value-init <另一运行的 value/current.pt>` 从那个网络起步、只做校准。门槛：留出解释方差不低于 `--gate`（0.1），且比状态摘要的最小二乘线高 `--margin`（0.03）。
- 种子：由 `--seed-root` 与轮号派生；`--exclude-seeds` 默认列出开发集（含 2000 局与 Defect 500 局两份）、最终测试集与两个 A0–A5 战斗评估集的种子文件（`main/cli.py` 的 `EXCLUDED_SEEDS`），给了这个参数就替换整份默认列表；检查点记下的训练种子也会避开。
- 资源：`--workers` 是同时运行的引擎数（默认 64，每个引擎配一个采样进程，约 280 MB 内存一对），内存不够时调小。
- 步骤、记录、清理与续跑的细则见 [learn 训练驱动](learn.md#训练驱动)。

输出目录（`--output`，放在 `runs/` 下）只有运行记录：

```
iterate.json               运行身份：起点检查点与种子根
groups/round-N/            每轮：整局轮的 run/，战斗轮的 fight-groups/ 与指向所挑那一轮的链接，合并轮的 run/ 与 fight-groups/；清理后只留摘要
seeds/                     每轮的种子与难度
state.json                 每轮各步的结果
value-pretrain.json        价值网络的预训练报告
status.json、history.jsonl、updates.jsonl   状态、每轮一行、每次更新一行
```

检查点在 `--checkpoints`（默认 `checkpoints/` 加 `--output` 在 `runs/` 下的相对路径，`checkpoints/` 不入库，`checkpoints/INDEX.md` 记来源与评估）：`current/` 是最新的策略，`iteration-NNNN/` 是每段局外轮的最后一轮（合并轮时是每 `--archive-every` 轮一个），`fights/iteration-NNNN/` 是每段战斗轮的最后一轮（交替时循环末的检查点就是它），`value/current.pt` 是价值网络（`pretrained.pt` 是预训练刚结束时的）。

## 蒸馏

换结构或尺寸时，从现有策略蒸馏一个结构版本 4 的学生作起点：

```bash
python -m main --device cuda distill --outside <局外源检查点> --fights <战斗源检查点> \
  --output runs/<运行> --checkpoints checkpoints/<运行> --seed-root <种子根> --rounds 40
```

- 两个源可以是同一个检查点；它们的词表与温度要相同、战斗与局外的温度要不同。每轮源网络打每角色 `--runs` 局（默认 192，`--ascension` 默认 9），学生在这些帧上拟合源的分布，学一遍即删（`--keep` 留下）。
- 学生按 `--profile`（默认 `configs/rtxpro6000-450m.json`）新建；检查点目录里已有 `round-NNNN/` 时从最新的一个续。
- 同尺寸输入扩展可传 `--initialize-from <检查点>`：新学生复制兼容策略权重，字段与关系嵌入按名称迁移，新增符号使用新行；优化器和日程从头开始。张量语义设置必须兼容，已有符号ID不能重排。已有学生轮次时照常严格续训，该参数仅对新学生生效；初始化源的训练种子随学生保存并避开留出种子。
- 固定的留出轮（每角色 `--held-runs` 局）每轮打分；留出 KL 连续 `--patience` 轮没有相对降低 `--tolerance` 时，学习率在已做更新数的 `--decay-fraction` 内线性降到零，然后结束（`--no-decay` 不衰减）。每轮一行写进输出目录的 `rounds.jsonl`。
- 细则见 [learn 蒸馏](learn.md#蒸馏)。

要让新学生读取怪物静态行为规则，使用 `--profile configs/rtxpro6000-monster-behavior.json`（20M、结构版本 4、合并牌）。该 profile 的 `model.monster_behavior=true`；默认 profile 与旧检查点保持关闭。规则图区分固定、随机与条件分支，覆盖不全时明确为部分或未知，不提供已抽出的隐藏下一招。蒸馏后的检查点会保存输入开关与规则摘要，之后按普通流程训练或评估。规则范围与目录复建见 [encoding](encoding.md#怪物行为规则图)。 同尺寸旧策略的接入命令：

```bash
python -m main --device cuda distill --outside <源检查点> --fights <源检查点> \
  --initialize-from <源检查点> --profile configs/rtxpro6000-monster-behavior.json \
  --output runs/<运行> --checkpoints checkpoints/<运行> --seed-root <种子根>
```

启用规则图会改变输入；权重初始化之后仍需蒸馏适配，不能把仅复制权重的模型当成已完成训练。


## 评估

```bash
# seeds.json 按角色列种子：五个角色各等量，只评部分角色时只列它们；评估种子须与训练隔离
python -m main --device cuda evaluate --checkpoint checkpoints/<运行>/fights/iteration-NNNN \
  --seeds runs/bootstrap-20261008/eval-a0/seeds-dev.json --ascension 9 --precision fp32 \
  --output runs/<运行>/eval-a9/iteration-NNNN
python -m main compare runs/<运行>/eval-a9/<a> runs/<运行>/eval-a9/<b> --head 60      # 配对符号检验
```

- `evaluate` 按检查点训练时的难度对局，`--ascension` 改难度；不给 `--precision` 时按检查点的精度（bf16），`fp32` 降低噪声。`--limit N` 只打每角色前 N 个种子。`--workers` 默认 48。
- 输出目录写 `metadata/seeds.json`、每局的摘要 `<角色>-<序号>.json`（不带帧）与 `report.json`。报告的格式见 [play](play.md#评估报告)。
- 开发集是 `runs/bootstrap-20261008/eval-a0/seeds-dev.json`（五角色各 100 个种子）；`seeds-final-test.json` 留到最后验收。

## 战斗评估

```bash
# 策略 greedy 逐场打到战斗结束，出报表；集里有 solver/ 时带上与求解器的对照，有 human.json 时另写 report-human.md
python -m main --device cuda fight-eval --checkpoint <检查点> --fights data/human-fights-a10 \
  --precision fp32 --output runs/<运行>/human-fights/<名字>
python -m main --device cuda fight-eval --checkpoint <检查点> --fights data/fight-eval-own-a9-ud-20261104 \
  --precision fp32 --output runs/<运行>/own-fights/<名字>
python -m main fight-compare runs/<运行>/own-fights/<a> [runs/<运行>/own-fights/<b>] [--solver <目录>] --text
```

- `fight-eval` 默认 8 个引擎（`--workers`，留出与训练同时跑的余地；单独跑时用 48：自有 A9 集 1,100 场 FP32 从 294 s 到 180 s），`--precision` 同 `evaluate`，`--per-kind N` 只打每类前 N 场作试跑，`--characters` 只打集里这些角色的战斗，`--solver` 指定求解器结果的目录（默认是集里的 `solver/`）。输出目录写 `fights.jsonl`（逐场的战况、代价分项与打法）、`metadata.json`、`report.json`、`report.txt`，人类战斗集另有 `report-human.md`（与人类逐场比较的净掉血与死亡）。
- 报表给分种类的平均代价（药价固定为 7／9／11，最终 Boss 1，死亡 100）、净掉血、死亡率、每场用药数与用过药的场次占比、死时持药未用的场数（不算整局最后一场）、危急帧上的用药概率；有求解器结果时再给逐场的代价差与行为差异表。`fight-compare` 不重打，从逐场行重出报表；给两个目录时逐场比较两次打法，给代价、净掉血、每场用药三项差。
- 现有的集在 `data/`：人类 A10 战斗集 `human-fights-a10`，自有 A9 集 `fight-eval-own-a9-20261029`、`fight-eval-own-a9-ud-20261104`，A0–A5 的 `fight-eval-20261022`、`fight-eval-20261023`。
- 新建一个集：

```bash
# 抽一次，之后固定：普通、精英、Boss 3:4:4，类内均匀，--root 定随机数
python -m main fight-set --sources <入场存档目录…> --exclude <要排除的 selection.json…> \
  --root <名字> --output data/<名字>
# 求解器在同一批存档上打一遍（按毫秒计时，不与采样或别的重任务并行）
python -m spire_codex_data.entry_battles run --selection data/<名字>/fights.json --output data/<名字>/solver
```

- `fight-set` 的来源是入场存档目录（每份存档一个文件，带对局的角色、种子、难度；整局轮的 `run/fights/` 不带，从同波的 `fights.jsonl` 补），去掉事件战斗和 `--exclude` 的 selection 里的战斗，默认 440 场。写出 `saves/`、`fights.json`（也是 `entry_battles` 的 selection）与 `seeds.json`。整局轮的入场存档会被训练的清理步删掉，要先复制出来。
- 集的种子不能拿去采样：`iterate --exclude-seeds` 要连同默认列表一起列上它的 `seeds.json`。`fight-eval` 会核对集的种子不在检查点的训练种子里。
- 格式与口径见 [play](play.md#战斗评估集) 与 [learn](learn.md#战斗评估报表)。

## 示范生成与求解器

`spire_codex_data`（下载公开对局、摘要锚点、入场存档的战斗）与 `combat_solver_cli` 是独立工具，命令见 [demos](../../implementation/demos.md) 与 [solver](../../implementation/solver.md)；训练不读它们的产出。

## Steam

```bash
python steam_takeover/install.py --game-dir "$GAME_DIR" --install
python -m main --device cuda play-steam --checkpoint <检查点> --bridge-dir "$TAKEOVER_DIR/bridge" --run-for 8h
```

`TAKEOVER_DIR` 是游戏数据目录下的 `spire_takeover`。接管的开关、每步间隔、决策记录与报错后的重置都在游戏内的“模型”面板上；`--max-decisions` 决策数到了就停，`--request-timeout`（默认 120 秒）是单次桥接请求的等待上限。见 [steam](../../implementation/steam.md)。

## 工作区战斗信号实验

本地训练改造工作区的多回合覆盖对照由 `.scratch/training-rework/scripts/p3_coverage.py` 执行，方案与验收维护在[工单07](../../../.scratch/training-rework/issues/07-multi-future-baseline.md)。入口：

```bash
python .scratch/training-rework/scripts/p3_coverage.py run --workers 48
python .scratch/training-rework/scripts/p3_coverage_audit.py
```

驱动依次生成隔离的训练池与测试池、冻结公开决策点、采集单未来和多未来动作差、按实际战斗决策预算采完整战斗对照，再更新、校准共享训练帧上的KL并评估。`pool/points/collect/control/fit/calibrate/battles/evaluate/analyze` 可分别执行；`--tag` 指定池、方法或评估模型。产物保存在脚本指定的 `runs/…/probe/`，推理检查点保存在对应的 `checkpoints/…/probe/`。已完成的阶段会复用产物；不完整的整局池和全战斗对照波需先检查。该工作区实验不改变主训练命令的默认行为；数据流见[训练实现](learn.md#多未来覆盖实验驱动)。
