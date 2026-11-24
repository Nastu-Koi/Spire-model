# Spire Model

基于玩家公开信息，为《杀戮尖塔 2》训练覆盖整局的策略，最终目标是**五角色 A10 整局通关率**，当前以五角色 A9 联合训练验证方法；最终接管 Steam 游戏。当前适配游戏 **0.111.0**。

一个结构7网络做局外与战斗的全部策略决策。先从冻结策略蒸馏，同时训练停止主干梯度的价值头；之后显式进入合并PPO，局外按整局结果、战斗按分组续局代价更新。

| 文档 | 内容 |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | 系统设计：模块与边界、数据流、输入、网络、训练、评估 |
| [docs/implementation/](docs/implementation/) | 各模块怎么实现、为什么、已知的坑 |
| [docs/trials/](docs/trials/route.md) | 路线总览与每项试错的详细分析 |
| [CONTEXT.md](CONTEXT.md) | 术语 |
| 本文 | 安装与命令 |

试过而放弃的做法与路线的演变见 [docs/trials/](docs/trials/route.md)。任务与验收在本地 `.scratch/`（不入库）。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `main/env/` | 引擎协议、控制分工、奖励、入场存档、种子、公开历史契约（[env](docs/implementation/env.md)） |
| `main/encoding/` | 公开观察、规则文本、冻结词表、批打包（[encoding](docs/implementation/encoding.md)） |
| `main/data/` | 分片与索引、对局校验、样本权重（[data](docs/implementation/data.md)） |
| `main/network/` | 网络、优化器、检查点、选择与重放（[network](docs/implementation/network.md)） |
| `main/play/` | 对局循环、多进程采样、整局轮、战斗组、战斗评估集、评估报告（[play](docs/implementation/play.md)） |
| `main/learn/`、`main/iterate.py`、`main/distill.py` | 数据供给、训练器、价值头与 GAE、裁剪目标、战斗代价与战斗组优势、训练驱动、蒸馏（[learn](docs/implementation/learn.md)） |
| `main/steam/` | 实机接管（[steam](docs/implementation/steam.md)） |
| `spire_codex_data/` | 公开对局下载、来源审计、摘要锚点、入场存档的战斗求解；独立工具，训练不读它的产出（[demos](docs/implementation/demos.md)） |
| `combat_solver_cli/` | CombatSolver worker 与客户端（[solver](docs/implementation/solver.md)） |
| `public_history/` | 无头与 Steam 共用的公开历史状态机（[env](docs/implementation/env.md#公开历史c)） |
| `steam_takeover/` | Steam Mod：实机接管的控制桥接（[steam](docs/implementation/steam.md)） |
| `sts2-cli/` | 基于 [wuhao21/sts2-cli](https://github.com/wuhao21/sts2-cli) 的无头引擎 |
| `configs/` | 结构7模型与训练配置（`rtxpro6000.json`）及显式学习率文件 |

源码、测试夹具、配置与文档入库；`data/`、`runs/`、`checkpoints/`、`build/` 和第三方 DLL 不入库。以下命令都在仓库根目录运行；`--device` 是 `python -m main` 的参数，要写在子命令前（默认 `cpu`）。

## 安装

需要 Steam 版游戏、.NET 9 SDK 和 Python 3.11：

```bash
conda env create -f environment.yml
conda activate sts2
pip install -e '.[test]'
```

在支持的 NVIDIA GPU 上，字段推理会使用 PyTorch 环境中的 Triton，首次调用时编译并缓存数值展开核。未安装 Triton 或找不到宿主编译器时自动使用 PyTorch 实现。

构建无头引擎（把游戏程序集复制到 `sts2-cli/lib` 并修改该副本）：

```bash
export GAME_DIR="$HOME/.local/share/Steam/steamapps/common/Slay the Spire 2"
bash sts2-cli/setup.sh "$GAME_DIR"
```

求解器依赖按 [solver](docs/implementation/solver.md#配置) 配置；Steam Mod 按 [steam](docs/implementation/steam.md) 从游戏原始程序集单独构建。

## 测试

```bash
python -m pytest -q -m 'not engine and not cuda'
COMBAT_SOLVER_CONFIG=combat_solver_cli/lib/config.json python -m pytest -q -m engine
python -m pytest sts2-cli/tests -q
```

`-m engine` 与 `sts2-cli/tests` 需要已配置的原生依赖；`test_native_potion_costs.py` 需要支持药水价格的求解器构建（见 [solver](docs/implementation/solver.md#已知的坑)）。修改 `sts2-cli` 时另须遵守其 `CLAUDE.md` 的完整对局回归。测试通过不代表训练效果已验证。

## 备份与模型

主模型使用结构 7，默认宽 288、16 层、约 1,942 万参数。实体、敌人意图、路线摘要和合法动作从第 1 层共同参与注意力。结构 6 检查点按原配置加载。新建结构 7 策略后通过蒸馏或训练获得权重。[网络与检查点](docs/implementation/network.md)

冻结备份在`checkpoints/backups/20261118-pre-rebuild/`：五份权重、实际旧代码/资源、依赖清单、SHA256及固定帧参考输出。读取方法见[backup](docs/implementation/backup.md)。旧权重只由冻结服务读取。

## 扩展既有检查点的公开词表

新建模型会登记原生静态动作、内容标识、共享效果操作和 58 类已核验机制标签。训练与推理在游戏程序集匹配时使用该构建的标签。新模型在局外读取永久牌组，战斗中读取实际战斗牌区。已有检查点按保存的输入规则读取。以下命令生成使用最新版编码的新检查点，保留已有符号、字段和关系编号。

```bash
python -m scripts.expand_checkpoint_vocabulary checkpoints/<源> checkpoints/<新检查点>
```

## 蒸馏与价值

```bash
python -m main --device cuda distill \
  --teachers checkpoints/backups/20261118-pre-rebuild \
  --profile configs/rtxpro6000.json --output runs/<运行> \
  --checkpoints checkpoints/<运行> --seed-root <种子根> --rounds 20
```

默认 A9，五角色各192局/轮，首轮源执行，之后源/学生各半；完整分布蒸馏。首轮用源对局结果预热价值头，之后只用学生结果。默认 `--held-runs 48` 分别用于固定教师 KL 留出集和每轮新采的学生价值留出集，每角色各48局。按轮保存检查点，`best` 是留出 KL 最低的检查点，不保证价值达标；重复同命令可续跑。蒸馏命令本身不启动强化学习。

`--workers` 控制同时运行的引擎数；建议按采样吞吐和峰值内存调整。单局引擎失败会隔离并记录，其余对局照常采样，已隔离局不进入训练或留出统计。未完成波有匹配的身份清单和完整索引时，只补采既未完成也未隔离的对局；无匹配清单的旧分片另存供核对。

蒸馏默认用 `--teacher-transport legacy`。四种传输都按旧教师的公开输入格式打分。`clean` 合批发送公开帧，`wire` 额外缓存已有编码，正式 GPU 采样可用 `parallel` 并行编码和打分。同一教师输入版本可从 `legacy` 切换到 `parallel`。教师输入版本变化时，使用新的输出与检查点目录，重新采集固定留出集。

使用 `--teacher-only-from-round 17` 可从指定轮起让教师执行全部训练对局。策略训练使用这些对局的教师动作分布，价值头使用同一批对局的终局回报。运行会记住切换轮次。学生独立留出整局仍用于价值准入。

已有蒸馏运行可在一轮完成后用 `--greedy-teacher-from-round 10` 续跑，从第 10 轮起教师在训练对局的每步都选最高分合法动作，并列时选候选顺序中的第一个。蒸馏目标仍取教师在温度 1 下的完整分布。默认教师按温度采样，实际使用的切换轮次会保存到运行目录。固定教师留出集持续用于跨轮比较。

配置 `--rounds 20 --target-win-rate 0.25` 后，只在第 20 轮及其后每隔 10 轮评估学生。每次从五角色各 48 个新 A9 种子统计整局胜率，达到 25% 才结束蒸馏。评估沿用学生留出设置，局外按训练温度采样，战斗取 greedy。当前本地启动脚本在保存达标轮检查点后暂停。显式传入 `--start-rl` 才使用该检查点启动合并 PPO。

蒸馏可用 `--learning-rates configs/learning-rates-bc.json` 采用 BC 的稳定阶段学习率。已有运行使用同一输出和 profile 从最近保存的检查点恢复优化器与日程。完整采样波可继续用于该轮更新，逐轮日志与检查点记录学习率。由蒸馏交接到 RL 时，可用 `iterate --learning-rates configs/learning-rates-grpo.json` 单独指定 PPO 学习率。

## 合并轮训练

蒸馏完成后启动五角色 A9 强化学习。

```bash
python -m main --device cuda iterate \
  --distill-run runs/v7-20261123-teacher-fixed/distill \
  --output runs/v7-all-character-rl --seed-root v7-all-character-rl --iterations 20
```

新运行默认 A9、五个角色共用一个策略（默认从蒸馏策略热克隆独立的战斗与局外动作打分头），每轮每角色 320 局。先用学生独立留出 EV ≥ 0.1 的轮次，再按固定教师留出 KL 选最低者。若只有学生已经打出胜负、价值头仍未达标的检查点，入口会冻结策略，用新的学生对局多轮留出早停校准价值头，再换留出种子验证。可用 `--checkpoint` 显式指定起点。

训练前先完成固定开发集评估及首版动态药价拟合。以后每 20 轮评估和尝试刷新药价，分别可用 `--eval-every`、`--price-every` 修改，`--price-pairs` 默认 1024 对。开发集每角色 100 局，使用 greedy FP32，报告各角色及等权平均通关率和对起点的配对胜负。`--dev-seeds` 可指定独立开发集，`--exclude-seeds` 可指定其他保留种子文件。

局外温度 0.7，整局战斗取 greedy，另按战斗类型分层温度（普通 0.45、精英 0.35、Boss 0.30）从战斗入场采组。首批 `--fight-groups` 默认 64 个不同入场，普通、精英、Boss 各续打 8、8、16 次，默认目标宏动作比例 `--fight-macro-ratio 0.5`。补采优先取新入场。战斗按零均值成对并列秩（含血量死区与全死敌血进度）计算优势，局外 GAE 按角色与幕做收缩去偏。两侧按整局有效宏动作比例设定 KL 锚定权重，并通过 `--outside-pg-scale`（默认 2.0）平衡局外策略梯度，每批轨迹做一遍 PPO。

`--workers` 是引擎总数，`--processes` 是采样 Python 进程数，默认每个引擎一个进程。新输出目录从学生权重初始化优化器和日程。相同输出目录恢复训练和已保存的启动步骤，`--iterations` 可加大。数据流及兼容口径见 [learn](docs/implementation/learn.md#合并-ppo)。

## 评估

```bash
# seeds.json 按角色列种子：五个角色各等量，只评部分角色时只列它们；评估种子须与训练隔离
python -m main --device cuda evaluate --checkpoint checkpoints/<奖励训练>/current \
  --seeds runs/bootstrap-20261008/eval-a0/seeds-dev.json --ascension 9 --precision fp32 \
  --output runs/<运行>/eval-a9/iteration-NNNN
python -m main compare runs/<运行>/eval-a9/<a> runs/<运行>/eval-a9/<b> --head 60      # 配对符号检验
```

- `evaluate` 按检查点训练时的难度对局，`--ascension` 改难度；不给 `--precision` 时按检查点的精度（bf16），`fp32` 降低噪声。`--limit N` 只打每角色前 N 个种子。`--workers` 默认 48。
- 输出目录写 `metadata/seeds.json`、每局的摘要 `<角色>-<序号>.json`（不带帧）与 `report.json`。评估口径见 [play](docs/implementation/play.md#评估)。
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

- `fight-eval` 默认 8 个引擎（`--workers`），`--precision` 同 `evaluate`，`--per-kind N` 只打每类前 N 场作试跑，`--characters` 只打集里这些角色的战斗，`--solver` 指定求解器结果的目录（默认是集里的 `solver/`）。输出目录写 `fights.jsonl`（逐场的战况、代价分项与打法）、`metadata.json`、`report.json`、`report.txt`，人类战斗集另有 `report-human.md`（与人类逐场比较的净掉血与死亡）。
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
- 格式与口径见 [play](docs/implementation/play.md#评估)。

## 示范生成与求解器

`spire_codex_data`（下载公开对局、摘要锚点、入场存档的战斗）与 `combat_solver_cli` 是独立工具，命令见 [demos](docs/implementation/demos.md) 与 [solver](docs/implementation/solver.md)；训练不读它们的产出。

## Steam

```bash
python steam_takeover/install.py --game-dir "$GAME_DIR" --install
python -m main --device cuda play-steam --checkpoint <检查点> --bridge-dir "$TAKEOVER_DIR/bridge" --run-for 8h
```

`TAKEOVER_DIR` 是游戏数据目录下的 `spire_takeover`。接管的开关、每步间隔、决策记录与报错后的重置都在游戏内的“模型”面板上；`--max-decisions` 决策数到了就停，`--request-timeout`（默认 120 秒）是单次桥接请求的等待上限。见 [steam](docs/implementation/steam.md)。

## 固定帧性能检查

```bash
python -m scripts.profile_pipeline --frames checkpoints/backups/20261118-pre-rebuild/frames.json \
  --device cuda --output .scratch/model-rebuild/profile-local.json
```

使用已有公开帧，覆盖解析、打包、设备复制、wire、普通/缓存推理及反向；不运行对局或更新参数。`--trace <路径>`额外导出算子与trace。固定帧性能结果与适用范围见[重构记录](docs/trials/74-model-system-rebuild.md#固定帧性能验收)。历史战斗信号实验见[试错73](docs/trials/73-multifuture-multiturn-budget.md)。
