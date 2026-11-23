# Spire Model

基于玩家公开信息，为《杀戮尖塔 2》训练覆盖整局的策略，最终目标是**五角色 A10 整局通关率**，当前在故障机器人 A9 验证方法；最终接管 Steam 游戏。当前适配游戏 **0.111.0**。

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

新蒸馏运行可用 `--teacher-transport clean`，让冻结教师直接读取采样器已清洗的公开帧；`wire` 在此基础上复用内容不变的编码。`parallel` 使用进程采样、并行教师编码和 GPU 合批，适用于正式采样。默认仍为 `legacy`。使用相同冻结教师与训练配置的旧运行可在完成上一轮后切换到 `parallel`。已完成的波与固定教师留出集继续使用原标签，未完成的波要求原采样身份。

使用 `--teacher-only-from-round 17` 可从指定轮起让教师执行全部训练对局。策略训练使用这些对局的教师动作分布，价值头使用同一批对局的终局回报。运行会记住切换轮次。学生独立留出整局仍用于价值准入。

## 合并轮训练

```bash
python -m main --device cuda iterate --checkpoint checkpoints/<蒸馏运行>/<达标轮目录> \
  --output runs/<奖励训练> --seed-root <种子根> --iterations 20 \
  --characters Defect --runs-per-character 960 --ascension 9
```

新 RL 运行只接受对应权重和难度的学生独立留出价值 EV≥0.1，回报方差为零不通过。可从达标的 `round-NNNN` 中选留出 KL 最低的一轮；无达标轮就不启动。本地批次可由外部脚本串联这两条命令，见[当前路线](docs/trials/route.md#当前路线)。

每轮整局局外温度.7、战斗greedy，战斗组温度.3。局外与战斗均接受收益更新及KL，宏动作比例来自真实整局计数，完整新战斗组补足目标。`--fight-groups`默认32，表示初始完整组批量，不是固定总组数。价值lambda=1，无单独四轮预训练阶段。

局外基线 V(s) 在整局选动作时一并保存，算优势时直接读取。继续旧运行时，已有采样缺少的基线由更新前的模型补算。

`--workers` 是引擎总数，`--processes` 是采样 Python 进程数，省略时每个引擎一个进程。增并发时同时检查整局和战斗组吞吐、CPU/GPU 利用率及训练峰值显存；单看显存已分配量不能判断 GPU 忙闲。

默认每20轮尝试动态药价刷新（`--price-every`），256对（`--price-pairs`），独立小MLP从上一版微调，验证改善才下轮启用。默认每20轮开发评估（`--eval-every`、`--dev-seeds`），greedy FP32；仅训 Defect 用 Defect 500 局开发集，五角色用各100局的开发集。`--exclude-seeds`覆盖开发、战斗及最终测试集；显式传入会替换默认列表，应连同原列表一并传入。全角色RL时显式给出角色及每角色局数。

新output从学生权重开始，优化器/日程重置；同output恢复current及完整训练状态，`--iterations`可加大。运行身份与训练设置须一致。命令与默认值以`--help`为准，数据流见[learn](docs/implementation/learn.md)。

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
