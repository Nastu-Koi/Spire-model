# Spire Model

基于玩家公开信息，为《杀戮尖塔 2》训练覆盖整局的共享策略。新主线使用 A10，覆盖铁甲战士、静默猎手、故障机器人、储君、亡灵契约师与愚者。

A10 使用一个共享主干和战斗、局外两组动作头与价值头。蒸馏先学习原五角色教师的动作分布，愚者由共享学生自玩。每轮固定策略主干，用整局通关 +1、死亡 −1 预热局外头（V = 2p − 1，p 为通关概率），再冻结局外估值，用每场战斗相对战前地图估值的边际价值差预热战斗头（终局 Boss 胜利出场端取 +1，任何战斗死亡出场端取 −1）。楼层与前三场 Boss 的奖励均为 0。PPO 用两条 GAE 链联合更新主干。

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
| `spire_codex_data/` | 公开对局下载、来源审计与愚者人类回放对齐；独立工具，训练不读它的产出（[demos](docs/implementation/demos.md)） |
| `public_history/` | 无头与 Steam 共用的公开历史状态机（[env](docs/implementation/env.md#公开历史c)） |
| `steam_takeover/` | Steam Mod：实机接管的控制桥接（[steam](docs/implementation/steam.md)） |
| `alpha_host/` | AlphaDefect v0.114.0 原生无头引擎适配宿主（由 `scripts/build_alpha_host.py` 构建） |
| `native_sim/` | 进程内 Rust 模拟器、公开态投影、纯 Rust v7 编码器与多线程采样池 `libspire_native.so`（[play](docs/implementation/play.md#进程内-rust-原生采样池)） |
| `configs/` | 结构7模型与训练配置（`rtxpro6000.json`、`rtxpro6000-a0.json`、`rtxpro6000-a9.json`、`rtxpro6000-a9-v12-262k.json` 等）及显式学习率文件 |

源码、测试夹具、配置与文档入库；`data/`、`runs/`、`checkpoints/`、`build/` 和第三方 DLL 不入库。以下命令都在仓库根目录运行；`--device` 是 `python -m main` 的参数，要写在子命令前（默认 `cpu`）。

## 安装

需要 Steam 版游戏、.NET 9 SDK 和 Python 3.11：

```bash
conda env create -f environment.yml
conda activate sts2
pip install -e '.[test]'
```

在支持的 NVIDIA GPU 上，字段推理会使用 PyTorch 环境中的 Triton，首次调用时编译并缓存数值展开核。未安装 Triton 或找不到宿主编译器时自动使用 PyTorch 实现。

训练主线使用 AlphaDefect v0.114.0 原生宿主。从 Steam 安装目录构建适配层。

```bash
export GAME_DIR="$HOME/.local/share/Steam/steamapps/common/Slay the Spire 2"
python scripts/build_alpha_host.py --game-dir "$GAME_DIR"
```

Steam Mod 按 [steam](docs/implementation/steam.md) 从游戏原始程序集单独构建。原 `combat_solver_cli/` 已退役删除。

可选使用进程内 Rust 采样池（`libspire_native.so`）替代 `.NET AlphaEngine + JSON IPC + Python 编码` 管线，支持 A9 与 A10（含愚者）；离线 Rust 工具链与上游源码缓存已内聚在 `native_sim/target/build-tools/` 与 `native_sim/target/campaign-upstream/`：

```bash
python native_sim/tools/build_campaign.py --offline          # 构建 native_sim/target/campaign/release/libspire_native.so
python native_sim/tools/build_campaign.py --offline --test   # 运行 spire-campaign 与 spire-native Rust 单测
```

在 `iterate`、`warmup-value`、`evaluate`、`fight-eval` 上附加 `--native-rust`（或 `--engine-root native-rust`）即可启用 `NativeSamplers` 与 `NativeRustEngine`（`--workers` 控制并发槽位，`--processes` 控制 Rust 工作线程数，建议 RTX PRO 6000 / 16 核机器用 `--workers 256 --processes 32`；双倍批 A9 五角色配置见 `configs/rtxpro6000-a9-v12-262k.json`）。

## 测试

```bash
python -m pytest -q -m 'not engine and not cuda'
python -m pytest -q -m engine
```

`-m engine` 需要已配置的原生依赖。测试通过不代表训练效果已验证。

## 备份与模型

主模型使用结构 7，默认宽 384、8 层、6 个注意力头、SwiGLU 中间宽度 1024。实体、敌人意图、路线摘要和合法动作从第 1 层共同参与注意力。结构 6 检查点按原配置加载。新建结构 7 策略后通过蒸馏或训练获得权重。[网络与检查点](docs/implementation/network.md)

冻结教师包不再随默认路径捆绑（如仍需从外部冻结教师蒸馏，通过 `--teachers <教师包目录>` 显式指定）；读取协议见 [backup](docs/implementation/backup.md)。旧权重只由冻结服务读取。

## 扩展既有检查点的公开词表

新建模型会登记原生静态动作、内容标识、共享效果操作和 58 类已核验机制标签。训练与推理在游戏程序集匹配时使用该构建的标签。新模型在局外读取永久牌组，战斗中读取实际战斗牌区。已有检查点按保存的输入规则读取。以下命令生成使用最新版编码的新检查点，保留已有符号、字段和关系编号。

```bash
python -m scripts.expand_checkpoint_vocabulary checkpoints/<源> checkpoints/<新检查点>
```

## 蒸馏与价值

```bash
python -m main --device cuda distill \
  --teacher-transport parallel --ascension 10 --teachers <教师包目录> \
  --profile configs/rtxpro6000.json --output runs/<运行> \
  --checkpoints checkpoints/<运行> --seed-root <种子根> --rounds 20
```

默认 A10。每轮五个原角色各 192 局，另外为愚者生成等量共享学生自玩对局。固定教师留出集衡量策略 KL，另一组固定校准种子衡量学生双阶段 EV 及五角色与教师的同种子胜率。两项 EV 均达到 0.1 且五角色合计胜率追平教师后，在达标轮中按最低留出 KL 交接 PPO。愚者胜率单列。

`--workers` 控制同时运行的引擎数；建议按采样吞吐和峰值内存调整。单局引擎失败会隔离并记录，其余对局照常采样，已隔离局不进入训练或留出统计。未完成波有匹配的身份清单和完整索引时，只补采既未完成也未隔离的对局；无匹配清单的旧分片另存供核对。

蒸馏默认用 `--teacher-transport legacy`。四种传输都按旧教师的公开输入格式打分。`clean` 合批发送公开帧，`wire` 额外缓存已有编码，正式 GPU 采样可用 `parallel` 并行编码和打分。同一教师输入版本可从 `legacy` 切换到 `parallel`。教师输入版本变化时，使用新的输出与检查点目录，重新采集固定留出集。

使用 `--teacher-only-from-round 17` 可从指定轮起让教师执行全部训练对局。策略训练使用这些对局的教师动作分布，价值头使用同一批对局的终局回报。运行会记住切换轮次。学生独立留出整局仍用于价值准入。

已有蒸馏运行可在一轮完成后用 `--greedy-teacher-from-round 10` 续跑，从第 10 轮起教师在训练对局的每步都选最高分合法动作，并列时选候选顺序中的第一个。蒸馏目标仍取教师在温度 1 下的完整分布。默认教师按温度采样，实际使用的切换轮次会保存到运行目录。固定教师留出集持续用于跨轮比较。

配置 `--rounds 20 --target-win-rate 0.25` 后，只在第 20 轮及其后每隔 10 轮评估学生。每次从五角色各 48 个新 A9 种子统计整局胜率，达到 25% 才结束蒸馏。评估沿用学生留出设置，局外按训练温度采样，战斗取 greedy。当前本地启动脚本在保存达标轮检查点后暂停。显式传入 `--start-rl` 才使用该检查点启动合并 PPO。

蒸馏可用 `--learning-rates configs/learning-rates-bc.json` 采用 BC 的稳定阶段学习率。已有运行使用同一输出和 profile 从最近保存的检查点恢复优化器与日程。完整采样波可继续用于该轮更新，逐轮日志与检查点记录学习率。由蒸馏交接到 RL 时，可用 `iterate --learning-rates configs/learning-rates-grpo.json` 单独指定 PPO 学习率。

## 六角色 A10 双链 PPO

训练入口读取蒸馏日志中的达标检查点。使用对应的运行目录和同名检查点目录。

```bash
python -m main --device cuda iterate --distill-run runs/a10-six/distill \
  --output runs/a10-six/ppo --seed-root a10-six-ppo --iterations 10
```

每轮运行整局（支持 `--characters` 指定角色集与 `--character-runs Character=N` 按角色局数配比，A9 五角色可使用 `configs/rtxpro6000-a9.json` 及 `outside_pg_scale=3.0`），从当前及前两轮真实存档选取换种子练习，并从本轮整局与练习中抽取 32,768 个不同宏决策。战斗与局外按「角色 × 阶段 × 是否专项练习」分别归一化优势。默认每轮按 4,096 决策步长训练 2 个 epoch（共 16 次优化步），维护衰减率 0.99 的 FP32 EMA 权重；每轮结束后自动清理超出最近 3 轮窗口的历史轨迹分片，仅保留历轮 `report.json` 与 `practice-starts.json`。第 10 轮后，起点、第 10 轮实时权重及 EMA 分别在开发集上做 FP32 贪心评估，报告位于 `evaluation-0010/report.json`；持续训练时可显式传入 `--archive-every N` / `--eval-every N`（配合 `--dev-seeds`），每 N 轮自动归档 `round-NNNN` 并在释放采样池与显存缓存后启动独立子进程完成 FP32 贪心 EMA 开发集评估（输出至 `eval-rNNNN-ema/report.json`，不影响 `iterate.json` 续训校验）。

### 六角色稠密奖励实验

```bash
python -m main --device cuda --seed 0 iterate --fresh-dense \
  --config configs/rtxpro6000.json --workers 64 --processes 64 \
  --output runs/a10-six-dense-cross-attention/ppo \
  --seed-root a10-six-dense-cross-attention-ppo --forever
```

`--fresh-dense` 从随机初始化开始同时学习策略、局外价值和战斗价值，跳过蒸馏与 EV／胜率准入。原始随机权重保存于 `initial`。特权交叉注意力结构使用新运行目录。`--forever` 持续训练并逐轮保存 `current`，用相同参数和输出目录恢复。需要跑完第 10 轮并做 600 局配对比较时，使用 `--iterations 10`。奖励与边界见 [环境实现](docs/implementation/env.md#奖励)。

### 多卡 SPMD 与跨进程异步 PPO

多卡同步数据并行可直接通过 `torchrun` 启动（配套 `configs/zhangchi-4xa100-a9-v7.json`）：

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m main --device cuda iterate --config configs/zhangchi-4xa100-a9-v7.json \
  --checkpoint checkpoints/a10-v7-redesign/rl-a9-five-v6/round-0051 \
  --output runs/a10-v7-redesign/rl-a9-five-v7 --seed-root a10-v7-redesign-rl-a9-five-v7 \
  --characters Ironclad Silent Defect Regent Necrobinder --ascension 9 --workers 20 --forever
```

跨进程 Actor-Learner 异步管线（`main/async_ppo.py`）通过 `--async-actor-gpus` / `--async-learner-gpus` 启用，可将采样与 GAE/PPO 更新隔离在独立 OS 进程（支持单卡共享或 Disaggregated 多卡切分，如 `4,5,6` 采样 + `7` 训练），默认严格限制最大 1 轮策略滞后（`--async-max-lag 1`）：

```bash
python -m main --device cuda iterate --config configs/rtxpro6000-a9-v7.json \
  --checkpoint checkpoints/a10-v7-redesign/rl-a9-five-v6/round-0051 \
  --output runs/a10-v7-redesign/rl-a9-five-v7 --seed-root a10-v7-redesign-rl-a9-five-v7 \
  --characters Ironclad Silent Defect Regent Necrobinder --ascension 9 \
  --workers 64 --async-actor-gpus 0 --async-learner-gpus 0 --async-max-lag 1 --forever
```

## 旧单价值头检查点

旧五角色检查点保留原合并轮驱动。以下校准、药价与秩优势参数适用于该驱动。

接受一次校准后低于门槛的有限 EV 时，可显式传入 `--allow-low-value-ev`。运行复用已完成的校准和留出采样，保存拟合后的价值头、优化器以及实际留出结果。当前本地启动脚本接受 `--start-rl --allow-low-value-ev`。

训练前先完成固定开发集评估及首版动态药价拟合。以后每 20 轮做一次开发集评估，每轮结束从上次药价训练的权重与 AdamW 状态继续微调，验证改善的价格从下一轮生效。两个周期分别可用 `--eval-every`、`--price-every` 修改，`--price-pairs` 默认 1024 对。开发集每角色 100 局，使用 greedy FP32，报告各角色及等权平均通关率和对起点的配对胜负。`--dev-seeds` 可指定独立开发集，`--exclude-seeds` 可指定其他保留种子文件。

局外温度 0.7，整局战斗取 greedy，另按战斗类型分层温度（普通 0.45、精英 0.35、Boss 0.30）从战斗入场采组。首批 `--fight-groups` 默认 64 个不同入场，普通、精英、Boss 各续打 8、8、16 次，默认目标宏动作比例 `--fight-macro-ratio 0.5`。补采优先取新入场。战斗按零均值成对并列秩（含血量死区与全死敌血进度）计算优势，局外 GAE 按角色与幕做收缩去偏。两侧按整局有效宏动作比例设定 KL 锚定权重，并通过 `--outside-pg-scale`（默认 2.0）平衡局外策略梯度，每批轨迹做一遍 PPO。

`--workers` 是引擎总数，`--processes` 是采样 Python 进程数，默认每个引擎一个进程。新输出目录从学生权重初始化优化器和日程。相同输出目录恢复训练和已保存的启动步骤，`--iterations` 可加大。数据流及兼容口径见 [learn](docs/implementation/learn.md#合并-ppo)。

## 评估

```bash
# seeds.json 按角色列种子：五个角色各等量，只评部分角色时只列它们；评估种子须与训练隔离
python -m main --device cuda evaluate --checkpoint checkpoints/<奖励训练>/current \
  --seeds configs/dev-a10-six.json --ascension 10 --precision fp32 --weights ema \
  --output runs/<运行>/eval-a10/iteration-NNNN
python -m main compare runs/<运行>/eval-a10/<a> runs/<运行>/eval-a10/<b> --head 60      # 配对符号检验
```

- `evaluate` 按检查点训练时的难度对局，`--ascension` 改难度；默认使用 FP32 贪心。`--limit N` 只打每角色前 N 个种子。`--workers` 默认 48。
- 输出目录写 `metadata/seeds.json`、每局的摘要 `<角色>-<序号>.json`（不带帧）与 `report.json`。评估口径见 [play](docs/implementation/play.md#评估)。
- A10 六角色开发集为 `configs/dev-a10-six.json`，每角色 100 个种子，同时报告原五角色 500 局小计；`seeds-final-test.json` 留到最后验收。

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

## 示范生成与搜索解耦

`spire_codex_data`（下载公开对局与愚者人类回放对齐）是独立工具，命令见 [demos](docs/implementation/demos.md)；训练不读它的产出。旧 C# `combat_solver_cli/` 已从本仓库删除。

愚者精英和 Boss 的人类回放可在 v0.114.0 Alpha 宿主里逐步重放。以下命令复用已审计的回放清单和玩家划分，输出按训练、验证分开的完整战斗决策。输入规格及隔离原因见 [人类战斗回放](docs/implementation/demos.md#愚者精英和-boss-的人类回放)。

```bash
python -m spire_codex_data.replay_align \
  --manifest runs/a10-v7-redesign/fool-r219-teacher/human.json \
  --raw data/fool-r219-spire-codex \
  --output runs/a10-v7-redesign/fool-native-alignment --workers 4
```

## Steam

```bash
python steam_takeover/install.py --game-dir "$GAME_DIR" --install
python -m main --device cuda play-steam --checkpoint <检查点> --bridge-dir "$TAKEOVER_DIR/bridge" --run-for 8h
```

`TAKEOVER_DIR` 是游戏数据目录下的 `spire_takeover`。接管的开关、每步间隔、决策记录与报错后的重置都在游戏内的“模型”面板上；`--max-decisions` 决策数到了就停，`--request-timeout`（默认 120 秒）是单次桥接请求的等待上限。见 [steam](docs/implementation/steam.md)。

## 固定帧性能检查

```bash
python -m scripts.profile_pipeline --frames <帧JSON> \
  --device cuda --output .scratch/model-rebuild/profile-local.json
```

使用已有公开帧，覆盖解析、打包、设备复制、wire、普通/缓存推理及反向；不运行对局或更新参数。`--trace <路径>`额外导出算子与trace。固定帧性能结果与适用范围见[重构记录](docs/trials/74-model-system-rebuild.md#固定帧性能验收)。历史战斗信号实验见[试错73](docs/trials/73-multifuture-multiturn-budget.md)。

### 构建 AlphaDefect 原生宿主

在仓库根目录运行以下命令，使用本机安装的 v0.114.0 和 .NET 9 SDK。构建脚本从固定提交准备源码，校验游戏程序集 SHA-256，并将 DLL 与本地化资源复制到 `build/alpha-game/`。已有参考项目克隆时可追加 `--source /path/to/AlphaDefect-Public`。

```sh
python3 scripts/build_alpha_host.py --game-dir "/path/to/Slay the Spire 2"
```

`main.env.engine.AlphaEngine` 支持六角色原生对局。原五角色沿用冻结蒸馏源，愚者从共享学生学习。正式 600 局开发集与训练、教师校准分开。
