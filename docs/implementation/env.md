# env：引擎接口、控制分工、存档与种子

`main/env/` 是最底层，不依赖 `main` 的其它子包。设计见[架构](../architecture.md)。

| 模块 | 内容 |
| --- | --- |
| `protocol.py` | 决策帧的校验、动作语义、执行命令、`segment_key`（多选的解码段）、角色表 |
| `control.py`、`treasure_rule.py`、`crystal_rule.py` | 策略与控制器的分工、宝箱流程、水晶球规划器 |
| `rewards.py` | A10 双链与旧轨迹的分版本奖励账本 |
| `saves.py` | 续局存档（`continue_save`）、战斗重进命令、战斗边界与各场战斗的结局（`FightTracker`） |
| `seeds.py` | 种子的分组键（`split_group`、`seed_group`），评估种子的隔离检查（`validate_evaluation_seeds`）；采样轮的种子与难度分配（由种子根与轮号派生：`round_seeds`、`round_ascensions`）与要避开的种子（`excluded_seeds`） |
| `public_history.py` | 公开历史契约的版本与 unknown 记忆 |
| `engine.py`、`dotnet_runtime.py` | Alpha 训练宿主、旧 CLI 宿主与 .NET 运行时选择 |
| `runtime.py`、`processes.py`、`dist.py` | 资源设置与可复现性清单（含关闭 duck shape、提高 Dynamo `recompile_limit`、固定 Inductor `subprocess` 工人并在多卡下按 `LOCAL_RANK` 绑定 GPU 与隔离编译缓存）；随父进程结束的子进程、结束进程组、归还空闲堆内存；多卡 SPMD 进程组与合并展平梯度规约 |
| `clock.py` | 进程内按名字累计的耗时与次数（各线程各记各的，读两次取差）；引擎回复的等待与解析在这里记，采样与采集进程的分项见 [play](play.md) |

## 契约版本

| 契约 | 当前版本 |
| --- | --- |
| 原生公开观察 | `public-state-v7` |
| 公开历史 | `public-history-v1` |
| 模型输入编码 | 按检查点结构选择，主线为 `public-encoding-v7` |
| 策略／控制器分工及索引 | `public-control-v1` |
| 奖励 | A10 主线 `a10-terminal-outcome-v3`，旧路线 `outcome-v1` |
| 战斗价值边界 | `signed-win-resource-difference-v5`、`dense-return-resource-difference-v3`（`main/env/value_boundaries.py`） |
| 对局记录 | `spire-trajectory-v1`（`main/env/protocol.py`） |
| 控制器规则 | 宝箱 `treasure-open-take-leave-v1`、水晶球 `crystal-public-geometry-v3`、单选事件 `single-event-without-usable-potion-v1` |

缺失旧历史时输入为 unknown，不补初始概率。旧版本采样的对局不能只改版本号后使用。

## 控制分工

`control.py` 为运行、索引、训练和 `spire_codex_data` 的锚点生成提供同一套判断：

- 普通宝箱（宝箱节点与问号房间里的）进入 `treasure` 阶段，统一执行 `treasure-open-take-leave-v1`：开箱 → 领取遗物 → 离开；出现多个可选遗物时报错，不擅自选第一个。遗物触发的选牌仍交给策略。
- 事件仅有一个可用 `CHOOSE_EVENT_OPTION`、其余合法动作仅为 `DISCARD_POTION`（或没有药水动作）时自动执行该选项；有可用药水、第二个事件选项或其他实质动作时交给模型，锁定选项不算可用。
- 水晶球：主模型选支付方案，规划器（`crystal-public-geometry-v3`）接管格子。第一次点击固定用 Big 工具点正中间 (5, 5)：开局没有任何碎片信息，搜索只会在空先验上打分；“第一次”由公开状态判定，即已揭示格子全部位于原生开局就已揭示的四角区域（每角 6 格），因为每次点击的中心必是未揭示格。之后每帧按已揭示格子、剩余点击和公开几何规则生成相容的矩形布局假设，按剩余预算做束搜索选格子和 Small／Big 工具；它不读真实布局或游戏随机数，近似搜索用独立随机源。开局候选缺失或棋盘预揭示更多格子时直接走搜索。支付和领奖照常训练，不加规划器评分奖励。
- 商店仅离开＋丢药、战斗仅结束回合＋丢药仍是策略决策；领奖全部交给策略。

控制器步骤不产生策略损失，作为 `environment_actions` 保留原始帧、动作与 actor。采样与训练只接受 `control_version=public-control-v1` 且宏动作里没有控制器步骤的轨迹。控制规则变了，旧的波的索引读不出，要用当前规则重采（见 [data](data.md)）。

非战斗阶段的可取消选择不发布 `CANCEL`（`selection_cancel = "combat-or-dead-end-v1"`）；没有任何可选牌、无法完成时仍提供，避免死局。战斗中保持原生取消语义，因为 CombatSolver 在“计划不选任何牌”时依赖它。Steam 端用同一规则（`main.steam.cancel_offered`）。

## 奖励

六角色 A10 整局首次确认通关给 +1，死亡给 −1，其余步骤给 0。楼层与前三场 Boss 计入进度报告。第三幕首 Boss 和二号 Boss 分别跟踪，二号 Boss 胜利和整局胜利的重复通知共结算一次。新训练数据使用 `a10-terminal-outcome-v3`。Alpha 宿主在终局的 `public.outcome` 中报告胜负、实际剩余生命与最大生命。战斗步数耗尽按失败结算，通信超时和引擎错误的轨迹不参与训练。

喝药和主动弃药的直接奖励均为 0。局外头可对同一份地图存档分别保留、拿掉指定药水，两次通关概率之差表示药水对胜率的估计影响，相应的有符号价值差为这个差值的两倍。

整局战斗和独立练习使用相同的战斗目标。宿主在原生 BeforeCombatStart 回调前保存入场地图存档与持久资源，非最终战存活时在战后首个奖励或地图决策前保存出场资源。这个边界计入自动回血，待领战利品归后续局外决策。非最终战存活的两次地图估值共用出场地图与特权背景，替换原生玩家存档中的当前和最大生命、金币、药水及容量、能量与球槽上限、完整牌组和遗物（含持久计数）；资源相同的差值为零。任何战斗死亡的出场价值取 −1，第三幕二号 Boss 获胜的出场价值取 +1，入场价值统一取战前地图存档下的 2p − 1，因此战斗死亡标签统一为 −2p，二号 Boss 获胜标签为 2(1 − p)。`AlphaEngine.value_map` 独立按 `VALUE_MAPS_PER_PROCESS=256` 计数复用宿主进程，避免边界读图触发高频进程重启。

稠密实验使用 `a10-dense-progress-v1`。起始位置建立计数基准，此后每进入一层给 +0.02，第一幕、第二幕和第三幕首 Boss 各给 +0.5。第三幕二号 Boss 通关当步共 +3，死亡当步为 0，累计进度分保留。药水直接奖励为 0。战斗沿用上述出入场取样边界，终局胜利出场端为 3，战死出场端为 0。战斗目标只含出场减入场的价值差。待领金币、卡牌及其他奖励在后续局外决策结算，战中已经永久改变的资源计入出场快照。

同一边界记录 `exit_hp`，供战斗结局辅助头使用。非最终战读取原生出场资源，最终胜利读取结算帧确认的生命值，战死或按失败结算的战斗截断取 0。

## 入场存档

合并 PPO 每轮的整局采样在每场不是事件引发的战斗的第一个决策（`events` 带 `encounter_started`）让引擎 `write_continue_save` 到临时文件再读回（`saves.continue_save`），见 [对局与采样](play.md#分片与摘要)。在房间里时引擎存的是进房前的状态（节点从已访问坐标里退回、房间清空；战斗中的存档见下段）；`anchor_state` 序列化的是已进房的状态，不能用。续打用一条命令 `resume_fight`（`saves.fight_resume_command(row)`：存档、遭遇、楼层、节点类型、是否第二 Boss），引擎加载后把节点记为已访问、标训练可用（契约 `initialization=fight-resume-v1`）并进入遭遇，回复就是战斗的第一个决策帧（`CliEngine.resume_fight`）。重进的战斗与原战斗开局相同：HP、最大 HP、金币、幕、楼层、卡组、遗物及其计数、药水、敌人和它们的随机 HP、开局手牌都一样，动作相同就逐帧相同，是重放；只有公开历史里“上一个节点有没有商店”在加载的对局里是未知。

战斗进行中写的存档是进这个房间时的整局状态：`RoomEntrySave` 在 `RunManager.EnterRoom` 进战斗房间之前把整局序列化一份（游戏自己选图进房时也在进房之前存档，无头引擎不存），`write_continue_save` 在战斗进行中写这一份，再把节点退回。开战时对整局的改动（Blood Vial 与 Fake Blood Vial 第一回合回血、Royal Poison 扣血、Maw Bank 进房加金币、Petrified Toad 给药水、Ember Tea 与 Happy Flower 计数）和敌人 HP、洗牌所用的随机数都不在存档里，重进时各发生一次。加格挡、加能量、抽牌（Anchor、Lantern、Bag of Preparation 等）只作用于本场战斗，存档里本来就没有，每次进入各生效一次。战斗结束之后（奖励、战后选图）、其它房间、以及不经过 `EnterRoom` 的事件引发的战斗里，写的仍是当时的状态。序列化不消耗随机数、不改状态，每场战斗不到 1 ms。

第 0 层的选图决策上写的续局存档用 `resume_save` 续打（`CliEngine.resume`，`RolloutRunner.run(until_act=)` 在那里停下并交回存档）：引擎在地图房间直接序列化，`resume_save` 在 `load_save` 之上同步玩家状态、标训练可用（契约 `initialization=act-resume-v1`）、不加节点。主线不用它。房间之后的选图处写的存档，续出来是回到上一个地图节点、要重进刚打完的房间，不能拿来续打。

`FightTracker` 按引擎随帧发来的 `encounter_started`／`encounter_completed` 划出战斗：一场战斗从开始事件起，到胜利事件之后的第一个决策或对局结束为止。它同时记每场的种类（普通、精英、Boss）和对策略而言的结局：胜、负（对局在战斗中以失败结束，含单场决策上限截断的战斗），或未完（被超时、引擎错误截断或段在战斗中停下）；`tally` 是对局记录与评估报告里的 `fights`。

## 种子与划分

`split_group(seed)`：原始 seed 去首尾空格、转大写、O/I 归一为 0/1 后取 SHA-256。`seed_group(run)` 是统一分组键：索引行带 `split_group` 时直接用；独立监督样本的 `seed` 已是这个摘要，不再哈希；其余对局按原始 seed 计算。

`validate_evaluation_seeds` 要求评估列出的角色（五个，或只训部分角色时的那几个）各有一组种子，跨角色不重复，并与检查点的训练种子不相交：采样对局按原始 seed 记、旧检查点里独立监督样本按分组摘要记，所以训练种子按原样和取 `split_group` 之后两种形式都比对。

`round_seeds(根, 轮, 每角色数, 避开的种子, characters)`：每个种子是 `<根>:<轮>:<角色>:<序号>` 的 SHA-256 前 16 位十六进制（大写），按原样、按游戏读法（`canonical`：O 作 0、I 作 1）和按 `split_group` 避开 `excluded_seeds` 给出的种子（种子文件里的与检查点记下的训练种子）。同一个根与轮号总是给出同一组，一个角色的种子与同时要了哪些角色无关。`round_ascensions` 让每个角色的种子从一个按（根，轮，角色）定的起点轮流取 [最低, 最高] 里的各级难度（训练驱动给的最低与最高相同）。

## 资源设置

`configure_runtime` 在每个命令开头执行：固定 PyTorch 线程数，关掉 TF32（矩阵乘与 cuDNN），使用 GPU 时把本进程的显存上限设为 min(84 GiB, 空闲显存 − 8 GiB)（`gpu_budget`；训练机 95.6 GiB、桌面约占 2.7 GiB 时取到 84 GiB，8 GiB 余量留给桌面与本进程在分配器之外的显存），余量不足 8 GiB 直接报错；返回 Python、PyTorch、CUDA、显卡等的可复现性清单，交给各命令。

`processes.end_with` 让工作进程在父进程消失时连同自己的进程组一起结束（父进程被杀不会做清理，否则读取进程会一直占着训练的显存与输出锁、采样进程占着引擎）；`end` 先对进程组发 SIGTERM、宽限后 SIGKILL；`release_memory` 调 `malloc_trim` 把 C 堆的空闲页还给系统，采样进程每次清掉解析缓存之后调用。

## 引擎进程

`AlphaEngine`（主线默认引擎）启动本仓库 `alpha_host/bin/Release/net9.0/AlphaHost.dll` 并加载 `build/alpha-game/` 中的固定 v0.114.0 游戏程序集，工作目录为仓库根；基类 `CliEngine` 默认 `root` 同样指向仓库根（传给引擎的文件路径须为绝对路径）。引擎在原进程里开下一局（先按游戏返回主菜单的方式结束上一局）；结束不了（停在战斗里、出过错）时换新进程；打满 `RUNS_PER_PROCESS` 局后换新，避免内存缓慢上涨。

`CliEngine` 开局（`reset`）默认带 `act_selection: "game"`，引擎照真实游戏发幕（`RunSimulator.GameActs`）：以 `StringHelper.GetDeterministicHashCode(seed)` 和流名 `act_selection` 新建 `Rng`，每一幕在 `UnlockState.all` 下已解锁的版本里抽一个，与游戏 `StartRunLobby.BeginRunLocally` 在第一幕选随机、档案已解锁并见过全部幕时相同。第一幕约一半是 Underdocks，第二、三幕目前各只有一版。不带这个字段时引擎每一幕取第一个版本（`RunState.CreateForTest` 的 `ActModel.GetDefaultList`，第一幕永远是 Overgrowth）：2026-11-04 以前的局都是这样开的，按种子从头重放这些局要用 `CliEngine(act_selection=None)`；`SolverEngine` 为重放原生夹具也这样开局。从存档续打不受影响，存档里记着幕。

引擎进程默认关掉 .NET 运行时按剖析重新编译与后台垃圾回收（`engine.RUNTIME_SETTINGS`：`DOTNET_TieredPGO=0`、`DOTNET_gcConcurrent=0`）。一轮的引擎占满整机核心时，运行时自己的这部分工作也在和对局抢 CPU；关掉后每步引擎 CPU 少约五分之一，同一存档、同一串选择下到达的公开状态逐帧相同。进程环境里显式设的值优先。

`CliEngine.reseed(seed)`（引擎命令 `reseed`，`RunSimulator.Reseed.cs`）在当前决策上[重新播种](../../CONTEXT.md)：局的 12 个随机流与每个玩家的 3 个，各换成以 `seed` 与流名新建的 `Rng` 的状态，就地载入（游戏自己持有的生成器引用不变），计数与种子字符串不变；公开状态与正在作答的帧不变。各幕预先排好的遭遇与事件、Boss、地图、共享遗物袋，以及遗物自己持有的生成器不动。同一种子播两次之后逐帧相同；不播种时引擎行为与没有这条命令时相同。训练代码不调用它，引擎命令与 `CliEngine.reseed` 保留作探针用（用过它的做法见 [trials 43](../trials/43-prune-iterate-options.md)）。

引擎的回复（每帧几十 KB）与发给它的命令用 orjson 解析、写出：引擎（System.Text.Json）写的数都在 64 位有符号或无符号整数以内（存档里有接近 2^64 的无符号数），也不写 NaN，orjson 读出的值与标准库相同。

## 公开历史（C#）

`public_history/PublicCombatCounters.cs` 供无头引擎和 Steam 共用。每帧按玩家扫描一次当前战斗的原生公开历史，按事件区分出牌开始与完成、重复序列首张、手动出牌、攻击、技能、小刀、额外抽牌、抽到状态牌、弃牌、消耗、获得格挡、施加束缚、能量、星星、厄斯提攻击及灾厄施加。战斗累计量包括生成充能球与闪电球、抽牌、生成牌、消耗、失去生命事件、结算牌与结算时为虚无的牌。每张相关牌的结算次数按战斗实例汇总，命中次数按受击目标与伤害来源汇总。能力中途获得也能读取此前的合格事件。嵌套选牌时，开始数与完成数可能不同。

虚空形态通过原生施加、层数改变、持有者回合开始和手动出牌结算事件维护免费额度。持有历史课时，两端都从已结算的非复制体攻击读取本回合与上一玩家回合的最后一张。诊断命令 `set_player` 为替换的遗物设置持有者，使其计数与战斗钩子能按正常流程执行。

`public_history/PowerProgress.cs` 按能力实例观察公开的施加、出牌、抽牌、消耗、受击与回合结束事件。计数从观察到施加或重置开始。魂缚锁链只把持有者打出的非复制体束缚牌算作已使用，胆小按攻击对该持有者的第一段命中结果判断。两端按原生生命栏模式导出敌人和召唤物的可见数值。

Alpha 和 Steam 还发布当前个人回合号与本回合未被完全格挡的受击次数，供回合边界预览读取。额外玩家回合计入个人回合号。确切的结算顺序见[战斗编码](encoding.md)。

战斗中的费用修正按原生顺序绑定具体卡牌实例，区分能量与星星、绝对费用与相对变化、只降不升及失效条件。附魔实例状态标明本次是否仍有效。暴走、爪击等仅修改战斗副本的牌标记本场成长。巨镰、遗传算法和愚者「炫技」 根据原始牌组与公开生成事件区分整局或本场成长。原牌与临时牌在抽牌堆里具有相同牌面且公开牌序不足以辨认时，成长范围为未知。

打出攻击牌的候选把单段公开伤害按实际目标引用绑定，使用独立的动态变量副本查询游戏悬停预览。数值在抵扣格挡前计算，可核验的重复次数单独提供。群攻和随机攻击各保留一个候选，随机攻击的总段数只放在候选上，各敌人分别给出命中时的单段伤害。牌面显示的额外重放次数属于卡牌本身。结算中选牌时，出牌区保存已选目标及当前这次之后的剩余重放次数。夜魇在公开选择提交时保存实际用于下回合复制的牌面，记录升级、基础数值、附魔及局部费用修正。中途接入缺少选择记录时，快照记为未知。

玩家、敌人及召唤物的每项可见能力单独发布，`stacks` 为层数，有计数图标时 `counter` 取原生 `DisplayAmount`。遗物发布图标状态 `relic_status` 与 `counter_visible`，并在数字可见时发布 `counter`。从战斗开始观察到的遗物闪光按实例记本轮及本场次数；闪光表示公开提示，具体触发条件由遗物规则决定。中途开始观察而缺少前缀时省略闪光计数。

`public_history/History.cs` 只接受公开事件、不依赖游戏程序集；`NativeHistory.cs` 把 0.111.0 的公开事件接到状态机。无头引擎和 Steam Mod 编译同一份代码，不能各自复制修改。

- 敌人意图在敌方开始行动时保存公开图标及显示数值，切回玩家方、开始抽牌前成为上一回合输入。
- 公开置顶／置底建立牌位与相对顺序。随机插入仅扩大原有牌的位置范围，插入的牌位置未知。整堆洗牌清除旧顺序。已知上下界相等时另给出精确位置。`AsyncLocal` 携带原生 Add／Shuffle 调用的公开位置语义，随异步续延流动。已知牌位通过 memory 的卡牌引用及 `known_draw_before` 关系表达。
- 药水在原生 Roll 生成奖励时更新累计值；强制掉落不改累计，跨幕不重置。问号房间跨幕重置，按 0.111.0 的累计顺序与相关遗物、事件规则计算。商店 blacklist 取决于上一地图点，输入分别提供允许／禁止商店的条件分布。
- `Capture` 只输出公开历史及当前对象的引用；Steam Mod 快照里的实例 ID 由 Python 控制端映射成当前帧的实体引用。读旧摘要不读取存档 odds。
- 快照（`NativeHistory.Snapshot`／`Restore`，`OddsHistory.Snapshot`／`Restore`）：`write_continue_save` 的回复带 `public_history`，记掉药累计值、问号房间各项累计值与所在幕、新手局计数、上一个点是否商店，未知的为 null。`main/env/saves.py` 把它放进存档的 `spire_public_history` 键，随存档走（第 0 层选图处的存档、战斗入场存档）；`resume_save`、`resume_fight` 前由 `resume_fields` 取出、作为命令的 `public_history` 交回，引擎在加载之后装上，代替 unknown。装回的是写存档那一局观察到的公开历史，不是存档里的 odds；幕不一致或版本不符时报错。战斗内的历史（上一回合意图、已知牌位）不进快照：入场存档在进房之前，开战时它们本来就是空的。

测试：

```bash
dotnet run --project public_history/tests/HistoryTests.csproj
python -m pytest -q main/tests/test_public_history.py
dotnet run --project public_history/tests/native/NativeHistoryTests.csproj -- \
  /absolute/repo /absolute/worker-config.json /absolute/SpireTakeover.dll
python public_history/tests/full_runs.py /absolute/Sts2Headless.dll /tmp/history-full-runs.json
```

原生测试把两端独立编译的状态机装入同一个诊断进程，驱动原生动作并逐帧比较 memory；私有 odds 和实际牌序只作测试断言的参照，不进入 `Capture`。

## 已知的坑

- 改引擎公开字段或随机数消耗会让重放证据与夹具的状态哈希失效；字段变化可用 `combat_solver_cli/tests/native/refresh_hashes.py` 重写哈希，随机数消耗变化则只能重新捕获。
- 引擎测试会重新编译 worker；有任务在跑时不要在主仓库编译。
- `CardSelectCmd` 装了测试选牌器就跳过选牌的暂停信号（`SignalPlayerChoiceBegun`），而真实游戏的 `StartTurn` 靠这个信号在回合准备第一次选牌时先跑 `AfterSideTurnStart`（橙子面团生成牌、提灯给能量等），再回到准备里余下的遗物。引擎因此在带选择上下文的选牌里让测试选牌器暂时让位（`SelectionMetadata`），游戏走本地玩家的路径：发出暂停信号，再问本地选牌器，而本地选牌器就是同一个无头选牌器（`RunSimulator.InstallSelector`）。去掉它，回合准备的手牌与随机数消耗就会与真实游戏不同（烤火手套的消耗选牌时手里还没有橙子面团的牌，选择悖论的生成牌在 `CombatCardGeneration` 上差一次生成），求解器按真实游戏模拟的计划也对不上（[solver](solver.md#回合准备选牌)）。

### Alpha 原生宿主

`alpha_host` 将 AlphaDefect 的 `RunSession` 接到策略的决策帧。启动时加载本机 v0.114.0 游戏程序集。Python 的 `AlphaEngine` 从标准输出读取小端四字节长度和 UTF-8 JSON 载荷。命令与诊断各有独立管道。宿主公开原生手牌、选择、角色、地图、里程碑和公开历史。领奖时可直接选牌，宿主在同一次策略动作里打开对应原生奖励并按卡实例完成选择。宝箱的开箱和拿遗物、水晶球的格子选择可由原有控制器执行。

第三幕首 Boss 的 A10 练习从原生地图存档出发。首战胜利后沿同一局的奖励与地图决策前往二号 Boss，牌组、药水、遗物计数、生命和公开历史随原生游戏推进。单独抽中二号 Boss 时，从首战之后的地图存档换新种子进入第二战。

训练适配层使用 AlphaDefect 提交 `800db303` 与仓库内的 v0.114.0 兼容补丁。构建脚本校验 Steam 的发布版本与程序集摘要。运行时从本地副本加载。Python 校验原生响应的游戏摘要，读档校验存档记录的摘要。战斗练习先用地图原有随机状态解析问号格，确定遭遇后、战斗初始化前才应用练习种子。
