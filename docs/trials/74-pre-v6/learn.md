# learn 与训练驱动：数据供给、训练器、价值网络、优势、裁剪目标、战斗代价与战斗评估报表

`main/learn/`、`main/iterate.py` 与 `main/distill.py`。设计见 [architecture](architecture.md#训练)。

| 模块 | 内容 |
| --- | --- |
| `loader.py` | 读取进程与打包进程：分片窗口 → 打包好的逻辑批 |
| `feeder_server.py` | 只由读取进程服务预载：起读取与打包进程共用的那一个共享内存管理进程 |
| `trainer.py` | `Learner`：唯一的训练器，按调用方给的目标（裁剪目标、蒸馏的 KL）或默认的 NLL 对宏动作求加权损失；`Learner.load`／`save` 在检查点与训练器之间转换（权重、优化器、日程、`progress` 元数据） |
| `advantage.py` | 优势文件 `advantages.json.gz` 的读写 |
| `segments.py` | 一轮各波的段（`read_waves`：从决策摘要或分片读出每个决策的帧指纹、动作与状态摘要），整局的回报（`RETURNS`），一组段共享前缀的分叉树（`tree`） |
| `value.py` | 价值网络（`Critic`、`Values`：读值、拟合、存取）、GAE（`gae`）、解释方差（`explained`）、预训练与门槛（`pretrain`、`run_pretrain`） |
| `streams.py` | 采样数据的流：份额上限后的组权重（`buffer_weights`）、有优势的对局（`priced`）、一路的批（`batches`）与读取进程数（`stream_feeders`）、几路合成一批（`sizes`、`Joint`） |
| `batches.py` | 一轮各波的份额与一遍的更新次数（`wave_shares`、`pass_updates`、`priced_macros`、`priced_waves`） |
| `clipped.py` | 裁剪目标：温度化策略的裁剪比值加对参考策略的 KL，κ 可按来源（波）分别给（`Clipped`；`Reference` 是载入的参考策略连同它的词表摘要，或采样时记下的分布；`with_advantages` 给一路的样本挂上优势） |
| `grpo.py` | 一遍更新（`group_update`）：各波的流按份额合成批，按裁剪目标更新，κ 与 token 预算可按波给；局外轮、战斗轮与合并轮都用它 |
| `costs.py` | 战斗代价：由一场战斗的战况按求解器的记账算代价（`cost`）与回报（`fight_return`）；战斗的 HP 去向（`relief`）；价格对象（`Prices`，固定价 `FIXED`；按敌血定死亡价的 `ByEnemies`、`death_price`） |
| `potion_prices.py` | 读拟合时写下的药价表（`load`：`fixed`、`linear`、`smoothed` 三种），给 `iterate --potion-prices`；拟合本身已删（[试错 63](../63-fitted-potion-prices.md)） |
| `fight_groups.py` | 战斗组的优势：段的回报按传入的价格由战况现算，共享前缀上用分叉树，其后按段回报减组均值或逐决策回报；剔掉全组同结果的组；头里按战斗种类记组内诊断 |
| `fight_report.py` | 战斗评估的报表：分种类的平均代价、净掉血、死亡率、用药、危急帧（`summary`），与求解器逐场的差距（`gap`），行为差异表（`behavior`），同一个集的两次打法逐场比较（`paired_plays`），对人类战斗集的逐场表（`human_table`） |
| `history.py` | 逐更新遥测（`updates.jsonl`）、逐轮汇总（`history.jsonl`）、状态（`status.json`）与输出目录的写锁 |
| `../iterate.py` | 训练驱动：预训练轮、局外轮、战斗轮、合并轮的步骤，可断点续跑 |
| `../distill.py` | 蒸馏：源网络采样、学生拟合源的分布、留出打分与收尾衰减 |

## 数据供给

数据量远超内存：同时在内存里的只有几个分片（`--window-shards`），打乱分片顺序和一起读入的样本。`loader_feeders` 个读取进程各持窗口的一部分，各带 `loader_workers` 个 fork 出的打包进程（20M profile 4 × 6，200M 与 450M 2 × 2）：一个读取进程解码分片时它的打包进程无事可做，读取进程多于两个才能让各进程的批交替到达。

- 一个打包进程一次准备一个逻辑批：每帧只解析一次；超出预算时按长度从短到长拆成几份，梯度累加后更新一次，所以拆分与进程数都不改变一次更新用到的样本。
- 读取进程不从训练进程 fork，而从**读取进程服务**（multiprocessing 的 `forkserver`，`loader._feeders`）fork：它是第一次 `stream()` 时另起的一个干净进程，只导入了 `main.learn.loader` 与 `main.learn.feeder_server`（不能预载默认的 `__main__`：`python -m main` 一导入就跑命令），参数经 pickle 传过去，读取进程自己设共享策略。原因：从训练进程 fork 的子进程，新分配的对象先落进训练进程半空的内存池，写一下就复制一整页；训练进程的堆被每轮的短命大对象（优势步的段、各轮的表）弄得越来越碎，几十个读取与打包进程复制得越来越多，更新期内存随轮次上涨。冻结 GC 只挡住回收写到的页，挡不住这一条。读取进程的父进程是服务进程：训练进程退出时服务进程读到管道尽头随之退出，读取进程按 `end_with` 跟着结束整组。坑：服务进程 fork 出的每个进程、以及从训练进程 fork 出的进程，都会拿到这根管道写端的副本，有一个活着服务进程就不退出，所以读取进程一开始就关掉自己那份（`loader._forget_server`）；从已有服务进程的进程 fork 出来的进程（例如测试里 fork 的训练进程）不能沿用父进程的服务进程（`waitpid` 等不到别人的子进程），`_feeders` 会丢掉它、另起一个。读取进程 fork 打包进程前冻结窗口（`gc.freeze`），否则打包进程里的一次回收会写遍继承来的样本、把它们复制一份；窗口用完再解冻。
- 读取进程 fork 时不能有自己的线程（线程持有的锁在子进程里永不释放）：张量按命名共享内存文件传递（torch `file_system` 策略），每个读取进程用自己的管道发消息（`multiprocessing.Queue` 会起写线程）。读取进程与打包进程组成一个进程组，训练进程提前停止时整组结束；强杀残留的共享文件由 `torch_shm_manager` 回收。整次运行只有一个管理进程，由服务进程起（预载 `feeder_server`：设共享策略、建一个 1 元素共享张量并一直持有）。坑：`file_system` 共享下，进程第一次建共享张量时如果还不知道任何管理进程，就自己另起一个；fork 出的子进程沿用父进程已知的那个；收到共享张量的进程会连上张量所指的管理进程，而且一直连到自己退出。服务进程什么都没建过时，每轮每个读取进程的第一批打包进程都各起一个管理进程，训练进程一直连着，它们就一个也不退出：每轮约 33 个，每个约 58 MB 私有内存（它链接 libtorch），在训练进程树之外。数管理进程要按命令名（`ps -eo comm`，显示为 `torch_shm_manag`），`pgrep -f` 会匹配到命令行里带这个词的 shell。
- 被结束的生产进程留下的共享文件要由消费方删：一遍按更新步数停下时读取进程与打包进程被整组结束，它们手里的批（打包进程预取的、管道里没读的）没人再释放，命名共享文件按创建进程的 pid 命名，被杀的进程永远不会“放手”，文件会留到训练进程退出，逐遍累积。`stream()` 结束时删掉这些进程（读取进程组成员，加读取进程报上来的历次打包进程 pid）的文件，但跳过自己仍映射着的——共享机制在释放张量时若发现文件名已没了会中止进程——这些留到下一次 `stream()` 开头再删（`_release_shared`、`_ENDED`）。
- 每个读取进程把窗口末尾不足一批的样本带入下个窗口；结束时主进程收各读取进程至多 B−1 个样本，合并后就地打包。每遍仅最后一批可能不足 B，更新次数为 ceil(N/B)。
- 打包卡住：一个逻辑批几秒就打完，等下一批超过 `STALL_SECONDS`（180 秒）就认定它不会来，从还没交付的那一批起重新起打包进程（标准错误打印一行）。训练进程超过 `FEEDER_SILENCE_SECONDS`（60 秒）收不到读取进程的消息时检查它们是否还活着，有死掉的就报错，不无限等。
- **读取进程让出 CPU**：读取进程与其打包进程 `os.nice(+5)`（`loader.FEEDER_NICE`），更新期几十个进程不与训练线程抢核。

## 训练器

`Learner.fit(logicals, total=, objective=, accumulate=)` 对调用方给的逻辑批走一遍：`objective(learner, prepared, micro)` 返回这一微批每个宏动作的损失、温度 1 下的熵和正确率计数（裁剪目标 `clipped.Clipped`、蒸馏的 `distill.Distill`）；不给时是每个宏动作在温度 1 下的 NLL。训练器按样本权重求和、按 `total / (B·k)` 缩放（`total` 是数据集的宏动作数，k 为 `accumulate`，默认 1），所以不满的最后一批与拆成微批都不改变一次更新；每 k 个逻辑批的梯度累加后走一步、裁剪梯度。正确率是更新前同一次前向里合法动作 Top-1 与所选动作一致的决策数除以有选择的决策数，不用样本权重。每次 `fit` 后 `policy_version` 加 1。

- **主机不等 GPU**：训练线程发射核函数、GPU 执行，两者只有在主机不同步时才重叠，所以一步里不做同步：批张量先钉住再异步拷（`encoding.batch._move`、`given`），裁剪目标的统计留在设备上累加（`Clipped.flush`／`means`），一步的逐样本行、正确率、梯度范数与统计打成一条异步拷进钉住内存（`trainer._Readback`），在下一步的反向发射之后才读回并记入 `updates.jsonl`。后果：非有限梯度晚一步才被发现，这一遍更新失败，磁盘上的策略仍是上一份归档，续跑重做这一遍。在一步里加代码时注意这几种写法会让主机等 GPU：从可分页内存拷到设备、从 Python 列表建设备张量、把设备上的数转成 Python 数。
- `Learner.load(检查点, 设备, training=, rates=, inference=)`：`inference` 只载来打（评估、蒸馏源），不恢复训练状态；否则严格续训（优化器、随机状态、日程）。`training` 是 profile 的训练设置，只换采样温度与容量设置（批怎么切、怎么打包），其余必须与检查点一致（给了 `rates` 时学习率不比较）；`rates`（`LearningRates`）换掉检查点的学习率，优化器状态与日程进度照旧（见 [network](network.md#检查点)）。

## 价值网络与 GAE

`value.py`，设计见 [architecture](architecture.md#价值网络)。

- **网络**（`Critic`）：`PolicyNetwork` 按 `CRITIC` 建一个结构版本 3 的小骨干（宽 128、4 头、8 层，局部编码器宽 64；约 2.4M 参数，不编译、用 sdpa），全局标记的最终状态接一个线性头、经 tanh 得到 V；头初始化为零，开始时 V 都在 0 附近。前向在 bf16 autocast 下跑。
- **词表与尺寸**（`value_reader`）：给了 `--value-vocabulary` 时，价值网络用那个检查点的词表读帧、按它的词表大小建表；否则用策略的。帧的解析跟着词表走：版本 3 的词表不合并同牌。
- **读值与拟合**（`Values`）：`read` 用滑动平均（`average`，`EMA` 0.998）按分片顺序读一轮每个宏动作的 V（批 512）；`fit` 走一遍这一轮（窗口 `FIT_WINDOW` 8 个分片：一个分片连同打包进程约 0.75 GB），每个宏动作的目标是它那一局的整局回报，均方误差，梯度裁剪 1.0，每步后更新滑动平均。骨干用与策略同样的 Muon／AdamW 分组，头用 AdamW，全部学习率固定为 `RATE`（2e-4，存档里的优化器载回后也改回这个值）。文件是 `<检查点目录>/value/current.pt`（网络、滑动平均、两个优化器、步数）。
- **GAE**（`gae(values, outcome, lam)`）：一局的局外决策按顺序，δ_t = V_{t+1} − V_t，最后一个的 V_{t+1} 换成整局回报，A_t = Σ λ^k δ_{t+k}。没有中间奖励、不折扣。
- **预训练**（`pretrain`，命令 `value-pretrain`）：数据是输出目录 `groups/round-0` 到 `round-(--rounds − 1)` 的 `run` 波，最后 `--held-out` 轮留出。
  - 先在留出上读两条参照线：状态摘要的最小二乘线（`line`：幕的指示变量、楼层、HP、最大生命、金币、遗物数、HP 比例，不止一个角色时加角色）与只按角色的均值（`character_only`）。
  - 训练部分按轮打乱，每拟合 `--check-every` 轮在留出上读一次（`check`：解释方差、按幕、角色内合起来的解释方差、按角色），比此前最好的高出 `GAIN`（0.005）才算提升并存下网络；连续 `--patience` 次没有提升就停，最多 `--passes` 遍。
  - 给了 `--value-init` 且这次运行还没有价值网络时，先把那个文件复制过来，第一次读数作为要超过的基准（`inherited`）。
  - 通过：最好的留出解释方差 ≥ max(`--gate`, 最小二乘线 + `--margin`)。报告写 `<输出>/value-pretrain.json`，网络另存一份 `value/pretrained.pt`；没通过时命令以 3 退出。
- **解释方差**（`explained`）：1 − Var(R − V) / Var(R)。

## 局外轮的优势

`Driver.advantages`：价值网络（滑动平均）先读这一轮 `run` 波每个宏动作的 V，再按段（一局）做 GAE（`--lam`），写进波目录的 `advantages.json.gz`。

- 文件格式 `rollout-advantages-v1`（`advantage.write`）：头里记 `kind=ppo-gae`、`lam`、`wave`、`runs`、`decisions`、优势的摘要（`advantage`：个数、均值、标准差、范围），正文是每段各决策的（宏动作序号、基线 V、优势）。更新只读正文的优势（`advantage.read`），按（段，宏动作序号）对上样本。
- 段的决策来自决策摘要（`segments.read_waves`）。greedy 战斗的战斗宏动作不留帧，不是策略宏动作，没有摘要行，所以 GAE 只沿一局的局外决策走，战斗决策既不读 V 也没有优势。
- `advantages` 步的记录：`explained`（这一轮的 V 对整局回报的解释方差）与按幕的 `explained_by_act`、V 的均值与标准差、回报均值、GAE 的标准差、蒙特卡洛优势（R − V）的标准差、每局的步数、读 V 的秒数。

### 读段

`segments.read_waves(轮目录, 波)`：每个决策要的是（序号、帧指纹、所选动作、是否在战斗中、帧的阶段、状态摘要：幕、楼层、HP、最大生命、金币、遗物数）。一波的决策摘要（`decisions.jsonl.gz`，采样进程交出段时记下，见 [play](play.md#采样对局的格式)）覆盖索引里的每一段时只读它，逐行转成段、同一段以后一行为准，段按索引的（分片，行）排，与读分片的顺序相同。摘要缺段的波（续跑时被打断在分片与摘要之间、帧读不出位置）整波退回读分片：要把帧全部解码一遍（时间几乎都在 `json` 解码与帧指纹上），各波的分片进同一个进程池，每个分片一个任务、只带该分片的索引行，`processes` 个进程（默认 CPU 数的一半，即物理核数：再多只有超线程的收益）按摘要的同一写法（`digests.decision`）算出决策；分片逐局读（`RunShards.runs`），一个进程手里只有一局解码后的帧；fork 前先 `gc.collect()` 加 `gc.freeze()`，否则进程里的回收会把驱动的堆页各复制一份；这些进程只活这一步，不像读取进程那样从服务进程起。

## 批与份额

`grpo.group_update` 把一轮的每一波当作一路（流），每个逻辑批按份额从各路取样本（`streams.sizes` 取整后加起来等于批大小）；`streams.priced` 只取有优势的段（剔掉的全组同结果的组的段没有）。局外轮的更新只有 `run` 一波，战斗轮只有 `fight-groups` 一波，合并轮两波都有。

- **份额权重**（`streams.buffer_weights`）：一波里按（角色，阶段）组等权、组内平分，单个决策不超过均匀份额的 `streams.WEIGHT_CAP` 倍（10；只出现几次的阶段按上限给，让出的份额分给其余组），整波之和为 1。战斗决策多，按组等权时每条分到的权重低于它在决策里的占比。`phase_weights="even"` 时每条决策权重相同（1 / 波的决策数），上限不起作用。`grpo.group_update(phase_weights=)` 把它用在每一波上并记进 `groups.phase_weights`；驱动传 `Settings.phase_weights`（`--phase-weights group|even`，默认 `group`），局外轮、战斗轮与合并轮的更新记录都带这一项。
- **尺度**。一波的组权重乘它占全部决策数的比例 N_波 / ΣN，训练器按 ΣN / B 缩放，所以一条决策每进一次批的权重都是 1/B。份额默认按各波的决策数（`batches.wave_shares`）。
- **一遍**。`pass_updates` 给出 ⌈ΣN / B⌉ 个逻辑批（局外轮与合并轮把它作为 `updates` 传入，B 是 profile 的逻辑批）；不给 `updates` 时最大的一路走完一遍为止（战斗轮）。别的路用完了从头再来（`streams.Joint`）。
- **按波的 token 预算**。`budgets={波: token 数}` 让这一波的微批按自己的预算打包（`streams.batches` 改的是该路配置副本的 `token_budget`，`shards.microbatches` 按它拆），其余波按 profile 的。合并轮给 `fight-groups` 取 `FIGHT_TOKEN_BUDGET` 与 profile 的较小者，与战斗轮相同。一个微批只来自一路，训练器按 `micro[0].source` 记形状。
- **读取进程**：每一路有自己的读取进程，数量按该路在批里的份额定：⌈份额 × profile 的 `loader_feeders`⌉、至少 2 个（`streams.stream_feeders`）；每个读取进程带 `loader_workers` 个打包进程。一路只有一个读取进程时，它解码下一批分片的间隙整条路停住。每一路的窗口是 `window_shards // 路数` 个分片（至少 1）。
- 每个样本按所在的路改记来源，训练器按来源分别报告损失。更新记录的 `waves.<波>.samples` 是这一遍里该波进批的样本数，`decisions` 是 ΣN。

## 裁剪目标

`grpo.group_update(learner, waves, reference, *, clip, kl, updates, window_shards, on_update, shares, accumulate, budgets)`，目标本身（`Clipped`）与参考（`Reference`）在 `clipped.py`。每个宏动作的损失：

L = −min(r·A, clip(r, 1 − ε, 1 + ε)·A) + κ·KL

- **优化温度化的策略**。宏动作按它记下的温度 T（`Sample.temperature`）从 π_T 抽出；r = π_θ,T(a) / π_old,T(a)，π_old,T(a) 是采样时记的 `old_log_prob`。宏动作的比值按整个宏动作算（各步之和）；宏动作几乎都只有一个决策。对数比值先截在 ±20，防止溢出。缺温度、对数概率或优势的样本报错。
- **裁剪**。比值在优势推的方向上越过 1 ± ε 后不再推；`clip_fraction` 是裁剪项起作用（A ≠ 0）的比例。A = 0 的宏动作没有策略梯度。
- **κ 按波给**。`kl` 是一个数，或 `{波: κ}`（必须恰好列出全部波）。`Clipped` 按微批取 κ：一个微批只来自一波（样本的 `source` 是波名，`with_advantages`），取那一波的；微批里来源不止一种或不在表里时报错。κ = 0 的微批不跑参考、KL 记 0。给表时 `Clipped.summary()` 另按波记 `sources.<波>`（`ratio_mean`、`clip_fraction`、`kl`、`zero_share`、各类比值与 `samples`）；只给一个数时没有这一项。
- **κ = 0 的波里 A = 0 的宏动作不跑**。它的损失恒为零、没有梯度：`group_update` 把 κ = 0 的各波 A = 0 的（局，序号）交给加载器（`skip`），打包时这些样本仍在原来的逻辑批里、不建 Replay（`loader.pack` 把它们作为最后一份、Replay 为 None），训练器跳过它们的前向与反传、计入 `unrun`（`Learner.fit`）。逻辑批的成员、每步的样本与权重、损失尺度都不变，每一步的梯度只差求和顺序（`test_without_a_kl_the_zero_advantage_samples_stay_in_their_batches_unrun_and_change_nothing`）。不跑的样本不进这一遍的损失、熵、正确率与 `Clipped` 的统计（`seen.zero_share` 因此为 0；各波的 `<波>_zero_share` 仍按全部样本算）。战斗轮约 24–30% 的决策 A = 0（全组选了同一动作的分叉树前缀为主）。
- **KL**。宏动作内各决策在合法动作上的 KL(π_θ,T ‖ π_ref,T) 之和，精确计算。`Reference.recorded()`：参考就是采这一轮的策略，`prepare_replay` 把各步记下的 `log_probs` 按槽位排成 `Replay.reference`（非合法槽位 −inf），`Clipped` 拿它当 π_ref,T，不载参考模型、不做参考前向；记下的分布与 `old_log_prob` 出自同一次采样前向，与训练端现算的差是跨批噪声。`Reference.load(检查点)` 载入一份冻结的策略，同批前向一次、不求导，词表必须与当前策略相同。κ = 0 时不跑参考、KL 记 0。
- **驱动怎么用**：局外轮 κ = `--kl`（默认 0.1），轮的 summary 说每段都记了分布（`distributions`）且策略摘要等于采样时的（`policy_digest`）时用 `recorded()`，否则载入 `current/`（没有时是起点检查点）作参考，更新记录的 `reference_recorded` 说是哪一种。战斗轮 κ = `Settings.fight_coefficient`：`--fight-kl`，不给时 0（`iterate.FIGHT_KL`）。合并轮 κ = `{run: --kl, fight-groups: --fight-kl，不给时 --kl}`；`recorded()` 另要求战斗组那一波也记了分布（`fight_groups.distributions`）。`Settings.fight_gradient` 关掉（`--no-fight-gradient`，只在合并轮、战斗 κ > 0 时接受）时，`Driver.price_fights` 以 `held=True` 写战斗组的优势（见[战斗组的优势](#战斗组的优势)），不剔除全同组、不算逐决策回报：战斗组那一波 `zero_share` 为 1、`unrun` 为 0，损失只有 κ·KL。
- **轮的种类变了就清动量**（`Driver._fresh_momentum`）：`update` 与 `update_fights` 在走一遍之前，从 `state.json` 找这次运行里轮号更小、已有 `update` 或 `fight_update` 的最后一轮，它记下的 `settings.turn` 与本轮不同、或者没有这样的轮时，调 `Learner.clear_momentum()`（`network.optim.clear_momentum`：把 Muon 各矩阵的 `momentum_buffer` 清零，AdamW 的状态不动，纯 AdamW 的优化器无事可做），清掉的缓冲数记在更新结果的 `momentum_cleared`（同类相接时为 0）。判断只读状态文件，所以中断后重做这一轮的更新、或逐轮新开进程，结果相同。
- **比值按优势的符号记**。`ratio_mean` 把所有样本混在一起，一个比值到 e^20 的样本就能把均值抬到上万。`Clipped` 另按 A < 0 与 A > 0 分记条数（`ratio_samples_<类>`）、比值超过 `OVER`（10）的条数（`ratio_over_<类>`）和最大比值（`ratio_max_<类>`，没有这类样本时为 null）；最大值跨微批取最大、不求和（`clipped.MAXIMA`、`combine`）。只有 A < 0 的样本，比值越大推得越重：r·A 比裁剪项小，min 取它。
- 熵按温度 1 报。每次更新记 `ratio_mean`、`clip_fraction`、`kl`、`zero_share`（A = 0 的比例）与各波的 `<波>_loss`、`<波>_zero_share`；`history.jsonl` 记一遍的均值。

## 战斗代价

`costs.py`：由一场战斗的战况算[战斗代价](CONTEXT.md)与战斗段的回报，记账取自 CombatSolver 0.44（`CombatBeamSolver.HealthResourceCost`、`ActEndingBossPolicy`、`PotionUsePolicy`），定价见 [ADR 0001](../../adr/0001-separate-combat-training.md)：

代价 = w·(入场 HP − 战后 HP) + (入场最大生命 − 战后最大生命) + Σ 药价 + 死亡价，回报 = −代价 / 100

`cost(战况, 价格)` 给分项（`Cost`：`hp`、`max_hp`、`potions`、`death`，`.total` 是合计），`fight_return(战况, 价格)` 给回报。

- **只读战况**：`kind`、`act`、`second_boss`、`ascension`、入场与战后（及最后一个决策时）的 HP 与最大生命、`potions_used`（content id）、`died`、`enemy_hp`、`enemy_peak`；`floor`、`run_id` 只进报错信息。回报不落盘，用到时按当时的价格现算。
- **HP 的去向**（`relief`，照搬求解器的 `ActEndingBossPolicy.ResolveHpRelief`）：
  - 普通与精英战 `none`，w = 1；
  - 第一、二幕的 Boss `act_clear_heal`，幕末回血，w = 1/5；
  - 难度 0–9 第三幕的 Boss `run_ending`（整局最后一场），w = 1，药价取 `final`；
  - 难度 10（`AscensionLevel.DoubleBoss`）的第三幕有两个 Boss：第二个（`second_boss` 为真）是 `run_ending`；第一个是 `none`，既不回血也不结束对局，w = 1、药价按 7／9／11。第三幕的 Boss 不是第二个时必须有 `ascension`，否则报错。
- **价格对象**：`Prices(tiers, final, free)` 的 `price(药水, 战况)` 按求解器的药水档（`tier`：`HIGH` 六种、`ELEVATED` 七种，其余为基础档）取 `tiers`，整局最后一场取 `final`；`free` 里的药水处处为 0。`FIXED` 是 7／9／11 与 1／1／1。有 `price(药水, 战况)` 的任何对象都能代替它；对象另有 `death(战况)` 时死亡价由它给，否则是 `DEATH`（100）。
- **拟合价表**（`potion_prices.py`）：`load(路径)` 读拟合写下的 JSON，`None` 或 `"fixed"` 给 `FIXED`。`linear` 按这场入场时的状态（战况的 `entry_state` 加 `character`、`ascension`，`features`）线性定价：幕 × 腰带满否 6 个基准价，每幕的缺血斜率与层数、持药数、难度、牌组 7 项、遗物数的斜率（按拟合时的均值与标准差标准化），角色、药水档与具体药水的偏移；整局最后一场取 `final`，`free` 为 0。`smoothed` 取 `previous` 与 `fitted` 两张表的均值，限在 `previous` 的 ±`cap`（0.3）之内，整局最后一场与零价药水照 `previous`。表里的列名与本代码的列（`Design.columns`）不同时拒绝读入。`describe()` 给种类与整张表的摘要（`digest`）。
- **按敌血的死亡价**（`ByEnemies(价格)`，`iterate.PRICES = ByEnemies(FIXED)`，给了 `potion_prices` 时驱动用 `ByEnemies(potion_prices.load(表))`）：药价照内层价格；死亡价 = `death_price(enemy_hp / enemy_peak)` = min(140, 60 + 125 × 占比)。`enemy_hp` 是这场最后一个决策时活着的敌人的 HP 之和，`enemy_peak` 是这场里活着的敌人最大生命之和的最大值（`fights.enemies_left`）；记录里没有 `enemy_peak` 时为 100。60／125／140 让它在起点策略的 Boss 死亡上（占比约 0.32）平均起来接近原来的 100。`describe()` 给出这几项与内层的价格表（`Prices` 记三项表，别的价格对象记它自己的 `describe()`），记进优势头的 `prices`。
- **零价药水**：求解器把稀有度为 5 的药水，以及有未熔化的石化蟾蜍（每场战斗开始给一块）时的药水形状石头，定为 0。5 是 `PotionRarity.Token`（枚举 None、Common、Uncommon、Rare、Event、Token）。帧里的药水实体不带稀有度；引擎的 `content_info` 命令（`{"cmd": "content_info", "ids": ["POTION.…"]}`，静态内容属性，与对局无关）对药水回 `rarity`（枚举名）。对 `public_catalog` 列出的 66 种药水全部查过：Token 只有 `POTION.POTION_SHAPED_ROCK`（石头本身就是 Token），所以蟾蜍那一条已被稀有度覆盖，`free` 默认是 `TOKEN` = {石头}。游戏更新后用同一命令重查。
- **战后 HP**：取战后第一个决策的值（含战后回血遗物）。死亡时 HP 项照算到 0（不管记录的 `exit_hp`），再加死亡价。最终 Boss 打赢时对局随之结束、没有战后决策，记录的 `exit_hp`、`exit_max_hp` 为 null：这时用这场最后一个决策时的 `last_hp`、`last_max_hp` 代替（掉血按 w = 1 照算，与求解器在最终 Boss 按完整 HP 比较一致）；连这两项也没有才记 0。其余战斗缺战后 HP 或最大生命报错。
- **死亡不计药价**：死在这场战斗里时药价项为 0。死了整局就结束，腰带里的药跟着作废，喝掉和留着一样不值钱；照计的话，同样是死，喝过药的段回报更低，各段全死的组也会因用药数不同而不算全同组，只教“别用药”。
- 最大生命的增减不打折，增加记为负代价。
- **复活不计价**：求解器给复活每点恢复的 HP 加价 9（`DeathSavePremium`），这里不照搬，因为复活约 24 HP 就是 216，比死亡价还大，回报会把被复活排在死亡之后。复活只按掉到它恢复后的 HP 计掉血；它用掉的瓶中精灵本该按药价计，但它不是 USE_POTION，引擎也不报防死事件，现在不进代价。
- **截断的战斗**：一场战斗打到单场决策上限（`RolloutRunner.max_fight_steps`，300）或整局步数上限时停在没赢的战斗里，战况记 `died`，照死亡计价（见 [play](play.md#采样对局的格式)）。

## 战斗组的优势

`fight_groups.py`：`advantages(轮目录, 价格, drop_uniform=, reward_to_go=, held=)` 给一轮的[战斗组](play.md#战斗组)写 `fight-groups/advantages.json.gz`。格式与局外轮的相同（`rollout-advantages-v1`），`kind=fight-groups`，头里记 `wave`、`prices`（`describe`：`Prices` 记它的三项表，别的价格对象记它自己 `describe()` 的返回值，没有这个方法就记类名）、`policy_version`、写出的段数（`written`）、`runs`、`decisions`、优势的摘要与 `stats`；剔除全同组时另记 `drop_uniform_groups: true`，逐决策回报时另记 `reward_to_go: true`。`held=True` 时每个决策的优势写成 0（`value` 与 `stats` 照算），头里另记 `held: true`；它与 `drop_uniform` 不能同开：要留住的帧不分组的结局。每次调用都按传入的价格从战况现算并重写（只读一波的决策摘要与战况，开逐决策回报时另解码分片），所以换价格不用重新采样。`iterate` 传驱动的价格（`Driver.prices`：`iterate.PRICES`，给了 `potion_prices` 时换成那张表），`drop_uniform` 固定为真（`iterate.DROP_UNIFORM`），`reward_to_go` 取 `--no-fight-reward-to-go` 的反面。

- **回报**：每条战斗段的 R = `costs.fight_return(战况, 价格)`，战况取这一波 `fights.jsonl` 里该段的那一行；每段必须恰好一行，缺行或多行都报错。
- **共享前缀**：同组各段从同一份入场存档开始，续打在动作给定时确定，所以在第一次选了不同动作之前帧都相同。分叉树（`segments.tree`）覆盖这段共享前缀：同一组的段按“到第 k 步为止帧相同”归并（帧的同一性是 `public` 与 `legal` 的指纹），到达者 ≥ 2 的节点上，优势 = 选同一动作者的回报均值 − 节点上全部到达者的回报均值；只有一种动作的节点记 0。动作是宏动作各步所选候选的元组。文件里的 `value` 在树节点上是节点均值。
- **分叉之后，不开逐决策回报**：优势 = R − 组内均值，不做状态回归：同一场战斗里幕、楼层、卡组这些状态摘要几乎不变。`value` 是组均值。
- **分叉之后，逐决策回报**（`reward_to_go=True`）：
  - 此后代价（`costs_to_go`）= 这场的代价（`costs.cost`，所以按敌血的死亡价照样生效）减去决策之前已付的：之前掉的血（段摘要里决策帧的 HP，乘这场的 HP 权重）、之前掉的最大生命、之前喝的药的药价（战死的不算，死亡本来就不计药价）。死亡记在战斗结束，每个决策之后都有。
  - 基线（`rewards_to_go`）：同组其他段里还在打这一回合的，取各自这一回合第一个决策起的此后代价，求平均；本段不进自己的基线，所以基线与本段的动作无关。没有别的段打到这一回合，就没有可比的，优势为 0（`stats.reward_to_go.unmatched` 计数）。按回报的单位（−代价 / 100）记。
  - 回合号与喝的药（`wave_steps`、`run_steps`）：从战斗组波的分片解码每个宏动作的帧，回合取玩家实体的 `round`（缺了沿用前一个宏动作的），喝的药是所选候选为 `USE_POTION` 的那瓶。每条段从帧里读出的药要与战况的 `potions_used` 一致，否则报错。解码要读整波的帧，与 `read_waves` 无摘要时一样按分片并行。
  - 前缀树照旧：经过同一节点的段到这个节点为止付的代价相同，节点上的比较本来就是此后代价的比较。
- **全组同结果的组**（组内各段的 R 全相等）：每个决策的优势显式记为 0，基线是 R。`drop_uniform=True` 把这类组整组剔掉：它的段不写进正文，更新时被 `streams.priced` 略过，分叉树与优势只用保留的组。一波的组全被剔掉时这一波没有有优势的决策，更新报错（`priced_waves`）。
- **剔除后各统计按哪些组算**：组数、全同组数、回报均值、组间方差占比、组内方差与 `kinds` 按全部组算；`segments`、`decisions`、`tree` 只按保留的组算；`dropped` 记剔掉的组数、段数与决策数。
- **头里的 `stats`**：组数、段数、决策数、回报均值、组间方差占比（单因素方差分析，`share`）、组内回报方差（`within_variance`：只算至少两段的组，各组的离差平方和相加，再除以各组自由度之和）、全同组数；`tree`：节点数、覆盖的决策数与比例、分叉节点数与比例；`reward_to_go`：按此后代价定价的决策数与无可比的决策数。
- **`kinds`：按战斗种类（普通、精英、Boss）各一份组内诊断**（`diagnostics`）。每份记组数、段数、全同组数、回报均值与组内回报方差，另有：
  - `death_rate`：先算每组内死亡段的比例，再在组间取平均；`death_varies`：生死有分歧的组数；`all_died`：各段全死的组数；
  - `potion_somewhere`：有段用过药的组数；`potions_per_segment`：先算每组内每段的用药数均值，再在组间取平均；
  - `potion_varies`：同一组里既有用药段又有不用药段的组数。在这些组上，先算组内“用药段 − 不用药段”的差，再在组间取平均，分别得到 `users_minus_others_death`（死亡率之差）与 `users_minus_others_cost`（战斗代价之差，HP）；
  - `users_minus_others_hp_lost`：掉血之差，只比活下来且有战后决策的段，两边都有这样的段的组才算；这样的组数是 `n_hp_pairs`；
  - 用药段指战况 `potions_used` 非空的段，即策略主动用了药；瓶中精灵被触发这类不经策略的消耗不算。

## 战斗评估报表

`fight_report.py`：由[战斗评估集](play.md#战斗评估集)的逐场行给报表。命令 `fight-eval` 打完即出，`fight-compare` 从写下的逐场行重出。代价按传入的价格现算，两个命令都用 `costs.FIXED`（死亡按 100 计，不是训练用的按敌血定价），换价格不用重打。

- **口径**（`record`）：行的战况加上种类、幕、楼层、第二 Boss、难度，交给 `costs.cost`。整局最后一场打赢的，对局随之结束，战后 HP 一律取这场最后一个决策的：策略一方本来就只有这个，求解器报告里的终局 HP 不用，两边同一口径。
- **`summary`**：分普通、精英、Boss 与全部（`all`），另加两组（`by_group`）：除最后一幕第二个 Boss 外的全部（`all_but_second_boss`）与第二个 Boss 单列（`second_boss`）。只训 A9 的网络没打过第二个 Boss（A10 才有），在人类 A10 集上读主行要看前一组。每组给：
  - 场数、打完的场数、死亡数与死亡率；
  - 净掉血（`hp_lost`／`hp_lost_error`）：入场 HP 减战后 HP，没有战后 HP 的（整局最后一场打赢）取最后一个决策的 HP，死了是入场 HP；
  - 平均代价与标准误，分项（`hp`、`max_hp`、`potions`、`death`）的平均；
  - 每场用药数、用过药的场数及其占比；
  - 死时持药未用（`held_at_death`）：不算整局最后一场，死亡场次中入场时腰带里有能喝的药、整场一瓶没用的场数与占比。瓶中精灵不算：它只会自己触发，引擎只给 AnyTime、CombatOnly 两种药水 USE_POTION 候选；
  - 危急帧：个数、出现危急帧的场数、在危急帧上用药的次数与比例，策略在温度 1 与战斗温度下的平均用药概率（求解器一方没有概率）。
- **`gap`**：两边都打完的战斗逐场配对，分种类给两边的平均代价、差（策略 − 求解器）的均值与标准误、两边的死亡数与每场用药数、策略更贵与更便宜的场数；`unpaired` 记两边各自没打完的场数和求解器没打的场数。
- **`behavior`（行为差异表）**：在两边都打完的战斗上，按动作种类与内容分行：
  - `potion`：每种药水一行，开场持有它的场数里用过它的场数，另记使用次数；
  - `setup`：开局选择，按来源遗物分（形状对不上的记 `other <来源区>/<操作> <下限>-<上限>`）；内容在能选多张时是选了几张（赌博筹码就是弃了几张），只能选一张时是选的牌；
  - `selection`：其余多选，按 trigger、操作与上下限分，内容是选了几张；
  - 每行给两边各自的次数、分母（这个键在这一边出现的次数）与比例。两边打法不同时，同一个键的分母可以不同。
- **`paired_plays`**：同一个集的两次打法逐场比较，分组同 `summary`，给：动作序列不同的场数、战况（`OUTCOME`：战后与最后一个决策的 HP 与最大生命、用药、死亡、决策数）不同的场数、死活不同的场数，以及三项差（第二次 − 第一次）的均值与标准误：代价（`difference`）、净掉血（`hp_lost_difference`）、每场用药（`potions_difference`）；另列动作不同的战斗 id。三项要一起读：拿血换药时代价降、净掉血升，只看一项会把它读成战斗变好或变差。
- **`human_table`**（`report-human.md`）：集里有 `human.json` 时，策略打完的每场与同一场人类的记录配对（入场 HP 必须相同，否则报错），按幕 × 种类（`HUMAN_CELLS`，第三幕第二个 Boss 单列）与合计给：场数、入场 HP、人类净掉血与毛掉血、策略净掉血（死亡记入场 HP）、差（策略 − 人类）± 标准误、策略更少／持平／更多的场数、策略死亡数与每场用药；再按角色给一张差值表，最后一张只看策略活下来的场次。Markdown。
- **`text`**：报表的几张表，依次是策略、求解器、差距、行为差异与两次打法。
- **输出**（`fight-eval --output`，放在 `runs/<名字>/` 下，只是运行记录）：`fights.jsonl`（逐场行，打完的带 `cost`：`FIXED` 下的分项与合计）、`metadata.json`（检查点、策略版本与权重摘要、精度、集、打了几场、角色、引擎数、危急帧打分的温度、秒数、采集进程计时）、`report.json`、`report.txt`，人类战斗集另有 `report-human.md`。

## 训练驱动

`main/iterate.py` 的 `Driver`，命令 `iterate`。轮 N（从 0 起）属于哪一种由 `Settings.turn(N)` 定：N < `warmup` 是预训练轮；之后 `joint` 时每轮都是合并轮，否则以 `outside_rounds + fight_rounds` 为一个循环，前 `outside_rounds` 轮是局外轮，其余是战斗轮。每轮依次做下表里属于它那种的步骤（合并轮的顺序是 `sample`、`fight_sample`、`advantages`、`fight_advantages`、`update`、`value`、`cleanup`）：

| 步骤 | 轮 | 做什么 | 写到 |
| --- | --- | --- | --- |
| `sample` | 预训练、局外、合并 | 一轮整局（`sample_runs`，[play 整局轮](play.md#整局轮)）：每角色 `runs_per_character` 局，局外按温度、战斗 greedy；循环里最后一个局外轮与每个合并轮（`records_entries`）另记战况与入场存档。没完成的局按 `Settings.quarantine`（2%，不是命令行参数）容忍，超出则这一步失败 | `groups/round-N/run/`，种子在 `seeds/iteration-NNNN.json`，难度在 `seeds/iteration-NNNN-ascensions.json` |
| `sample` | 战斗 | 在轮目录里建 `run` → `../round-M/run` 的链接（M 是这个循环最后一个局外轮，`entries_round`），抄来它的 summary 并记 `entries_from`，再采战斗组（`fight_groups.sample_fight_groups`，[play 战斗组](play.md#战斗组)）；失败段同样按 2% 核对 | `groups/round-N/fight-groups/` |
| `fight_sample` | 合并 | 从本轮自己的 `run` 记下的战斗采战斗组（`sample_joint_fights`，同战斗轮的 `play_fight_groups`），不建链接；失败段按 2% 核对 | `groups/round-N/fight-groups/` |
| `advantages` | 局外、合并 | [局外轮的优势](#局外轮的优势) | `run/advantages.json.gz` |
| `fight_advantages` | 战斗、合并 | [战斗组的优势](#战斗组的优势)，价格 `Driver.prices` | `fight-groups/advantages.json.gz` |
| `update` | 局外、合并 | 一遍[裁剪目标](#裁剪目标)，κ = `kl`。合并轮两波一起：κ 按波（`run` 取 `kl`，`fight-groups` 取 `fight_coefficient`），`fight-groups` 的 `token_budget` 取 `FIGHT_TOKEN_BUDGET` 与 profile 的较小者 | 检查点目录的 `current/`、`iteration-NNNN/` |
| `value` | 局外、合并 | 价值网络在这一轮的整局上拟合一遍并保存 | `value/current.pt` |
| `fight_update` | 战斗 | 一遍裁剪目标，κ = `fight_coefficient`（默认 0：不跑参考，A = 0 的决策不跑，记 `unrun`）；批的 `token_budget` 取 `FIGHT_TOKEN_BUDGET` 与 profile 的较小者 | 检查点目录的 `current/`、`fights/iteration-NNNN/` |
| `cleanup` | 局外、战斗、合并 | 见下 | 记下释放的空间 |

- 预训练轮之后的第一轮开始前要有 `value/current.pt`，否则报错并提示先跑 `value-pretrain`（`open_values`）。驱动不看预训练是否过了门槛。
- **设置**（`Settings`，命令行见 `--help`）：起点检查点、`config`（profile：换掉检查点的采样温度，其余训练设置必须与检查点一致，学习率另由 `learning_rates` 给）、`runs_per_character`（192）、`characters`（默认五个）、`seed_root`、`exclude_seeds`、`workers`（64）与 `processes`、`max_steps`（10000）、`engine_root`、`ascensions`（命令行的 `--ascension a` 给 [a, a]，默认 9）、`batch`（1024，必须是 profile 逻辑批的整数倍）、`window_shards`（8）、`learning_rates`、`clip`（0.2）、`kl`（0.1）、`warmup`（4）、`lam`（0.99）、`outside_rounds`（15）、`fight_rounds`（5）、`fight_groups`（600）、`fight_reward_to_go`（真）、`potion_prices`（None：固定价；战斗组的挑选与回报都按它，驱动开始时就读入，读不了直接报错）、`joint`（假）、`fight_kl`（None：合并轮取 `kl`，战斗轮取 0）、`archive_every`（5）、`value_vocabulary`、`value_config`。不在命令行上的：`quarantine`（0.02）、`fight_group_size`（8）、`fight_group_priority`（0.5）、`fight_group_kind_size`（`{boss: 16}`）、`fight_group_shares`（普通、精英、Boss 2:4:5，`FIGHT_SHARES`）。每轮的设置连同它属于哪种记进 `state.json`。
- **采样种子**：由 `seed_root` 与轮号派生（`env.seeds.round_seeds`，十六位十六进制，每角色等量）；避开 `exclude_seeds` 的文件（命令行默认 `cli.EXCLUDED_SEEDS`：开发集、开发集 2000、最终测试集、Defect 500 与两个战斗评估集的种子）和检查点记下的训练种子（`env.seeds.excluded_seeds`），按原样、按游戏读法（O 作 0、I 作 1）和按 `split_group` 三种写法核对。每局的难度由 `round_ascensions` 在 `ascensions` 窗口里分配（窗口是一个数时全都是它）。
- **轮的记录**：`sample` 记局数、失败数、结果、通关率、决策数与各阶段的数、秒数、通道（`channels`：网络这一轮答了多少决策）、前向拆分（`split`）、策略版本与摘要、采集进程计时；战斗轮记 `entries_from` 与 `fight_groups`（组数、段数、写出与失败数、结果、挑选的账、决策数、战况数、秒数、采集进程计时）；合并轮的 `fight_sample` 记同样的这些。`update` 记策略路径与版本、更新数、优化器步数（`pass_updates`）、`batch`、`accumulate`、损失、正确率、熵、份额与每批样本数、各波的进批情况、梯度范数、秒数与等批秒数（`wait_share`）、微批形状、`clip`、`kl`、`seen`（裁剪目标的统计）、参考与 `reference_recorded`、`greedy_fights`；合并轮的 `kl` 是按波的表，`seen.sources` 按波记统计，另记 `fight_advantages`、`unrun` 与 `budgets`。`value` 记均方误差、步数与累计步数。`fight_advantages` 记组数、回报均值、组间方差占比、组内方差、全同组与剔除、树的覆盖、`kinds` 与 `reward_to_go`。
- **检查点**：`--checkpoints`，默认 `checkpoints/` 加 `--output` 在 `runs/` 下的相对路径（`network.checkpoint.checkpoints_for`）；输出不在 `runs/` 下时必须给出，也不能放进 `runs/`。`state.json` 记下它（`checkpoints`），续跑给了别的目录就报错；记有更新而检查点目录里没有 `current/` 时报错（否则会从起点检查点载入，丢掉已做的更新）。每次更新后存 `current/` 并按轮归档：局外轮与合并轮到 `iteration-NNNN/`，战斗轮到 `fights/iteration-NNNN/`（硬链接，`archive_checkpoint`）。检查点的 `progress` 记轮号、这次更新的记录、`advantage`（固定写 `act-groups`，沿用旧检查点的取值）与累积的训练种子（`training_seeds`）。
- **归档的去留**（`prune_archives`，清理步做，按 `Settings.keeps_archive`）：交替时一个归档所在的轮与下一轮属于同一种就删掉，所以留下的是每段局外轮与每段战斗轮的最后一轮，以及正在做的这一轮；一个循环末的检查点是 `fights/iteration-NNNN/`（含这个循环全部的局外与战斗更新）。合并轮只留 (N − `warmup` + 1) 是 `archive_every` 倍数的轮，以及正在做的这一轮；启动脚本的评估间隔取它的倍数。
- **清理**（`cleanup`，局外轮、战斗轮与合并轮做，预训练轮不做）：删掉到这一轮为止各轮 `run` 与 `fight-groups` 两波的分片（`accepted/`）、索引、优势、决策摘要、入场存档（`fights/`）、战况（`fights.jsonl`）与 `picks.json`，留 `summary.json`、`quarantine/` 与轮目录的 `metadata/`；下一个战斗轮还要挑的那一轮的入场存档与战况不删，经战斗轮的链接也不删；合并轮的入场存档本轮用完即删。预训练轮的分片在第一个局外轮的清理里删掉，所以 `value-pretrain` 要在那之前跑。输出目录下的 `interrupted/` 整个删。
- **断点续跑**：重跑同一条命令（`--iterations` 可加大）。每一步落盘后才记入 `state.json`，已记下的步骤跳过；被打断的步骤留下的目录移到 `interrupted/` 后重做（这一轮的清理把它删掉）；被打断的整局轮整轮重采，被打断的战斗组按 `picks.json` 接着打剩下的段。策略更新已保存而未记入时不会再更新一次：只认这次运行自己的 `current/`，其元数据的轮号与更新记录对得上就沿用（`_saved_update`）。SIGTERM 与 Ctrl+C 一样结束正在进行的步骤，`status.json` 记下停在哪一步。输出目录的 `iterate.json` 记运行身份（`format`、起点检查点的绝对路径、`seed_root`），续跑与它不符就报错，要换只能用新输出目录；其余设置可以在两次运行之间改，从剩下的步骤生效；只是已开始的一轮必须按它开始时的种类做完，改了模式（`joint`、`outside_rounds`、`fight_rounds`）使这一轮换了种类时报错。同一输出目录不能同时被两个进程写（`.training.lock`）。
- **采样进程**：驱动加载策略后、第一次更新之前 fork 一组（`workers` 个引擎；`processes` 个进程，默认等于引擎数），整个运行的各轮都用它，前向按 `bias_budget(网络配置)` 拆分。每轮结束后它们的引擎退出、进程留下（`Samplers.rest`），训练期只留进程、不留引擎。原因见 [play](play.md#采样进程分工)。
- 采样、策略更新、价值网络在同一个进程里轮流用 GPU，每步结束归还显存缓存（`release`）；全局层是同一个被编译的函数，各步的梯度模式、精度和模块不同，所以驱动放宽编译器对同一函数变体数的上限（`COMPILED_VARIANTS`），否则后出现的运行方式一直不被编译。

看内存时注意：`ps` 的 RSS 含 fork 共享页，各进程的值不能相加；采样进程的私有内存随段变长而涨。

## 蒸馏

`main/distill.py`，命令 `distill`，设计见 [architecture](architecture.md#蒸馏)。

- **源与路由**：`--fights` 与 `--outside` 两个检查点（可以是同一个）按推理载入，词表必须相同、温度必须相同且战斗与局外的温度不同：采样进程给每个决策标上它的温度，`DistillSamplers._answer` 每次前向把这一批交给两个网络各算一遍、按温度取对应网络的那一行（战斗温度的取战斗源）；每个网络有自己的编码表。
- **一轮**（`sample_round`）：源网络在 `--ascension`（默认 9）上打每角色 `--runs` 局整局，全部决策按温度抽、战斗也留帧，每个决策带着它在全部候选上的分布；写成数据目录 `<--data 或输出>/round-NNNN/run/`。没记下分布就报错。
- **学生**（`load_student`）：检查点目录里有 `round-*` 时载入最新的一个严格续训，否则按 `--profile`（默认 `configs/rtxpro6000-450m.json`）新建结构版本 4 的网络（`torch.manual_seed(0)`），词表是源的词表加上合并同牌要的 `copies`；模型开启 `monster_behavior` 时另登记行为图符号和关系（`student_vocabulary`）；`--warmup`、`--muon-lr` 只对新学生有效。`--initialize-from` 对新学生调用 `initialize_student`：校验尺寸、注意力头数等语义设置，复制非表参数，保留已有符号ID；字段表和关系表会排序，故按名称重映射 `encoder.field`、`encoder.program_relation` 与各全局层 `relation` 的已登记嵌入行。新行保留新学生初始化值，不恢复源优化器或日程；初始化来源与源训练种子进入检查点元数据。已有轮次仍严格续训。
- **目标**（`Distill`）：每个决策 KL(π_源 ‖ π_学生)，在温度 1 下比较：源的分布由记下的温度 T 下的分布还原，π ∝ exp(T · log π_T)；一个宏动作的损失是它各决策之和，样本权重按（角色，阶段）组等权（`data.group_weights`，不设上限）。正确率是两者最可能候选一致的比例。
- **留出**：种子根 `<--seed-root>:held`、每角色 `--held-runs` 局的固定一轮（排除权重初始化源继承的训练种子）（`round-0000`，保留），每轮后分战斗与局外两边打分（每个决策的 KL、argmax 一致率），合起来的 KL 记作这一轮的留出 KL。
- **收尾**：留出 KL 连续 `--patience` 轮没有相对降低 `--tolerance` 时开始衰减：学习率在已做更新数的 `--decay-fraction` 内线性降到零（从这一轮的检查点按衰减长度重新载入），降完就结束；`--no-decay` 不衰减。状态在检查点目录的 `state.json`。
- **存放**：检查点 `<--checkpoints>/round-NNNN/`，只留最新 `--keep-checkpoints` 个；每轮一行写进输出目录的 `rounds.jsonl`；训练轮的分片学完即删（`--keep` 留下）。`--check-sources <轮目录>` 只给两个源在自己那一边打分。
- 采样进程在训练之前 fork、各轮共用，轮间引擎休息，原因同训练驱动。

## 遥测

`updates.jsonl` 每次成功更新后写入：损失、正确率、策略熵、裁剪前梯度范数、各组学习率、耗时（`duration_seconds`，从上一步结束算起）与其中阻塞在取批上的秒数（`wait_seconds`，等读取进程的时间；两者之差是训练进程自己的时间）、宏动作数，各波的损失与零优势比例，裁剪目标的比值均值、裁剪比例、KL 与按符号的比值统计，按路（`sources`）的加权损失、权重、样本数与加权熵，以及 `round` 与 `stage`（`groups` 为局外更新，`fights` 为战斗更新，`joint` 为合并轮的更新）。更新记录的 `wait_share` 是一遍的等批占比（Σ等批 / Σ耗时）：占比高说明更新阶段卡在读取端。同一条更新记录的 `shapes` 按来源合计这一遍微批的形状：微批数、行数、真实 token 数与补齐后的 token 数（行数 × 长度桶）、注意力对数（每行长度的平方和）与补齐后的对数（行数 × 长度桶²）；真实与补齐之比就是全局层花在补齐上的份额。

`history.jsonl` 每轮一行：`turn`、局数与通关率、采样秒数；局外轮另有 `explained`、`gae_std`、`monte_carlo_std`、更新的步数、损失、熵、KL、裁剪比例、比值均值、更新秒数、价值网络的 `value_mse` 与秒数；战斗轮另有组间方差占比、回报均值、更新的步数、损失、熵、裁剪比例、比值均值、采样与更新秒数、价格摘要（`fight_prices`）。合并轮有局外轮的全部各项（`kl`、`clip_fraction`、`ratio_mean` 只算局外决策），另有战斗决策的 `fight_kl`、`fight_clip_fraction`、`fight_ratio_mean`、`fight_loss`，以及组间方差占比、回报均值、战斗组采样秒数与价格摘要。`status.json` 是最近写入的状态（`running`、`updating`、`completed`、`interrupted`、`failed`，带轮与步骤），不能证明进程仍存活。

## 已知的坑

- 局外轮的 KL 参考平时是采样时记下的分布；轮里有段没记分布、或手里的策略摘要与轮的 `policy_digest` 不同时，驱动退回载入一份完整的参考检查点（450M 要多占一份显存），更新记录的 `reference_recorded` 为假。
- 战斗轮默认不算 KL：一遍里比值漂出窗口的样本被裁掉，但没有东西把策略拉回采样时的分布。
- 合并轮的战斗决策有 KL，A = 0 的也要跑（战斗轮约 24–30% 不跑），战斗那部分的更新相应变慢。
- 预训练轮的数据在第一个局外轮的清理里删掉，之后不能再重跑 `value-pretrain`。

## 战斗信号的固定状态验证

本地探针入口与验收由[训练改造工单02](../../../.scratch/training-rework/issues/02-probes.md)维护。探针先冻结种子隔离的状态点与候选，两个估计器使用相同的每点轨迹预算；每个独立重复重新抽未来，两个候选共享未来种子，策略抽样独立。参照未来与估计未来隔离，策略随机数在同一次采样进程中不重置；恢复时使用另一个已记录的策略随机数种子。当前重新播种不改变抽牌顺序，因此结果只描述这一条件下的动作差估计，不等于完整信息集Q。

`metadata.json` 与脚本快照记录输入哈希、采样分组和判据；`points.json` 保存状态与动作，`arms.jsonl` 保存每条轨迹的分组、未来种子、代价与战况，`per-point.json` 保存重复估计及独立参照，`report.json` 报告按种子配对的误差与动作收益区间，`validation.json` 记录完整性核对。共同独立参照本身有噪声，MSE绝对值包含参照误差；配对MSE差值在期望中消去共同参照噪声项。按估计选择替代动作的收益，相对于始终选择原候选计算，单位为每个测试点的HP代价减少。

这类探针只采样并估计动作差，不更新策略；其正结果支持做受限的小步更新验证，不能直接替代完整PPO、独立留出迁移或整局胜率验收。

## 多未来覆盖实验驱动

工作区的 `p3_coverage.py`（`.scratch/training-rework/scripts/`）比较扩展到多个回合的二候选动作差更新与完整战斗组更新。全战斗对照复用 `fight_groups.advantages(reward_to_go=True)` 与 `grpo.group_update`，重放并强制候选的续打只用于估计动作差，不进入裁剪目标，防止把强制动作的占位对数概率当作采样概率。预算按引擎实际执行的战斗决策数统计，找点主干分别计入两种二候选方法，重放前缀也计入；完整战斗对照每遍内不放回挑入场，耗尽后以新的组身份和策略抽样继续采，直到预算满足。KL在各组共享的训练帧上校准。实验参数、验收、种子与进度维护在工单07和运行目录，不改变训练驱动默认行为。
