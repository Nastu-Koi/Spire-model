# network：网络、优化器、检查点

`main/network/`。设计见 [architecture](architecture.md#全局骨干)。

| 模块 | 内容 |
| --- | --- |
| `model.py`、`attention.py` | `PolicyNetwork`：实体编码器、字段间注意力、局部程序编码器、带关系偏置的全局层、决策头；`GraphedStack` 把 20M 采样时的全局层按桶补齐后作 CUDA graph 重放；`EncoderTables` 与 `SharedEncoder.from_tables` 是采样时按内容存表的实体编码 |
| `config.py` | profile 的 `model` 与 `training` 节（`ModelConfig`、`TrainConfig`），采样温度，一次运行的学习率（`LearningRates`）；`ModelConfig.backend` 是注意力实现（`sdpa` 默认，`reference` 供 `tiny()` 的 CPU 正确性检查），`TrainConfig.optimizer` 是 `muon_adamw`（默认）或全用 AdamW 的 `adamw` |
| `optim.py` | Muon／AdamW 分组（`HybridOptimizer` 把两者合成一个优化器，`BatchedMuon`）、学习率日程（`BootstrapSchedule`：预热、查找表衰减、收尾衰减） |
| `checkpoint.py` | 检查点保存、载入、版本检查、归档（`archive_checkpoint` 用硬链接发布不可变的快照）；`checkpoints_for`：由输出目录定检查点目录 |
| `policy.py` | `SessionPolicy`（一个会话的策略与编码缓存）、`choose_batch`（多会话一批选择，`Choice` 带所选候选、对数概率与采样分布 `log_probs`）、`Decisions`／`prepare_decisions`（采样进程把决策打包：批与合法槽位掩码）、`replay_batch`／`prepare_replay`（把宏动作的决策步合成一批算对数概率，带记下的采样分布作 KL 的参考） |

## 配置

| | 20M（`configs/rtxpro6000.json`） | 200M（`configs/rtxpro6000-200m.json`） | 450M（`configs/rtxpro6000-450m.json`） |
| --- | --- | --- | --- |
| 结构版本 | 3 | 3 | 4 |
| 层数、宽度、头数 | 24、256、4 | 24、768、12 | 32、1024、16 |
| FFN | 704 | 2304 | 3072 |
| 局部编码器 | 宽 128、4 头、2 层 | 宽 384、6 头、2 层 | 宽 512、8 头、2 层 |
| 参数 | 约 21.3M | 约 195M | 约 454M |
| 层重算 | 关 | 必须开（`checkpoint_layers`） | 必须开 |

200M 是 20M 的三倍宽度版本：深度不变，沿关系做多跳推理的层数和学习率随深度的行为与小配置一致；局部编码器与骨干保持 1:2 宽度比，头维度 64。关系偏置是 `[批, 头, token, token]` 的稠密张量（各全局层的表并排一次查表、直接按各层读取的 [层, 批, 头, query, key] 布局就地散布、就地填充 −inf，在 autocast 下直接建成注意力的 dtype，多条关系的和在该 dtype 里相加；每次散布的元素数不超过 `attention.BIAS_ELEMENTS`：采样一批几千对一次建完，训练微批到 pair 预算时退回逐层）。200M 不开层重算时一个逻辑批放不进显存，所以必须开；显存预算（`token_budget`、`pair_budget`）取 profile 里的值，给同机运行的评估留出显存。`ModelConfig.tiny()` 只用于 CPU 正确性检查。

### 结构版本 4

版本 4（[ADR 0006](../../adr/0006-structure-v4-450m.md)）的张量与函数和版本 3 相同，检查点按自己记下的版本载入；两者的区别在训练时怎么算：

- **全局层的关系偏置保持稀疏**：在 GPU 上求梯度的前向（训练的重放）里，`flex_relation_biases` 只建一张 `[批, token, token]` 的关系编号表（无关系为 0）和按长度屏蔽补齐 key 的块掩码，各层共用；注意力走 flex attention，`score_mod` 按编号查本层的表。表按序列复制一份、用 FP32：反传把每个分数的梯度原子地加进表里，共用一份几百格的表时争用让反传慢几百倍（[试错 29](../29-collector-throughput.md)），BF16 的副本则在 BF16 里累加梯度。表的第 0 行在前向里换成常数零，与稠密路径的 `padding_idx` 一样不收梯度；直接读权重的话，第 0 行会收到所有无关系对的梯度（与稠密的表梯度余弦只有 0.71）。每对 token 最多一条关系，稠密路径对多条求和，所以多于一条时报错（每个前向等一次设备）。不求梯度的前向（采样的 CUDA graph、参考策略）仍用稠密偏置，数值相同。
- **实体编码器按行分块重算**：开层重算的训练前向里，字段编码（`SharedEncoder._fields`）按实体行切成每块不超过 `RECOMPUTE_FIELD_SLOTS`（65,536）个字段格的块，每块单独 checkpoint；每组程序的局部块也各自 checkpoint。字段编码在 FP32 下跑，一个到 token 预算的微批有约三万个实体 × 三十多个字段，不重算时留下 40–60 GB 激活，全局层只占 7–14 GB（工单 66）。

450M 上一次完整更新（512 个宏动作，含优化器状态）的显存峰值从版本 3 的 76.0 GB 降到 14.9 GB，损失相同，每次更新慢约 7%。训练打包再对实体行去重（[encoding](encoding.md#批打包)）后，450M 每个逻辑批的前向加反向在战斗帧上从 3.28 s 降到 1.77 s、局外从 3.72 s 降到 2.57 s，CPU 打包从约 1.8 s 降到 1.1 s（工单 66）。

局部程序编码器按节点数分组、每组补齐到 2 的幂（`ProgramGroup`），但每组的字段表只装真实节点的字段，`nodes` 记各节点在补齐的 `programs × length` 布局里的行；编码器对紧凑表算字段块，再散布进零矩阵（`SharedEncoder.programs`）。原因：一组里的节点数参差（采样时只编码编码表里还没有的程序，`wire.GROUPED` 把它们并成两组，见 [play](play.md#采样进程分工)），补齐行占多数，字段块的注意力与逐元素核在补齐行上照算；补齐行经字段块后本来就是零，紧凑计算的结果与补齐计算相同。

全局层以 `torch.compile(dynamic=True)` 编译（`compile_blocks`）：宽度 256 的矩阵很小，一步要发几千个小算子，融合 norm、残差与门控比算力更要紧。编译在每个进程首次前向时进行，形状变化不重编。

## 优化器与学习率

| 参数组 | 优化器 | 学习率 |
| --- | --- | --- |
| Transformer 的 Attention／FFN 矩阵（全局层、局部块与字段块） | Muon | `1e-3` |
| 查找表（符号、字段名嵌入，局部与各全局层的关系偏置表） | AdamW，无权重衰减 | 起始 `1e-2`，第一轮内（`embedding_decay_updates`）几何衰减到 `1e-3`（`embedding_lr_final`）后恒定 |
| 其余骨干参数 | AdamW | `1e-5`（两档相同） |
| 头部 | AdamW | 20M `3e-5`，200M `1e-5`（fan-in 增至三倍） |

- 日程：前 `bootstrap_warmup_updates` 次更新线性预热（20M 为 200，200M 与 450M 为 1000），之后恒定；梯度裁剪 1.0；逻辑批 512 个宏动作，超出显存预算时拆成微批、梯度累加后更新一次。续训接着检查点的日程进度，已过预热就不再预热。
- 收尾衰减：日程可以让所有参数组在 N 次更新内线性降到 0，之后停止（`distill` 在留出 KL 不再下降时用它，N 取已做更新数的 `--decay-fraction`）。衰减长度记入调度状态，中断后只能以同一长度续接；衰减完的检查点不能再续训，只能载来打。
- 一次运行的学习率可以单独给（`iterate --learning-rates <json>`；`network.config.LearningRates`）：四组 `muon`、`backbone`、`embedding`、`head` 的峰值，`embedding` 是查找表衰减结束后的值，有衰减时起点按原比例一起改，衰减的长度与比例不变。严格续训时优化器状态、更新计数与日程进度照旧恢复，只换学习率；保存的检查点 `training` 里写实际用的值，下次不给文件就沿用。带 `--config` 严格续训时，给了文件则 profile 里的学习率不参与一致性比较（用文件的），不给文件则 profile 的学习率必须与检查点一致；查找表衰减长度不算学习率，照旧要一致。`configs/learning-rates-grpo.json` 是迭代用的一组小学习率（20M profile 各组的十分之一），`learning-rates-grpo-x2.json` 是它的两倍。不给文件时沿用检查点的学习率。
- 日志记各组实际学习率、裁剪前梯度范数分布与裁剪比例，每 100 次更新抽样各参数组的绝对与相对 L2 变化（embedding 的相对变化按整组范数，含本批未触及的行）。
- Muon 用 `optim.BatchedMuon`：同形状矩阵的 Newton–Schulz 迭代堆成一次批量矩阵乘（PyTorch 的实现逐矩阵做，逐矩阵的核函数发射比 GPU 执行慢），动量与更新量逐矩阵与 `torch.optim.Muon` 相同、只差批量核函数的舍入，状态格式相同，两者的检查点互相可续。
- Muon 在 PyTorch 实现里按矩阵形状调整更新量，最优值仍可能随宽度漂移，200M 的 Muon 学习率要单独确认。
- `optim.clear_momentum(优化器)` 把 Muon 的动量缓冲清零、返回清掉的个数（`Learner.clear_momentum()` 包一层）。Muon 的更新量是正交化后的动量，长度与动量的大小无关，所以换了一类数据之后旧动量不会随衰减淡出，要显式清掉；训练驱动在轮的种类切换时调它（见 [learn](learn.md)）。

## 精度

默认 BF16 autocast；实体编码器与决策头（query、key）在所有路径上用 FP32，对数概率与加权损失 FP32。原因：同一个决策的概率在采样时几个会话一批、不填充，训练时填充到桶；全局层在 BF16 下对相同输入逐位一致，但实体编码器的批小且大小不定，FP32 矩阵核在小批上末位不同、散射求和不保证累加顺序，这些差异进入 BF16 后被逐层放大。`encoder_precision=fp32` 可让整个编码不用 autocast。裁剪目标的比值用采样时记下的 `old_log_prob`，采样与重放之间的这种数值差异会进入比值。采样时实体与程序的编码取自编码表（[play](play.md#采样进程分工)），是在更早的另一批里算的，同属这类 FP32 跨批差异：v30 第三幕的离线对照里，表上取的与本批现算的编码差均值 1.4e-7，同一批决策的 greedy 一致率与对数概率差（99.2–99.9%、均值 1e-3）和把同一批拆成两半的差别相当。

精度有两套写法：profile 的 `precision` 取 `no`／`bf16`，是训练的混合精度，采样也按它；`evaluate` 与 `fight-eval` 的 `--precision` 取 `bf16`／`fp32`，`fp32` 关掉全局层的 autocast，用于降低评估噪声（[play 已知的坑](play.md#已知的坑)）。

## 检查点

一个检查点是一个目录：`weights.pt`、`optimizer.pt`、`runtime.pt`（随机状态、调度状态与训练配置）、`manifest.json`（格式、编码与公开历史版本、训练版本、结构与训练配置、词表、规则文本摘要、`progress`：策略版本、更新数、训练过的种子 `training_seeds`，以及写它的命令另记的东西：`iterate` 的轮号与这次更新的记录、`distill` 的轮号）。只存 `state_dict`，包结构变化不影响载入。保存先写进暂存目录再原子发布：已存在的目录不覆盖，只有 `current/` 原地交换（Linux 的 `renameat2`），读的一方总看到完整的一份；归档用硬链接（`archive_checkpoint`）。训练命令的检查点目录见 [learn 训练驱动](learn.md#训练驱动)与[蒸馏](learn.md#蒸馏)；输出目录只有运行记录。

载入（`load_model`）核对格式、公开历史版本、编码版本、规则文本摘要、训练配置里有 `ascension` 与结构版本，不符即拒绝；带 profile 严格续训时，采样温度与容量设置（`CAPACITY_SETTINGS`：长度桶、token 与 token 对预算、微批上限、读取与打包进程数，只改一个逻辑批怎么切、怎么打包）取 profile 的，其余训练设置必须一致（`TrainConfig.with_sampling`）；严格续训（`restore_training`）另核对训练版本（`bc-decay-v5`，覆盖损失尺度、优化器分组、控制步骤过滤和衰减）、`runtime.pt` 与 manifest 的训练配置一致、优化器分组与调度状态，一致才恢复。

| 用法 | 行为 |
| --- | --- |
| `iterate --checkpoint <检查点>` | 第一轮从该检查点严格续训（恢复优化器、随机状态和调度进度）；之后从这次运行自己的 `current/` 续 |
| 加 `--config <profile>` | 只把采样温度换成 profile 里的，其余训练设置必须与检查点一致 |
| 加 `--learning-rates <json>` | 换学习率，profile 的学习率不参与比较 |
| `evaluate`、`fight-eval`、`distill` 的源 | 只载来打（`Learner.load(inference=True)`），不恢复训练状态；衰减完的检查点也能用 |
| `play-steam` | 只载模型与词表（`load_model`） |
| `distill` 的学生 | 检查点目录里最新的 `round-NNNN/` 严格续训，没有时按 profile 新建 |

检查点记结构版本，其它版本按版本报错。只编辑 manifest 不能改已保存优化器的学习率（manifest 与 `runtime.pt` 不一致即拒绝），换学习率用 `--learning-rates`。

## 已知的坑

- 查找表的学习率只能在从初始化出发时取高值；对一个已围绕固定随机表训练过的网络，`1e-2` 会破坏已学内容。改变表的学习率要从初始化重新训练。
- 其余 AdamW 组的学习率未作进一步筛选。

## 全局层只算真实 token

一个批里各决策的长度参差（采样一次前向 50–166 个 token、中位 79），按最长的补齐后补齐占 token 的三到六成。全局层的投影、q／k 归一化、前馈与残差都是逐 token 的，只有注意力要看到同一条决策的全部 token。所以 eager 的全局层（训练、可微重放、450M 采样里装不进[打包布局](#采样时的全局层cuda-graph)的前向）只带真实 token：`_hidden` 把编码器输出的 `[真实 token, 宽]` 直接送进各层，`Block.forward(x, valid, bias, slots)` 在 `[真实 token, 宽]` 上做归一化、投影与前馈，`Attention._packed` 只把 q、k、v 按 `slots`（每个 token 在 `[决策 × 长度]` 补齐布局里的位置）散进补齐布局去做注意力（稠密偏置的 SDPA 或 flex），输出再按 `slots` 取回；末层归一化之后才散回 `[决策, 长度, 宽]` 给决策头。补齐位置的 q、k、v 为零，与补齐路径相同（零的 RMSNorm 是零，键被偏置屏蔽、查询的输出不读），所以两条路径的值在数学上相同（`test_a_block_on_the_real_tokens_only_computes_the_padded_blocks_values`）；在 GPU 上只差矩阵形状不同的 bf16 舍入，FP32 下与补齐路径的差和补齐路径自身两次的差（flex 反传的原子加）分不出（工单 train-speed：三步后参数更新量相对差 0.47% 对 0.45%）。

450M 上（工单 train-speed，ppo-one 的起点、真实的局外与战斗轮）：一步（1,024 个宏动作）的 GPU 时间战斗 4.31 → 3.47 s，补齐只剩在注意力上；token 预算随之从 49,152 提到 98,304（一步的微批从约 4 个减到约 2 个，每个微批的主机开销与同步摊薄）后，每步局外 3.92 → 2.86 s、战斗 4.53 → 3.68 s，显存峰值 14 → 11–14 GB。旧路径加大预算反而变慢（补齐跟着变多）。

## 采样时的全局层：CUDA graph

一次采样前向只带少量决策，20M 的 24 层全局层要发射几百个小核函数，解释器与分发器发射它们的时间比 GPU 跑完还长。采样进程（`Samplers`）打开 `PolicyNetwork.graphed()`：无梯度、评估模式、在 GPU 上的前向把批补齐到桶形状（行数 `ROW_BUCKETS`、每条决策的 token 数 `PAD_BUCKETS`；补的行各有一个有效 token，注意力才有限），每种形状第一次出现时录一张 CUDA graph（录前在旁路流上热身两次），之后把输入拷进图的缓冲区重放，输出切回原形状。重放的核函数就是 eager 在补齐批上发射的那些，所以 greedy 选择与 eager 相同，对数概率只差补齐带来的 bf16 舍入。训练与可微重放不走这条路。超出最大桶的批退回 eager；补齐后 行数 × token 数² 超过 `GRAPH_PAIRS`（2^24）的批也走 eager：每张图留着自己的一份 24 层关系偏置，约 192 字节 × 行数 × token 数²，录下就不释放，一张 256 行 × 768 token 的图约 29 GB（工单 59 的采样显存耗尽）；这么宽的批受 GPU 限制而不是主机，eager 并不更慢。

宽度超过 `GRAPH_MAX_WIDTH`（512）的网络在**打包布局**上录图（`PackedStack`，`PolicyNetwork._packed`）。450M 一次前向的算量大，上面的行桶与长度桶把真实 token 放大到 2–2.6 倍（全局层每次前向：这样的图 26.95 ms，eager 只算真实 token 18.41 ms）；可 eager 每次前向发射 32 层要花主机约 15 ms，采集进程把下一次前向的准备与上一次的 GPU 重叠之后（[play](play.md#采样进程分工)），这 15 ms 成了瓶颈。打包布局两头都顾到：

- 一次前向的决策按长度从长到短、首次适配地首尾相接装进宽 `PACK_WIDTH`（256）的行（`pack_rows`，用 batch 的主机端长度 `host_lengths`），行数按 `PACK_ROWS`（1–8 逐个，之后 10、12、14、16、20、24、28、32）分桶，每桶每种精度一张图。行里每个格属于一条决策（`segment`），关系偏置在同一条决策的格之间照常、其余为 −inf（`relation_biases(allowed=)`）；空格只能看自己，注意力才有限。所以每条决策的状态与它单独一次前向的相同，补齐只剩行尾与桶。
- 各图共用输入：隐状态、有效格与各层偏置各一块缓冲，按最大桶分配一次（BF16 偏置约 2.1 GB，FP32 约 4.3 GB），一张图读它的前面一段；一次前向把输入直接写进去（偏置用 `relation_biases(out=)` 就地建）再重放。各自一份的话每行要多 67 MB（BF16）的偏置副本。前向在同一条流上依次重放，下一次的写入排在上一次之后，共用是安全的。
- 一条决策长于一行、或行数超过最大桶时，这次前向走 eager 的真实 token 路径。

## 采样时的实体编码：编码表

实体编码器的输出只依赖内容：一个 token 的编码只看它自己的字段行（`fields`），一个程序的向量只看它的节点、边与所绑实体的编码（`_program`）。依赖整条决策的部分（引用的加法、`token_programs` 的取用、`local_norm`、投影、全局层）都在这之后。所以采样时采集进程把编码按内容留在 `EncoderTables` 里：`TableBatch`（`main/play/wire.py` 解包出来的批）只带新内容的字段和每个 token、程序在表里的行。`from_tables` 先把新 token 与所有新程序节点合成一次 `fields`（`Fields.cat` 补齐到最宽的字段数），写进 token 表；再算新程序（绑定从 token 表取）、写进程序表；最后按行取出全部 token 的编码与程序，其余与 `forward` 相同。训练与可微重放不走这条路。协议与行的分配见 [play](play.md#采样进程分工)。

## 静态怪物行为输入

`ModelConfig.monster_behavior` 默认为 `false`，启用时使用现有局部程序编码器处理敌人的静态行为规则图，策略参数的形状不变。检查点记录开关和规则目录摘要，规则不匹配时拒绝载入。该开关由模型检查点决定，不属于训练续跑时可替换的采样设置。新学生可使用 `configs/rtxpro6000-monster-behavior.json` 蒸馏起步；同尺寸策略通过 `distill --initialize-from` 按名称迁移已有嵌入并复制其余兼容权重，新增规则仍需训练适配。学生词表登记新规则，源网络保持自己的读取方式。输入范围与覆盖限制见 [encoding](encoding.md#怪物行为规则图)。
