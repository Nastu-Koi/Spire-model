# data：分片、索引、样本与权重

`main/data/` 是训练各轮的波（整局轮的 `run`、战斗轮的 `fight-groups`、蒸馏的轮）共用的分片格式及其读取。

| 模块 | 内容 |
| --- | --- |
| `index.py` | 分片写入（`ShardWriter`）、索引行（`index_row`）、读索引（`read_index`）、一局的分片行（`member`） |
| `shards.py` | 对局校验（`validate_run`）、`RunShards`（一个或几个目录读成一个数据集；`read` 一次读进整片，`runs` 逐局交出）、样本与权重（`samples`、`group_weights`）、微批切分（`microbatches`） |

## 格式

一个分片目录是 gzip 分片加索引：`accepted/*.jsonl.gz` 每局（或每条段）一行、各为一个 gzip 成员；`index.jsonl.gz` 首行是表头（`kind=policy_index` 与控制版本），之后每局一行：`run_id`、`seed`、`split_group`、角色、难度、各阶段可训练宏动作数（`phases`）、来源 `source`、契约哈希、分片与行号；采样的对局另记 `ROLLOUT_FIELDS`（`policy_version`、`policy_digest`、`iteration`、`victory`，所在组 `group`，结局 `outcome`，每个有选择的决策是否记下了采样分布 `distributions`）。`summary.json` 是这一波的摘要，`contracts` 记各契约哈希对应的引擎契约。

索引的计数按当前控制规则过滤：只数主策略的可训练宏动作（`control.policy_macros`；greedy 战斗不留帧的宏动作也不算）。加载时拒绝表头不符（旧控制版本）的索引，读分片时复核每局的计数与来源，对不上就报错。

`ShardWriter(flush=True, resume=True)` 供训练各轮的波使用：每行写完即刷到索引，中断后续写同一目录，已登记的行保留，新对局写进新分片；中断时打开而未登记的分片留在原处、跳过不用。分片按决策步数封顶（默认每片 2000 步）。

### 来源

`validate_run` 按来源核对每一局，分片读出时与组样本时都会调用：

| `source` | 谁写 | 约束 |
| --- | --- | --- |
| `rollout` | 训练与蒸馏的采样 | `sampling=full_distribution`；公开历史、控制与奖励账本都是当前版本；宏动作里没有控制器步骤；每个宏动作有有限的 `old_log_prob` 与 `reward`；只有战斗的宏动作可以不留帧（要带决策计数） |
| `evaluation` | 评估 | 完整对局 |
| `independent`、`recorder_bc`、`demonstration` | 示范数据（`spire_codex_data` 的导出、求解器 `verify` 的产物、旧的录制）；训练不再读它们 | `independent`、`recorder_bc` 要求 `bc_only`、`status=partial`、声明的 `teacher_visibility`；`demonstration` 要求 `teacher_visibility=public` |

完整对局要求 `status=complete` 且 `victory` 为布尔值；停在幕开头或战斗结束处的段例外（`victory` 为空、`outcome=reached`、带 `segment`）。每个宏动作的步必须与引擎的判定一致：标签在完整合法候选里、`forced` 等于“只有一个候选”、同一宏动作不跨揭示边界、帧的难度与契约与对局相同。

## 多个目录

`RunShards` 可以读多个分片目录，读成一个数据集：每个目录各有自己的索引与 `summary.json`，不合并文件；权重归一、检查点契约与种子集合按合起来的整体算。最大的放第一个：每个读取进程都持有整份索引，第一个目录的行原样使用，其后目录的行各多带一个目录标记（`root`）。训练的一次更新只读一波，价值网络的预训练读几轮的 `run` 波。

## 权重与损失尺度

每个（角色，阶段）组占 1/G，组内宏动作等分，不分来源（`group_weights`）；训练驱动的更新另给单条决策设上限（`streams.buffer_weights`，见 [learn](learn.md#批与份额)）。权重按整个数据集的索引计数归一，分窗口读取不改变组的总权重。反传用 `N/B × Σ(w_i·L_i)`（N 是全数据宏动作数，B 是逻辑批大小）：每个完整批的梯度不因数据集增长而按 1/N 缩小，组间相对权重保留；最后不足 B 的批仍用 N/B。

不做按组重采样：稀有组的副本会落在同一个读取窗口的相邻几批里，模型拟合的是眼前的重复；要均衡，副本必须分散到整轮。

一个逻辑批按 `microbatches` 切成微批：样本不拆分，短的先取，每个微批的样本数、token 数与 token 对数分别不超过 `microbatch_size`、`token_budget`、`pair_budget`；单个样本超出预算时自成一个微批。切分只改变计算顺序，不改样本权重，所以这几项（连同长度桶与读取进程数）在严格续训时取 profile 的值（`config.CAPACITY_SETTINGS`）。预算按补齐后的行数 × 长度计，而全局层的投影与前馈只算真实 token（[network](network.md#全局层只算真实-token)），补齐只落在注意力上：450M 的 `token_budget` 因此取 98,304，一步两个微批左右。

## 已知的坑

- 一局的总宏动作数不是可训练样本数；控制器过滤后的计数在索引里。
- 控制规则或索引格式变了，旧的波读不出（索引表头不符），只能用当前代码重采。
