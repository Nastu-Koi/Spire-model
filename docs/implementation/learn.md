# learn：蒸馏、合并PPO、价值与药价

## 蒸馏

Round logs record separate wall-clock seconds for teacher sampling, policy updates, value fitting, teacher held-out scoring, student rollouts, and student value scoring. Value replay packs only the first policy decision of each macro; policy training still packs the full macro.

`distill.sample_round`交错提交各角色的整局，最多保留 `--workers` 个在途任务，完成即写压缩分片。学生请求由共享推理线程微批执行；独立冻结源通过公开 JSON 帧打分。`LabeledPolicy`按显式角色和战斗上下文选择源，行为策略按整局选择。首轮源执行，之后每角色对局源、学生各半。

`scripts/frozen_teacher_view.py` 在冻结源码进程中使用该版本的字段白名单，再按实体类型还原旧公开格式。它同时处理候选与解码器候选表，保留原生候选标识、目标、卡牌位置、能力层数和原有奖励关系。学生采样、训练和回放使用当前公开帧。四种教师传输都将此文件纳入适配器摘要，避免跨输入版本复用轨迹或留出标签。

每步`log_probs`记录行为温度下分布，`teacher_log_probs`独立记录T=1源分布。Replay分别携带reference与teacher_reference；KD只读取后者，不用行为温度还原源目标。完整合法候选按稳定标识对齐，多选作为宏动作，样本等权。留出 KL 和价值拟合的汇总误差在设备上累加，阶段结束再回传读数。

每轮保存身份摘要，包含模型、源、种子与轨迹执行方式。每轮检查点保存为 `round-NNNN`，`best` 按固定教师留出轨迹的 KL 选取，与价值准入独立。A10 六角色学生在独立、固定的配对校准种子上整局贪心。每局同时保留战斗与局外价值样本。蒸馏命令不启动 RL；调用方在达标轮中选择 RL 起点。

指定 `--target-win-rate` 后，`student-win-target.json` 固定首次评估轮、10 轮间隔和胜率目标。首次评估轮由 `--rounds` 指定。中间轮继续训练策略、拟合价值头和计算教师留出 KL，跳过学生整局采样。评估轮使用所有计划种子作为分母，在检查点中保存结果与是否满足门槛。达标后本地启动脚本写入 `distill-ready` 并退出。脚本的 `--start-rl` 模式先校验达标检查点，再进入 RL。RL 入口会在需要时执行独立价值头校准。

所有蒸馏采样波在开始前写 `sampling-identity.json`；兼容纯教师波的旧名 `source-wave.json`。单局引擎失败写入 `quarantine`，有原生 stderr 时保留末尾诊断。继续采其他对局，训练和留出统计仅使用通过校验的完成局；整波没有可用决策时不能更新。相同身份续跑时校验角色、种子、权重摘要、轮次和难度，核对学生子波并从主波修补缺失学生记录，只补采既未完成也未隔离的对局。身份不匹配时报错，缺少清单的旧波另存后重采。

指定 `--teacher-only-from-round` 后，运行保存起始轮次。从这一轮起，蒸馏训练波的所有对局由教师执行，主分片同时用于策略和价值拟合。采样身份显式记录纯教师模式，恢复时校验；独立学生留出评估沿用当前策略。

`--greedy-teacher-from-round` 单独控制训练波中的教师执行方式。生效后，串行决策和并行采样都对教师执行的整局取 argmax。轨迹标记 `sampling=argmax`，确定性动作的行为对数概率为 0，每个有选择的步骤保存按原生候选顺序排列的 `teacher_log_probs`。训练直接读取该软标签。运行保存切换轮次，训练波的身份和对局索引分别记录 greedy 方式，恢复中断采样时核对两者。混合波中的学生对局继续按其行为策略行动，固定教师留出轨迹与独立学生价值评估沿用各自的采样方式。

`distill --learning-rates` 读取 `LearningRates` 的四组数值。严格续跑用 `Learner.load(..., rates=...)` 恢复优化器矩与日程步数，重设各组的学习率。采样身份由采样前权重与采样设置决定，因此从同一轮起点恢复时可以复用已完成的波。省略参数时续用检查点学习率。`rounds.jsonl` 记录策略更新实际用到的学习率和梯度裁剪比例。

并行采样在首批引擎工作进程启动前初始化回放进程服务器，并在同一服务器预加载共享内存管理器。采样和后续加载共用该服务器，所有训练窗口的加载工人复用同一个管理器。

## 价值

每轮蒸馏先拟合原五角色教师的动作分布。随后固定本轮策略主干，局外头与特权编码以每个局外宏决策的真实整局胜负 ±1 为标签，用 MSE 拟合 V = 2p − 1。用这一版局外估值经多引擎并行读图与批量前向，给每一场战斗生成相对入场地图估值的边际价值差标签（非最终战存活取同背景出场估值减入场估值，第三幕二号 Boss 获胜取 +1 减入场估值，任何战斗死亡取 −1 减入场估值），同场所有战斗宏决策共享该标签。战斗预热只更新战斗标量头。愚者从共享学生自玩收集两类样本。

`rounds.jsonl` 的 `value_fit.outside` 与 `value_fit.combat` 各记录拟合步数和宏决策数。独立校准的 `value_gate.by_target` 分别报告局外终局回报、非最终战资源价值差、最终 Boss 边际价值差的样本数与 EV。零样本或目标无方差时 EV 记作 null。准入要求合并战斗和局外 EV 各达到 0.1，以及原五角色合计胜率达到同批冻结教师水平。达标轮按最低留出 KL 选择。

旧单价值头检查点仅使用局外宏动作拟合终局价值。旧合并 PPO 从决策摘要读取已采样的局外价值，用更新前的模型补算缺值。

## 旧检查点的合并 PPO

`iterate.distill_start` 按留出价值准入和教师 KL 选择蒸馏轮。存在胜负而缺达标轮时，`Driver.prepare_value` 在独立的训练与留出种子上重新拟合和验证价值头，达标后保存初始检查点。启动状态保存价值报告、开发基线和药价拟合结果。

`--allow-low-value-ev` 允许从已有有效校准数据得到的有限低 EV 启动合并 PPO。报告中的 `passed` 仍由实测 EV 判断，`continued_with_low_ev` 记录本次许可。该许可连同价值头和它的优化器写入运行的初始检查点，恢复准备阶段时复用同一份权重。

`coverage.counts` 从整局决策摘要统计有效局外和战斗宏动作，包括未存帧的 greedy 战斗。战斗组按角色与类型选初始入场（默认优先占比 0.65，目标宏动作比例 `fight_macro_ratio=0.5`），每次补采前原子保存选中的批次。中断续跑使用持久化的入场计划和已写入的轨迹身份。入场池耗尽后开始下一遍，使用新的组标识和独立动作采样。

`fight_groups.rank_labels`（`rank-midrank-v2`）使用成对死区比较计算严格零均值的并列秩优势：生死分化组以存活严格优先、全幅度 `[-1, 1]` 输出且战死分支共享负秩；全存活组使用 `2 HP` 等效血量死区并按 `0.5` 幅度上限缩放；全死组在记录了敌方峰值血量时按剩余敌血占比（`5%` 死区、`0.5` 幅度）破平局。前两幕 Boss 适用幕末回血折算权重 `0.2`，终局 Boss 存活段资源代价记为 `0`。分叉树对到达同一节点的续打以节点真实均值重算基线，并对同动作的标签取平均。分叉后按任一续打到达回合的第一条决策确定剩余代价，回合与饮药记录优先从波的决策摘要读取，缺失时回退解码分片。各回合单独排序，单条续打无法比较时标签为零。

`grpo.group_update` 各波的数据消费一遍，按整局宏动作份额设定各波的 KL 锚定权重，并支持通过 `advantage_scales`（默认 `outside_pg_scale=2.0`）独立放大局外策略梯度而不改变战斗帧 KL 约束。逻辑批按实际采到的样本数分配批尺寸，尾批继续消费剩余数据。两个来源的 PPO 使用采样时的动作分布，宏动作内部累计对数概率和 KL。零优势只影响 PPO 收益项。轮日志分别记录真实宏动作计数、战斗覆盖和有效优势数量。

已有的旧训练目录沿用已记录的 HP 幅度目标、入场抽取、训练流和价格版本。新运行的排序策略和入场采样方式写入运行身份与采样计划。

## 旧合并轮的动态药价

`Driver.refresh_prices` 用单独的种子生成战后公开点（排序战斗模式下仅在药价准备波开启公开点录制，默认 `price_pairs=1024`），再由 `potion_collect` 每种子取一对候选续局，经 `Samplers` 并行执行留药与丢药分支。续局核对公开前缀，再从相同点开始留药或执行合法丢药。训练标签为弃药后续代价减留药后续代价（前两幕 Boss 计入回血权重，终局 Boss 获胜不计掉血代价）。边界库存由上一价格版本估值，终局库存价值为零。续打样本不足时沿用当前有效价格。

`potion_model.PotionMLP`（`potion-mlp-v2`，兼容读取 `v1`）以药水档位固定价为先验残差，结合公开入场特征、档位独热与强正则药水嵌入，采用 Huber 损失（`delta=25 HP`）训练与留出门控验证，使用时最低为零，并在评估模式下按药水与输入特征缓存单次推理结果。低频药水优先查找拥有足够样本的已验证版本，否则使用当前模型的零嵌入共享上下文残差曲线估值。首版通过后从第一轮生效。此后默认每轮结束用本轮策略的配对标签微调。每次完成训练都将药价词表、权重和 AdamW 状态原子写入 `fit-state-NNNN.pt`，即使留出未改善也保留训练进度。下一次从前一份训练状态续训。已接受的价格单独存入版本目录，在下一轮 PPO 生效。

## 恢复与评估

策略和价值优化器分别保存。current在价值拟合后更新，轮状态记录每步及价格版本；同一运行恢复，不混用新运行初始化。采样、价值held、价格held、开发/最终测试按seed隔离。开发集greedy FP32，实际难度显式保存；正式能力结论来自固定开发/战斗对照，不来自训练胜率或蒸馏一致率。

A10 双链 GAE 均使用 γ=1、λ=0.95。局外链计入两次局外宏决策之间的全部整局奖励。按幕截断时，更新前用采样权重对分片中的下一幕首张特权地图帧批量估值，作为局外链末步的自举值。终局与战斗专项练习的局外自举值为零。每轮 PPO 更新前，使用采样权重的局外头与多引擎池并行提取地图帧并按 256 帧合批，为整局与练习计算战斗末步目标：非最终战存活取同一地图背景下的出入场价值差，最终 Boss 获胜取 +1 减入场价值，任何战斗死亡取 −1 减入场价值。战斗中间步向本场下一战斗决策自举。只对选中批内的优势按「角色 × 阶段 × 是否专项练习」分别去均值、再以各阶段组内标准差归一化（消除共享 Critic 跨角色向均值收缩及高胜率专项练习对常规战斗的负优势偏移），并在统计中记录 `character_means`；战斗价值目标保留原始单位。

贪心学生校准也在分片索引保存策略摘要和终局结果。旧评估索引缺少结果时，按分片与行号读取已完成整局并核对对局标识。若重算优化步后的学生权重与缓存不同，运行保留旧学生波，用当前权重重新采对应种子。

A9 v7 单卡配置使用 4 个 feeder（4 卡配置 `configs/zhangchi-4xa100-a9-v7.json` 为每 rank 4 个 feeder / 4 个打包进程，并关闭 `compile_model` 以规避 PyTorch 2.10 Inductor 在多卡 NCCL 下的编译期 `futex` 死锁与首轮编译停顿，同时保留采样 CUDA 图与原生 BF16 SDPA）。`loader.stream` 优先检查波目录下的 `obs-cache/` 旁路（`main/data/obs_cache.py`）：若目标 `run_id` 齐全且词表指纹与 `single_stack` 一致，则通过单个 `forkserver` 子进程一次性解码紧凑二进制观测并分块派生打包进程直接组装 `Replay`（通过消费确认管道将 `/dev/shm` 在途逻辑批上限锁定为 `CACHED_INFLIGHT_BATCHES=16`，且 `gae.fit_epochs` 在单轮决策数超过 `MAX_CACHED_EPOCH_DECISIONS=200_000` 时改为按 epoch 逐遍流式读取而不跨 epoch 驻留共享内存张量，避免 `262k` 等大批量撑爆 `/dev/shm`，同时跳过 Epoch 1 的 gzip+JSON 解码与 `observation()` 重解析，按内容哈希跨局去重本地效果程序）；任一局缺失或校验不匹配时自动回退到 JSON 分片流式读取路径。回退路径下，每个 feeder 首批解码达 1 个逻辑批或前序打包已排空时即刻派发打包，仅在已有在飞打包任务时再攒够 2 个逻辑批合并派发，且当 `loader_feeders > 4` 时将在飞窗口上限收紧为 1 以控制内存峰值；打包进程对分片新解码的已清洗帧开启 `observation(..., mutate=True)`，并在逻辑批内复用同一次观测解析的结果来计算长度、切分微批并打包张量。最后不足一个逻辑批的样本由独立进程汇总打包。多卡 SPMD（`torchrun --nproc_per_node=N`）下，`main/env/dist.py` 提供进程组与按 dtype 合并展平的 `all_reduce_grads`；`Learner._optimize_batches` 按 `world_size` 缩减单卡 `loss_scale` 并在 `clip_grad_norm_` 前跨 rank 规约全量参数梯度（全局未用参数还原为 `None` 梯度，与单卡 AdamW/Muon 步进逐位一致），`Clipped.sync_distributed` 汇总全量 `approx_kl`、阶段熵、在线 EV 与 `aux_combat` 指标；`gae.price` 将战斗端点与自举地图帧切片 `scatter` 至各 rank 并行估值后回传 rank 0 落盘，`gae.fit_epochs` 通过 `_partition_table` 按分片顺序将选中集合均分为互不相交的等长子集，使各 rank 仅解码与缓存自己的 1/N 分片。开启 `TrainConfig.async_collection`（默认 `false`，`configs/rtxpro6000-a9-v7.json` 亦保持 `false`，见试错 [112](../trials/112-same-process-async-prefetch-dynamo-gil.md)，且不支持与多卡 SPMD 同开）时，PPO 维护独立推理副本 `_CollectionActor`（关闭采样 CUDA 图录制以允许与训练并发），在每轮首个 epoch 结束并释放加载器进程池与共享内存后同步当前权重快照，并在独立 CUDA stream 上于后台预采下一轮首波 `runs-000` 与第二个 epoch 重叠；每轮报告另记录 `async_prefetched` 与 `prefetch_overlap_seconds`。

A10 的 PPO 先在完整轨迹上计算两条 GAE 链的价值目标，再从本轮整局与练习中按不低于 `ppo_batch_size` 且向下对齐到 `ppo_step_size` 的最大整数倍抽取全部可用宏决策（充分利用每轮采到的决策，避免多余决策被截断浪费），在选中集合内按「角色 × 阶段 × 是否专项练习」中心化并按阶段组内标准差归一化两阶段优势。每个 epoch 按 `ppo_step_size`（默认 4,096；`configs/rtxpro6000-a9-v3.json` 为 8,192 / `ppo_batch_size=65536`）拆分为多次优化步并完整遍历该集合一次（默认 2 个 epoch），每步以 `ema_decay`（默认 0.99）更新 FP32 EMA；`TrainConfig.outside_pg_scale`（默认 `1.0`，`rtxpro6000-a9.json` 为 `3.0`，`rtxpro6000-a9-v4.json` 为 `2.0`）可在双链联合 PPO 中独立放大局外策略梯度项而不改变战斗项或价值/熵系数；`TrainConfig.critic_backbone_grad_scale`（默认 `1.0`）控制价值头与 `aux_combat` 回传到共享主干的梯度缩放，`0.0` 时在 `_replay_scores` 处对价值输入 `detach()`（A9 主线保持 `1.0`，见试错 [111](../trials/111-a9-v4-critic-backbone-detach.md)）；`TrainConfig.outside_value_backbone_grad_scale`（默认 `null`，继承前者）可单独缩放或切断局外价值头回传至主干的梯度而不影响 `combat` 价值头与 `aux_combat`；`TrainConfig.advantage_clip`（默认 `null`）在归一化优势进入 PPO 策略损失前做对称截断（`[-clip, +clip]`）以抑制战死尾部极值尖峰。`configs/rtxpro6000-a9-v8.json` 面向高噪声多角色 A9 RL 切换为 `adamw` 优化器、`ppo_step_size=16384`、`outside_value_backbone_grad_scale=0.0`、`advantage_clip=3.0`、`outside_pg_scale=2.5`、`other_temperature=1.0` 与 `ema_decay=0.995`；`TrainConfig.act_stratified_gae=true`（默认 `false`）启用按 `(character, practice, act)` 分幕中心化（组内 `<16` 回退 `(character, practice)`）并按 `(phase, practice, act)` 分幕标准差缩放，消除 Act 3 终局大方差对 Act 1–2 的尺度淹没；`configs/rtxpro6000-a9-v9.json`（本地 `ppo_batch_size=131072 / ppo_step_size=32768`）与 `configs/zhangchi-4xa100-a9-v9.json`（4×A100 `262144 / 65536`）保留 436 轮原版 `PhaseCritic`（见试错 [116](../trials/116-critic-v2-outside-cross-attn-overfit.md)），联合启用 `act_stratified_gae=true`、`practice_use_aux=true`（以单常量锚点激活 `PhaseCritic.tower` 读取 `aux_p_win`）与 `other_temperature=0.85`；`configs/rtxpro6000-a9-v12-262k.json` 依托进程内 Rust 原生采样池将单卡 A9 五角色批大小翻倍至 `ppo_batch_size=262144 / ppo_step_size=65536`，并恢复 `other_temperature=1.0`、`outside_entropy=0.001` 与 `bootstrap_warmup_updates=12`。多 epoch 仅在首遍从分片流式解包（跳过未选中对局并复用已清洗帧，避免重复 `clean_public`）并缓存已打包的 CPU 逻辑批，后续 epoch 打乱逻辑批顺序直接重放，避免重复解压与打包，全部 epoch 结束后立刻清空缓存并回收残留的命名共享内存文件。微批切分在逻辑批内按长度桶排序，桶跨级且已有足够样本时提前切出以压低 padding。`TrainConfig.target_kl`（默认 `0.02`）启用近似 KL 早停：某遍 `approx_kl > 1.5 × target_kl` 时提前结束本轮剩余 epoch。支持 `--character-runs Character=N` 按角色调整单波采样局数；断点续跑强制校验不可变实验身份以及配置与学习率文件的 SHA-256。每个 epoch 的报告记录实际不同决策数、优化步数、两阶段熵、近似 KL、早停标记、两阶段在线 EV、`aux_combat` 胜负准确率/血量 MAE、跨层读出权重和梯度范数。使用 `--denoise` 续训时，同时减半各组（含价值头）学习率并把目标决策数与优化步批量翻倍。`distill --policy-only` 支持纯策略 KL 蒸馏（跳过每轮价值拟合、愚者价值波及评估期的价值读出），配合 `--eval-every N` 每 N 轮评估一次学生整局胜率，达标后通过 `warmup-value`（32k 六角色大样本、`FIT_BATCH=128`、冻结主干、硬 EV 门禁 `outside ≥ 0.30 / combat ≥ 0.25`）一次性预热双价值头与 `aux_combat`，同一命令（`--phase terminal --reset-critic`）也负责 Phase 1（稠密进度）→ Phase 2（纯终局 `±1`）切换校准。Phase 1（稠密进度）练习规划按 `aux_combat` 预测的单场战斗胜率 $[\hat{p}_{\text{fight}}(1-\hat{p}_{\text{fight}})]^2$（20% 均匀保底）加权抽样；Phase 2（纯终局 `±1`）改按 `(character, act, kind)`（样本不足 12 场时依次回退至 `(act, kind)` 与 `kind`）分层对 `public_value` 做单调校准得到单场存活率 `p_win`（避免普通战混桶或强弱角色混桶拉偏校准，同时避免在 `private=None` 公开入场帧上读取 OOD 的 `aux_p_win`），再按 $[\hat{p}(1-\hat{p})]^3$ 叠加轻度类型加权（Boss 2×、精英 1.5×，均匀保底 5%）抽样。

PPO 运行、练习入场估值、GAE 分片读取与战斗端点地图估值均复用 `loader.forkserver_context` 预载了 `feeder_server` 的同一个 `forkserver`，确保所有工作进程与加载打包进程共用唯一一个 `torch_shm_manager`；`Samplers` 子进程在 fork 后关闭继承的 `forkserver` 保活管道，避免拖住服务进程退出。练习入场加载、GAE 分片解码与地图帧合批的进程池由 `loader.process_pool` 创建，每个工人只用 1 个 intra-op 线程：从 `forkserver` fork 的进程默认每核一个线程，十几个工人同时拷贝结果张量时线程池互相争核，单进程毫秒级的拷贝会拖到秒级。feeder、打包进程与采样进程各自设为 1 个线程。

六角色 A10 稠密实验通过 `iterate --fresh-dense` 从 profile 创建共享随机模型，按全局 `--seed` 初始化并保存 `initial` 检查点。随后直接用 PPO 的双链 GAE 学习两头。局外头用 softplus 输出非负的剩余回报估值。战斗头保持带符号的价值差，非最终战存活仍用同背景出入场估值，终局胜负的出场端分别为 3 和 0。局外链累计楼层、Boss 和通关的实际整局奖励。轨迹、恢复标记和检查点校验各自的奖励与目标版本，定价拒绝混用两种轨迹。显式指定轮次上限并完成至少 10 轮后，以 `initial`、第 10 轮实时权重和 EMA 进行同种子评估。

A10 双链 PPO 的 `--forever` 从 `current` 的下一轮持续训练。每轮提交最新权重、优化器和报告，第 10 轮检查点单独归档；显式传入 `--archive-every N` / `--eval-every N`（不写入 `iterate.json` 续训身份，默认关闭）时，每 N 轮额外归档 `round-NNNN`，并在 `pool.rest()` 与 `torch.cuda.empty_cache()` 后启动独立子进程完成 FP32 贪心 EMA 开发集评估（输出至 `eval-rNNNN-ema/report.json`）。每轮结束后自动清理超出最近 3 轮练习窗口的旧轮次轨迹、练习与战斗分片，仅保留历轮 `report.json` 与 `practice-starts.json`（蒸馏同样在每轮落盘后清理早于最新 1 轮的训练波分片，保留留出波与 `summary.json`）。练习池 `practice.recent_entries` 自动跳过 `save.spire_standalone.ruleset` 与当前轮不匹配的旧轮波。正式配对评估由带轮次上限的运行或周期评估子进程执行。跨进程异步 PPO（`main/async_ppo.py`，由 `--async-actor-gpus` 与 `--async-learner-gpus` 触发）由无 CUDA 状态的 CPU supervisor 分别派生独立的 Actor 与 Learner 进程组（单卡直起，多卡经 `torch.distributed.run` 启动独立进程组），通过 `/dev/shm` 原子文件总线（`bootstrap.json`、`ready/round-NNNN.json`、`done/round-NNNN.json`、保留最新 2 份不可变快照的 `weights/v*.pt`）解耦采集与定价/训练：Actor 以 `inference=True` 运行并保留 `SamplingGraphs` CUDA 图（权重变更时经表 epoch 重置 `Samplers` 与工人端 `Sent` 映射），Learner 独占锁、契约、GAE 定价（使用最新 Critic）、PPO 2-Epoch 优化、权重发布与检查点落盘（原始波清理窗口扩展至 `KEEP_RAW_ROUNDS + 1` 避免与练习规划竞争），并在 `--async-max-lag`（默认 1）下将策略滞后严格封顶在 1 轮，同时在每轮 `report.json` 记录 `async_round_lag`、`async_policy_lag`、`async_actor_wait_seconds`、`async_learner_wait_seconds`、`effective_round_seconds` 与 `effective_decisions_per_second`。

战斗结局辅助监督随选中的宏决策写入优势文件。每个战斗宏决策读取同场胜负及 `(出场 HP − 入场 HP) / 入场最大 HP`，生命差限制在 [−1, 1]。胜负交叉熵和生命差平方误差之和以 0.1 权重加入 PPO 损失。标量战斗目标仍由出入场价值差给出。

A10 暖启动按阶段筛选宏动作后再打包、计算共享主干。两个价值头分别使用各自阶段的标签。直接为一批战斗估值时，读图宿主按实际待读存档数启动并复用，最多 16 个。战死或最终战只读入场存档，非最终战存活且出入场资源相同时直接取零。GAE 定价优先读取采样写盘时旁路生成的轻量标量摘要 `gae-scalars.jsonl.gz`（核对与分片索引的 `run_id` 完全一致，避免二次解压解析全量决策帧，缺失或不完整时自动回退至最多 16 个进程的 `_read_wave_shard` 分片解码），PPO 跨轮复用同一个 `FightTargets` 实例，首次定价时在后台启动最多 16 个独立原生宿主读战斗端点的地图存档，后续 PPO 轮复用这些宿主并使用当前模型权重。地图估值校验地图阶段、特权记录和局外标志后，只将主干状态送入局外价值头，跳过特权张量打包与拷贝；每读完一批标量或解码完一个分片，就把其中的存档交给空闲宿主读取，读取与后续解码重叠。地图帧按原输入顺序切块，切法固定为按 8 份切、每块最多 256 帧，与合批进程数无关，所以估值逐位不变；最多 16 个进程并行解析观测，各块按顺序一到就在 CUDA 上以 BF16 计算主干；练习入场公开估值也按 8 份、每块最多 256 帧切块（切法与进程数无关），每块一个进程（最多 24 个）读取公开入场帧、解析观测并合批，各块按顺序一到就前向。分片读取器将 gzip 的字节行直接交给 JSON 解码器，逐局校验协议与索引。PPO 的报告（`report.json`）分别记录每波新采样与已恢复的决策数、整局采样局数/胜场/总胜率与分角色胜率（`sampling_runs`、`sampling_wins`、`sampling_win_rate`、`sampling_by_character`，随每轮报告永久保留，不受 3 轮分片清理影响）、采集器各阶段、练习规划、GAE 定价和各次更新用时。
