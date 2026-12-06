# play：对局、采样、战斗组与评估

## 对局边界

`RolloutRunner`只执行完整合法候选，固定控制器动作单独记录。`FightTracker`根据公开encounter事件维护战斗归属，多选在战斗中的归属不靠界面阶段猜测。公开历史随入场存档续接。无头与Steam保持相同模型输入和控制分工。

A10 双链采样的战斗记录保存入战和战后首个决策的资源快照。每份快照含当前及最大生命、药水栏、金币，以及原牌组内各张遗传算法的格挡、巨镰的伤害和愚者「炫技」 的瞄准值。相同牌的多张副本分别保存，缺失数值写为 `null`。战后快照包含自动回血，采集时玩家尚未选择战利品。诊断记录用终局生命结束战斗。训练分片另外为全部战斗保存原生估值边界：非最终战存活保留出场地图背景和战前完整持久资源，战死或第三幕二号 Boss 保留战前原生地图存档与持久资源。

## 采样进程分工

PPO 整局首波的目标局数为 `96 × max(1, ppo_batch_size // 32768)`，补采波为 96。按角色数整除后，默认每角色至少分配 16 局，再受 `runs_per_character` 上限约束；显式角色配额优先。扩容首波在启动前将默认每角色局数写入轮目录的 `first-wave-size.json`。已有首波且没有该记录的旧轮次按原配额续采。多卡 SPMD（`torchrun`）下，各 rank 按 `todo[rank::world_size]` 并行采样并各自写入 `.rank-r` 子目录，波末由 rank 0 调用 `merge_rank_waves` 原子合并分片、索引、摘要、GAE 标量与战斗入场存档（重写 `fights.jsonl` 内路径指向正式目录，与单卡落盘格式完全一致）；`evaluate` 命令同样支持按 `listed[rank::world_size]` 多卡分片并行评估并由 rank 0 汇总 `report.json`。开启 `TrainConfig.async_collection` 时，后台单线程在独立 CUDA stream 上使用同步后的独立推理副本预采下一轮首波 `runs-000`（与当前轮第二个 PPO epoch 并行），跳过该轮采样 CUDA 图录制以避免并发流冲突。

RL 整局采样在局外宏动作首次出现多个可选动作时请求价值。采集进程从该次前向的第 0 个 token 读取全局表示，按采样精度运行的主干与动作打分共享，价值头使用 FP32。价值标量与动作结果同批回传，多选的后续步骤沿用宏动作首值。

`Samplers` 的引擎/解析线程位于采样进程，网络由采集进程统一批量执行（CUDA 采样使用 `torch.inference_mode()`，在 `collect()` 期间临时将采集进程 PyTorch CPU 线程数固定为 1 避免与采样进程争抢 OpenMP 核，并在未达 `INFER_TARGET_BATCH=48` 且仍有并发引擎活跃时通过最多 `2 ms` 的短凑批窗口合并请求；单引擎单进程模式下 `_drain` 读到 `"decisions"` 后直接跳出而不再额外调用 `connection.poll()`）。发送端从组批结果读取规则和绑定，缓存未命中时才打包规则节点与边；`collate(..., tensors=False)` 跳过采样发包路径不读取的 `route_slot` 全表扫描。wire 传输扁平数组，`wire.unpack` 在 CPU 侧完成稀疏字段聚合、对齐填充（结构 7 下新 token 与程序节点对齐同一列宽以消除 `Fields.cat` 的 GPU 补齐）并将批张量与可选的 `temperatures`/`private`（`int32`）合并为按 dtype 连续的单包异步 H2D 传输（零 GPU 组装核）。结构 7 跨同轮多波复用 `EncoderTables` 缓存实体及规则向量，并通过 `SharedBank` 从已完成局的 `obs-cache` 自动收割高频静态 token（最多 32,768）与无绑定非路线程序（最多 6,144）预编码进 `EncoderTables` 只读前缀区，各采样进程按 16 字节编码摘要直接命中共享前缀（权重变化、精度切换、显式 `clear_tables()`、休眠或关闭采样池时重建；四个路线查询随本帧重算）。PPO 多轮循环外复用同一个 `Samplers` 采样池以保持原生宿主温热，轮末仅释放设备端 `EncoderTables` 显存。

CUDA 前向在飞时，采集进程用一个可复用的专用线程解包下一批；解包沿用主线程的 CUDA stream，`_PinnedRing` 按 `(device, dtype, trailing_shape)` 维护每线程最多 16 个带 CUDA 事件的锁页暂存槽位（就绪即复用、满槽才同步），`encoding.batch._HostPinnedRing` 仅对推理模式下不超过 65,536 元素的小张量复用锁页环以避免训练大微批触发槽位等待。主线程通过连续一维锁页缓冲池 `_readback_pool` 异步拷贝 `choose_table` 的连续回传表（确保走真异步 `cudaMemcpyAsync` 而非隐式同步），在上一批回传完成后发送答复并回收槽位，同时负责登记各批未注册名称。采集进程支持至多两次在飞前向，只在结果需要返回时等待。价值行里有没有战斗行由主机标志 `Batch.host_in_combat` 判断；只要批内有任一行请求价值，采集进程即为全批构造零填充 `private` 以进入融合 CUDA 图（不请求价值的采样行在工作进程侧仍忽略返回值）。结构 7 在至多 `SamplingGraphs.MAX_ROWS`（256）个续局并行的采样轮中启用 `SamplingGraphs`，优先通过 `PolicyNetwork.choose_table` 在单次 CUDA 图重放内完成局部投影、8 层全局主干、跨层读出、策略头、采样/argmax、特权 Critic 与回传表拼接；未命中融合图的批次按分块图或实际长度执行。结构 6 保留前后两段全局注意力。

`Samplers.timing` 用采集线程的墙钟计时。`waiting_seconds` 包含等采样进程发来请求，以及有在飞前向时轮询连接和 CUDA 完成事件的时间。管道读取与反序列化计入 `other_seconds`。重建批张量、准备主机输入、提交解包设备操作与等待解包线程的主线程墙钟时间（扣除期间已单独计时的回传和发送）计入 `unpacking_seconds`。`choosing_seconds` 包含提交前向、安排结果回传以及回传时的等待。`network_encoder`、`network_layout`、`network_layers` 和 `network_heads` 记录相应主机调用经过的时间，包含调用中发生的同步。分析前向提交可另测主线程 CPU 时间，并用 CUDA profiler 统计核函数与拷贝的设备执行时间。`rest()` 释放引擎，保留 RL 采样进程。

CUDA BF16 采样每轮使用固定策略权重。采集线程在轮内保留 AMP 转换后的线性层权重，前向调用按采样精度启用 BF16。常规采集轮结束时退出缓存作用域，下轮使用该轮的策略权重。

## 蒸馏源与学生轨迹

基础路径使用有界引擎线程。`parallel` 的标注波使用最多 48 个引擎工作进程，主进程统一协调学生打分和分片写入，并复用相同的已完成局核对和续采逻辑。学生请求最多合并 16 帧，首个请求最多等 2ms 收集同批请求；采样和贪心分别执行，保留每帧温度与合法候选顺序，每批一次回传。源请求由独立进程合并，源与学生各自编码公开 JSON 帧。行为按整局选择，角色及战斗上下文显式路由。行为分布与源目标分布分别保存。源请求超时、退出、候选不匹配或概率不归一化均报错。

蒸馏的 `clean` 教师适配器只接收 `RolloutRunner` 已清洗的帧，跳过重复清洗并使用二进制 JSONL；旧适配器仍可接收原始公开帧。适配器摘要绑定运行身份。采样摘要按教师记录实际批数、帧数、每批帧数、总服务时间、平均合批等待和平均请求等待；请求等待包含进入队列后等前一批和本批合批的时间。

`parallel` 从引擎进程原样转发公开 JSON 帧。每位教师的 CPU 编码进程先按对局复用编码登记，GPU 端再合并就绪请求。战斗教师允许提前编码两批，同一工作进程的包按顺序消费，每次 GPU 前向至多取该进程一个包。CUDA 使用冻结模型自身的计算图。每轮采样身份记录所用适配器，旧运行切换时保留原运行身份和留出集。

学生微批直接观察采样器已经清洗的帧，在该批内回传结果，不给每块输入张量单独分配锁页内存。策略更新的数据搬运和多进程采集的锁页流水仍沿用各自方式。

`wire` 教师适配器在独立冻结进程内使用内容编码表，按完整字段、程序和绑定判等；同一权重只对新增内容做局部编码。一个批次超出表容量时直接走普通打包。学生执行时先发出冻结教师标签请求，再进行学生推理；两份结果都齐备后才执行动作，教师分布不参与学生选择。旧教师源码和权重不在原目录修改，也不与学生共享词表或编码表。

## 分片与摘要

A10 双链按幕分段时，目标幕的第一个地图决策作为下一段起点。当前段保存续局存档，并在训练分片的 `bootstrap_frame` 中保留该地图的公开观测及特权状态。该帧没有采样动作，也不增加样本数。

`WaveWriter`保存完整段的分片、索引、决策摘要与 GAE 轻量标量摘要（`gae-scalars.jsonl.gz`，与摘要和战斗记录同受 `.pending-auxiliary.json` 原子回滚保护）；未完成段隔离到quarantine。决策摘要同时记录每条保留帧宏动作的回合号与所用药品，供战斗逐决策回报直接读取。greedy战斗不保留训练帧与采样分布，但digest的frameless记录宏动作数，用于真实采样比例。写出的段、种子和契约可核对，摘要不能充当进程存活证明。

`FightLog` 记录战斗类型、幕、楼层、入场和出场 HP、用药、死亡、敌血、公开入场摘要及续打存档。存档在第一公开战斗决策保存，战后第一个决策关闭记录。免费控制步骤不进入策略样本。Alpha 的终局帧通过 `public.outcome.hp` 和 `max_hp` 给出末战出场生命，用于核对双 Boss 练习的资源与终局状态。旧终局帧缺少这两个字段时，获胜记录的出场生命保留为空。

## 战斗组

合并轮从本轮整局存档挑组，训练配额normal/elite/boss=2:4:5，组8/8/16，优先占比0.65，并按战斗类型使用分层采样温度（普通0.45、精英0.35、Boss 0.30）；缺失类别明确记short。通用抽样助手及固定评估集保持3:4:4与0.5默认，训练显式传入自己的配额与优先级。

`sample_fight_groups(target_macros=...)`按完整组收集，缓存候选战斗代价，并在剩余宏动作目标跨越多批时一次持久化并提交多批入场以减少尾批等待；未达到真实整局战斗宏动作数时继续生成新组、新run/group身份，不重复训练已有段。采样进程在短战斗段模式下按多段间隔释放解析缓存以复用同组规则与字段解析。中断续跑识别已写run，继续未完成组。摘要记录目标、收集数及类别缺口。

## 药价公开点

`potion_points.PointEngine`在战后首个持药选图点记录公开状态、对应入场摘要，以及从该局种子起一直到当前点的原生动作前缀，跨幕时继续累积。配对续局从开局重放，核对原始公开决策指纹及合法候选后才留药或执行合法 DISCARD_POTION。旧幕锚点仍可读取并须通过相同校验。前两幕停止于下一幕开头，第三幕到终局；边界公开库存保存在cut_state，成本与拟合由learn层处理。

## 评估

开发评估greedy FP32，固定种子与训练种子隔离。`fight_eval`使用固定入场存档，逐场报告固定价格成本、净HP、死亡、用药等；动态价可另报，不能用重定价后的改善替代战斗改善。最终测试集不用于训练、价格拟合或选型。

局外等价副本共用一个策略槽。随机采样在选中的槽内等概率执行一个合法副本。需要保存逐个原生动作的分布时，把该槽概率等分给各副本。训练回放将同槽教师概率求和。

A10/A9 战斗练习池保留当前轮及前两轮整局入场存档，以当前模型的公开价值（开启 `TrainConfig.practice_use_aux=true` 时，在公开入场帧用单常量锚点激活 `PhaseCritic.tower` 读出 `aux_p_win`）按 `(character, act, kind)` 分层排序并按分箱实测胜率校准（样本不足 12 场时依次回退至 `(act, kind)` 与 `kind`）。相同分值共享一个校准概率。普通练习在剔除低胜率尾部后按池中可用角色均分名额（缺额由其他角色补足），并在各角色内混合 95% 不确定性权重（默认按 $[\hat{p}(1-\hat{p})]^3$、Boss 2×/精英 1.5×；启用 `aux_p_win` 校准时按 $[\hat{p}(1-\hat{p})]^2$、Boss 2×/精英 2.5×）和 5% 均匀抽样保底。二号 Boss 有可用存档时占 10% 名额，先按遭遇近期败率平方选遭遇，再抽对应存档。每轮预先保存所选局面、胜率与新种子，重启复用同一计划。开发报告记录各幕到达次数、双 Boss 链和第二战各自的入场次数与胜率。

A10 的采样进程将特权观测编码为有序整数行，并随 `RolloutRunner` 对新鲜引擎帧使用 `clean_frame(..., copy_metadata=False)` 跳过冗余元数据深拷贝；`entity_fields` 按 `fields_of` 实际读取字段建缓存键使同内容不同 `ref` 的卡牌副本共享同一 `FieldRow`。收集进程在批内有价值请求时对全批填充 `int32` 特权行并随 `wire.unpack` 同包异步送入设备。策略读取公开观测，价值头单独消费对应的特权行。采样进程在写出训练波分片（`packed_line` 采用 `orjson` 与 level-1 gzip 流式压缩）的同时，向 `encode_run_cache` 传递轻量 `step_meta`（避免重复解压解析步骤帧）与已编码的 `priv_by_decision` 并复用 `FieldRow` 缓存的 16 字节摘要，直接将本局公开观测、去重后的字段行与效果程序、合法动作掩码、标签、采样分布和特权行压缩为每局紧凑二进制块（`main/data/obs_cache.py`，`obs-cache/` 旁路与 `index.jsonl`），随 `WaveWriter` 原子追加并在多卡 `merge_rank_waves` 时通过硬链接与索引重映射合并。

## 进程内 Rust 原生采样池

当 CLI 传入 `--native-rust`（或 `--engine-root native-rust`）时，`iterate`、`ppo`、`async_ppo`、`warmup-value`、`evaluate`、`fight-eval` 与 `compare_a10_checkpoints` 切换至 `main/play/native_pool.py` 的 `NativeSamplers` 与 `NativeRustEngine`（驱动 `native_sim/target/campaign/release/libspire_native.so`，由 `native_sim/tools/build_campaign.py --offline` 构建）。

- **全链路进程内化**：OS 线程池（`mimalloc` + `local_dynamic_tls`；模块主线程加载时执行一次 `sim_create`/`sim_destroy` 预热以将主堆绑定至主线程，并对每个 `sim_*` FFI 出口通过 `ClearActiveGuard` 清空线程局部 `ModifierArena::ACTIVE`）直接在 Rust 内执行 `spire-campaign` 模拟器、公开态投影（`sim/`，支持 A9 五角色与 A10 六角色含愚者，并补齐 `FromSimpleGrid` 同 ID 异属性卡牌按完整 `offered_face` + `selection_sort_key` 排序）、纯 Rust v7 编码与 `turn_preview`（`enc/`）、`SplitFrame` 静态牌组/地图零拷贝复用、单趟紧凑 JSON 拼接与硬件 SHA-NI `frame_key` 摘要、以及离主线程的 `SPOC1` `obs-cache` / `digest` / `gae_scalars` / gzip 分片打包。
- **双链 PPO 跳过冗余完整 JSON 分片（`shard_frames=False`）**：`main/ppo.py`（及 `async_ppo.py`）在使用 `NativeSamplers` 采样训练波时传入 `shard_frames=False`，跳过正常完局对局的每步 50KB JSON 序列化、`frame_key` SHA-256 与 `accepted/*.jsonl.gz` / `decisions.jsonl.gz` 写入，仅保留 `SPOC1` `obs-cache`、`gae-scalars.jsonl.gz`、战斗入场存档与 `contracts.json`（支持 `WaveWriter(resume=True)` 续采与 `merge_rank_waves` 多卡合并；失败对局仍输出 `quarantine/` 诊断轨迹）。`pool/mod.rs` 在 `shard_frames=False` 下始终保留 `MacroSpec.first_priv_rows`，确保 `SPOC1` 完整携带战斗与局外特权行。
- **零拷贝三缓冲 pinned-host 合批与训练态编码加速**：采样侧以三缓冲 pinned-host 槽位与连续 GPU 路由表（`put_route` / `route_buffers`）送入 CUDA Graphs；训练重放侧 `main/data/obs_cache.py` 将所有 `ProgramGroup` 节点行与实体 token 合并去重至单一 `batch.tokens`（通过 `ProgramGroup.field_index` 索引，`fields=None`），消除重复字段编码与 75% H2D 流量，同时 `main/network/model.py` 的 `SharedEncoder._single_tokens` 在训练态改用按 `ProgramGroup` 连续 `index_select` 替代逐程序 `F.pad` 与千路 `torch.stack`，并在 `main/encoding/batch.py` 的 `_HostPinnedRing`（`MAX_SLOTS=128`）复用 pinned 缓冲。
- **采样内联 GAE 战斗边界估值（`inline_boundary_values`）与 `value_map` 瞬态清理**：双链采样（`two_chain=True` 且 `value_boundaries=True`）时，每场战斗结束当下在 Rust 内存内由活体 `Campaign` 直接克隆生成战前/战后 `value_map` 帧（`values::finish_frames` + `NativeTrainingEngine::build_value_map_frame`，`episode_mode="run"`，消除 `O(N^2)` 动作历史重放），经纯 Rust v7 编码器并入 `NativeSamplers` 正在运行的 GPU `choose_table` 批中算出 `V_outside`（`v_before` / `v_after`，不计入 `decision_rows` 采样决策数），绑定当前 `valued_policy_digest` 后写入 `gae-scalars.jsonl.gz`（`shard_frames=False` 时不再序列化冗余 `context` 存档）。`RunManager::load_value_map()` 统一清理全部房间内瞬态覆盖层（`debug_clear_pending_choices()`、`current_event`、`reward_screen`、`card_reward_bundles`、商店/事件恢复标记等），且 `resume("value_map")` 与 `finish_frames()` 共用 `prepare_value_map_clone`，防止事件嵌套战斗（如 Battleworn Dummy）战后挂起的选牌/奖励覆盖层污染 `value_map` 导致 `phase != "map"`。`main/learn/gae.py` 在 `policy_digest(model)` 匹配时直接复用预估值并跳过启动 `FightTargets`；权重不匹配或读取旧分片时自动回退至 `FightTargets`（`NativeRustEngine` 的 `sim_resume_packet("value_map", ...)`）。`main/learn/advantage.py` 使用 `orjson` 与 level-1 gzip 落盘 `advantages.json.gz`。
- **战斗练习入场紧凑缓存（`entry-cache/`）与规则集兼容过滤**：`FightLog` 在每次保存非事件战斗入场存档时，直接在 Rust 内对已剥离 `privileged` 且设为 `episode_mode="practice"` 的入场公开帧执行纯 Rust v7 编码，并在完局时复用 `encode_run_cache_spoc1` 打包为 `entry-cache/`（`SPOC1` 旁路，与 `obs-cache/` 同样受 `.pending-auxiliary.json` 原子回滚保护与 `merge_rank_waves` 多卡合并支持），同时在 `fights.jsonl` 记录 `entry_cache` 与 `entry_cache_step`；当 `shard_frames=False` 时不再写出每场战斗单独的 `.frame.json.gz` 小文件。`main/learn/practice.py` 的 `recent_entries` 抽检各轮首份入场存档的 `save.spire_standalone.ruleset`，自动跳过与当前轮规则集不兼容的旧轮波（保证更新 Rust 补丁后续训时练习池无缝过渡）；`entry_values` 优先通过 `process_pool`（至多 8 个 worker）直接解码 `entry-cache/` 并调用 `pack_cached_batch` 组装批量送入 GPU（与前向重叠、零 Python `observer`/`collate` 开销），缺失或损坏时自动回退至 `.frame.json.gz`。
- **可选多选授牌确认关闭与离线工具链内聚**：`native_sim/campaign` 的 `Candidate::ConfirmGrant` 在应用已选授牌后，若当前 `PendingCardGrant` 仍处于开启状态且 `min_pick == 0`（如 `EVENT.OROBAS` 的 `SEA_GLASS`），自动补发 `RunAction::GrantDeckCard { idx: grant.options.len() }` 关闭选牌界面，避免点击 `FINISH_SELECTION` 后滞留循环。`native_sim/tools/build_campaign.py --offline` 直接读取本仓 `native_sim/target/build-tools` 与 `native_sim/target/campaign-upstream`，无外部仓库依赖。

