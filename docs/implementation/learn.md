# learn：蒸馏、合并PPO、价值与药价

## 蒸馏

Round logs record separate wall-clock seconds for teacher sampling, policy updates, value fitting, teacher held-out scoring, student rollouts, and student value scoring. Value replay packs only the first policy decision of each macro; policy training still packs the full macro.

`distill.sample_round`交错提交各角色的整局，最多保留 `--workers` 个在途任务，完成即写压缩分片。学生请求由共享推理线程微批执行；独立冻结源通过公开 JSON 帧打分。`LabeledPolicy`按显式角色和战斗上下文选择源，行为策略按整局选择。首轮源执行，之后每角色对局源、学生各半。

每步`log_probs`记录行为温度下分布，`teacher_log_probs`独立记录T=1源分布。Replay分别携带reference与teacher_reference；KD只读取后者，不用行为温度还原源目标。完整合法候选按稳定标识对齐，多选作为宏动作，样本等权。留出 KL 和价值拟合的汇总误差在设备上累加，阶段结束再回传读数。

每轮保存身份摘要，包含模型、源、种子与轨迹执行方式。每轮检查点保存为 `round-NNNN`，`best` 按固定教师留出轨迹的 KL 选取，与价值准入独立。学生当前策略另用每轮新的一批留出种子评估价值：整局战斗贪心，仅记录局外帧，不请求教师标签。蒸馏命令不启动 RL；调用方在达标轮中选择 RL 起点。

所有蒸馏采样波在开始前写 `sampling-identity.json`；兼容纯教师波的旧名 `source-wave.json`。单局引擎失败写入 `quarantine`，有原生 stderr 时保留末尾诊断。继续采其他对局，训练和留出统计仅使用通过校验的完成局；整波没有可用决策时不能更新。相同身份续跑时校验角色、种子、权重摘要、轮次和难度，核对学生子波并从主波修补缺失学生记录，只补采既未完成也未隔离的对局。身份不匹配时报错，缺少清单的旧波另存后重采。

指定 `--teacher-only-from-round` 后，运行保存起始轮次。从这一轮起，蒸馏训练波的所有对局由教师执行，主分片同时用于策略和价值拟合。采样身份显式记录纯教师模式，恢复时校验；独立学生留出评估沿用当前策略。

并行采样在首批引擎工作进程启动前初始化回放进程服务器，并在同一服务器预加载共享内存管理器。采样和后续加载共用该服务器，所有训练窗口的加载工人复用同一个管理器。

## 价值

`value.Values`使用当前PolicyNetwork及其value_head，不创建独立骨干或EMA网络。默认AdamW2e-4，每轮遍历一次局外价值样本，目标为该执行策略的终局±1。源对局仅初期预热，随后学生样本单独使用。主干前向不建反向图；只优化价值头。主干更新后重新取特征，同轮参数固定时可复用。

准入为学生独立held EV=1−Var(R−V)/Var(R)≥.1，方差为零不通过；不附加线性基线差值门槛。RL启动前检查学生价值准入。每轮局外 GAE 直接读取决策摘要中的 `sampled_value`，同轮旧数据缺值时，`Values.read` 用更新前的模型只补算缺值的宏动作。PPO 更新后，价值拟合重新计算新主干特征。

## 合并PPO

`iterate.Driver`默认DefectA9合并轮。`coverage.counts`读取整局有帧决策和frameless战斗宏动作；`wave_shares`采用真实整局份额，而非重打缓冲区大小。战斗组通过新续局补足真实战斗宏动作目标，保留完整组，记录目标与收集数量。侧内even，每逻辑批1024宏动作，按两侧份额近似一遍。多选步骤共享宏动作信用。

局外lambda=gamma=1，终局±1；战斗为树与逐决策回报。训练死亡价min(140,60+125*剩余敌血占比)，评估死亡100。全同结果组保留A0与KL。两侧clip.2、KL.1，不做逐批优势std归一化。组配额normal:elite:boss=2:4:5，组大小8/8/16，优先半随机半。

## 动态药价

`potion_model.PotionMLP`是药水embedding加两层64宽MLP，独立于主模型。`PriceVersions`通过完整版本目录及原子指针发布模型和AdamW恢复状态。当前轮冻结价格版本，下轮才使用新接受版本。增量微调从上一接受参数与优化器出发，同批held误差优于旧版才接受；失败保留旧版。固定价格平滑锚不随版本累乘。

`play.potion_points.PointEngine`记录战后公开点、幕锚点与动作前缀，续局先精确重放并核对公开状态，再执行合法丢药。`potion_collect`每种子一对，优先稀有药水，标签只统计战后未来HP/maxHP/死亡；下一幕边界库存用上一版本价格结算，终局库存0。入场状态作为预测条件，是近似而非精确逐次用药状态估值。每20轮默认256对，seed级75/25训练/验证，拟合成本单列。

## 恢复与评估

策略和价值优化器分别保存。current在价值拟合后更新，轮状态记录每步及价格版本；同一运行恢复，不混用新运行初始化。采样、价值held、价格held、开发/最终测试按seed隔离。开发集greedy FP32，实际难度显式保存；正式能力结论来自固定开发/战斗对照，不来自训练胜率或蒸馏一致率。
