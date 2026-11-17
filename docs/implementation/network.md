# network：版本6模型与检查点

## 模型

`config.ModelConfig`只接受结构6；默认尺寸与信息流见[architecture](../architecture.md#主模型)。`PolicyNetwork.hidden`是采样、部署、蒸馏、PPO重放和价值读取的统一边界。

`SharedEncoder.fields`以字段符号、字段名和数值基函数编码字段，字段注意力后按稳定身份/动态状态掩码分别查询汇聚，再融合。数值含原值、log、连续幅度通道和用于区分相邻整数的细粒度基函数；基函数不表示真实游戏周期。`program_nodes`保留局部节点序列，包含类型化关系和实体绑定。

前段全局层后，`RuleRead`以当前规则通道表示加可学习槽位查询完整节点；摘要追加到本帧序列，随后执行后段层。动作索引与第0状态token不移动。同对多关系使用求和的稠密关系偏置，各后端语义一致。

`ValueHead`为两个LayerNorm/Linear/GELU/Linear残差块，加LayerNorm/Linear/tanh。入口detach，`PolicyNetwork.values`在no_grad下取当前主干特征。策略优化器排除所有value_head参数，价值头使用独立AdamW。

## 缓存

`EncoderTables`存固定权重下的实体编码、规则节点及摘要数量。wire只发送本轮尚未登记的内容。最终摘要不能按规则缓存，它依赖本帧前段表示。新轮/新权重创建新表。缓存路径仅允许无梯度推理，重放与训练现算可微节点。不同长度阶段使用统一前向，`graphed`不启用旧的固定布局图。

局势条件读取按节点填充长度和摘要槽数分组批量执行，避免每个规则单独发射小算子。节点有效mask随静态编码一起缓存；owner偏置和动作索引一次构建，避免逐规则设备同步。前后段分别按实际序列长度分配，不把前段padding再次作为后段真实长度。

## 优化器

全局/局部Transformer矩阵使用Muon，其余使用分组AdamW；查找表、主干、策略头各自学习率。默认主配置使用新调度，无旧高嵌入峰值。价值优化器及其梯度不参与策略裁剪或策略步进。

## 检查点

`weights.pt`保存含价值头的模型；`optimizer.pt`保存策略优化器；`runtime.pt`保存调度、训练配置、Python/NumPy/Torch/CUDA RNG及价值优化器状态；`manifest.json`记录结构6、public-encoding-v6、公开历史、规则目录摘要、词表、实际难度、源与种子、进度和价值准入结果。暂存目录原子发布，current可原子替换。

新运行使用权重、创建新优化器与日程；严格续跑验证训练/编码/规则版本和参数分组并恢复全部状态。旧结构权重交由独立冻结代码服务，新加载器不会忽略缺失张量或推断旧难度。

## 冻结蒸馏源

`scripts/frozen_teacher.py`是独立JSONL适配器；`learn.teachers`核对文件摘要、启动独立Python、检查候选集合与分布归一化，超时或子进程错误显式传播。原始公开帧跨边界，各端自行编码，不共享词表或TableBatch。请求经后台队列最多等待2ms，合并最多32个请求并保序返回；各进程采用主训练设备执行FP32批量推理。备份内原始serve.py保持不变，恢复验证仍可独立使用。
