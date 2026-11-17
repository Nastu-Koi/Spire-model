# 冻结策略备份

备份根为`checkpoints/backups/20261118-pre-rebuild`，位于Git忽略的大文件目录。它包含实际工作区源码而非仅Git HEAD，必要本地资源、五份检查点四文件、Python依赖精确版本及逐文件SHA256清单`backup.json`。`host-runtime.json`补充.NET运行时/SDK、GPU与驱动信息，同样进入摘要清单。

| 模型名 | 来源 |
|---|---|
| defect-best | human-aux masked-long |
| defect-fallback | ppo-def-joint iteration-0078 |
| all-outside | ppo-all iteration-0074 |
| all-fight | ppo-all/fights iteration-0079 |
| all-single | distill-1/eval-round-0020 |

`all-outside`与`all-fight`组成全角色双源策略；`all-single`为独立单网络备份。保留不代表重新验证了历史评估排名。

```bash
python checkpoints/backups/20261118-pre-rebuild/serve.py \
  --root checkpoints/backups/20261118-pre-rebuild/source \
  --checkpoint checkpoints/backups/20261118-pre-rebuild/models/defect-best
```

进程先输出ready及实际导入路径；随后每行输入`{"id":1,"frames":[公开决策帧]}`，返回按candidate_ref键控的T=1完整log_probs。使用备份清单记录的Python环境；不要用新核心loader载旧权重。独立进程强制冻结导入根，不污染新main命名空间。

`frames.json`与`inference-reference.json`保存固定已有公开帧和各权重的CPU FP32参考输出。恢复验收加载全部五份权重，不运行新游戏。迁移机器时复制整个备份目录并核对backup.json中的摘要；本地保留不是云端异地备份。
