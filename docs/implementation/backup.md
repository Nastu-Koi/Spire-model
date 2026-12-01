# 冻结策略备份

冻结教师包曾位于仓库外独立目录（已退役删除，主线编码与引擎不再依赖它）；如从外部归档恢复旧教师做蒸馏，通过 `--teachers <教师包目录>` 显式指定，包内约定包含实际旧版源码 `source/`、独立推理服务 `serve.py`、三份教师权重（`all-outside`、`all-fight`、`defect-best`）、参考帧及 SHA256 清单 `backup.json`。`host-runtime.json` 补充 .NET 运行时/SDK、GPU 与驱动信息。

| 模型名 | 来源 |
|---|---|
| defect-best | human-aux masked-long |
| all-outside | ppo-all iteration-0074 |
| all-fight | ppo-all/fights iteration-0079 |

`all-outside` 与 `all-fight` 组成五角色全角色双源教师（A9 ~35% 胜率），`defect-best` 为故障机器人专用教师。

```bash
python ../Spire-teacher-frozen/serve.py \
  --root ../Spire-teacher-frozen/source \
  --checkpoint ../Spire-teacher-frozen/models/defect-best
```

进程先输出ready及实际导入路径；随后每行输入`{"id":1,"frames":[公开决策帧]}`，返回按candidate_ref键控的T=1完整log_probs。使用备份清单记录的Python环境；不要用新核心loader载旧权重。独立进程强制冻结导入根，不污染新main命名空间。

`frames.json`与`inference-reference.json`保存固定已有公开帧和各权重的CPU FP32参考输出。恢复验收加载全部五份权重，不运行新游戏。迁移机器时复制整个备份目录并核对backup.json中的摘要；本地保留不是云端异地备份。
