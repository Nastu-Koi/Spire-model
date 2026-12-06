## Agent skills

### Issue tracker

任务与规格使用工作区 Markdown；读写前查看 `docs/agents/issue-tracker.md`。

### Triage labels

使用五个默认 triage 标签；设置任务状态前查看 `docs/agents/triage-labels.md`。

### Domain docs

使用 single-context 布局；探索代码前按 `docs/agents/domain.md` 读取术语与设计文档。

## 验证命令

- 轻量单测（无引擎/无 GPU）：`/home/nastukoi/miniconda3/envs/sts2/bin/python -m pytest -q -m 'not engine and not cuda'`
- 原生采样池与核心链路回归：`/home/nastukoi/miniconda3/envs/sts2/bin/python -m pytest -q -W error::UserWarning main/tests/test_native_pool.py main/tests/test_two_chain.py main/tests/test_loader.py main/tests/test_audit_p1_ppo_resume.py`
- 原生 `.NET` 引擎测试：`/home/nastukoi/miniconda3/envs/sts2/bin/python -m pytest -q -m engine`
- Rust 模拟器与编码器离线单测：`python3 native_sim/tools/build_campaign.py --offline --test`
- 重建 `libspire_native.so`：`python3 native_sim/tools/build_campaign.py --offline`

## 文档

### 代码改动同步更新文档

改了代码的行为、命令行参数、默认值、文件格式、模块边界或数据流，就在同一次改动里更新对应文档：用法改 `README.md`，设计改 `docs/architecture.md`，实现改 `docs/implementation/<模块>.md`，新术语先进 `CONTEXT.md`。文档描述的是工作区里的代码现状；发现文档与代码不符时，以代码为准改文档（代码本身有错则另开工单）。

### 试错记录

试过而放弃、或没带来提升的做法统一记在 `docs/trials/`，其它文档不写试错经过、实测对比数字和“曾经……后来……”的叙述，只写现状及其理由。

- `docs/trials/route.md` 是路线总览：按时间列出各阶段、转折与当前路线，每项试错一行（结论一句话）并链接到它的子文档。
- 每项试错一份子文档 `docs/trials/<NN>-<slug>.md`（编号按时间递增），结构固定：**时间与来源**（工单路径或提交哈希）、**动机**、**做法**（关键参数与命令）、**结果**（实测数字原样保留，注明运行与版本）、**原因分析**、**结论与后续**（被什么取代、代码是否已删）、**教训**。
- 一项尝试被放弃、或删掉一段代码路线时，在同一次改动里写它的子文档并更新 `route.md`；从其它文档删去的历史内容搬到这里，不直接丢弃。
- 仍在进行、结论未定的实验留在 `.scratch/` 工单里，有了结论再进 `docs/trials/`（成功的做法写进设计与实现文档，失败的写成试错记录）。
