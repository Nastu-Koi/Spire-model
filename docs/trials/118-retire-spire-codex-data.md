# 退役独立示范生成与回放对齐工具 `spire_codex_data`

- **时间**：2026-12-06
- **来源**：用户明确要求清理，紧随旧 C# 求解器退役（[109](109-retire-combat-solver-to-rust.md)）
- **状态**：已删除 `spire_codex_data/` 与 `docs/implementation/demos.md`，清理 `pyproject.toml`、`main/tests/test_layers.py` 及现行文档中的引用

## 动机

`spire_codex_data/` 原用于下载 Spire Codex 公开对局、生成摘要锚点、配合旧 `combat_solver_cli/` 求解入场战斗，以及离线对齐愚者人类回放。摘要锚点与求解器示范自 2026-10-14（[16](16-student-solver-labels.md)）与 2026-11-07（[66](66-repo-slim.md)）已退出训练主线，`combat_solver_cli/` 已于 2026-12-02 退役（[109](109-retire-combat-solver-to-rust.md)），当前训练主线全面基于纯 RL 自博弈与进程内 Rust 原生采样池，`main/` 对 `spire_codex_data/` 零运行时依赖。

## 做法

1. 删除 `spire_codex_data/`（含其单测）与独立实现文档 `docs/implementation/demos.md`。
2. 从 `pyproject.toml` 移除 `spire-codex-data` 入口脚本、`spire_codex_data*` 包发现项与 `spire_codex_data/tests` 测试路径；删除 `main/tests/test_layers.py` 中仅校验 `spire_codex_data` 导入边界的测试，更新 `main/cli.py` 与 `main/play/fight_eval.py` 中的帮助文案。
3. 同步清理 `README.md`、`CONTEXT.md`、`docs/architecture.md` 与 `docs/implementation/env.md` 中对 `spire_codex_data` 与 `demos.md` 的引用。

## 结果

- `/home/nastukoi/miniconda3/envs/sts2/bin/python -m pytest -q -m 'not engine and not cuda'`：`631 passed`，0 个与 `spire_codex_data` 相关的失败（另有 4 个既有无关失败：`test_distributed` 数值容差、`test_fight_advantages` 的 `orjson`/`numpy.float64` 序列化与 `test_layers` 的既有跨层导入）。
- 仓库内现行代码与文档零残留 `spire_codex_data` / `demos.md` 引用（历史源码与文档仍可通过 Git 历史追溯）。

## 原因分析

`spire_codex_data/` 作为离线示范工具早已与训练主线解耦，继续保留只会增加维护面、打包入口和失效文档引用。

## 结论与后续

仓库不再维护离线回放/摘要示范管线，`fight-eval` 仍兼容读取既有静态 `solver/` 对照目录。

## 教训

- 退出主线的独立离线管线在确认零依赖后应及时整体退役，避免文档、打包配置与测试路径持续漂移。
