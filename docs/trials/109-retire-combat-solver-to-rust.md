# 退役旧 C# 战斗求解器并将搜索/MCTS 方向解耦至 Rust 模拟器

- **时间**：2026-12-02
- **来源**：`.scratch/retire-combat-solver/spec.md`
- **状态**：已删除 `combat_solver_cli/`、`docs/implementation/solver.md` 及 3 个旧 0.111.0 求解器原生测试；Rust 侧在 `../Spire-simulator/src/search.rs` 建立 `SearchEnv` 与 UCT-MCTS 骨架并通过 `cargo test`

## 动机

`combat_solver_cli/` 绑定旧版 0.111.0 游戏程序集与第三方商业 CombatSolver 0.44.0 DLL，且自 2026-10-14 起（见 [16](16-student-solver-labels.md)）已退出训练主线。另一方面，独立 Rust 模拟器 `../Spire-simulator/` 在纯步进场景下比原生 .NET 快 6.09× 且支持零 IPC 状态 `Clone` 分叉，更适合承载未来的 MCTS / 束搜索等树搜索方向。

## 做法

1. 在 `../Spire-simulator/src/search.rs` 建立通用 `SearchEnv` trait、`MctsConfig`、`MctsResult` 与 UCT-MCTS 内核 `run_mcts`，配套单元测试与说明文档 `../Spire-simulator/docs/search-and-mcts.md`。
2. 从 `Spire-model` 删除 `combat_solver_cli/`、`docs/implementation/solver.md` 及仅依赖该求解器的 3 个原生测试，清理 `pyproject.toml`、`main/tests/test_layers.py` 及 `spire_codex_data/{anchor,entry_battles}.py` 中的顶层硬导入。
3. 同步更新 `README.md`、`docs/architecture.md` 与 `docs/trials/route.md`。

## 结果

- `../Spire-simulator`：`cargo test --release --offline search::tests` 通过（`1 passed`）。
- `Spire-model`：`main/tests` 与 `spire_codex_data/tests` 非引擎 CPU 测试全量通过，训练主线完全零外部求解器包残留。

## 结论与后续

`Spire-model` 聚焦端到端策略/价值训练与原生评估；未来需要战斗求解、MCTS 或测试时搜索时，直接在 `../Spire-simulator/src/search.rs` 上扩展。

## 教训

- 树搜索类工作天然依赖高步进吞吐与廉价状态分叉，放在独立 Rust 模拟器中比挂在 C# 游戏 DLL 上更轻、更快、更易维护。
