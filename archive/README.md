# Research archive

This index preserves scientific provenance. Dates, approvals, work queues and proposed manuscript conditions in archived documents describe their original period. Consult the [current state](../docs/CURRENT_STATE.md) for final decisions and the [evidence index](../docs/CURRENT_STATE.md#evidence-by-question) for completed work.

## Research trajectory

**FerroAI → seven-system PXRD classification → same-parent measurement consistency → exploratory quantitative inversion → return to classification → GEN4.2 V3.1 frozen baseline & PiezoAI v1.1.0 local release.**

- [Project history](../docs/PROJECT_HISTORY.md): dated decisions and rationale.
- [Current scientific state](../docs/CURRENT_STATE.md) records retained results, terminated campaigns and known limitations.
- [Frozen classification results](../xrd_robustness/reports/RESULTS.md): Phase 1 evidence and limitations.
- [Calibration](../xrd_robustness/reports/CALIBRATION_ANALYSIS.md) and [parent-budget study](../xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md).
- [Multi-task backbone freeze decision](../docs/archive/GEN4_2_FINAL_FREEZE_DECISION_20261213.md) and [PiezoAI v1.1.0 deployment pointer](../docs/state/piezoai_current.json).

## Archived historical modules (`archive/`)

- **`archive/xrd_inversion/`** — Historical exploratory parameter-inversion and DONUT-inspired PXRD work ([README](xrd_inversion/README.md)).
- **`archive/xrd_pre_refinement/`** — Historical BaTiO3 single-family pre-refinement pilot ([README](xrd_pre_refinement/README.md)).
- **`archive/research_bridge/`** — Superseded remote worker/bridge prototype ([README](research_bridge/README.md)).
- **`archive/pxrd_autolab/`** — Historical autonomous pilot scaffolding ([README](pxrd_autolab/README.md)).
- **`archive/server_migration/`** — Historical V11 server migration, prefetch, and HPO pipeline (V11 CI retired; frozen gradient evidence preserved; [README](server_migration/README.md)).
- **GEN4.3 intake (historical)** — See the [historical data protocol](../docs/archive/GEN4_3_DATA_PROTOCOL.md). Its dated script paths are provenance, not a current execution entry point.
- **PAW module archive (local, not distributed)** — Discontinued auxiliary XRD anomaly-warning module; historical assets and negative results retained locally.
- **Removed presentation & handoff bloat** — Historical 2026-10-23 `docs/showcase/` binaries and one-off Oct 2026 Codex handoff notes remain recoverable from Git history if ever needed.

## Archived historical documents (`docs/archive/`)

All non-active historical plans, RRUFF/simulator forensic audits, V9–V11 diagnostics, and superseded protocols have been consolidated under `docs/archive/` so `docs/` stays focused on active authoritative documentation.
