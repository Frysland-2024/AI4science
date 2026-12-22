# Documentation

This repository is maintained in frozen reference mode following the conclusion of the 2026 research cycle. Active documentation is organized around the unified research progression from physics-guided PXRD simulation to the standalone **PiezoAI v1.1.0** laboratory classifier.

## Core documents

- [CURRENT_STATE.md](CURRENT_STATE.md) — Unified research summary, retained baselines, technical lineage, and evidence-by-question index
- [DATA_AND_REPRODUCIBILITY.md](DATA_AND_REPRODUCIBILITY.md) — Public vs. local data boundaries and reproducibility policy
- [PROJECT_HISTORY.md](PROJECT_HISTORY.md) — Chronological record of scientific decisions, negative findings, and pivots
- [PiezoAI v1.1.0 Acceptance](../deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) & [Deployment Guide](../deployments/PiezoAI_v1.1.0/README_DEPLOY.md) — Release metrics, stress tests, and local software usage

## Simulation & consistency reports (`xrd_robustness/reports/`)

- [RESULTS.md](../xrd_robustness/reports/RESULTS.md) — Matched Dynamic JS vs. Dynamic ERM results (14,060-parent study, RRUFF-301 few-shot, CNRS-318 zero-shot)
- [CALIBRATION_ANALYSIS.md](../xrd_robustness/reports/CALIBRATION_ANALYSIS.md) — Probability calibration analysis on frozen seven-system models
- [PARENT_BUDGET_EFFICIENCY.md](../xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md) — Parent-budget scaling study across 984 to 9,842 structures

## Archived records

Earlier seven-system benchmark protocols (`InformedXRD`, `RRUFF-1036`), simulator forensics, domain-pivot decisions, and retired workflow notes are indexed in [docs/archive/README.md](archive/README.md) and [archive/README.md](../archive/README.md) for provenance.
