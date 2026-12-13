# Documentation guide

**Start here for current research, not with the chronological archive.**

## Active project
- [Shiyi PZT 2021 historical measurement group](SHIYI_PZT_2021_CATEGORY2_PROJECT_NOTE.md) ? four recovered same-lab cross-instrument scans registered in PIEZO v0.9.8.
- [PiezoAI current deployment](../piezoai_current.json) ? authoritative four-system v1.0.0 pointer; historical three-system records are superseded.
- [GEN4.3 PIEZO data protocol](GEN4_3_DATA_PROTOCOL.md) ? current measured-data labels and crystal-system evaluation scope.
- [PiezoAI measurement-adaptive design principle](PIEZOAI_MEASUREMENT_ADAPTIVE_PRINCIPLE_20261213.md) — owner-confirmed principle for adapting to real laboratory measurement conditions.
- [Current state](CURRENT_STATE.md) — authoritative scientific status and execution boundaries.
- [Archived 380-only paired machine plan](../server_migration/phase2_paired_plan.json) — read-only historical record (380-epoch JS campaign terminated on 2026-12-07 pending JS redesign).
- [Historical V11 HPO plan](PXRD_154975_CLOUD_HPO_EXECUTION_PLAN_20261103.md) — technical reference.

<!-- DOCS_SYNC:BEGIN research_status -->
**Research status (2026-12-07):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **INCOMPLETE**; execution: **TERMINATED**. Manuscript status: **BLOCKED_PENDING_PHASE2**.

- Phase 1 establishes method effectiveness and is interim evidence only, insufficient for a standalone paper. The complete research contribution requires Phase 2 scale-up, optimization and competitive real-domain evaluation.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_TERMINATED.
- Primary real-world benchmark: **InformedXRD** (seven-system protocol; new scoring locked).
- **RRUFF-1036**: frozen Literature Comparison Dataset. **CNRS-461**: local experimental evaluation domain.
- Target Stage 0: PASS; HPO: PASS; Confirmation: NOT_RUN; Final training: PARTIAL_TERMINATED; Synthetic Test: NOT_RUN; RRUFF scoring: PASS; InformedXRD scoring: PASS.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

- [Data and reproducibility](DATA_AND_REPRODUCIBILITY.md).
- [InformedXRD primary real-world protocol](INFORMEDXRD_PRIMARY_REAL_WORLD_PROTOCOL_20261207.md) — frozen same-cohort seven-system protocol (standalone epoch-85 ERM baseline completed; new/JS scoring locked).
- [Dual external benchmark results (2026-12-07)](REAL_DOMAIN_COMPETITION_TABLES_20261207.md) — Table 1 (AlphaDiffract literature context + RRUFF-1036 fallback) and Table 2 (same-cohort InformedXRD seven-system comparison).
- [PXRD model acquisition registry](INFORMEDXRD_MODEL_ACQUISITION_20261207.md) and AlphaDiffract RRUFF-734 [source audit](ALPHADIFFRACT_734_SOURCE_AUDIT_20261207.md) / [follow-up](ALPHADIFFRACT_734_FOLLOWUP_20261207.md).
- 2026-12-07 diagnostic audits: [V11 ERM real-domain diagnosis](V11_ERM_REAL_DOMAIN_DIAGNOSIS_20261207.md), [V9–V11 same-cohort real-transfer diagnostic](V9_V11_REAL_TRANSFER_20261207.md), and [V9–V11 PXRD simulator forensics](SIMULATOR_FORENSICS_20261207.md).
- [RRUFF literature benchmarking](RRUFF_REAL_DOMAIN_LITERATURE_BENCHMARK_2026-10-22.md); the former Cu1011 protocol is archived via [merged PR #68](https://github.com/Frysland-2024/AI4science/pull/68); see the [frozen RRUFF-1036 release](../xrd_robustness/manifests/rruff_1036_release.json) and [historical Cu1011 rationale](RRUFF_CU1011_PRIMARY_BENCHMARK_FREEZE_ALPHA_2026_RATIONALE.md).

## Verified Phase 1 interim results
- [Main results](../xrd_robustness/reports/RESULTS.md).
- [Calibration analysis](../xrd_robustness/reports/CALIBRATION_ANALYSIS.md).
- [Parent-budget experiment](../xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md).

## History, negative results and older proposals
- [Archived PAW research and v0.8 prototype](../archive/README.md) ? discontinued auxiliary anomaly-warning module; source assets and negative results retained for reproducibility.
- [Research history](PROJECT_HISTORY.md).
- [Archive index](../archive/README.md).
- [Historical showcase assets](showcase/HISTORICAL_PRESENTATION.md).

**Rule:** The existence of a historical plan does not make it an active task. Do not run experiments based solely on old docs or closed PRs. Preserve provenance and negative results without promoting them to the public README.
