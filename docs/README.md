# Documentation guide

**Start here for current research, not with the chronological archive.**

## Active project
- [Current state](CURRENT_STATE.md) — authoritative scientific status and execution boundaries.
- [Current 380-only paired machine plan](../server_migration/phase2_paired_plan.json) — read-only and execution-deferred.
- [Historical V11 HPO plan](PXRD_154975_CLOUD_HPO_EXECUTION_PLAN_20261103.md) — technical reference.

<!-- DOCS_SYNC:BEGIN research_status -->
**Research status (2026-12-07):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **INCOMPLETE**; execution: **DEFERRED**. Manuscript status: **BLOCKED_PENDING_PHASE2**.

- Phase 1 establishes method effectiveness and is interim evidence only, insufficient for a standalone paper. The complete research contribution requires Phase 2 scale-up, optimization and competitive real-domain evaluation.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_DEFERRED.
- Primary real-world benchmark: **InformedXRD** (seven-system protocol in preparation; scoring locked).
- **RRUFF-1036**: extended benchmark, frozen and parked. **CNRS-461**: local experimental evaluation domain.
- Target Stage 0: PASS; HPO: NOT_RUN; Confirmation: NOT_RUN; Final training: NOT_RUN; Synthetic Test: NOT_RUN; RRUFF scoring: NOT_RUN; InformedXRD scoring: NOT_RUN.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

- [Data and reproducibility](DATA_AND_REPRODUCIBILITY.md).
- [InformedXRD primary real-world protocol](INFORMEDXRD_PRIMARY_REAL_WORLD_PROTOCOL_20261207.md): same-cohort seven-system evaluation under preparation; not permission to score.
- [RRUFF literature benchmarking](RRUFF_REAL_DOMAIN_LITERATURE_BENCHMARK_2026-10-22.md); the former Cu1011 protocol is archived via [merged PR #68](https://github.com/Frysland-2024/AI4science/pull/68); see the [parked RRUFF-1036 release](../xrd_robustness/manifests/rruff_1036_release.json) and [historical Cu1011 rationale](RRUFF_CU1011_PRIMARY_BENCHMARK_FREEZE_ALPHA_2026_RATIONALE.md).

## Verified Phase 1 interim results
- [Main results](../xrd_robustness/reports/RESULTS.md).
- [Calibration analysis](../xrd_robustness/reports/CALIBRATION_ANALYSIS.md).
- [Parent-budget experiment](../xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md).

## History, negative results and older proposals
- [Research history](PROJECT_HISTORY.md).
- [Archive index](../archive/README.md).
- [Historical showcase assets](showcase/HISTORICAL_PRESENTATION.md).

**Rule:** The existence of a historical plan does not make it an active task. Do not run experiments based solely on old docs or closed PRs. Preserve provenance and negative results without promoting them to the public README.
