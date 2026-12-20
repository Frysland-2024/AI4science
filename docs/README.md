# Documentation guide

**Start here for the frozen project baseline and maintenance boundaries. Research development closed on 2026-12-17.**

## Thesis scope and interpretation of results

The thesis follows the transition from general PXRD classification to dominant crystal-system identification in ferroelectric and piezoelectric materials. The [current state](CURRENT_STATE.md) and [release evidence](../deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) govern the interpretation of frozen results.

1. **Method and scale.** The [seven-system V9 study](../xrd_robustness/reports/RESULTS.md) found gains in simulated out-of-distribution performance and few-shot adaptation. The [four training-set sizes](../xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md) tested within V9 support same-budget gains. The separate V11 paired campaign stopped early. Neither study isolates the contribution of consistency training to the final application.
2. **Choice of evaluation domain.** Optimizing performance on RRUFF mineral patterns and identifying the dominant crystal system in PIEZO laboratory measurements are different objectives. Peak-width sensitivity helps explain why a gain on RRUFF alone cannot establish a gain on the target materials. A necessary trade-off between domains has not been demonstrated.
3. **Application.** PiezoAI v1.1.0 predicts five systems. Category I supports dominant-system labels without certifying phase purity. The reported 19-group leave-one-group-out evaluation of the linear head yielded 130/133 correct scans (97.74%). Macro-F1 of 0.9902 averages the four represented reference classes and counts monoclinic predictions as errors. The saved matrix supports these totals. Exact folds and per-scan predictions were unavailable for reconstruction.
4. **Limits.** Report Category II separately as 16/23 working-reference matches. This set informed release selection. Neither cohort establishes independent external performance. Discuss weak transfer across material families, pseudocubic ambiguity and missing real monoclinic positives in Category I. Review flags indicate uncertainty and cannot establish phase coexistence. Space-group identification, lattice-parameter inference and quantitative phase analysis remain outside the released classifier's scope.

## Frozen project and authoritative references
- [Current state](CURRENT_STATE.md) and [evidence by question](CURRENT_STATE.md#evidence-by-question) cover scientific status, frozen baselines and execution boundaries.
- [GEN4.2 final freeze decision](GEN4_2_FINAL_FREEZE_DECISION_20261213.md) & [closure audit](GEN4_2_CLOSURE_AUDIT_20261213.md) — frozen phase-final baseline and broadening / March–Dollase audit records.
- [PiezoAI current deployment](state/piezoai_current.json) · [acceptance](../deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) · [deployment guide](../deployments/PiezoAI_v1.1.0/README_DEPLOY.md) — official standalone PySide6 GUI/CLI/ONNX **PiezoAI v1.1.0** ABO₃ 5-crystal-system release; prior v1.0.0 and staging candidates are retired.
- [PiezoAI measurement-adaptive design principle](PIEZOAI_MEASUREMENT_ADAPTIVE_PRINCIPLE_20261213.md) — owner-confirmed principle for adapting to real laboratory measurement conditions.
- [Archived 380-only paired machine plan](../archive/server_migration/phase2_paired_plan.json) records the campaign terminated on 2026-12-07. Its earlier manuscript condition no longer applies.
- [Historical V11 HPO plan](archive/PXRD_154975_CLOUD_HPO_EXECUTION_PLAN_20261103.md) — historical technical reference.

<!-- DOCS_SYNC:BEGIN research_status -->
**Historical V9/V10-V11 record (2026-12-07):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **TERMINATED**; execution: **TERMINATED**. Legacy manuscript gate: **NOT_APPLICABLE**.

- V9 evidence is frozen. V10-V11 ended without completing all planned stages; no Phase 2 completion obligation or manuscript gate remains. Current publication readiness requires independent assessment.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_TERMINATED.
- Primary real-world benchmark: **InformedXRD** (seven-system protocol; new scoring locked).
- **RRUFF-1036**: frozen Literature Comparison Dataset. **CNRS-461**: local experimental evaluation domain.
- Target Stage 0: PASS; HPO: PASS; Confirmation: NOT_RUN; Final training: PARTIAL_TERMINATED; Synthetic Test: NOT_RUN; RRUFF scoring: PASS; InformedXRD scoring: PASS.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

- [Data and reproducibility](DATA_AND_REPRODUCIBILITY.md).
- [InformedXRD primary real-world protocol](archive/INFORMEDXRD_PRIMARY_REAL_WORLD_PROTOCOL_20261207.md) — frozen same-cohort seven-system protocol (standalone epoch-85 ERM baseline completed; new/JS scoring locked).
- [Dual external benchmark results (2026-12-07)](archive/REAL_DOMAIN_COMPETITION_TABLES_20261207.md) — Table 1 (AlphaDiffract literature context + RRUFF-1036 fallback) and Table 2 (same-cohort InformedXRD seven-system comparison).
- [PXRD model acquisition registry](archive/INFORMEDXRD_MODEL_ACQUISITION_20261207.md) and AlphaDiffract RRUFF-734 [source audit](archive/ALPHADIFFRACT_734_SOURCE_AUDIT_20261207.md) / [follow-up](archive/ALPHADIFFRACT_734_FOLLOWUP_20261207.md).
- 2026-12-07 diagnostic audits: [V11 ERM real-domain diagnosis](archive/V11_ERM_REAL_DOMAIN_DIAGNOSIS_20261207.md), [V9–V11 same-cohort real-transfer diagnostic](archive/V9_V11_REAL_TRANSFER_20261207.md), and [V9–V11 PXRD simulator forensics](archive/SIMULATOR_FORENSICS_20261207.md).
- [RRUFF literature benchmarking](archive/RRUFF_REAL_DOMAIN_LITERATURE_BENCHMARK_2026-10-22.md); the former Cu1011 protocol is archived via [merged PR #68](https://github.com/Frysland-2024/AI4science/pull/68); see the [frozen RRUFF-1036 release](../xrd_robustness/manifests/rruff_1036_release.json) and [historical Cu1011 rationale](archive/RRUFF_CU1011_PRIMARY_BENCHMARK_FREEZE_ALPHA_2026_RATIONALE.md).

## Verified Phase 1 interim results
- [Main results](../xrd_robustness/reports/RESULTS.md).
- [Calibration analysis](../xrd_robustness/reports/CALIBRATION_ANALYSIS.md).
- [Parent-budget experiment](../xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md).

## History, negative results and older proposals
- [PGCR research concept (2026-12-18)](archive/PGCR_RESEARCH_CONCEPT_20261218.md) — `RESEARCH CONCEPT — UNVALIDATED — DEFERRED`; physics-guided classification refinement reserve referencing local PQE archive.
- [Archived PAW research and v0.8 prototype](../archive/README.md) — discontinued auxiliary anomaly-warning module; source assets and negative results retained for reproducibility.
- [Research history](PROJECT_HISTORY.md).
- [Archive index](../archive/README.md).

**Rule:** The existence of a historical plan does not make it an active task. Do not run experiments based solely on old docs or closed PRs. Preserve provenance and negative results without promoting them to the public README.
