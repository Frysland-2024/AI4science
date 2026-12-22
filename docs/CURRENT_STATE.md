# AI4science Current State

> **Authority:** This document records current scientific state, frozen baselines, and evidence boundaries. Structured legacy V10–V11 execution state is synced from `research_state.json`. Chronology and rationale live in [PROJECT_HISTORY.md](PROJECT_HISTORY.md); agent operating rules live in [AGENTS.md](../AGENTS.md) and [RESEARCH_WORKFLOW.md](archive/RESEARCH_WORKFLOW.md).

## Project closure (2026-12-17)

**Research development is formally closed; the project is in frozen maintenance.** Retain the existing models, software, data, simulators, and [PXRD Analysis Skill](https://github.com/Frysland-2024/pxrd-analysis-skill) without changing frozen evaluation protocols. The [machine-readable project closure](state/gen4_domain_direction.json) governs current execution status; historical campaign records are provenance only.

- **Completed and retained:** V9 Phase 1 evidence, the GEN4.2 V3.1 base model, the official **PiezoAI v1.1.0** 5-crystal-system release, the verified PIEZO v1.1 simulator and its compiled 5-class ABO₃ structure library, and the reusable PXRD Analysis Skill. All staging candidates (`PiezoAI v1.0.0`, Dot Flat, `v1.1-rc1`, `v1.2-rc1`) are retired.
- **Actively terminated:** V10–V11, GEN3, GEN4.1, GEN4.2 development, and GEN4.3. PAW remains retired and the PiezoAI latent-feature exploration remains closed. Unfinished historical experiments are not pending obligations.
- **Known limits, not backlog:** Pseudocubic ambiguity, weak transfer in the cross-family stress test, and lack of independent external validation of the laboratory-cohort aggregates. The exploratory latent-feature probes did not establish a reliable additional structural readout over conventional methods under the conditions tested ([history](PROJECT_HISTORY.md)).
- **Separate matters:** Thesis preparation and academic publication are handled independently. Closure is not a publication-readiness decision or authorization to resume experiments.

## 1. Public-repository scope

Raw laboratory measurements, spectrum-level results, sample/process records, model weights, local filesystem paths, and unapproved derived findings remain local. Public documentation covers only methods, software, frozen public benchmarks, and explicitly authorized anonymous aggregates.

## 2. Frozen baseline, terminated campaigns & deployment state (2026-12-17)

| Track | State | Boundary & authoritative reference |
|---|---|---|
| **GEN4.2 V3.1** | **TERMINATED DEVELOPMENT / FROZEN BASELINE RETAINED** (2026-12-17) | Cu Kα simulator with a source library of 154,975 records (154,968 distinct parent fingerprints); multi-task backbone frozen. Broadening & March–Dollase audits closed; P2/P3 did not meet promotion gate; no dedicated MD repair retraining authorized. See [GEN4_2_FINAL_FREEZE_DECISION_20261213.md](archive/GEN4_2_FINAL_FREEZE_DECISION_20261213.md). |
| **PiezoAI v1.1.0** | **OFFICIAL LOCAL RELEASE (NORMAL MAINTENANCE)** | Standalone PySide6 desktop GUI, CLI, portable zero-install package, and CPU ONNX Runtime backend (`model_bundle.json`): ABO₃ domain-adapted ResNet18 backbone + unified 5-crystal-system linear head (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`). Supports `.rasx/.raw/.ras`/text parsing, `{111}/{200}` local zoom, batch CSV/JSON/XLSX export, and calibrated 5-class entropy review (`H > 0.850`). Supersedes retired `PiezoAI v1.0.0`, Dot Flat, `v1.1-rc1`, and `v1.2-rc1`. See [piezoai_current.json](state/piezoai_current.json), [ACCEPTANCE.md](../deployments/PiezoAI_v1.1.0/ACCEPTANCE.md), and [README_DEPLOY.md](../deployments/PiezoAI_v1.1.0/README_DEPLOY.md). |
| **PAW module** | **DISCONTINUED / ARCHIVED** (2026-12-13) | Retired and not integrated into PiezoAI. Historical prototypes remain local-only archives. |
| **GEN3** | **TERMINATED** (2026-12-17) | Historical reference only; completed epoch-50 checkpoint frozen. See [GEN3_ADAPTIVE_JS_EXECUTION_PLAN_20261208.md](archive/GEN3_ADAPTIVE_JS_EXECUTION_PLAN_20261208.md). |
| **GEN4.1** | **TERMINATED** (2026-12-17) | Prior deferred plan is closed; historical artifacts retained. |
| **GEN4.3 (domain-specific)** | **TERMINATED** (2026-12-17) | Domain-priority direction and v2 candidate-admission protocol recorded for provenance only ([GEN4_DOMAIN_SCOPE_DECISION_20261212.md](archive/GEN4_DOMAIN_SCOPE_DECISION_20261212.md), [GEN4_3_DATA_PROTOCOL.md](archive/GEN4_3_DATA_PROTOCOL.md)); no formal split, training, or scoring authorized. The [historical machine-readable protocol](state/gen4_3_data_protocol.json) retains its then-effective status and original audit paths for provenance; those paths are not current execution entry points. |
| **Ceramic-XRD case study** | **CLOSED / HANDED OFF** (2026-12-01) | Generic closure record only ([EXTERNAL_CERAMIC_XRD_COLLABORATION.md](archive/EXTERNAL_CERAMIC_XRD_COLLABORATION.md)). Separate archived case-study track, distinct from the host laboratory's internal PIEZO powder-XRD cohort retained locally for PiezoAI. Working materials remain outside this repository. |
| **PQE (Quantitative Extension)** | **DEFERRED / ARCHIVED** (2026-12-18) | R&D terminated and archived locally (`_local/tasks/piezo_lattice_explore_20261217/`). Simulated feasibility confirmed without extra ML regressors, but independent Class A real quantitative truth is absent; `PiezoAI v1.2.0` **NOT INITIATED**; `PiezoAI v1.1.0` **UNCHANGED**. |
| **PGCR (Research Concept)** | **UNVALIDATED / DEFERRED** (2026-12-18) | Independent research concept archived at [PGCR_RESEARCH_CONCEPT_20261218.md](archive/PGCR_RESEARCH_CONCEPT_20261218.md) (`RESEARCH CONCEPT — UNVALIDATED — DEFERRED`); references PQE reserve; no development initiated. |

### PiezoAI v1.1.0 evaluation and limits

- Category I (dominant crystal system, reported 19-group LOGO) — **130/133 (97.74%)**, four-class Macro-F1 **0.9902**. The saved confusion matrix supports both values. Per-fold membership and entropy alerts could not be independently reconstructed.
- Category II (complex patterns) — **16/23** working-reference hits. The public tetragonal BaTiO₃ check yielded **19/19**. Both checks informed the release decision.
- Blind5-Main — **96.67%** mean recall across five classes on new simulated profiles from the training structure pool. This measures robustness to rendering changes. The real Category I cohort has no monoclinic positives.
- Review scores express relative matches. Inspect flagged or ambiguous cases manually. See [acceptance and evidence limits](../deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) for stress tests and the reported entropy threshold.

- **Design principle (2026-12-13):** AI should adapt to experimental measurements rather than forcing lab scans to match idealized ranges ([PIEZOAI_MEASUREMENT_ADAPTIVE_PRINCIPLE_20261213.md](archive/PIEZOAI_MEASUREMENT_ADAPTIVE_PRINCIPLE_20261213.md)).

## 3. Retained scientific decisions and frozen validation boundaries

- **Legacy six-profile OOD retired (2026-12-13):** Artificial six-profile OOD has zero weight in any future model selection, early stopping, or simulator acceptance. Preserve full GEN4 80/10/10 split (15,496 Test parents) for normal train-law Val/Test evaluation; retain independent March–Dollase diagnostic and historical OOD scores for reproducibility.
- **Target-domain priority (2026-12-12):** Ferroelectric/piezoelectric and ABO₃ measured crystal-system classification was the research target ([GEN4_DOMAIN_SCOPE_DECISION_20261212.md](archive/GEN4_DOMAIN_SCOPE_DECISION_20261212.md), [gen4_domain_direction.json](state/gen4_domain_direction.json)). OPXRD-98 and extreme synthetic OOD are not dedicated optimization targets; space-group and lattice-parameter heads were optional extensions, not outstanding tasks.
- **Phase 1 (V9) interim evidence (COMPLETE / FROZEN):** Same-parent Dynamic JS vs matched Dynamic ERM on 14,060 parents (+5.46 pp Simulated OOD Macro-F1 across 5 seeds; RRUFF-301 K=1/2/5 few-shot gains +4.33/+4.60/+5.45 pp; CNRS-318 zero-shot completed at +1.87 pp Macro-F1 delta with low absolute accuracy and bootstrap CI crossing zero). Phase 1 alone is interim method evidence; see [RESULTS.md](../xrd_robustness/reports/RESULTS.md).

### Evidence by question

| Question | Evidence and scope |
|---|---|
| Does same-parent supervision improve V9 classification? | [Matched V9 results](../xrd_robustness/reports/RESULTS.md) separate simulated OOD, RRUFF few-shot and CNRS zero-shot results. The [calibration analysis](../xrd_robustness/reports/CALIBRATION_ANALYSIS.md) examines probability quality on frozen models without additional training. |
| Do the gains persist across training-set sizes? | The [completed supplementary study](../xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md) compared 984, 2,460, 4,921 and 9,842 parents at fixed optimizer steps. JS exceeded ERM on simulated OOD Macro-F1 in [all 20 paired comparisons](../xrd_robustness/reports/parent_budget_efficiency/paired_deltas.csv) across five seeds per size ([40 runs](../xrd_robustness/reports/parent_budget_efficiency/per_seed_metrics.csv)). The study reused the V9 simulated Test split. [Paired uncertainty](../xrd_robustness/reports/parent_budget_efficiency/results.json) did not establish a reduction in the required number of parents. |
| Did V11 replicate the matched comparison? | The paired campaign ended before completion. The [standalone ERM evaluations](archive/REAL_DOMAIN_COMPETITION_TABLES_20261207.md) document historical performance. They cannot establish a paired V11 JS effect. |
| What does the deployed model support? | The [release record](state/piezoai_current.json) identifies the software. The [acceptance report](../deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) distinguishes internal leave-one-group-out evaluation of the linear head, checks used for release selection and new simulated profiles from the same structure pool. These answer different questions from independent validation on new laboratory materials. |

## 4. Legacy V10–V11 status record (auto-synced)

<!-- DOCS_SYNC:BEGIN research_status -->
**Historical V9/V10-V11 record (2026-12-07):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **TERMINATED**; execution: **TERMINATED**. Legacy manuscript gate: **NOT_APPLICABLE**.

- V9 evidence is frozen. V10-V11 ended without completing all planned stages; no Phase 2 completion obligation or manuscript gate remains. Current publication readiness requires independent assessment.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_TERMINATED.
- Primary real-world benchmark: **InformedXRD** (seven-system protocol; new scoring locked).
- **RRUFF-1036**: frozen Literature Comparison Dataset. **CNRS-461**: local experimental evaluation domain.
- Target Stage 0: PASS; HPO: PASS; Confirmation: NOT_RUN; Final training: PARTIAL_TERMINATED; Synthetic Test: NOT_RUN; RRUFF scoring: PASS; InformedXRD scoring: PASS.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

## Historical Phase 2 plan: paired JS/ERM, 380 total cap (TERMINATED)

**Historical, terminated 2026-12-07.** The 380-epoch cap is inactive. The partial V11 campaign consumed 19.93 active GPU hours (4×2 HPO-Lite PASS selecting `A0 / λ=12`; paired training stopped at ERM epoch 60 / JS epoch 70) and was terminated rather than paused. Standalone epoch-85 V11 ERM external evaluations and 2026-12-07 forensic audits remain preserved as historical evidence:

- [Termination record in PROJECT_HISTORY.md](PROJECT_HISTORY.md#2026-12-07-termination-of-v11-380-epoch-js-campaign-for-full-js-redesign)
- [Archived 380-epoch machine plan](../archive/server_migration/phase2_paired_plan.json)
- [Frozen 108,478-parent Train gradient gate](../archive/server_migration/gradient_gate_v11_train_108478.json)
- [Historical external benchmark comparison](archive/REAL_DOMAIN_COMPETITION_TABLES_20261207.md)
- [V9–V11 simulator forensics](archive/SIMULATOR_FORENSICS_20261207.md) and [V11 ERM diagnosis](archive/V11_ERM_REAL_DOMAIN_DIAGNOSIS_20261207.md)
- [Archived RRUFF / InformedXRD / AlphaDiffract audits](README.md)

No legacy V10–V11 schedule, GPU budget, or held-out scoring route is active. Any future training or formal external scoring requires a scoped plan and explicit owner authorization.

## Local PIEZO asset governance (2026-12-17)

The PIEZO structural catalogue (187 frozen + 9 verified COD CC0 monoclinic ABO₃ perovskites), simulation assets (`piezo_simulator_archive_v1`), and `GEN4 V3.1` base model are retained locally alongside the official **PiezoAI v1.1.0** release. All staging candidates and superseded v1.0.0 deployment artifacts are retired. This ABO₃ R&D cycle is formally closed and software enters normal maintenance. Structure inventories, raw spectra, weights, and provenance records remain local.
