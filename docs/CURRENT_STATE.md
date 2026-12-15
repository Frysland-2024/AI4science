# AI4science Current State

> **Authority:** This document records current scientific state, frozen baselines, and evidence boundaries. Structured legacy V10–V11 execution state is synced from `research_state.json`. Chronology and rationale live in [PROJECT_HISTORY.md](PROJECT_HISTORY.md); agent operating rules live in [AGENTS.md](../AGENTS.md) and [RESEARCH_WORKFLOW.md](RESEARCH_WORKFLOW.md).

## 1. Public-repository scope

Raw laboratory measurements, spectrum-level results, sample/process records, model weights, local filesystem paths, and unapproved derived findings remain local. Public documentation covers only methods, software, frozen public benchmarks, and explicitly authorized anonymous aggregates.

## 2. Active baseline & deployment state (2026-12-15)

| Track | State | Boundary & authoritative reference |
|---|---|---|
| **GEN4.2 V3.1** | **FROZEN PHASE-FINAL BASELINE** (2026-12-13) | 154,975-parent Cu Kα simulator; multi-task backbone frozen. Broadening & March–Dollase audits closed; P2/P3 did not meet promotion gate; no dedicated MD repair retraining planned. See [GEN4_2_FINAL_FREEZE_DECISION_20261213.md](GEN4_2_FINAL_FREEZE_DECISION_20261213.md). |
| **PiezoAI v1.0.0** | **DEPLOYED LOCAL RESEARCH PREVIEW** | Frozen GEN4 V3.1 encoder + 4-class linear head (`Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`). Supports `.rasx/.raw/.ras`/text parsing, `{111}/{200}` local zoom, batch CSV/XLSX export, and Plan D dual-trigger review (`H > 1.068` OR `[20°, 80°]` sidehead `S > 0.431`, with seamless pure-entropy fallback). See [piezoai_current.json](state/piezoai_current.json) and [ACCEPTANCE.md](../deployments/PiezoAI_v1.0.0/ACCEPTANCE.md). |
| **PAW module** | **DISCONTINUED / ARCHIVED** (2026-12-13) | Retired and not integrated into PiezoAI. Historical prototypes remain local-only archives. |
| **GEN3** | **SEMI-RETIRED** (2026-12-13) | Historical reference only; completed epoch-50 checkpoint frozen. See [GEN3_ADAPTIVE_JS_EXECUTION_PLAN_20261208.md](archive/GEN3_ADAPTIVE_JS_EXECUTION_PLAN_20261208.md). |
| **GEN4.3 (domain-specific)** | **NO ACTIVE CAMPAIGN** | Domain-priority direction and v2 candidate-admission protocol recorded for provenance only ([GEN4_DOMAIN_SCOPE_DECISION_20261212.md](GEN4_DOMAIN_SCOPE_DECISION_20261212.md), [GEN4_3_DATA_PROTOCOL.md](archive/GEN4_3_DATA_PROTOCOL.md)); no formal split, training, or scoring authorized. |
| **Ceramic-XRD case study** | **CLOSED / HANDED OFF** (2026-12-01) | Generic closure record only ([EXTERNAL_CERAMIC_XRD_COLLABORATION.md](EXTERNAL_CERAMIC_XRD_COLLABORATION.md)). Separate archived case-study track, distinct from the host laboratory's internal PIEZO powder-XRD cohort retained locally for PiezoAI. Working materials remain outside this repository. |

### PiezoAI v1.0.0 unified evaluation口径 (anonymous internal retrospective aggregates)

- **Category I (single-phase, n = 135):** spectrum-level Top-1 accuracy **132/135 (97.78%)**. All 3 errors are pseudocubic tetragonal→cubic confusions. Group-equalized legacy metrics are retired.
- **Category II (non-single-phase / anomaly, n = 21: 5 MPB + 16 impure/secondary-phase):** stratified interpretability cohort only; never merged into Category I single-phase accuracy.
- **Exploratory pure-entropy fallback (`H > 1.068`):** **5.19% FPR** (7/135) on Category I; **13/21** flagged on Category II.
- **Plan D dual-trigger review gate (`H > 1.068` OR `[20°, 80°]` 5-seed synthetic sidehead `S > 0.431`, 9-fold LOPO):** **5.93% FPR** (8/135) on Category I; **18/21** flagged on Category II (**4/5 MPB + 14/16 impure/secondary-phase**), leaving frozen 4-class outputs untouched. Output scores are uncalibrated relative scores among 4 classes; this hint is not calibrated OOD rejection or phase-purity certification.
- **Design principle (2026-12-13):** AI should adapt to experimental measurements rather than forcing lab scans to match idealized ranges ([PIEZOAI_MEASUREMENT_ADAPTIVE_PRINCIPLE_20261213.md](PIEZOAI_MEASUREMENT_ADAPTIVE_PRINCIPLE_20261213.md)). Pseudocubic ambiguity is retained as a documented failure-case limitation rather than an active optimization target.

## 3. Active scientific & validation decisions

- **Legacy six-profile OOD retired (2026-12-13):** Artificial six-profile OOD has zero weight in any future model selection, early stopping, or simulator acceptance. Preserve full GEN4 80/10/10 split (15,496 Test parents) for normal train-law Val/Test evaluation; retain independent March–Dollase diagnostic and historical OOD scores for reproducibility.
- **Target-domain priority (2026-12-12):** Ferroelectric/piezoelectric and ABO₃ measured crystal-system classification is the end goal ([GEN4_DOMAIN_SCOPE_DECISION_20261212.md](GEN4_DOMAIN_SCOPE_DECISION_20261212.md), [gen4_domain_direction.json](state/gen4_domain_direction.json)). OPXRD-98 and extreme synthetic OOD are not dedicated optimization targets; space-group and lattice-parameter heads are optional extensions.
- **Phase 1 (V9) interim evidence (COMPLETE / FROZEN):** Same-parent Dynamic JS vs matched Dynamic ERM on 14,060 parents (+5.46 pp Simulated OOD Macro-F1 across 5 seeds; RRUFF-301 K=1/2/5 few-shot gains +4.33/+4.60/+5.45 pp; CNRS-318 zero-shot completed at +1.87 pp Macro-F1 delta with low absolute accuracy and bootstrap CI crossing zero). Phase 1 alone is interim method evidence; see [RESULTS.md](../xrd_robustness/reports/RESULTS.md).

## 4. Legacy V10–V11 status record (auto-synced)

<!-- DOCS_SYNC:BEGIN research_status -->
**Research status (2026-12-07):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **INCOMPLETE**; execution: **TERMINATED**. Manuscript status: **BLOCKED_PENDING_PHASE2**.

- Phase 1 establishes method effectiveness and is interim evidence only, insufficient for a standalone paper. The complete research contribution requires Phase 2 scale-up, optimization and competitive real-domain evaluation.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_TERMINATED.
- Primary real-world benchmark: **InformedXRD** (seven-system protocol; new scoring locked).
- **RRUFF-1036**: frozen Literature Comparison Dataset. **CNRS-461**: local experimental evaluation domain.
- Target Stage 0: PASS; HPO: PASS; Confirmation: NOT_RUN; Final training: PARTIAL_TERMINATED; Synthetic Test: NOT_RUN; RRUFF scoring: PASS; InformedXRD scoring: PASS.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

## Phase 2 current plan: paired JS/ERM, 380 total cap (execution DEFERRED)

**Historical, terminated 2026-12-07.** This heading is retained as a stable link anchor; the 380-epoch cap is inactive. The partial V11 campaign consumed 19.93 active GPU hours (4×2 HPO-Lite PASS selecting `A0 / λ=12`; paired training stopped at ERM epoch 60 / JS epoch 70) and was terminated rather than paused. Standalone epoch-85 V11 ERM external evaluations and 2026-12-07 forensic audits remain preserved as historical evidence:

- [Termination record in PROJECT_HISTORY.md](PROJECT_HISTORY.md#2026-12-07-termination-of-v11-380-epoch-js-campaign-for-full-js-redesign)
- [Archived 380-epoch machine plan](../archive/server_migration/phase2_paired_plan.json)
- [Frozen 108,478-parent Train gradient gate](../archive/server_migration/gradient_gate_v11_train_108478.json)
- [Historical external benchmark comparison](archive/REAL_DOMAIN_COMPETITION_TABLES_20261207.md)
- [V9–V11 simulator forensics](archive/SIMULATOR_FORENSICS_20261207.md) and [V11 ERM diagnosis](archive/V11_ERM_REAL_DOMAIN_DIAGNOSIS_20261207.md)
- [Archived RRUFF / InformedXRD / AlphaDiffract audits](README.md)

No legacy V10–V11 schedule, GPU budget, or held-out scoring route is active. Any future training or formal external scoring requires a scoped plan and explicit owner authorization.
