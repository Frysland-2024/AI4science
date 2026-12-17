# AI4science Current State

> **Authority:** This document records current scientific state, frozen baselines, and evidence boundaries. Structured legacy V10–V11 execution state is synced from `research_state.json`. Chronology and rationale live in [PROJECT_HISTORY.md](PROJECT_HISTORY.md); agent operating rules live in [AGENTS.md](../AGENTS.md) and [RESEARCH_WORKFLOW.md](RESEARCH_WORKFLOW.md).

## Project closure (2026-12-17)

**Research development is formally closed; the project is in frozen maintenance.** Retain the existing models, software, data, simulators, and [PXRD Analysis Skill](https://github.com/Frysland-2024/pxrd-analysis-skill) without changing frozen evaluation protocols. The [machine-readable project closure](state/gen4_domain_direction.json) governs current execution status; historical campaign records are provenance only.

- **Completed and retained:** V9 Phase 1 evidence, the GEN4.2 V3.1 baseline, PiezoAI v1.0.0, the verified PIEZO v1.1 simulator and its compiled structure library, and the reusable PXRD Analysis Skill. A retained artifact does not imply all stages in its originating campaign were completed.
- **Actively terminated:** V10–V11, GEN3, GEN4.1, GEN4.2 development, and GEN4.3. PAW remains retired and the PiezoAI latent-feature exploration remains closed. Unfinished historical experiments are not pending obligations.
- **Known limits, not backlog:** Pseudocubic ambiguity, weak transfer in the cross-family stress test, and lack of independent external validation of the laboratory-cohort aggregates. The exploratory latent-feature probes did not establish a reliable additional structural readout over conventional methods under the conditions tested ([history](PROJECT_HISTORY.md)).
- **Separate matters:** Thesis preparation and academic publication are handled independently. Closure is not a publication-readiness decision or authorization to resume experiments.

## 1. Public-repository scope

Raw laboratory measurements, spectrum-level results, sample/process records, model weights, local filesystem paths, and unapproved derived findings remain local. Public documentation covers only methods, software, frozen public benchmarks, and explicitly authorized anonymous aggregates.

## 2. Frozen baseline, terminated campaigns & deployment state (2026-12-17)

| Track | State | Boundary & authoritative reference |
|---|---|---|
| **GEN4.2 V3.1** | **TERMINATED DEVELOPMENT / FROZEN BASELINE RETAINED** (2026-12-17) | 154,975-parent Cu Kα simulator; multi-task backbone frozen. Broadening & March–Dollase audits closed; P2/P3 did not meet promotion gate; no dedicated MD repair retraining authorized. See [GEN4_2_FINAL_FREEZE_DECISION_20261213.md](GEN4_2_FINAL_FREEZE_DECISION_20261213.md). |
| **PiezoAI v1.0.0** | **DEPLOYED LOCAL RESEARCH PREVIEW** | Standalone PySide6 desktop GUI, CLI, and ONNX Runtime CPU backend (`model_bundle.json`): frozen GEN4 V3.1 encoder with default `piezo` 4-class linear head (`Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) + optional `general` 7-class inorganic crystal mode (`gen4_general7_head.onnx`, review alerts disabled). Supports `.rasx/.raw/.ras`/text parsing, `{111}/{200}` local zoom, batch CSV/XLSX export, and Plan D dual-trigger review (`H > 1.068` OR `[20°, 80°]` sidehead `S > 0.431`, with seamless pure-entropy fallback). See [piezoai_current.json](state/piezoai_current.json), [ACCEPTANCE.md](../deployments/PiezoAI_v1.0.0/ACCEPTANCE.md), and [README_DEPLOY.md](../deployments/PiezoAI_v1.0.0/README_DEPLOY.md). |
| **PAW module** | **DISCONTINUED / ARCHIVED** (2026-12-13) | Retired and not integrated into PiezoAI. Historical prototypes remain local-only archives. |
| **GEN3** | **TERMINATED** (2026-12-17) | Historical reference only; completed epoch-50 checkpoint frozen. See [GEN3_ADAPTIVE_JS_EXECUTION_PLAN_20261208.md](archive/GEN3_ADAPTIVE_JS_EXECUTION_PLAN_20261208.md). |
| **GEN4.1** | **TERMINATED** (2026-12-17) | Prior deferred plan is closed; historical artifacts retained. |
| **GEN4.3 (domain-specific)** | **TERMINATED** (2026-12-17) | Domain-priority direction and v2 candidate-admission protocol recorded for provenance only ([GEN4_DOMAIN_SCOPE_DECISION_20261212.md](GEN4_DOMAIN_SCOPE_DECISION_20261212.md), [GEN4_3_DATA_PROTOCOL.md](archive/GEN4_3_DATA_PROTOCOL.md)); no formal split, training, or scoring authorized. |
| **Ceramic-XRD case study** | **CLOSED / HANDED OFF** (2026-12-01) | Generic closure record only ([EXTERNAL_CERAMIC_XRD_COLLABORATION.md](EXTERNAL_CERAMIC_XRD_COLLABORATION.md)). Separate archived case-study track, distinct from the host laboratory's internal PIEZO powder-XRD cohort retained locally for PiezoAI. Working materials remain outside this repository. |

### PiezoAI v1.0.0 unified evaluation口径 (anonymous strict 19-group lineage-held-out CV)

- **Category I (dominant crystal-system supported; not certified absolute single-phase purity; n = 133, 19 sample/batch lineage groups):** spectrum-level Top-1 accuracy **129/133 (96.99%)** (group-equalized **96.71%**, Macro-F1 **0.9440**; 65-sample-group sensitivity **129/133 [96.99%]**). Errors comprise 3 pseudocubic tetragonal→cubic confusions and 1 cross-group trigonal→tetragonal confusion; cubic recall (`7/7`, 3 groups) is small-sample. Under 8-project cross-family LOPO stress testing, accuracy is **66/123 (53.66%)** (**66/67 [98.51%]** on 7 projects excluding the single trigonal/orthorhombic-dense family; 1 cubic-only project excluded). Legacy full-fit retrospective resubstitution checks are superseded as validation/acceptance metrics.
- **Category II (Phase-Coexistence / Phase-Boundary Regime, n = 23: 5 Composition-Driven MPB + 2 Temperature-Driven Phase Coexistence [PPT] + 16 Impurity / Secondary Phase; strict lineage-held-out):** evaluated with all shared-lineage Category I spectra excluded from training (`18/23` cases); never merged into Category I accuracy. **Composition-Driven MPB (n = 5):** Top-1 **4/5 (80.00%)**, Top-2 **5/5 (100.00%)** (1 partial Top-2 hit); **Temperature-Driven Phase Coexistence / PPT (n = 2):** Top-1 **2/2 (100.00%)**, Top-2 **2/2 (100.00%)** (combined MPB + PPT n = 7: Top-1 **6/7 [85.71%]**, Top-2 **7/7 [100.00%]**); **Impurity / Secondary Phase (n = 16, working-host reference):** Top-1 **11/16 (68.75%)**, or **8/13 (61.54%)** excluding 3 low-confidence orthorhombic working candidates (**20/23 [86.96%]** Top-1 agreement with deployed full-fit head).
- **Exploratory pure-entropy fallback (`H > 1.068`):** **4.51% FPR** (6/133) on Category I and **13/23** flagged on Category II (**4/5 MPB + 0/2 PPT + 9/16 Impurity**) at the deployed threshold (9-fold LOPO 95%-quantile per-fold calibration: **5.26% FPR** [7/133] and **13/23**).
- **Plan D dual-trigger review gate (`H > 1.068` OR `[20°, 80°]` 5-seed synthetic sidehead `S > 0.431`):** **6.02% FPR** (8/133) on Category I and **18/23 (78.26%)** flagged on Category II (**4/5 MPB + 0/2 PPT + 14/16 Impurity**), flagging **3/4** Category I lineage-CV errors while leaving frozen 4-class outputs untouched. Output scores are uncalibrated relative scores among 4 classes; this hint is not calibrated OOD rejection or phase-purity certification.
- **Design principle (2026-12-13):** AI should adapt to experimental measurements rather than forcing lab scans to match idealized ranges ([PIEZOAI_MEASUREMENT_ADAPTIVE_PRINCIPLE_20261213.md](PIEZOAI_MEASUREMENT_ADAPTIVE_PRINCIPLE_20261213.md)). Pseudocubic ambiguity is retained as a documented failure-case limitation rather than an active optimization target.

## 3. Retained scientific decisions and frozen validation boundaries

- **Legacy six-profile OOD retired (2026-12-13):** Artificial six-profile OOD has zero weight in any future model selection, early stopping, or simulator acceptance. Preserve full GEN4 80/10/10 split (15,496 Test parents) for normal train-law Val/Test evaluation; retain independent March–Dollase diagnostic and historical OOD scores for reproducibility.
- **Target-domain priority (2026-12-12):** Ferroelectric/piezoelectric and ABO₃ measured crystal-system classification was the research target ([GEN4_DOMAIN_SCOPE_DECISION_20261212.md](GEN4_DOMAIN_SCOPE_DECISION_20261212.md), [gen4_domain_direction.json](state/gen4_domain_direction.json)). OPXRD-98 and extreme synthetic OOD are not dedicated optimization targets; space-group and lattice-parameter heads were optional extensions, not outstanding tasks.
- **Phase 1 (V9) interim evidence (COMPLETE / FROZEN):** Same-parent Dynamic JS vs matched Dynamic ERM on 14,060 parents (+5.46 pp Simulated OOD Macro-F1 across 5 seeds; RRUFF-301 K=1/2/5 few-shot gains +4.33/+4.60/+5.45 pp; CNRS-318 zero-shot completed at +1.87 pp Macro-F1 delta with low absolute accuracy and bootstrap CI crossing zero). Phase 1 alone is interim method evidence; see [RESULTS.md](../xrd_robustness/reports/RESULTS.md).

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

The PIEZO structural catalogue and simulation assets are frozen for local maintenance (2026-12-17). The verified v1.1 physics implementation is the sole execution reference; superseded builds remain historical. Catalogue entries, admission decisions, and verified compiled structures are distinct. Source checks and composition-consistent pairing are build gates, not evidence of an experimentally confirmed phase boundary. No new data generation, training, scoring, or campaign resumption is authorized. PiezoAI v1.0.0 remains frozen. Structure inventories and provenance records remain local.
