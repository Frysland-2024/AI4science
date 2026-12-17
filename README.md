# AI4Science — Physics-Guided PXRD Crystal-System Classification & PiezoAI

Crystal-system identification from powder X-ray diffraction (PXRD) patterns via physics-guided simulation, same-parent consistency supervision, and a frozen general-domain encoder supporting the local PiezoAI v1.0.0 research preview.

![Project Overview](docs/assets/project_overview.svg)

## Research development closed (2026-12-17)

The current AI4science research development cycle is formally closed. Existing models, software, data, simulators, and the [PXRD Analysis Skill](https://github.com/Frysland-2024/pxrd-analysis-skill) are retained in frozen maintenance. Unfinished historical experiments are not open tasks; thesis and publication work are separate. See [current state](docs/CURRENT_STATE.md) and the [machine-readable closure](docs/state/gen4_domain_direction.json).

### Retained results and artifacts

| Track | Status | Reference |
|---|---|---|
| **Phase 1 (V9)** | **COMPLETE / FROZEN** — Controlled Dynamic JS vs matched Dynamic ERM (+5.46 pp Simulated OOD Macro-F1; RRUFF-301 few-shot gains) | [RESULTS.md](xrd_robustness/reports/RESULTS.md) · [Supervision Framing](docs/archive/PXRD_SUPERVISION_FRAMING.md) |
| **GEN3 → GEN4 / GEN4.2 V3.1** | **DEVELOPMENT TERMINATED; FROZEN PHASE-FINAL BASELINE RETAINED** — 154,975-parent Cu Kα simulator, multi-task supervision, broadening & March–Dollase audits closed | [GEN4.2 Final Freeze](docs/GEN4_2_FINAL_FREEZE_DECISION_20261213.md) · [Closure Audit](docs/GEN4_2_CLOSURE_AUDIT_20261213.md) |
| **PiezoAI v1.0.0** | **LOCAL RESEARCH PREVIEW** — Standalone PySide6 desktop GUI, CLI, and ONNX Runtime CPU backend (`model_bundle.json`): frozen GEN4 V3.1 encoder with default `piezo` 4-class linear head (`Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) + optional `general` 7-class inorganic crystal head; multi-format parsing (`.rasx/.raw/.ras`/text), `{111}/{200}` zoom, batch export, Plan D dual-trigger review (`H > 1.068` OR `[20°, 80°]` sidehead `S > 0.431`, with pure-entropy fallback); PAW retired | [Deployment Pointer](docs/state/piezoai_current.json) · [ACCEPTANCE.md](deployments/PiezoAI_v1.0.0/ACCEPTANCE.md) · [README_DEPLOY.md](deployments/PiezoAI_v1.0.0/README_DEPLOY.md) |

### PiezoAI v1.0.0 anonymous aggregate metrics (strict 19-group lineage-held-out CV)

- **Category I (dominant crystal-system supported; not certified absolute single-phase purity; n = 133, 19 sample/batch lineage groups):** spectrum-level Top-1 accuracy **129/133 (96.99%)** (group-equalized **96.71%**, Macro-F1 **0.9440**; 65-sample-group sensitivity **129/133 [96.99%]**). Errors comprise 3 pseudocubic tetragonal→cubic confusions and 1 cross-group trigonal→tetragonal confusion; cubic recall is small-sample (`7/7`, 3 groups). Under 8-project cross-family LOPO stress testing, accuracy is **66/123 (53.66%)** (**66/67 [98.51%]** across 7 projects excluding the single trigonal/orthorhombic-dense family; 1 cubic-only project excluded).
- **Category II (Phase-Coexistence / Phase-Boundary Regime, n = 23: 5 Composition-Driven MPB + 2 Temperature-Driven Phase Coexistence [PPT] + 16 Impurity / Secondary Phase; strict lineage-held-out):** evaluated separately with any shared-lineage Category I scans removed from training (`18/23` cases), never pooled into Category I accuracy. **Composition-Driven MPB (n = 5):** Top-1 **4/5 (80.00%)**, Top-2 **5/5 (100.00%)** (1 partial hit where Top-2 matches coexisting set); **Temperature-Driven Phase Coexistence / PPT (n = 2):** Top-1 **2/2 (100.00%)**, Top-2 **2/2 (100.00%)** (combined MPB + PPT n = 7: Top-1 **6/7 [85.71%]**, Top-2 **7/7 [100.00%]**); **Impurity / Secondary Phase (n = 16, working-host reference):** Top-1 **11/16 (68.75%)**, or **8/13 (61.54%)** excluding 3 low-confidence orthorhombic working candidates (**20/23 [86.96%]** Top-1 agreement with deployed full-fit head).
- **Exploratory pure-entropy fallback (`H > 1.068`):** **4.51% FPR** (6/133) on Category I and **13/23** flagged on Category II (**4/5 MPB + 0/2 PPT + 9/16 Impurity**) at the deployed threshold (9-fold LOPO 95%-quantile per-fold calibration: **5.26% FPR** [7/133] and **13/23**).
- **Plan D dual-trigger review gate (`H > 1.068` OR `[20°, 80°]` 5-seed synthetic sidehead `S > 0.431`):** **6.02% FPR** (8/133) on Category I and **18/23 (78.26%)** flagged on Category II (**4/5 MPB + 0/2 PPT + 14/16 Impurity**), flagging **3/4** Category I lineage-CV errors while leaving frozen 4-class outputs untouched. Both review cues are screening aids, not calibrated OOD rejection or phase-purity certification.
- **Scope boundary:** These are internal grouped leave-out development-cohort aggregates on the laboratory dataset, not independent external validation. Raw spectra, spectrum-level records, sample/process metadata, model weights, and private lab analyses remain strictly local.

## Phase 1: verified interim method evidence

Simulated measurements derived from the same parent crystal share both the crystal-system label and parent identity. Phase 1 tested whether simulator-known parent provenance provides useful relational supervision (**Dynamic JS** vs matched two-view **Dynamic ERM**):

| Evaluation | Outcome | Limit |
|---|---|---|
| Simulated OOD (5 matched seeds) | Macro-F1: ERM **0.6507**, JS **0.7053** (+5.46 pp) | 14,060-parent synthetic study, not real-spectrum accuracy |
| RRUFF-301 few-shot adaptation | Macro-F1 delta: **+4.33 / +4.60 / +5.45 pp** at K = 1 / 2 / 5 | Few-shot adaptation, not zero-shot |
| CNRS-318 zero-shot | Paired Macro-F1 delta +1.87 pp; accuracy 0.200 → 0.210 | Below majority baseline; bootstrap CI crosses zero |
| Simulated parent-budget study | JS higher OOD Macro-F1 across four tested budgets | Post-main supplementary analysis; no quantitative structure-saving claim |

See [RESULTS.md](xrd_robustness/reports/RESULTS.md), [CALIBRATION_ANALYSIS.md](xrd_robustness/reports/CALIBRATION_ANALYSIS.md), and [PARENT_BUDGET_EFFICIENCY.md](xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md).

## Legacy V10–V11 status record (auto-synced)

<!-- DOCS_SYNC:BEGIN research_status -->
**Historical V9/V10-V11 record (2026-12-07):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **TERMINATED**; execution: **TERMINATED**. Legacy manuscript gate: **NOT_APPLICABLE**.

- V9 evidence is frozen. V10-V11 ended without completing all planned stages; no Phase 2 completion obligation or manuscript gate remains. Current publication readiness requires independent assessment.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_TERMINATED.
- Primary real-world benchmark: **InformedXRD** (seven-system protocol; new scoring locked).
- **RRUFF-1036**: frozen Literature Comparison Dataset. **CNRS-461**: local experimental evaluation domain.
- Target Stage 0: PASS; HPO: PASS; Confirmation: NOT_RUN; Final training: PARTIAL_TERMINATED; Synthetic Test: NOT_RUN; RRUFF scoring: PASS; InformedXRD scoring: PASS.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

The schema-4 generated block above records the retired V10–V11 campaign. Campaign dispositions at closure (2026-12-17): GEN3, GEN4.1, GEN4.2 and GEN4.3 terminated; GEN4.2 V3.1 retained as the frozen phase-final baseline; PiezoAI v1.0.0 deployed locally; PAW retired. No resumption or new training/scoring authorized. See [CURRENT_STATE.md](docs/CURRENT_STATE.md).

## Repository layout

- `xrd_robustness/` — PXRD simulation, training, evaluation, and non-data-bound tests ([README](xrd_robustness/README.md))
- `deployments/PiezoAI_v1.0.0/` — Local PiezoAI PySide6 desktop GUI, CLI, and parsing/export utilities ([ACCEPTANCE.md](deployments/PiezoAI_v1.0.0/ACCEPTANCE.md))
- `docs/` — Active status, freeze decisions, design principles, and reproducibility policy ([Guide](docs/README.md) · [Current State](docs/CURRENT_STATE.md) · [Data Policy](docs/DATA_AND_REPRODUCIBILITY.md))
- `docs/state/` — Machine-readable deployment and direction state JSONs
- `scripts/` & `tests/` — Documentation sync/consistency checks, public-report preflight, task runner, and unit tests
- `archive/` & `docs/archive/` — Historical modules (`xrd_inversion`, `xrd_pre_refinement`, `research_bridge`, `pxrd_autolab`, `server_migration`) and archived protocols/audits ([Archive Guide](archive/README.md) · [Project History](docs/PROJECT_HISTORY.md))

## Quick verification (fresh clone)

```bash
python scripts/sync_docs.py --check
python scripts/check_docs_consistency.py --root .
python scripts/check_public_report_preflight.py --ref HEAD
python -m pytest -q tests/ xrd_robustness/tests/ -m "not data_bound"
```

[License](LICENSE) · [Citation](CITATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Local PIEZO asset governance (2026-12-17)

The PIEZO structural catalogue and simulation assets are frozen for local maintenance (2026-12-17). The verified v1.1 physics implementation is the sole execution reference; superseded builds remain historical. Catalogue entries, admission decisions, and verified compiled structures are distinct. Source checks and composition-consistent pairing are build gates, not evidence of an experimentally confirmed phase boundary. No new data generation, training, scoring, or campaign resumption is authorized. PiezoAI v1.0.0 remains frozen. Structure inventories and provenance records remain local.
