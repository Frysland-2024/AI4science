# AI4Science — Physics-Guided PXRD Crystal-System Classification & PiezoAI

Crystal-system identification from powder X-ray diffraction (PXRD) patterns via physics-guided simulation, same-parent consistency supervision, and ABO₃ domain-adapted recognition delivered in the official **PiezoAI v1.1.0** local release.

![Project Overview](docs/assets/project_overview.svg)

## Research development closed & PiezoAI v1.1.0 official release (2026-12-17)

**PiezoAI v1.1.0** is the sole official software release for laboratory ABO₃ perovskite PXRD 5-crystal-system recognition (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`). All staging candidates (`PiezoAI v1.0.0`, Dot Flat, `PiezoAI-ABO3-FT-v1.1-rc1`, and `PiezoAI-ABO3-FT5-v1.2-rc1`) are formally retired, this ABO₃ R&D cycle is closed, and the software enters normal maintenance alongside retained base models, simulators, data, and the [PXRD Analysis Skill](https://github.com/Frysland-2024/pxrd-analysis-skill). See [current state](docs/CURRENT_STATE.md) and [ACCEPTANCE.md](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md).

### Retained results and artifacts

| Track | Status | Reference |
|---|---|---|
| **Phase 1 (V9)** | **COMPLETE / FROZEN** — Controlled Dynamic JS vs matched Dynamic ERM (+5.46 pp Simulated OOD Macro-F1; RRUFF-301 few-shot gains) | [RESULTS.md](xrd_robustness/reports/RESULTS.md) · [Supervision Framing](docs/archive/PXRD_SUPERVISION_FRAMING.md) |
| **GEN3 → GEN4 / GEN4.2 V3.1** | **DEVELOPMENT TERMINATED; FROZEN BASELINE RETAINED** — 154,975-parent Cu Kα simulator, multi-task supervision, broadening & March–Dollase audits closed | [GEN4.2 Final Freeze](docs/GEN4_2_FINAL_FREEZE_DECISION_20261213.md) · [Closure Audit](docs/GEN4_2_CLOSURE_AUDIT_20261213.md) |
| **PiezoAI v1.1.0** | **OFFICIAL LOCAL RELEASE (NORMAL MAINTENANCE)** — Standalone PySide6 desktop GUI, CLI, portable zero-install bundle, and CPU ONNX Runtime backend (`model_bundle.json`): ABO₃ domain-adapted ResNet18 backbone + unified 5-crystal-system head (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`), multi-format parsing (`.rasx/.raw/.ras`/text), `{111}/{200}` zoom, batch CSV/JSON/XLSX export, and calibrated 5-class entropy review (`H > 0.850`); prior v1.0.0 and staging candidates retired | [Deployment Pointer](docs/state/piezoai_current.json) · [ACCEPTANCE.md](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) · [README_DEPLOY.md](deployments/PiezoAI_v1.1.0/README_DEPLOY.md) |

### PiezoAI v1.1.0 unified research & acceptance metrics (2026-12-17)

- **Real Laboratory Category I (strict 19-group lineage-held-out LOGO, n = 133):** Top-1 accuracy **130/133 (97.74%)**, 4-class Macro-F1 **0.9902** (`O 30/30`, `T 61/63`, `R 32/33`, `C 7/7`), false-monoclinic absorption **2/133 (1.50%)** — outperforming retired `PiezoAI v1.0.0` (129/133, 96.99%, Macro-F1 0.9440).
- **Real Laboratory Category II (strict lineage-held-out complex/MPB/PPT/impurity, n = 23):** **16/23 (69.57%)** (`M = 1`; 2 samples contain non-perovskite monoclinic impurity phases).
- **External Public Real Validation (Zenodo `18233071`, n = 19 tetragonal BaTiO₃):** **19/19 (100.0%, `M = 0`)**.
- **Untouched 5-Class Blind Voigt Suites (seed `20261288`, n = 1,424 per suite, zero structure overlap):** Blind5-Main 5-class Macro **96.67%** (4-class O/T/R/C **97.92%**, Monoclinic Recall **91.67%**, Precision **100.0%**, F1 **0.9565**, weak-monoclinic MPB `|β-90°| ≤ 0.5°` **87.50%**); Blind5-Stress 5-class Macro **88.70%** (Monoclinic F1 **0.8873**); Blind5-StrainTexture 5-class Macro **83.24%** (Monoclinic F1 **0.8031**). Physical resolution boundary probe (`|β-90°| = 0.086°`) confirms expected sub-0.1° Cu Kα resolution limit.
- **Calibrated 5-class entropy review (`H > 0.850`, 19-group OOF LOGO 95th percentile):** **5.26% OOF Cat I FPR** (7/133), **100% OOF error capture** (3/3), full-fit Cat I FPR **0.00%** (0/133). Output scores are uncalibrated relative match scores, not strict probabilities or phase-purity certification.
- **Scope boundary:** Raw lab spectra, sample/process metadata, private structure inventories, model weights, and portable binaries remain strictly local.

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

The schema-4 generated block above records the retired V10–V11 campaign. Campaign dispositions at closure (2026-12-17): GEN3, GEN4.1, GEN4.2 and GEN4.3 terminated; GEN4.2 V3.1 retained as the frozen base model; **PiezoAI v1.1.0** released as the sole official local software; prior v1.0.0 and staging candidates retired; PAW retired. See [CURRENT_STATE.md](docs/CURRENT_STATE.md).

## Repository layout

- `xrd_robustness/` — PXRD simulation, training, evaluation, and non-data-bound tests ([README](xrd_robustness/README.md))
- `deployments/PiezoAI_v1.1.0/` — Official PiezoAI v1.1.0 PySide6 desktop GUI, CLI, ONNX export, portable builder, and parsing/export utilities ([ACCEPTANCE.md](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md))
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

The PIEZO structural catalogue (187 frozen + 9 verified COD CC0 monoclinic ABO₃ perovskites), simulation assets (`piezo_simulator_archive_v1`), and `GEN4 V3.1` base model are retained locally alongside the official **PiezoAI v1.1.0** release. All staging candidates and superseded v1.0.0 deployment artifacts are retired. This ABO₃ R&D cycle is formally closed and software enters normal maintenance. Structure inventories, raw spectra, weights, and provenance records remain local.
