# AI4Science — Physics-Guided PXRD Crystal-System Classification & PiezoAI

Crystal-system identification from powder X-ray diffraction (PXRD) patterns via physics-guided simulation, same-parent consistency supervision, and ABO₃ domain-adapted recognition delivered in the official **PiezoAI v1.1.0** local release.

![Project Overview](docs/assets/project_overview.svg)

## Research development closed & PiezoAI v1.1.0 official release (2026-12-17)

**PiezoAI v1.1.0** is the sole official software release for laboratory ABO₃ perovskite PXRD 5-crystal-system recognition (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`). All staging candidates (`PiezoAI v1.0.0`, Dot Flat, `PiezoAI-ABO3-FT-v1.1-rc1`, and `PiezoAI-ABO3-FT5-v1.2-rc1`) are formally retired, this ABO₃ R&D cycle is closed, and the software enters normal maintenance alongside retained base models, simulators, data, and the [PXRD Analysis Skill](https://github.com/Frysland-2024/pxrd-analysis-skill). See [current state](docs/CURRENT_STATE.md) and [ACCEPTANCE.md](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md).

### Retained results and artifacts

| Track | Status | Reference |
|---|---|---|
| **Phase 1 (V9)** | **COMPLETE / FROZEN** — Controlled Dynamic JS vs matched Dynamic ERM (+5.46 pp Simulated OOD Macro-F1; RRUFF-301 few-shot gains) | [RESULTS.md](xrd_robustness/reports/RESULTS.md) · [Supervision Framing](docs/archive/PXRD_SUPERVISION_FRAMING.md) |
| **GEN3 → GEN4 / GEN4.2 V3.1** | **DEVELOPMENT TERMINATED; FROZEN BASELINE RETAINED** — Cu Kα simulator with a source library of 154,975 records (154,968 distinct parent fingerprints), multi-task supervision, broadening & March–Dollase audits closed | [GEN4.2 Final Freeze](docs/GEN4_2_FINAL_FREEZE_DECISION_20261213.md) · [Closure Audit](docs/GEN4_2_CLOSURE_AUDIT_20261213.md) |
| **PiezoAI v1.1.0** | **OFFICIAL LOCAL RELEASE (NORMAL MAINTENANCE)** — Standalone PySide6 desktop GUI, CLI, portable zero-install bundle, and CPU ONNX Runtime backend (`model_bundle.json`): ABO₃ domain-adapted ResNet18 backbone + unified 5-crystal-system head (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`), multi-format parsing (`.rasx/.raw/.ras`/text), `{111}/{200}` zoom, batch CSV/JSON/XLSX export, and calibrated 5-class entropy review (`H > 0.850`); prior v1.0.0 and staging candidates retired | [Deployment Pointer](docs/state/piezoai_current.json) · [ACCEPTANCE.md](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) · [README_DEPLOY.md](deployments/PiezoAI_v1.1.0/README_DEPLOY.md) |

### PiezoAI v1.1.0 unified research & acceptance metrics (2026-12-17)

- Category I (dominant crystal system, reported 19-group LOGO) — **130/133 (97.74%)**, four-class Macro-F1 **0.9902**. The saved confusion matrix supports both values. Per-fold membership and entropy alerts could not be independently reconstructed.
- Category II (complex patterns) — **16/23** working-reference hits. The public tetragonal BaTiO₃ check yielded **19/19**. Both checks informed the release decision.
- Blind5-Main — **96.67%** mean recall across five classes on new simulated profiles from the training structure pool. This measures robustness to rendering changes. The real Category I cohort has no monoclinic positives.
- Review scores express relative matches. Inspect flagged or ambiguous cases manually. See [acceptance and evidence limits](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) for stress tests and the reported entropy threshold.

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

## Local use and recovery

1. Locate the [official deployment](docs/state/piezoai_current.json). In a local checkout with the required private model files and the existing Windows test environment, launch `deployments/PiezoAI_v1.1.0/Launch_PiezoAI_GUI.bat`, or run the GUI using `.venvs/xrd_test/Scripts/python.exe`.
2. The approved offline Windows ZIP can run independently: extract it locally, open its `PiezoAI.bat`, or use `PiezoAI_CLI.bat --verify-only` from the extracted folder. A public clone intentionally does not include that ZIP or private model files. See the [deployment guide](deployments/PiezoAI_v1.1.0/README_DEPLOY.md).
3. For local CLI use, first run `.venvs/xrd_test/Scripts/python.exe deployments/PiezoAI_v1.1.0/piezoai_cli.py --verify-only`. Pass the actual input file or folder path as a quoted argument to the same CLI; the supported current mode is the default five-class PiezoAI mode. Legacy general-mode and Plan D options shown in compatibility help are not current release capabilities.
4. Consult the [acceptance record](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) for evidence and limitations. Monoclinic support is validated on synthetic profiles, not independently established across real material families. Formal review uses `H > 0.850`; low-margin and coverage cautions are separate. The frozen portable ZIP retains its original guide; corrections to the repository documentation do not change the packaged software. See [data and reproducibility policy](docs/DATA_AND_REPRODUCIBILITY.md) and the local ignored `_local/WORKSPACE_LAYOUT.md` for recovery of retained assets.

## Quick verification (configured local environment)

The first three checks use standard Python. The full offline test suite also requires the test dependencies in `xrd_robustness/pyproject.toml`, ONNX and ONNX Runtime; GUI tests use PySide6 when available. On Windows, reuse the existing `.venvs/xrd_test/Scripts/python.exe` interpreter in place of `python` when present. Do not download or regenerate private model weights to verify a public clone.

```bash
python scripts/sync_docs.py --check
python scripts/check_docs_consistency.py --root .
python scripts/check_public_report_preflight.py --ref HEAD
python -m pytest -q tests/ xrd_robustness/tests/ -m "not data_bound"
```

[License](LICENSE) · [Citation](CITATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Local PIEZO asset governance (2026-12-17)

The PIEZO structural catalogue (187 frozen + 9 verified COD CC0 monoclinic ABO₃ perovskites), simulation assets (`piezo_simulator_archive_v1`), and `GEN4 V3.1` base model are retained locally alongside the official **PiezoAI v1.1.0** release. All staging candidates and superseded v1.0.0 deployment artifacts are retired. This ABO₃ R&D cycle is formally closed and software enters normal maintenance. Structure inventories, raw spectra, weights, and provenance records remain local.
