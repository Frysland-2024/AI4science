# AI4Science — Physics-Guided PXRD Classification & PiezoAI

Built jointly by [@Frysland-2024](https://github.com/Frysland-2024) and [@CUIFA01](https://github.com/CUIFA01).

We built this repository around a practical materials-characterization question: how far can physics-guided powder X-ray diffraction (PXRD) simulation and consistency training take crystal-system identification from synthetic benchmarks into real laboratory ferroelectric ceramics?

This research cycle wrapped up in December 2026. The codebase, evaluation records, and **PiezoAI v1.1.0** desktop/CLI software remain here in maintenance mode for reference and reproducibility, alongside our companion [pxrd-analysis-skill](https://github.com/Frysland-2024/pxrd-analysis-skill).

![Project Overview](docs/assets/project_overview.svg)

## What we built

### 1. PiezoAI v1.1.0 (ABO₃ Perovskite 5-Crystal-System Classifier)

Our final software deliverable is a standalone laboratory tool (`deployments/PiezoAI_v1.1.0/`) for identifying the dominant crystal system in ABO₃ perovskite PXRD patterns across five classes (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`).

- **Interface & runtime:** PySide6 desktop GUI and CLI backed by CPU ONNX Runtime (with verified PyTorch parity), designed to run offline with zero cloud dependencies.
- **Lab-friendly workflow:** Direct parsing of `.rasx`, `.raw`, `.ras`, and two-column text scans, interactive `{111}/{200}` peak-splitting zoom, batch export (`CSV`/`JSON`/`XLSX`), and a calibrated five-class entropy review flag (`H > 0.850`) for ambiguous scans.

| Evaluation set | Result | Notes & limits |
|---|---|---|
| Real lab Category I (19-group LOGO, n = 133) | **130/133 (97.74%)**, 4-class Macro-F1 **0.9902** | Dominant crystal system; no real monoclinic positives in this cohort |
| Real lab Category II (complex / boundary, n = 23) | **16/23** working-reference hits | Informed release selection; treat flagged cases for manual inspection |
| Public tetragonal BaTiO₃ check (Zenodo, n = 19) | **19/19** | Public sanity check that informed release selection |
| Blind5-Main simulated suite (5 classes) | **96.67%** mean recall | New simulated renders from the training structure pool (91.67% monoclinic recall) |

For full stress tests, per-class breakdowns, and evidence boundaries, see [ACCEPTANCE.md](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md). Raw laboratory spectra, private structure inventories, model weights, and portable binaries are kept strictly local.

### 2. Physics-Guided Simulation & Same-Parent Consistency (Phase 1)

Before narrowing to ABO₃ ferroelectrics, we studied seven-crystal-system PXRD classification using a Cu Kα diffraction simulator and tested whether knowing that two simulated measurements share the same parent crystal (**Dynamic JS** consistency vs. matched two-view **Dynamic ERM**) improves robustness under measurement perturbations:

| Study | Outcome | Scope |
|---|---|---|
| Simulated OOD (14,060 parents, 5 seeds) | Macro-F1 **0.7053** vs. **0.6507** (**+5.46 pp**) | Synthetic out-of-distribution benchmark |
| RRUFF-301 few-shot adaptation | **+4.33 / +4.60 / +5.45 pp** Macro-F1 (K = 1 / 2 / 5) | Few-shot adaptation, not zero-shot |
| CNRS-318 zero-shot | +1.87 pp paired Macro-F1 (accuracy 0.200 → 0.210) | Below majority baseline; CI crosses zero |
| Parent-budget efficiency | JS higher OOD Macro-F1 across all 4 budgets | Supplementary study on the V9 split |

Detailed methodology and historical seven-system benchmark records (including the archived `InformedXRD` and `RRUFF-1036` protocols) live in [RESULTS.md](xrd_robustness/reports/RESULTS.md) and [docs/README.md](docs/README.md).

## Repository layout

- `deployments/PiezoAI_v1.1.0/` — Standalone PySide6 GUI, CLI, ONNX export/parity checker, portable packager, and [deployment guide](deployments/PiezoAI_v1.1.0/README_DEPLOY.md)
- `xrd_robustness/` — Cu Kα PXRD simulator, training/evaluation code, and Phase 1 reports ([README](xrd_robustness/README.md))
- `docs/` — Documentation index ([docs/README.md](docs/README.md)), frozen state summary ([CURRENT_STATE.md](docs/CURRENT_STATE.md)), [data & reproducibility policy](docs/DATA_AND_REPRODUCIBILITY.md), [project history](docs/PROJECT_HISTORY.md), and archived design notes (`docs/archive/`)
- `scripts/` & `tests/` — Offline unit tests, documentation checks, and public-report preflight checks
- `archive/` — Earlier exploratory modules preserved for provenance ([archive/README.md](archive/README.md))

## Local use & verification

In a local checkout with the private model files and Python environment configured (on Windows, replace `python` with `.venvs/xrd_test/Scripts/python.exe`):

```bash
# Launch the desktop GUI (Windows) or verify the local CLI bundle
deployments/PiezoAI_v1.1.0/Launch_PiezoAI_GUI.bat
python deployments/PiezoAI_v1.1.0/piezoai_cli.py --verify-only

# Run repository consistency checks and offline test suite
python scripts/sync_docs.py --check
python scripts/check_docs_consistency.py --root .
python scripts/check_public_report_preflight.py --ref HEAD
python -m pytest -q tests/ xrd_robustness/tests/ -m "not data_bound"
```

A public clone intentionally omits private model weights and the offline Windows portable ZIP; the first three checks and non-weight tests run without them.

[License](LICENSE) · [Citation](CITATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
