# AI4Science — Physics-Guided PXRD Classification & PiezoAI

Built jointly by [@Frysland-2024](https://github.com/Frysland-2024) and [@CUIFA01](https://github.com/CUIFA01).

We built this repository around a practical materials-characterization question: how far can physics-guided powder X-ray diffraction (PXRD) simulation and consistency training take crystal-system identification from synthetic benchmarks into real laboratory ferroelectric ceramics?

This research cycle wrapped up in December 2026. The codebase, frozen evaluation records, and **PiezoAI v1.1.0** desktop/CLI software remain here in maintenance mode for reference and reproducibility, alongside our companion [pxrd-analysis-skill](https://github.com/Frysland-2024/pxrd-analysis-skill).

![Project Overview](docs/assets/project_overview.svg)

## Research progression

The repository follows one continuous line of work from methodological foundations to a deployed laboratory tool:

1. **Physics-guided simulation & same-parent consistency (`xrd_robustness/`):** We built a Cu Kα PXRD perturbation simulator and tested whether pairing two independently perturbed patterns from the same parent crystal (**Dynamic JS** consistency vs. matched **Dynamic ERM**) improves robustness on a 14,060-parent seven-crystal-system benchmark.
2. **Large-library scaling & real-domain diagnosis (`xrd_robustness/`):** Scaling to 154,975 structures and auditing real-world benchmarks (`InformedXRD`, `RRUFF-1036`, local `CNRS-461`) exposed clear sim-to-real transfer limits for universal seven-system recognition. We terminated the universal campaign and froze a multi-task Cu Kα ResNet-18 backbone trained on the 154,975-structure library.
3. **ABO₃ domain adaptation & PiezoAI v1.1.0 (`deployments/PiezoAI_v1.1.0/`):** Narrowing to ferroelectric/piezoelectric ABO₃ perovskite ceramics, we fine-tuned that frozen 154,975-structure ResNet-18 backbone on multi-regime Voigt ABO₃ simulations using same-parent consistency and weight anchoring (zero measured-label access during encoder adaptation), then fitted a five-crystal-system linear head (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) paired with a five-class Shannon-entropy manual-review threshold (`H > 0.850`).

*Technical lineage note:* PiezoAI v1.1.0 carries forward the simulation and same-parent consistency methodology from the 14,060-parent study, while directly fine-tuning the frozen 154,975-structure multi-task ResNet-18 backbone rather than the earlier seven-system checkpoint.

## 1. PiezoAI v1.1.0 (ABO₃ Perovskite 5-Crystal-System Software)

Our standalone laboratory tool (`deployments/PiezoAI_v1.1.0/`) runs offline via PySide6 desktop GUI and CLI backed by CPU ONNX Runtime (with verified PyTorch parity). It parses `.rasx`, `.raw`, `.ras`, and two-column text scans directly, provides interactive `{111}/{200}` peak-splitting zoom, exports batch `CSV`/`JSON`/`XLSX` tables, and flags ambiguous scans for manual review using five-class Shannon entropy (`H > 0.850`; output scores are uncalibrated relative match scores, not statistically calibrated probabilities).

![PiezoAI v1.1.0 desktop GUI running on synthetic Cu K-alpha ABO3 demo spectra](docs/assets/piezoai_gui_demo.png)
*PiezoAI v1.1.0 desktop GUI displaying synthetic Cu Kα ABO₃ demonstration spectra (no laboratory measurements shown).*

| Evaluation set | Result | Notes & limits |
|---|---|---|
| Real lab Category I (19-group LOGO, n = 133) | **130/133 (97.74%)**, 4-class Macro-F1 **0.9902** | Dominant crystal system; no real monoclinic positives in this cohort |
| Real lab Category II (complex / boundary, n = 23) | **16/23** working-reference hits | Informed release selection; treat flagged cases for manual inspection |
| Public tetragonal BaTiO₃ check (Zenodo, n = 19) | **19/19** | Public sanity check that informed release selection |
| Blind5-Main simulated suite (5 classes) | **96.67%** mean recall | New simulated renders from the training structure pool (91.67% monoclinic recall) |

For full stress tests, per-class breakdowns, and evidence boundaries, see [ACCEPTANCE.md](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md). Raw laboratory spectra, private structure inventories, model weights, and portable binaries are kept strictly local.

## 2. Physics-Guided Simulation & Same-Parent Consistency

In the foundational seven-crystal-system study (`xrd_robustness/`), we evaluated whether simulator-retained parent identity (**Dynamic JS** vs. matched two-view **Dynamic ERM**) improves robustness under measurement perturbations:

| Study | Outcome | Scope |
|---|---|---|
| Simulated OOD (14,060 parents, 5 seeds) | Macro-F1 **0.7053** vs. **0.6507** (**+5.46 pp**) | Synthetic out-of-distribution benchmark |
| RRUFF-301 few-shot adaptation | **+4.33 / +4.60 / +5.45 pp** Macro-F1 (K = 1 / 2 / 5) | Few-shot adaptation, not zero-shot |
| CNRS-318 zero-shot | +1.87 pp paired Macro-F1 (accuracy 0.200 → 0.210) | Below majority baseline; CI crosses zero |
| Parent-budget efficiency | JS higher OOD Macro-F1 across all 4 budgets | Supplementary study on the 14,060-parent split |

![Simulated Test Paired OOD Macro-F1 comparison between Dynamic ERM and Dynamic JS](xrd_robustness/figures/figure_3_simulated_test_paired_ood.png)

Detailed methodology, calibration analysis, and historical seven-system benchmark records (including the archived `InformedXRD` and `RRUFF-1036` protocols) live in [RESULTS.md](xrd_robustness/reports/RESULTS.md) and [docs/README.md](docs/README.md).

## Public runnable example (no private weights required)

A public clone intentionally omits private model weights and laboratory scans. You can still test the `piezoai_utils` parsing, `[10°, 80°]` grid resampling, `{111}/{200}` inspection, and entropy review logic offline using synthetic Cu Kα profiles and an explicitly labeled synthetic test double:

```bash
python examples/public_piezoai_demo.py --plot-out demo_spectra.png
```

## Repository layout

- `deployments/PiezoAI_v1.1.0/` — Standalone PySide6 GUI, CLI, ONNX export/parity checker, portable packager, and [deployment guide](deployments/PiezoAI_v1.1.0/README_DEPLOY.md)
- `xrd_robustness/` — Cu Kα PXRD simulator, same-parent consistency training, real-domain evaluation adapters, and frozen reports ([README](xrd_robustness/README.md))
- `examples/` — Offline public demonstration using synthetic Cu Kα profiles (`public_piezoai_demo.py`)
- `docs/` — Documentation index ([docs/README.md](docs/README.md)), unified current state ([CURRENT_STATE.md](docs/CURRENT_STATE.md)), [data & reproducibility policy](docs/DATA_AND_REPRODUCIBILITY.md), [project history](docs/PROJECT_HISTORY.md), and archived notes ([docs/archive/README.md](docs/archive/README.md))
- `scripts/` & `tests/` — Offline unit tests, documentation checks, and public-report preflight checks
- `archive/` — Earlier exploratory modules preserved for provenance ([archive/README.md](archive/README.md))

## Verification & testing

```bash
# Run offline unit tests, public demo, and repository consistency checks
python scripts/sync_docs.py --check
python scripts/check_docs_consistency.py --root .
python scripts/check_public_report_preflight.py --ref HEAD
python examples/public_piezoai_demo.py --no-plot
python -m pytest -q tests/ xrd_robustness/tests/ -m "not data_bound"
```

In a local checkout with private model weights configured (on Windows, substitute `.venvs/xrd_test/Scripts/python.exe` for `python`), you can also launch the desktop GUI (`deployments/PiezoAI_v1.1.0/Launch_PiezoAI_GUI.bat`) or verify local model integrity (`python deployments/PiezoAI_v1.1.0/piezoai_cli.py --verify-only`).

[License](LICENSE) · [Citation](CITATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
