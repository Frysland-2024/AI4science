# xrd_robustness — Physics-Guided PXRD Simulation & Paired-Pattern Training

This package contains the Cu Kα powder X-ray diffraction (PXRD) simulator, paired-pattern consistency training code, and evaluation scripts behind the AI4Science PXRD study—from the 14,060-crystal seven-system benchmark to the 154,975-structure ResNet-18 later adapted into [PiezoAI v1.1.0](../deployments/PiezoAI_v1.1.0/README_DEPLOY.md).

## Core experiment

On the 14,060-crystal seven-system benchmark, we compare two training objectives under identical simulated data exposure using a 1D ResNet-18-GN network:

- **Dynamic ERM:** two independently perturbed Cu Kα patterns from the same crystal, trained with cross-entropy loss only.
- **Dynamic JS:** the same two patterns and labels, plus a Jensen–Shannon consistency term (`lambda_js = 60`) encouraging both views of the same crystal to produce similar predictions.

## Main seven-system results

| Evaluation | Dynamic ERM | Dynamic JS | Change |
|---|---:|---:|---:|
| Simulated Test OOD Macro-F1 | 0.65074 ± 0.00721 | 0.70534 ± 0.00977 | +0.05460 |
| Simulated Test OOD Accuracy | 0.65078 ± 0.00780 | 0.70524 ± 0.00856 | +0.05445 |
| RRUFF-301 K=1 Macro-F1 | 0.2847 ± 0.0269 | 0.3280 ± 0.0329 | +0.0433 |
| RRUFF-301 K=2 Macro-F1 | 0.3026 ± 0.0407 | 0.3486 ± 0.0335 | +0.0460 |
| RRUFF-301 K=5 Macro-F1 | 0.3555 ± 0.0302 | 0.4099 ± 0.0271 | +0.0545 |
| CNRS-318 zero-shot seed-level Macro-F1 | 0.18837 ± 0.02634 | 0.20708 ± 0.02134 | +0.01871 ± 0.00675 |

## Reports and machine-readable results

- [Main Results Summary](reports/RESULTS.md) — Validation, simulated OOD, RRUFF-301 few-shot, and CNRS-318 overview
- [CNRS-318 Zero-Shot Analysis](reports/CNRS_318.md) — Dataset composition, zero-shot protocol, per-class metrics, and negative-result limitations
- [Parent-Structure Sample Efficiency](reports/PARENT_BUDGET_EFFICIENCY.md) — Training-set scaling study across 984 to 9,842 parent crystals ([paired deltas](reports/parent_budget_efficiency/paired_deltas.csv))
- [Probability Calibration Analysis](reports/CALIBRATION_ANALYSIS.md) — Reliability metrics (ECE, NLL, Brier) on simulated OOD and CNRS-318
- Machine-readable JSON summaries: [validation_results.json](reports/validation_results.json), [simulated_test_results.json](reports/simulated_test_results.json), and [rruff301_fewshot_results.json](reports/rruff301_fewshot_results.json)

## Installation & tests

```bash
python -m pip install -e ".[test]"
python -m pytest -q -m "not data_bound"
```

Optional scientific and plotting dependencies:

```bash
python -m pip install -e ".[science,figures,test]"
```

CLI help after installation:

```bash
xrd-train --help
```

## Key modules

| Path | Role |
|---|---|
| `src/xrd_robustness/simulator.py` | Cu Kα PXRD perturbation simulator |
| `src/xrd_robustness/online_views.py` | Paired simulated views from one crystal structure |
| `src/xrd_robustness/models/ml4pxrd_resnet1d.py` | 1D ResNet-18-GN network |
| `src/xrd_robustness/training/objectives.py` | Dynamic ERM and Dynamic JS training losses |
| `src/xrd_robustness/training/runner.py` | Training CLI (`xrd-train`) |
| `src/xrd_robustness/gen3/` & `src/xrd_robustness/gen4/` | Voigt/FCJ forward physics and large-library ResNet/ConvNeXt models (original directory names kept for checkpoint compatibility) |
| `scripts/run_simulated_test.py` | Simulated OOD test script |
| `scripts/run_cnrs318_zero_shot.py` | CNRS-318 zero-shot evaluation script |
| `scripts/analyze_cnrs318_results.py` | CNRS-318 metrics and bootstrap analysis |

See [Data and Reproducibility](../docs/DATA_AND_REPRODUCIBILITY.md) for dataset provenance and offline testing scope. Raw datasets, checkpoints, and generated spectra are not tracked publicly.
