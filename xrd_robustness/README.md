# xrd_robustness — Physics-Guided PXRD Simulation & Consistency Training

This package contains the core Cu Kα powder X-ray diffraction (PXRD) simulation, same-parent consistency training, and real-domain benchmark evaluation code that forms the foundation of the AI4Science PXRD project—from the initial 14,060-parent seven-crystal-system study through the 154,975-structure multi-task backbone used to build [PiezoAI v1.1.0](../deployments/PiezoAI_v1.1.0/README_DEPLOY.md).

## Core experiment: same-parent consistency supervision

Two training objectives are compared under matched data exposure on the 14,060-parent seven-system benchmark:

- **Dynamic ERM:** two independently perturbed simulated views from the same parent crystal structure, trained with cross-entropy label supervision only.
- **Dynamic JS:** the same two views and labels, plus Jensen–Shannon consistency between their predictive distributions (`lambda_js = 60`).

The backbone is ResNet-18-GN.

~~~text
simulator-retained parent identity
            ↓
measurement-equivalent views
            ↓
relationship supervision
            ↓
prediction consistency
~~~

## Frozen seven-system results

| Evaluation | Dynamic ERM | Dynamic JS | Change |
|---|---:|---:|---:|
| Simulated Test OOD Macro-F1 | 0.65074 ± 0.00721 | 0.70534 ± 0.00977 | +0.05460 |
| Simulated Test OOD Accuracy | 0.65078 ± 0.00780 | 0.70524 ± 0.00856 | +0.05445 |
| RRUFF-301 K=1 Macro-F1 | 0.2847 ± 0.0269 | 0.3280 ± 0.0329 | +0.0433 |
| RRUFF-301 K=2 Macro-F1 | 0.3026 ± 0.0407 | 0.3486 ± 0.0335 | +0.0460 |
| RRUFF-301 K=5 Macro-F1 | 0.3555 ± 0.0302 | 0.4099 ± 0.0271 | +0.0545 |
| CNRS-318 zero-shot seed-level Macro-F1 | 0.18837 ± 0.02634 | 0.20708 ± 0.02134 | +0.01871 ± 0.00675 |

See [reports/RESULTS.md](reports/RESULTS.md) for definitions, uncertainty, and additional metrics.

Public result artifacts:

- [reports/validation_results.json](reports/validation_results.json)
- [reports/simulated_test_results.json](reports/simulated_test_results.json)
- [reports/rruff301_fewshot_results.json](reports/rruff301_fewshot_results.json)
- [Training-set size study](reports/PARENT_BUDGET_EFFICIENCY.md) and [paired results](reports/parent_budget_efficiency/paired_deltas.csv)
- [Calibration analysis of frozen models](reports/CALIBRATION_ANALYSIS.md)

[MANUSCRIPT.md](MANUSCRIPT.md) preserves the historical seven-system outline. See the [evidence index](../docs/CURRENT_STATE.md#evidence-by-question) for the scope of each study and how the subsequent 154,975-structure multi-task backbone (`src/xrd_robustness/gen4/`) connects to PiezoAI v1.1.0.

## Install

~~~bash
python -m pip install -e ".[test]"
python -m pytest -q -m "not data_bound"
~~~

Optional scientific and plotting dependencies:

~~~bash
python -m pip install -e ".[science,figures,test]"
~~~

## Main code

| Path | Purpose |
|---|---|
| `src/xrd_robustness/models/ml4pxrd_resnet1d.py` | ResNet-18-GN 1D diffraction backbone |
| `src/xrd_robustness/training/objectives.py` | Dynamic ERM and Dynamic JS consistency objectives |
| `src/xrd_robustness/simulator.py` | Cu Kα PXRD measurement perturbation simulator |
| `src/xrd_robustness/online_views.py` | Paired simulated views from one parent structure |
| `src/xrd_robustness/training/runner.py` | Training CLI entry point (`xrd-train`) |
| `src/xrd_robustness/gen3/` & `src/xrd_robustness/gen4/` | GPU/CPU Voigt/FCJ forward physics & multi-task ResNet/ConvNeXt backbones (directory names kept for frozen checkpoint compatibility) |
| `scripts/run_simulated_test.py` | Simulated final evaluation |
| `scripts/run_cnrs318_zero_shot.py` | CNRS-318 zero-shot evaluation |
| `scripts/build_cnrs318_audit_artifact.py` | CNRS-318 zero-shot audit artifact builder |

CLI entry point after installation:

~~~bash
xrd-train --help
~~~

## Evidence and reproducibility

- [../docs/CURRENT_STATE.md](../docs/CURRENT_STATE.md)
- [../docs/DATA_AND_REPRODUCIBILITY.md](../docs/DATA_AND_REPRODUCIBILITY.md)
- [../docs/archive/README.md](../docs/archive/README.md)

Raw datasets, checkpoints, generated spectra, and bulky intermediate outputs are intentionally not tracked.
