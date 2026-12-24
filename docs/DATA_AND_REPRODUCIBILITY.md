# Data and Reproducibility

This repository publishes the source code, frozen experiment configurations, compact manifests, scientific result summaries, and offline unit tests without redistributing external datasets, trained model weights, or private laboratory scans.

## What is tracked publicly

- Core simulation, training, and evaluation code (`xrd_robustness/`)
- PiezoAI v1.2.0 desktop GUI, CLI, physical descriptors, and ONNX utilities (`deployments/PiezoAI_v1.2.0/`)
- Offline public demonstration script (`examples/public_piezoai_demo.py`)
- Frozen experiment configurations (`xrd_robustness/configs/`) and compact split/evaluation manifests (`xrd_robustness/manifests/`)
- Scientific result reports and machine-readable summaries:
  - [`xrd_robustness/reports/RESULTS.md`](../xrd_robustness/reports/RESULTS.md)
  - [`xrd_robustness/reports/CNRS_318.md`](../xrd_robustness/reports/CNRS_318.md)
  - [`xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md`](../xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md)
  - [`xrd_robustness/reports/CALIBRATION_ANALYSIS.md`](../xrd_robustness/reports/CALIBRATION_ANALYSIS.md)
  - [`deployments/PiezoAI_v1.2.0/ACCEPTANCE.md`](../deployments/PiezoAI_v1.2.0/ACCEPTANCE.md)

## What is intentionally kept local

- Materials Project crystal structure dumps, raw RRUFF spectra, and raw opXRD/CNRS source archives (externally sourced; obtain from original providers under their licenses)
- Private laboratory ferroelectric ceramic scans and private structure inventories
- Trained PyTorch training checkpoints, spectrum caches, and intermediate build artifacts (the packaged Windows portable bundle `PiezoAI_v1.2.0_portable.zip` with CPU ONNX inference weights is published separately as a GitHub Release attachment rather than in Git history)

## Materials Project structures

Structure acquisition uses `xrd_robustness/scripts/acquire_mp_structures.py` and reads an API key from the environment (`MP_API_KEY` or `PMG_MAPI_KEY`). Never commit API keys.

## Experimental datasets

- **RRUFF-301 (few-shot adaptation):** Real mineral PXRD patterns used to test label-efficient adaptation (`K = 1, 2, 5` labels/class). Raw spectra must be obtained directly from RRUFF.
- **CNRS-318 (zero-shot evaluation):** Independent experimental Cu Kα scans derived from opXRD/COD. Labels are reconstructed from deposited crystal structures rather than manually verified spectrum by spectrum; see [`CNRS_318.md`](../xrd_robustness/reports/CNRS_318.md) for dataset composition and limitations.
- **ABO₃ laboratory ceramics (PiezoAI v1.2.0):** Private measured spectra remain strictly local. Public verification uses the offline synthetic demo (`examples/public_piezoai_demo.py`) and the public Zenodo tetragonal BaTiO₃ check reported in [`ACCEPTANCE.md`](../deployments/PiezoAI_v1.2.0/ACCEPTANCE.md).

## Running offline verification

```bash
# Public PiezoAI preprocessing & entropy-review demo (synthetic Cu K-alpha curves)
python examples/public_piezoai_demo.py --no-plot

# PiezoAI offline unit and synthetic ONNX tests
python -m pytest -q tests/test_piezoai_app_utils.py tests/test_piezoai_predictor_cli.py tests/test_public_demo.py

# xrd_robustness offline tests (excludes local data-bound tests)
cd xrd_robustness
python -m pip install -e ".[test]"
python -m pytest -q -m "not data_bound"
```

Tests marked `data_bound` require ignored local datasets and are skipped in public CI. Full end-to-end training reruns additionally require downloading the external structure/spectrum datasets and running on GPU with the tracked configurations and seeds.
