# PiezoAI v1.1.0 Deployment Guide

**PiezoAI v1.1.0** is the official standalone desktop and command-line release for **ABO₃ perovskite piezoelectric/ferroelectric PXRD 5-crystal-system recognition** (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) under Cu Kα radiation.

## What's New in v1.1.0
- **Unified ABO₃ Domain-Adapted Backbone**: Replaces the frozen general-purpose `GEN4 V3.1` encoder with a domain-adapted ResNet18 backbone fine-tuned on multi-regime Voigt ABO₃ simulations (clean, high-noise/broadening, and anisotropic strain + preferred orientation).
- **Native 5-Crystal-System Recognition (M/O/T/R/C)**: Adds verified monoclinic ABO₃ perovskite support (`PZT`, `PMN-PT`, `PZN-PT`, `KNN`, `BaTiO₃`, `NaNbO₃`, `PbZrO₃`, etc.) without splitting 4-class and 5-class modes.
- **Calibrated 5-Class Entropy Review**: Uses a 19-group OOF LOGO calibrated Shannon entropy threshold (`H > 0.850`, 5.26% OOF Cat I FPR, 100% OOF error capture) for phase-coexistence (MPB/PPT) and out-of-scope screening.
- **Zero-Install Portable Distribution**: Runs offline via CPU ONNX Runtime (~31.5 MB backbone + 100 KB linear head) with zero PyTorch dependency required for end users.

## Quick Start

### 1. Native Desktop GUI (Recommended for Lab Use)
- **In-repo**: Double-click `Launch_PiezoAI_GUI.bat` or run:
  ```powershell
  python deployments/PiezoAI_v1.1.0/piezoai_gui.py
  ```
- **Portable Bundle**: Extract `PiezoAI_v1.1.0_portable.zip` and double-click `PiezoAI.bat`.
- Drag and drop `.rasx`, `.raw` (Rigaku FI / Bruker RAW1.01), `.ras`, `.csv`, `.txt`, `.xy`, `.xye`, or `.dat` files or folders directly into the window.

### 2. Command-Line Batch Inference (CLI)
```powershell
# Verify bundle integrity & SHA-256 checksums
python deployments/PiezoAI_v1.1.0/piezoai_cli.py --verify-only

# Batch classify a folder and export CSV, JSON, and XLSX
python deployments/PiezoAI_v1.1.0/piezoai_cli.py <input_dir> -r --csv results.csv --json results.json --xlsx results.xlsx
```

### 3. Rebuilding ONNX & Portable Package (Maintainers)
```powershell
python deployments/PiezoAI_v1.1.0/export_onnx.py
python deployments/PiezoAI_v1.1.0/build_portable.py
```

## Model Scope & Operational Guidance
- **Target Domain**: Cu Kα powder XRD of ABO₃ perovskite ceramics covering `10°–80°` (minimum observed coverage `>= 85.7%` recommended; partial scans are flagged automatically).
- **Physical Resolution Boundary**: Ultra-weak monoclinic distortions (`|β - 90°| < 0.1°`) fall below conventional laboratory Cu Kα instrumental resolution and naturally behave as pseudosymmetric orthorhombic/tetragonal patterns.
- **Review Policy**: Output scores are uncalibrated relative match scores, not strict Bayesian probabilities. Samples flagged with `H > 0.850` or low margin should be inspected in the `{111}` / `{200}` zoom windows and confirmed against PDF cards or Rietveld refinement.
