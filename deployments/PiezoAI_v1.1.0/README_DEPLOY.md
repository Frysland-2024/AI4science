# PiezoAI v1.1.0 Deployment Guide

**PiezoAI v1.1.0** is the official standalone desktop and command-line release for **ABO₃ perovskite piezoelectric/ferroelectric PXRD 5-crystal-system recognition** (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) under Cu Kα radiation.

## What's New in v1.1.0
- **Unified ABO₃ Domain-Adapted Backbone**: Replaces the frozen general-purpose `GEN4 V3.1` encoder with a domain-adapted ResNet18 backbone fine-tuned on multi-regime Voigt ABO₃ simulations (clean, high-noise/broadening, and uniform spacing shifts + reflection intensity noise).
- **Native 5-Crystal-System Recognition (M/O/T/R/C)**: Adds monoclinic ABO₃ perovskite recognition without splitting 4-class and 5-class modes. Monoclinic support is verified on synthetic profiles; cross-family real monoclinic validation is not established (see [acceptance](ACCEPTANCE.md)).
- **Five-class entropy review** — The default threshold `H > 0.850` prompts manual review. Low entropy cannot exclude phase coexistence or an unsupported structure.
- **Zero-Install Portable Distribution**: Runs offline via CPU ONNX Runtime (~31.5 MB backbone + 100 KB linear head) with zero PyTorch dependency required for end users.

## Quick Start

### 1. Native Desktop GUI (Recommended for Lab Use)
- **In-repo**: Double-click `Launch_PiezoAI_GUI.bat` or run:
  ```powershell
  python deployments/PiezoAI_v1.1.0/piezoai_gui.py
  ```
- **Portable Bundle**: Use the approved local ZIP. The public checkout excludes model weights. Extract `PiezoAI_v1.1.0_portable.zip` and double-click `PiezoAI.bat`.
- Drag and drop `.rasx`, `.raw` (Rigaku FI / Bruker RAW1.01), `.ras`, `.csv`, `.txt`, `.xy`, `.xye`, or `.dat` files or folders directly into the window.

### 2. Command-Line Batch Inference (CLI)
```powershell
# For an extracted ZIP use PiezoAI_CLI.bat --verify-only from the bundle folder.
# For the local checkout with private model files
python deployments/PiezoAI_v1.1.0/piezoai_cli.py --verify-only

# Batch classify a folder and export CSV, JSON, and XLSX
$inputDir = 'path-to-your-spectra-folder' # replace with your actual folder
python deployments/PiezoAI_v1.1.0/piezoai_cli.py "$inputDir" -r --csv results.csv --json results.json --xlsx results.xlsx
```

### 3. Verify the frozen ONNX model and build the portable package (maintainers)
```powershell
python deployments/PiezoAI_v1.1.0/export_onnx.py --verify-only
python deployments/PiezoAI_v1.1.0/build_portable.py
```

## Model Scope & Operational Guidance
- **Target Domain**: Cu Kα powder XRD of ABO₃ perovskite ceramics covering `10°–80°` (minimum observed coverage `>= 85.7%` recommended; partial scans are flagged automatically).
- **Weak distortions** — The model can miss weak monoclinic splitting. Check the measured profile and instrument calibration before interpreting near-symmetric cases.
- **Review Policy**: Output scores are uncalibrated relative match scores, not strict Bayesian probabilities. The formal manual-review alert is `H > 0.850`. Low-margin or limited-coverage cautions are separate indicators, not additional formal review triggers. Inspect flagged or ambiguous spectra in the `{111}` / `{200}` zoom windows and confirm against appropriate reference cards or Rietveld refinement.
