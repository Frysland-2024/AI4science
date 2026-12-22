# PiezoAI v1.1.0 Deployment Guide

**PiezoAI v1.1.0** is an offline desktop and command-line tool for five-crystal-system screening (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) of **ABO₃ perovskite piezoelectric and ferroelectric ceramics** from Cu Kα powder XRD scans.

## Highlights
- **ABO₃-adapted model:** Fine-tunes the 154,975-structure Cu Kα ResNet-18 on Voigt-profile ABO₃ simulations covering clean patterns, high noise/broadening, peak shifts, and intensity variations.
- **Unified five-system classifier:** Classifies `Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, and `Cubic` ceramics in a single mode. Monoclinic accuracy is verified on simulated patterns; real-sample monoclinic validation is not yet established (see [ACCEPTANCE.md](ACCEPTANCE.md)).
- **Offline CPU inference:** Runs via ONNX Runtime (~31.5 MB model + 100 KB classifier head) with no PyTorch or internet connection required for end users.
- **Manual-review flagging:** Flags ambiguous scans when five-class Shannon entropy exceeds `H > 0.850`, and provides interactive `{111}` / `{200}` peak-splitting zoom for inspection.

## Quick Start

> Note: Git source clones do not include binary model weights or laboratory scans. Download the pre-packaged Windows bundle (`PiezoAI_v1.1.0_portable.zip`, including CPU ONNX Runtime and inference weights) from the [PiezoAI v1.1.0 Release](https://github.com/Frysland-2024/AI4science/releases/tag/piezoai-v1.1.0), or place the model files under `deployments/PiezoAI_v1.1.0/models/` in a local checkout.

### Desktop GUI (recommended for lab use)
- **From a local checkout:** Double-click `Launch_PiezoAI_GUI.bat` or run:
  ```powershell
  python deployments/PiezoAI_v1.1.0/piezoai_gui.py
  ```
- **From a portable bundle:** Extract `PiezoAI_v1.1.0_portable.zip` and double-click `PiezoAI.bat`. To test the workflow immediately, open or drag `examples/BaTiO3_Tetragonal_Synthetic.xy` (a synthetic Cu Kα tetragonal BaTiO₃ demo pattern; see `examples/README.txt`).
- Drag and drop `.rasx`, `.raw` (Rigaku FI / Bruker RAW1.01), `.ras`, `.csv`, `.txt`, `.xy`, `.xye`, or `.dat` files or folders directly into the window.

### Command-line batch processing (CLI)
```powershell
# Verify model files (or run PiezoAI_CLI.bat --verify-only inside a portable bundle)
python deployments/PiezoAI_v1.1.0/piezoai_cli.py --verify-only

# Classify a folder recursively and export CSV, JSON, and XLSX
$inputDir = 'path-to-your-spectra-folder' # replace with your folder path
python deployments/PiezoAI_v1.1.0/piezoai_cli.py "$inputDir" -r --csv results.csv --json results.json --xlsx results.xlsx
```

## Scope & limitations
- **Intended input:** Cu Kα powder XRD of ABO₃ perovskite ceramics over `10°–80°` (at least `85.7%` angular coverage recommended; partial scans are flagged automatically).
- **Relative scores, not probabilities:** Output values are relative class scores rather than calibrated probabilities. The main manual-review trigger is `H > 0.850` (low-margin and partial-coverage warnings are separate cautions).
- **What low entropy cannot guarantee:** Low entropy does not rule out phase coexistence, secondary impurities, or non-perovskite structures. Weak monoclinic splitting can also be missed; confirm borderline cases in the `{111}` / `{200}` zoom view, with reference cards, or by Rietveld refinement.

## Maintainer utilities (ONNX verification & packaging)
```powershell
python deployments/PiezoAI_v1.1.0/export_onnx.py --verify-only
python deployments/PiezoAI_v1.1.0/build_portable.py
```
