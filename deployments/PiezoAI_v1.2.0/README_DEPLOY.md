# PiezoAI v1.2.0 Deployment Guide

**PiezoAI v1.2.0** builds directly on the frozen **PiezoAI v1.1.0** five-crystal-system weights (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) for **ABO₃ perovskite piezoelectric and ferroelectric ceramics** from Cu Kα powder XRD scans, adding pure-CPU deterministic physical descriptors, explicit applicability guardrails, and unified JSON evidence export with zero heavy crystallographic dependencies.

## What's New in v1.2.0 (Additive Only, Frozen v1.1.0 Weights Unchanged)
- **Bit-for-bit frozen v1.1.0 parity:** Uses the exact same ONNX backbone (`piezoai_backbone.onnx`) and five-class linear head (`piezoai_five_class_head.npz`) as v1.1.0, preserving all published validation metrics and the `H > 0.850` Shannon-entropy review flag.
- **Quantitative `{200}_pc` physical descriptors (`piezoai_v12_modules.py`):** Computes envelope FWHM, sub-peak splitting positions, and sub-grid left/right area asymmetry in the `44.0°–46.8°` pseudocubic `{200}` window.
- **Conditional relative lattice geometry fit — LBPF (`piezoai_physics.py`):** Deterministic Cu Kα1/Kα2 pseudo-Voigt linear-basis fit anchored from `{110}` for `Tetragonal` (`P4mm`) and `Cubic` (`Pm-3m`) predictions (`a`, `c`, `c/a`, `z0`, `R_prof`), explicitly labeled as a relative geometry reference (not Rietveld/Le Bail refinement).
- **Explicit applicability guardrails (`--unconfirmed-wavelength`, `--scope`):** Refuses to guess radiation wavelength when Cu Kα is unconfirmed and bypasses ABO₃ classification assertions when a sample is marked out-of-domain (`non_perovskite`).
- **Unified evidence export (`--evidence-json`):** Exports auditable `piezoai-evidence-v1.2.0` JSON combining frozen v1.1.0 scores, physical descriptors, conditional LBPF, guardrail status, and scientific boundary statements.

## Quick Start

> Note: Git source clones do not include binary model weights or laboratory scans. Download the pre-packaged Windows bundle (`PiezoAI_v1.2.0_portable.zip`, including CPU ONNX Runtime, inference weights, and public synthetic examples) from the `piezoai-v1.2.0` GitHub Release, or place the model files under `deployments/PiezoAI_v1.2.0/models/` in a local checkout.

### Desktop GUI (recommended for lab use)
- **From a local checkout:** Double-click `Launch_PiezoAI_GUI.bat` or run:
  ```powershell
  python deployments/PiezoAI_v1.2.0/piezoai_gui.py
  ```
- **From a portable bundle:** Extract `PiezoAI_v1.2.0_portable.zip` and double-click `PiezoAI.bat`. Open or drag `examples/01_single_phase_BaTiO3_T.xy` (or `examples/02_knn_with_CuO_impurity.xy`) to test the full workflow offline.
- Supports `.rasx`, `.raw` (Rigaku FI / Bruker RAW1.01), `.ras`, `.csv`, `.txt`, `.xy`, `.xye`, and `.dat` files or folders.

### Command-line batch processing (CLI)
```powershell
# Verify frozen v1.1.0 model files (or run PiezoAI_CLI.bat --verify-only inside a portable bundle)
python deployments/PiezoAI_v1.2.0/piezoai_cli.py --verify-only

# Classify a folder recursively and export CSV, JSON, XLSX, and v1.2.0 evidence JSON
$inputDir = 'path-to-your-spectra-folder'
python deployments/PiezoAI_v1.2.0/piezoai_cli.py "$inputDir" -r --csv results.csv --json results.json --xlsx results.xlsx --evidence-json evidence.json

# Test honest guardrail blocking when wavelength is unconfirmed
python deployments/PiezoAI_v1.2.0/piezoai_cli.py scan.xy --unconfirmed-wavelength --evidence-json blocked.json
```

## Scope & Limitations
- **Intended input:** Cu Kα powder XRD of ABO₃ perovskite ceramics over `10°–80°` (at least `85.7%` angular coverage recommended; partial scans are flagged automatically).
- **Relative scores, not probabilities:** Output values are relative class scores rather than calibrated probabilities; low entropy does not rule out phase coexistence, secondary impurities, or non-perovskite structures.
- **Physical descriptors are references, not refinement:** `{200}_pc` FWHM/splitting and conditional LBPF (`a`, `c`, `c/a`) are pure-CPU deterministic reference descriptors and do not replace calibrated Rietveld or Le Bail refinement.
- **Monoclinic validation:** Monoclinic accuracy is currently verified on simulated patterns; real-sample monoclinic validation is not yet established (see [ACCEPTANCE.md](ACCEPTANCE.md)).

## Maintainer Utilities (Verification & Packaging)
```powershell
python deployments/PiezoAI_v1.2.0/verify_v120.py
python deployments/PiezoAI_v1.2.0/build_portable.py
```
