# PiezoAI v1.1.0 Acceptance & Scientific Record

**Release Status**: Official Local Lab Release (`deployed_official_release`)
**Model Artifact**: `PiezoAI-v1.1.0` (promoted from verified release candidate `PiezoAI-ABO3-FT5-v1.2-rc1`)
**Supported Crystal Systems (5)**: `Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`
**Review Policy**: Calibrated 5-class Shannon entropy (`H > 0.850`, 19-group OOF LOGO 95th percentile; OOF Cat I FPR 5.26%, OOF error capture 3/3 = 100%)

## 1. Unified R&D Progression & Authoritative Metrics

All evaluations below use identical real-world lab datasets (133 Category I single-phase ABO₃ spectra under strict 19-group lineage LOGO, 23 Category II complex/MPB/PPT/impurity spectra, and 19 public Zenodo `18233071` tetragonal BaTiO₃ spectra) and untouched 5-class blind Voigt test suites (seed `20261288`, `n=1,424` per suite, zero structure overlap with training/calibration).

| Model Stage | Classes | Real Cat I (19-grp LOGO, n=133) | Cat I 4c Macro-F1 | Real Cat II (n=23) | Zenodo BaTiO₃ (n=19) | Blind5-Main 5c Macro | Blind5-Main 4c O/T/R/C | Blind5-Main Mono Recall / F1 | Blind5-Stress 5c Macro | Blind5-StrainTex 5c Macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PiezoAI v1.0.0` (frozen GEN4 V3.1) | 4 | 129/133 (96.99%) | 0.9440 | 17/23 | 18/19 | 38.22% | 47.77% | 0.00% / 0.0000 | — | — |
| Dot Flat Candidate (frozen GEN4 + flat head) | 4 | 127/133 (95.49%) | 0.9491 | 15/23 | 19/19 | — | 83.2%* | — | — | — |
| `PiezoAI-ABO3-FT-v1.1-rc1` (4c FT) | 4 | 129/133 (96.99%) | 0.9725 | 17/23 | 19/19 | 78.56% | 98.20% | 0.00% / 0.0000 | 88.23% (4c) | — |
| **`PiezoAI v1.1.0` (Official 5c FT)** | **5** | **130/133 (97.74%)** | **0.9902** | **16/23** | **19/19** | **96.67%** | **97.92%** | **91.67% / 0.9565** | **88.70%** | **83.24%** |

*\*Dot Flat Candidate was evaluated on the 4-class Blind4-Main suite (`83.2%`, Blind4-Stress `75.8%`).*

## 2. Detailed Real-Lab & Blind-Suite Breakdown (`PiezoAI v1.1.0`)

- **Real Category I (19-group LOGO, n=133)**:
  - Overall accuracy: **`130/133` (`97.74%`)**, 4-class Macro-F1: **`0.9902`**
  - Per-class recall: Orthorhombic `30/30` (100%), Tetragonal `61/63` (96.83%; 2 predicted Monoclinic), Trigonal `32/33` (96.97%; 1 predicted Tetragonal), Cubic `7/7` (100%)
  - False-Monoclinic Absorption Rate on non-monoclinic Cat I: **`2/133` (`1.50%`)**
- **Real Category II (strict lineage-held-out, n=23)**: **`16/23`** (`69.57%`; 1 Monoclinic prediction; 2 samples in Cat II contain non-perovskite monoclinic impurity phases).
- **Public External Real Validation (Zenodo `18233071`, n=19 tetragonal BaTiO₃)**: **`19/19` (`100.0%`, `M=0`)**.
- **Blind5-Main-Voigt (`n=1,424`, seed `20261288`)**:
  - 5-class Macro Acc **`96.67%`**, 4-class O/T/R/C **`97.92%`**
  - Monoclinic Recall **`91.67%`**, Precision **`100.0%`**, F1 **`0.9565`**
  - Weak-Monoclinic MPB subset (`|β - 90°| <= 0.5°`, `n=128`): **`87.50%`** (11/12 monoclinic parent structures at 100%)
- **Blind5-Stress-Voigt (`n=1,424`)**: 5-class Macro **`88.70%`**, 4-class **`86.79%`**, Monoclinic Recall **`96.35%`**, Precision **`82.22%`**, F1 **`0.8873`**.
- **Blind5-StrainTexture-Voigt (`n=1,424`)**: 5-class Macro **`83.24%`**, 4-class **`83.87%`**, Monoclinic Recall **`80.73%`**, F1 **`0.8031`**.
- **Physical Resolution Boundary Probe**: Unseen KNN `Pm` (`β = 89.914°`, `|β - 90°| = 0.086°`) yields `0/20` monoclinic (`20/20` orthorhombic), confirming the expected Cu Kα resolution limit below `0.1°` shear.

## 3. Software & Parity Verification

- **ONNX vs. PyTorch Numerical Parity** (`export_onnx.py`):
  - `logits_5` max abs error: `3.11e-6` (threshold `< 1e-5`)
  - `scores_5` max abs error: `8.82e-7` (threshold `< 1e-5`)
  - `h5_entropy` max abs error: `1.72e-6` (threshold `< 1e-5`)
  - `features_3584` max abs error: `2.17e-5` (threshold `< 5e-5`)
  - Backbone ONNX size: `33,042,272` bytes (`31.51 MB`); 5-class head size: `102,869` bytes (`100.5 KB`).
- **Retired Candidates**: `PiezoAI v1.0.0`, Dot Flat candidate, `PiezoAI-ABO3-FT-v1.1-rc1`, and staging `PiezoAI-ABO3-FT5-v1.2-rc1` are formally retired and superseded by `PiezoAI v1.1.0`.
