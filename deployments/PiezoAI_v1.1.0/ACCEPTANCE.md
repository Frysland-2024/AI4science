# PiezoAI v1.1.0 Acceptance & Scientific Record

**Release Status**: Official Local Lab Release (`deployed_official_release`)
**Model Artifact**: `PiezoAI-v1.1.0` (promoted from verified release candidate `PiezoAI-ABO3-FT5-v1.2-rc1`)
**Supported Crystal Systems (5)**: `Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`
**Review policy** — Flag five-class Shannon entropy `H > 0.850`. The release notes report the 95th percentile of out-of-fold (OOF) Category I entropy, 7/133 flags (5.26%), covering 3/3 errors, and 0/133 flags on the full fit. The flag fraction uses all 133 records as denominator. The OOF entropy values were unavailable for independent recalculation.

## 1. Release evidence and historical comparisons

Category I labels describe the dominant crystal system without certifying phase purity. The archived confusion matrix supports the aggregate metrics. The evaluation code fits a linear head leaving out one lineage at a time. The retained grouping rule reproduces 19 groups. Exact fold assignments and row-level predictions from the run were unavailable. The four-class F1 averages O/T/R/C with monoclinic predictions retained as errors.

Category II counts matches to a set of working targets. The code excludes the matching Category I lineage when present and otherwise uses the full Category I fit. Both Category II and the public tetragonal BaTiO₃ set informed candidate acceptance. Their counts come from saved summaries and provide limited evidence about future samples.

Blind5 uses 16 new renders per parent from the same eligible pool used during training. Main, Stress and StrainTexture use seeds `20261288`, `20261289` and `20261290`. Macro scores average class recalls. They measure sensitivity to simulated profiles with shared structures. StrainTexture applies a uniform spacing perturbation per scan and independent reflection intensity noise. Its name does not imply calibrated strain or texture.

| Model Stage | Classes | Real Cat I (19-grp LOGO, n=133) | Cat I 4c Macro-F1 | Real Cat II (n=23) | Zenodo BaTiO₃ (n=19) | Blind5-Main 5c Macro | Blind5-Main 4c O/T/R/C | Blind5-Main Mono Recall / F1 | Blind5-Stress 5c Macro | Blind5-StrainTex 5c Macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PiezoAI v1.0.0` (frozen GEN4 V3.1) | 4 | 129/133 (96.99%) | 0.9440 | 17/23 | 19/19 | 38.21% | 47.77% | 0.00% / 0.0000 | — | — |
| Dot Flat Candidate (frozen GEN4 + flat head) | 4 | 127/133 (95.49%) | 0.9491 | 15/23 | 19/19 | — | 83.2%* | — | — | — |
| `PiezoAI-ABO3-FT-v1.1-rc1` (4c FT) | 4 | 129/133 (96.99%) | 0.9725 | 17/23 | 19/19 | 78.56% | 98.20% | 0.00% / 0.0000 | — | — |
| **`PiezoAI v1.1.0` (Official 5c FT)** | **5** | **130/133 (97.74%)** | **0.9902** | **16/23** | **19/19** | **96.67%** | **97.92%** | **91.67% / 0.9565** | **88.70%** | **83.24%** |

The retired v1.0.0 and four-class fine-tuned simulation results and public checks use the same-run archived comparisons. The four-class candidate scored 88.23% on the four-class subset of Stress. The starred Dot Flat figure comes from the separate Blind4-Main suite. Historical candidate metrics without retained row records remain reported values.

## 2. Detailed Real-Lab & Blind-Suite Breakdown (`PiezoAI v1.1.0`)

- **Real Category I (19-group LOGO, n=133)**:
  - Overall accuracy: **`130/133` (`97.74%`)**, 4-class Macro-F1: **`0.9902`**
  - Per-class recall: Orthorhombic `30/30` (100%), Tetragonal `61/63` (96.83%; 2 predicted Monoclinic), Trigonal `32/33` (96.97%; 1 predicted Tetragonal), Cubic `7/7` (100%)
  - False-Monoclinic Absorption Rate on non-monoclinic Cat I: **`2/133` (`1.50%`)**
- **Real Category II (working-reference hits, n=23)**: **`16/23`** (`69.57%`; 1 Monoclinic prediction; 2 samples in Cat II contain non-perovskite monoclinic impurity phases).
- **Public release check (Zenodo `18233071`, n=19 tetragonal BaTiO₃)**: **`19/19` (`100.0%`, `M=0`)**.
- **Blind5-Main-Voigt (`n=1,424`, seed `20261288`)**:
  - 5-class mean recall **`96.67%`**, 4-class O/T/R/C **`97.92%`**
  - Monoclinic Recall **`91.67%`**, Precision **`100.0%`**, F1 **`0.9565`**
  - Weak-Monoclinic MPB subset (`|β - 90°| <= 0.5°`, `n=128`): **`87.50%`** (112/128 profiles; 7/8 weak-subset parent structures fully correct). Across all 12 monoclinic parents in Blind5-Main, 176/192 profiles were correctly classified and 11/12 parent structures had all 16 profiles correctly classified.
- **Blind5-Stress-Voigt (`n=1,424`)**: 5-class Macro **`88.70%`** (archived figure, **88.71%** from unrounded confusion-matrix recalls), 4-class **`86.79%`**, Monoclinic Recall **`96.35%`**, Precision **`82.22%`**, F1 **`0.8873`**.
- **Blind5-StrainTexture-Voigt (`n=1,424`)**: 5-class Macro **`83.24%`**, 4-class **`83.87%`**, Monoclinic Recall **`80.73%`**, F1 **`0.8031`**.
- **Weak-distortion probe** — At `|β - 90°| = 0.086°`, one KNN structure yielded 0/20 monoclinic and 20/20 orthorhombic predictions. This observation is specific to the tested model and rendering conditions. It cannot establish an instrument resolution threshold.

## 3. Software & Parity Verification

- **ONNX vs. PyTorch Numerical Parity** (`export_onnx.py`):
  - `logits_5` max abs error: `3.11e-6` (threshold `< 1e-5`)
  - `scores_5` max abs error: `8.82e-7` (threshold `< 1e-5`)
  - `h5_entropy` max abs error: `1.72e-6` (threshold `< 1e-5`)
  - `features_3584` max abs error: `2.17e-5` (threshold `< 5e-5`)
  - Backbone ONNX size: `33,042,272` bytes (`31.51 MB`); 5-class head size: `102,869` bytes (`100.5 KB`).
- **Retired Candidates**: `PiezoAI v1.0.0`, Dot Flat candidate, `PiezoAI-ABO3-FT-v1.1-rc1`, and staging `PiezoAI-ABO3-FT5-v1.2-rc1` are formally retired and superseded by `PiezoAI v1.1.0`.
