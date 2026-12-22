# CNRS-318 Zero-Shot Experimental Evaluation

## Overview & Dataset

CNRS-318 is an independent, naturally imbalanced real-domain Cu Kα PXRD benchmark containing **318 unique crystal-structure parents** derived from opXRD/COD (`manifests/cnrs318_eval_manifest.csv`). Labels are reconstructed from deposited crystal structures rather than manually verified spectrum by spectrum.

Evaluation was strictly **zero-shot**: no CNRS scan or label was used for training, adaptation, checkpoint selection, or hyperparameter tuning. All five matched training seeds (`20260711`–`20260715`) of the 14,060-structure Dynamic ERM and Dynamic JS (`lambda = 60`) models were evaluated directly on the fixed `318 × 3501` float32 input grid (`10°–80°`).

## Summary Findings (Negative Result for Unrestricted Zero-Shot Transfer)

While all five matched training seeds favored Dynamic JS over Dynamic ERM in Macro-F1 (`+1.87 pp` mean paired gain) and calibration metrics improved together, **absolute zero-shot accuracy remained low (0.200 → 0.210, below the majority-class baseline)** and the class-stratified paired-parent 95% confidence interval crossed zero (`[-0.0093, +0.0461]`). This negative result showed that general seven-system classification trained purely on simulated patterns does not transfer reliably to unrestricted real laboratory scans without domain adaptation or narrower chemical scope.

| Quantity | Value |
|---|---|
| Seed-level Macro-F1, ERM → JS (mean ± sample SD) | **0.1884 ± 0.0263 → 0.2071 ± 0.0213** |
| Mean paired Δ = Macro-F1(JS) − Macro-F1(ERM) | **+0.0187 ± 0.0068** (5/5 positive seeds) |
| Class-stratified paired-parent 95% CI | **[−0.0093, +0.0461]** (crosses zero) |
| Pooled Macro-F1 | 0.1912 → 0.2091 |
| Pooled balanced accuracy | 0.2182 → 0.2388 |
| Pooled overall accuracy | 0.2000 → 0.2101 |
| Pooled ECE ↓ | 0.6826 → 0.6124 |
| Pooled NLL ↓ | 8.3200 → 6.1186 |
| Pooled Brier score ↓ | 1.4338 → 1.3156 |

## Per-Seed Paired Macro-F1

| Seed | Dynamic ERM | Dynamic JS | Δ (JS − ERM) |
|---|---:|---:|---:|
| 20260711 | 0.2067 | 0.2212 | +0.0145 |
| 20260712 | 0.1469 | 0.1756 | +0.0286 |
| 20260713 | 0.1842 | 0.1971 | +0.0129 |
| 20260714 | 0.2149 | 0.2295 | +0.0147 |
| 20260715 | 0.1892 | 0.2120 | +0.0228 |

## Per-Class F1 (Five Seeds Pooled)

| Crystal system | Parents (n) | ERM F1 | JS F1 | ΔF1 |
|---|---:|---:|---:|---:|
| Triclinic | 21 | 0.1474 | 0.1767 | +0.0292 |
| Monoclinic | 87 | 0.2928 | 0.2801 | −0.0128 |
| Orthorhombic | 77 | 0.1123 | 0.1811 | +0.0688 |
| Tetragonal | 41 | 0.2984 | 0.2362 | −0.0623 |
| Trigonal | 33 | 0.0968 | 0.1015 | +0.0047 |
| Hexagonal | 12 | 0.1667 | 0.2500 | +0.0833 |
| Cubic | 47 | 0.2238 | 0.2383 | +0.0145 |

## Data & Reproducibility Notes

- Two measured scans retain small negative baseline intensities (`pattern_409`: min `−0.2917`; `pattern_127`: min `−0.0029`) because the frozen preprocessing did not apply intensity clipping.
- Hexagonal support is small (`n = 12`), contributing to wide bootstrap uncertainty.
- Evaluation manifest and run hashes are recorded in [`../manifests/cnrs318_eval_manifest.csv`](../manifests/cnrs318_eval_manifest.csv) and [`../manifests/cnrs318_zero_shot_run_record.json`](../manifests/cnrs318_zero_shot_run_record.json).
