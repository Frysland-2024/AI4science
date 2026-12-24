# AI4Science — Physics-Guided PXRD Classification & PiezoAI

Built jointly by [@Frysland-2024](https://github.com/Frysland-2024) and [@CUIFA01](https://github.com/CUIFA01).

Powder X-ray diffraction (PXRD) classifiers trained on ideal simulated patterns often fail on real laboratory scans due to peak shifts, broadening, preferred orientation, and noise. This project tests how far physics-guided Cu Kα simulation and paired-pattern training can bridge that gap, and delivers **PiezoAI v1.1.0**, an offline crystal-system screening tool for ABO₃ ferroelectric and piezoelectric ceramics.

The project concluded in December 2026 and is kept here for reference and reproducibility alongside our companion [pxrd-analysis-skill](https://github.com/Frysland-2024/pxrd-analysis-skill).

![Project Overview](docs/assets/project_overview.png)

## Method & why we pivoted to ABO₃ perovskites

We built a Cu Kα PXRD simulator with realistic instrument and sample perturbations, then trained a 1D ResNet-18 on two differently perturbed patterns from the same crystal using Jensen–Shannon consistency (**Dynamic JS**) against a standard cross-entropy baseline (**Dynamic ERM**).

1. **Seven-system study (`xrd_robustness/`):** On 14,060 crystal structures, Dynamic JS consistently outperformed Dynamic ERM on simulated out-of-distribution tests and few-shot mineral adaptation (`RRUFF-301`). However, zero-shot transfer to real `CNRS-318` scans stayed near chance.
2. **Scaling limits:** Expanding the general library to 154,975 structures and testing on measured datasets (`InformedXRD`, `RRUFF-1036`, `CNRS-461`) still showed clear sim-to-real limits across arbitrary chemistries. We stopped the general seven-system effort and kept the 154,975-structure ResNet-18 weights.
3. **ABO₃ pivot (`deployments/PiezoAI_v1.1.0/`):** Narrowing to one structurally coherent family—ABO₃ perovskite ceramics—let us fine-tune that 154,975-structure ResNet-18 on Voigt-profile ABO₃ simulations (using no measured lab labels during feature training) and fit a five-crystal-system classifier (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) with a Shannon-entropy review flag (`H > 0.850`).

![Principle and System Architecture](docs/assets/architecture_principle.png)

## PiezoAI v1.1.0: capabilities, results & limits

**PiezoAI v1.1.0** runs offline on a standard CPU as a PySide6 desktop app or CLI (via ONNX Runtime, verified against PyTorch). It reads `.rasx`, `.raw`, `.ras`, and two-column text scans, provides interactive `{111}/{200}` peak-splitting zoom, and exports batch `CSV`/`JSON`/`XLSX` tables.

![PiezoAI v1.1.0 desktop GUI running on synthetic Cu K-alpha ABO3 demo spectra](docs/assets/piezoai_gui_demo.png)
*PiezoAI v1.1.0 running on synthetic Cu Kα ABO₃ demo spectra (no laboratory measurements shown).*

| Evaluation set | Result | Scope & limits |
|---|---|---|
| Lab Category I (133 measured scans; 19-group leave-one-group-out validation) | **130/133 (97.74%)** accuracy; 4-class Macro-F1 **0.9902** | Dominant crystal system, not phase purity; no real monoclinic positive samples |
| Lab Category II (23 complex / boundary cases) | **16/23 (69.57%)** agreement with working reference labels | Used for release selection, not independent validation; flagged cases require manual review |
| Public tetragonal BaTiO₃ (Zenodo, 19 measured scans) | **19/19 (100%)** correctly classified | Single-class public check used for release selection, not independent validation |
| Blind5-Main (1,424 simulated patterns; 5 classes) | **96.67%** mean class recall; **91.67%** monoclinic recall | New simulated profiles from training-pool crystal structures; tests profile robustness, not generalization to unseen structures |

*Category I Macro-F1 is calculated from the aggregate confusion matrix across orthorhombic, tetragonal, trigonal and cubic classes, with monoclinic predictions retained as errors. Exact fold assignments and individual predictions are unavailable in the archived record. See [evaluation details](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) for the evidence and limitations.*

**What PiezoAI cannot do:**
- It is scoped strictly to Cu Kα scans of ABO₃ perovskites (`10°–80°`).
- Output values are relative class scores, not calibrated probabilities; low entropy does not rule out phase mixtures, impurities, or non-perovskite phases.
- Weak monoclinic splitting can be missed, and monoclinic accuracy is currently verified only on simulated patterns. See [ACCEPTANCE.md](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) for full stress tests.

## Seven-system simulation & negative results

In the 14,060-crystal study (`xrd_robustness/`), paired-pattern training (**Dynamic JS**) improved robustness where the domain gap was moderate, but did not solve unrestricted zero-shot transfer:

| Benchmark | Dynamic JS vs. Dynamic ERM | Interpretation |
|---|---|---|
| Simulated OOD (5 seeds) | Macro-F1 **0.7053** vs. **0.6507** (**+5.46 pp**) | Clear gain under unseen perturbations |
| RRUFF-301 few-shot (K = 1 / 2 / 5) | **+4.33 / +4.60 / +5.45 pp** Macro-F1 | Consistent gain with a few real examples |
| CNRS-318 zero-shot | +1.87 pp paired Macro-F1 (acc. 0.200 → 0.210) | **Negative result:** below majority baseline; CI crosses zero |

![Test Results on Real PXRD Data (RRUFF-301 few-shot comparison)](docs/assets/rruff301_real_pxrd_results.png)
*Few-shot adaptation on real RRUFF-301 PXRD scans (7 / 14 / 35 real patterns): consistency training (Dynamic JS) consistently improves over the baseline (Dynamic ERM).*

![Simulated data-efficiency comparison across training parent-crystal budgets](xrd_robustness/figures/figure_5_parent_budget_efficiency.png)
*Data efficiency on simulated OOD tests across training-set sizes (984 to 9,842 parent crystals, 5 seeds per budget).*

## Quick start & download

- **Windows portable app (recommended — PiezoAI v1.2.0):** Download `PiezoAI_v1.2.0_portable.zip` from the GitHub Releases page (`piezoai-v1.2.0`), extract it, and run `PiezoAI.bat`. Built directly on frozen **v1.1.0** ONNX weights with pure-CPU `{200}_pc` physical profile descriptors, conditional LBPF relative lattice geometry (`a, c, c/a`), explicit applicability guardrails, unified JSON evidence export, and public synthetic Cu Kα examples (`examples/01_single_phase_BaTiO3_T.xy`, `examples/02_knn_with_CuO_impurity.xy`, `examples/03_series_distortion/`; no raw laboratory scans are included). The frozen [PiezoAI v1.1.0 Release](https://github.com/Frysland-2024/AI4science/releases/tag/piezoai-v1.1.0) remains archived for reproducibility.
- **Offline public demo from source:** Git clones exclude binary model weights and laboratory scans. You can still test the `piezoai_utils` file parser, `10°–80°` resampling, `{111}/{200}` peak view, and entropy review logic offline using simulated Cu Kα curves and clearly labeled placeholder demo scores:

```bash
python examples/public_piezoai_demo.py --plot-out demo_spectra.png
```

## Where to go next

- **Software & deployment:** [PiezoAI v1.2.0 Deployment Guide](deployments/PiezoAI_v1.2.0/README_DEPLOY.md), [PiezoAI v1.1.0 Deployment Guide](deployments/PiezoAI_v1.1.0/README_DEPLOY.md), and [Evaluation Summary](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md)
- **Research code & reports:** [xrd_robustness README](xrd_robustness/README.md), [Seven-System Results](xrd_robustness/reports/RESULTS.md), [CNRS-318 Zero-Shot Analysis](xrd_robustness/reports/CNRS_318.md), and [Calibration Analysis](xrd_robustness/reports/CALIBRATION_ANALYSIS.md)
- **Data & reproducibility:** [Data and Reproducibility](docs/DATA_AND_REPRODUCIBILITY.md)

## Author Contributions

**[@Frysland-2024](https://github.com/Frysland-2024):** Conceptualization, research design, physics-guided PXRD simulation, consistency-learning methodology, model development, domain adaptation, and PiezoAI development.

**[@CUIFA01](https://github.com/CUIFA01):** Data quality assessment, model implementation and training, formal analysis, sample efficiency evaluation (lead), benchmarking, failure analysis, model validation, visualization, and software testing.

Both authors contributed to research discussions, interpretation of results, and research presentations. Computational resources for both research stages were provided by [@CUIFA01](https://github.com/CUIFA01).

This repository contains a consolidated release of the research code, experimental results, and PiezoAI software. The public Git history was consolidated for this release.

[License](LICENSE) · [Citation](CITATION.cff) · [Third-party notices](THIRD_PARTY_NOTICES.md)
