# AI4science Current State

> **Scope:** Authoritative summary of the completed 2026 research cycle, retained software and models, technical lineage, and evidence boundaries. Chronological decisions live in [PROJECT_HISTORY.md](PROJECT_HISTORY.md); repository maintenance and data-security rules live in [AGENTS.md](../AGENTS.md).

## Research progression & technical lineage

The repository spans three connected stages of one practical materials-characterization problem—identifying crystal systems from powder X-ray diffraction (PXRD) patterns under realistic measurement perturbations:

1. **Physics-guided simulation & same-parent consistency (`xrd_robustness/`, 14,060-parent 7-system study):** We built a Cu Kα PXRD perturbation simulator and tested whether enforcing prediction consistency across two independently perturbed views of the same parent structure (**Dynamic JS** vs. matched **Dynamic ERM**, ResNet-18-GN) improves out-of-distribution robustness. This study (`V9` frozen evidence) showed consistent gains on simulated OOD (+5.46 pp Macro-F1 across 5 seeds), RRUFF-301 few-shot adaptation (+4.33 / +4.60 / +5.45 pp for K = 1 / 2 / 5), and parent-budget scaling, while zero-shot transfer on CNRS-318 remained weak (below majority baseline, CI crossing zero).
2. **Large-library scaling & real-domain transfer diagnosis (154,975-structure library):** Scaling to 154,975 structures (154,968 distinct parent fingerprints) and auditing real-world benchmarks (`InformedXRD`, `RRUFF-1036`, local `CNRS-461`) revealed substantial sim-to-real transfer limitations for universal seven-system classification. We terminated the universal seven-system campaign (`V10–V11`) and froze a multi-task Cu Kα ResNet-18 backbone (`GEN4.2 V3.1`) trained on the 154,975-structure library.
3. **ABO₃ domain adaptation & PiezoAI v1.1.0 (`deployments/PiezoAI_v1.1.0/`):** Focusing on ferroelectric/piezoelectric ABO₃ perovskite ceramics, we fine-tuned the frozen multi-task ResNet-18 backbone on multi-regime Voigt ABO₃ simulations using the same-parent consistency principle and pretrained weight anchoring (with zero measured-label access during encoder adaptation), then fitted a five-crystal-system linear head (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) with a five-class Shannon-entropy manual-review threshold (`H > 0.850`, operating on uncalibrated relative match scores rather than calibrated probabilities). This model is packaged as the offline desktop/CLI tool **PiezoAI v1.1.0**.

*Technical lineage note:* PiezoAI v1.1.0 inherits the physics-guided simulation and same-parent consistency methodology from Stage 1, and directly fine-tunes the frozen 154,975-structure multi-task ResNet-18 backbone from Stage 2 (not the earlier 14,060-parent seven-system checkpoint).

## Project closure (2026-12-17)

**Research development is formally closed; the project is in frozen maintenance.** Existing models, software, simulators, evaluation records, and the companion [PXRD Analysis Skill](https://github.com/Frysland-2024/pxrd-analysis-skill) are preserved without modifying frozen evaluation protocols. The machine-readable closure record ([docs/state/gen4_domain_direction.json](state/gen4_domain_direction.json)) governs current execution status.

- **Retained assets:** 14,060-parent consistency study evidence (`V9`), the frozen 154,975-structure multi-task backbone (`GEN4.2 V3.1`), the official **PiezoAI v1.1.0** 5-crystal-system software release, the verified local ABO₃ simulator/structure library, and the PXRD Analysis Skill. Earlier staging candidates (`PiezoAI v1.0.0`, flat-head candidate, four-class/five-class release candidates) are retired.
- **Terminated or deferred tracks:** Universal 7-system scale-up (`V10–V11`), intermediate simulator/domain campaigns (`GEN3`, `GEN4.1`, `GEN4.3`), the discontinued anomaly-warning prototype (`PAW`), exploratory latent-feature probes, and quantitative lattice extension (`PQE` / `PGCR`). None are active backlog items.
- **Known scientific limits:** Pseudocubic ambiguity near small distortions, weak transfer in cross-family stress tests, absence of real monoclinic positives in the internal Category I cohort, and lack of independent external validation for the laboratory cohort aggregates.
- **Public-repository scope:** Raw laboratory measurements, spectrum-level results, sample/process records, model weights, local filesystem paths, and portable binaries remain local. Public documentation includes only code, methods, frozen public benchmarks, synthetic examples, and explicitly authorized anonymous aggregates.

## PiezoAI v1.1.0 evaluation & limits

- **Real laboratory Category I (dominant crystal system, reported 19-group LOGO, n = 133):** **130/133 (97.74%)**, four-class Macro-F1 **0.9902**. The saved confusion matrix supports both values; per-fold membership and out-of-fold entropy alerts could not be independently reconstructed. No real monoclinic positives appear in this cohort.
- **Real laboratory Category II (phase-coexistence / boundary / impurity patterns, n = 23):** **16/23** working-reference hits.
- **Public tetragonal BaTiO₃ check (Zenodo `18233071`, n = 19):** **19/19**. Both Category II and the Zenodo check informed release selection.
- **Blind5-Main simulated suite (5 classes):** **96.67%** mean recall across new simulated renders from the training structure pool (91.67% monoclinic recall).
- **Operational guidance:** Output scores are uncalibrated relative match scores, not Bayesian probabilities. Five-class Shannon entropy `H > 0.850` triggers manual review. See [deployments/PiezoAI_v1.1.0/ACCEPTANCE.md](../deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) and [deployments/PiezoAI_v1.1.0/README_DEPLOY.md](../deployments/PiezoAI_v1.1.0/README_DEPLOY.md) for stress tests and usage details.

## Evidence by question

| Question | Evidence and scope |
|---|---|
| Does same-parent supervision improve 7-system PXRD classification? | [RESULTS.md](../xrd_robustness/reports/RESULTS.md) separates simulated OOD (+5.46 pp Macro-F1), RRUFF-301 few-shot (+4.33 / +4.60 / +5.45 pp), and CNRS-318 zero-shot (+1.87 pp, low absolute accuracy, CI crossing zero). [CALIBRATION_ANALYSIS.md](../xrd_robustness/reports/CALIBRATION_ANALYSIS.md) examines probability calibration on the frozen models. |
| Do the gains persist across training-set sizes? | [PARENT_BUDGET_EFFICIENCY.md](../xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md) compared 984, 2,460, 4,921, and 9,842 parents at fixed optimizer steps; Dynamic JS exceeded Dynamic ERM on simulated OOD Macro-F1 in all 20 paired comparisons ([paired_deltas.csv](../xrd_robustness/reports/parent_budget_efficiency/paired_deltas.csv), [per_seed_metrics.csv](../xrd_robustness/reports/parent_budget_efficiency/per_seed_metrics.csv)). |
| Did universal 7-system scale-up replicate the matched comparison? | The paired 154,975-structure campaign ended before completion. Standalone ERM benchmark records ([REAL_DOMAIN_COMPETITION_TABLES_20261207.md](archive/REAL_DOMAIN_COMPETITION_TABLES_20261207.md)) and simulator forensics ([SIMULATOR_FORENSICS_20261207.md](archive/SIMULATOR_FORENSICS_20261207.md)) document the sim-to-real transfer bottleneck. |
| What does PiezoAI v1.1.0 support and where are its limits? | The release pointer ([piezoai_current.json](state/piezoai_current.json)) and [ACCEPTANCE.md](../deployments/PiezoAI_v1.1.0/ACCEPTANCE.md) distinguish internal 19-group LOGO evaluation, release-selection checks, and simulated Blind5 stress panels from independent external laboratory validation. |

## Historical universal 7-system campaign record (auto-synced)

<!-- DOCS_SYNC:BEGIN research_status -->
**Historical V9/V10-V11 record (2026-12-07):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **TERMINATED**; execution: **TERMINATED**. Legacy manuscript gate: **NOT_APPLICABLE**.

- V9 evidence is frozen. V10-V11 ended without completing all planned stages; no Phase 2 completion obligation or manuscript gate remains. Current publication readiness requires independent assessment.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_TERMINATED.
- Primary real-world benchmark: **InformedXRD** (seven-system protocol; new scoring locked).
- **RRUFF-1036**: frozen Literature Comparison Dataset. **CNRS-461**: local experimental evaluation domain.
- Target Stage 0: PASS; HPO: PASS; Confirmation: NOT_RUN; Final training: PARTIAL_TERMINATED; Synthetic Test: NOT_RUN; RRUFF scoring: PASS; InformedXRD scoring: PASS.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

Historical archives for the terminated campaign and earlier prototypes are indexed in [docs/archive/README.md](archive/README.md) and [archive/README.md](../archive/README.md).
