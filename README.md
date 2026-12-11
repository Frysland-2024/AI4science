# AI4Science — PXRD Crystal-System Classification

**Research focus:** Learning to identify the seven crystal systems from powder X-ray diffraction (PXRD) patterns, with simulated measurement variation and same-parent consistency supervision.

This repository contains the research code, reproducible experiment records and results for an undergraduate AI-assisted materials-characterization project.

## Research idea

Different simulated measurements of the same parent crystal share the same crystal-system label. We compare conventional **Dynamic ERM** with **Dynamic JS**, which additionally encourages consistent predictions across paired measurements of the same parent. The contribution investigated here is the use of simulator-known parent identity as relationship supervision, not the invention of JS divergence.

![Method overview](xrd_robustness/figures/figure_1_method_overview.png)

Phase 1 asks whether simulator-known parent provenance can provide extra supervision; Phase 2 originally paired scaled V11 Dynamic JS with matched Dynamic ERM; that campaign was terminated, and later generations pursue competitive real-spectrum performance. See the [Phase 1 scientific narrative](docs/PXRD_SUPERVISION_FRAMING.md) for the literature context and evidence boundaries.

## Phase 1: completed interim evidence

| Evaluation | Reported outcome | Important limit |
|---|---|---|
| Simulated OOD (five matched seeds) | Macro-F1: ERM **0.6507**, JS **0.7053** (+5.46 pp) | Historical 14,060-parent study, not a real-spectrum score |
| RRUFF-301 few-shot adaptation | Macro-F1 improvement: **+4.33 / +4.60 / +5.45 pp** at K=1/2/5 | Few-shot, not zero-shot |
| CNRS-318 zero-shot | Paired Macro-F1 gain +1.87 pp; accuracy 0.200 → 0.210 | Below majority baseline; uncertainty interval crosses zero |
| Simulated parent-budget comparison | JS higher OOD Macro-F1 at four tested budgets | Supplementary post-main analysis, not proven structure savings |

Read the [full results and caveats](xrd_robustness/reports/RESULTS.md), [calibration analysis](xrd_robustness/reports/CALIBRATION_ANALYSIS.md) and [data-efficiency report](xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md).

## Current status

<!-- DOCS_SYNC:BEGIN research_status -->
**Research status (2026-12-07):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **INCOMPLETE**; execution: **TERMINATED**. Manuscript status: **BLOCKED_PENDING_PHASE2**.

- Phase 1 establishes method effectiveness and is interim evidence only, insufficient for a standalone paper. The complete research contribution requires Phase 2 scale-up, optimization and competitive real-domain evaluation.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_TERMINATED.
- Primary real-world benchmark: **InformedXRD** (seven-system protocol; new scoring locked).
- **RRUFF-1036**: frozen Literature Comparison Dataset. **CNRS-461**: local experimental evaluation domain.
- Target Stage 0: PASS; HPO: PASS; Confirmation: NOT_RUN; Final training: PARTIAL_TERMINATED; Synthetic Test: NOT_RUN; RRUFF scoring: PASS; InformedXRD scoring: PASS.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

Current campaign status (2026-12-11): V11 paired campaign TERMINATED; Gen3 completed and frozen; Gen4 LK aggregate results recorded on the isolated research branch; Gen4.1 MP9 indefinitely DEFERRED, not launched; Gen4.2 is a future candidate only. No new training or scoring is authorized. The schema-4 generated block above describes the legacy V10-V11 campaign, not the later generations. See docs/CURRENT_STATE.md for the current decision and evidence boundaries.

The main branch tracks the two-phase PXRD recognition project only. The completed YIXIN ceramic-XRD collaboration is a separate branch and is not part of PXRD phase progress.

See [current state](docs/CURRENT_STATE.md) for scientific context and evidence boundaries.

## Code and reproducibility

- [Experiment code and commands](xrd_robustness/README.md)
- [Reproducibility and data policy](docs/DATA_AND_REPRODUCIBILITY.md)
- [Full research results](xrd_robustness/reports/RESULTS.md)
- [Current project state](docs/CURRENT_STATE.md)
- [Historical V11/cloud HPO execution plan](docs/PXRD_154975_CLOUD_HPO_EXECUTION_PLAN_20261103.md)
- [Integrated V11 Linux migration and deterministic prefetch pipeline](server_migration/README.md) — code and offline CI validated; local Stage 0 PASS (RTX 4060 / Gen 2); HPO PASS; paired final training PARTIAL_TERMINATED; 380-epoch JS campaign terminated pending redesign
- [Project history and archived directions](docs/PROJECT_HISTORY.md) · [Archive guide](archive/README.md)

Experimental files and local datasets may not all be distributed in this repository; consult the data policy and evidence manifests before attempting reproduction.

## Project history

The research evolved from **FerroAI → PXRD classification → same-parent supervision → exploratory parameter inversion → return to seven-system classification**. The inversion/DONUT/AutoLab work is historical, not an active thesis deliverable. The full decision trail and negative results remain available through the archive guide, linked reports and Git history; they are intentionally not reproduced on the public landing page.

[License](LICENSE) · [Citation](CITATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
