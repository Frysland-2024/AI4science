# PiezoAI Measurement-Adaptive Design Principle

**Status:** Owner-confirmed product and research design principle
**Date:** 2026-12-13
**Scope:** PiezoAI and future measurement-domain heads built on the shared GEN4 encoder

## Core principle

> **AI should adapt to experimental measurements, rather than requiring experimental measurements to adapt to AI.**

PiezoAI is intended to support real laboratory workflows. Users should not be required to acquire an ideal, complete, fixed-range XRD scan solely to satisfy the model's preferred input format. The system should make the best defensible use of the measurement that is actually available.

## Practical implications

1. **Accept realistic measurement variation.** Design for different scan ranges, partial angular coverage, scan step sizes, local high-resolution scans, and other documented acquisition differences where technically supportable.
2. **Represent what was observed.** Preserve the measured range and an explicit observation/missingness mask. Do not silently treat unmeasured angles as observed zero-intensity signal.
3. **Adapt the model, not the evidence.** Prefer robust preprocessing, mask-aware feature handling, and domain-head training that can use incomplete measurements. Do not ask laboratory users to change routine acquisition protocols merely to improve a benchmark score.
4. **Report capability conditional on input.** Evaluate and communicate performance by real input condition, including scan range and coverage. Full-range and partial-range results must be distinguishable.
5. **Be honest about limits.** If the available measurement does not contain enough diagnostic information, PiezoAI should qualify its result, request a targeted supplementary scan where useful, or abstain. It must not manufacture certainty.
6. **Validate with both controlled and real measurements.** Artificially truncated full scans are useful controlled experiments, but they do not replace evaluation on naturally incomplete laboratory data.

## Research implementation direction

The current promising route is a frozen GEN4 V3.1 encoder with a PIEZO-specific linear classification head. Future optimization should test whether the head can use variable-coverage inputs robustly, potentially using observation masks and measurement-condition-aware training, while preserving strict sample/batch grouping in validation.

The design objective is not to maximize a single accuracy number under one idealized acquisition protocol. It is to maximize reliable usefulness across the measurement conditions encountered in practice, while explicitly identifying conditions where the available evidence is insufficient.

## Evidence and claim boundary

The exploratory A/B evaluation available on 2026-12-13 includes many partial-coverage spectra and is encouraging, but it does not by itself establish robustness across all scan ranges or acquisition conditions. Any measurement-adaptive capability must be demonstrated through controlled range/coverage experiments and independently grouped real-spectrum evaluation. Confidence values must be calibrated before being presented as probabilities.

This principle does not authorize changes to frozen GEN4 checkpoints, formal held-out evaluation protocols, or new training runs. Implementation and formal experiments require their own scoped plan and authorization.

## Owner decision: pseudocubic failure case (2026-12-13)

Pseudocubic ferroelectric/ piezoelectric symmetry ambiguity is retained as a known failure-case category and future research direction, not a required deliverable of the current undergraduate thesis or GEN4.3. Stop dedicated optimization for this problem; do not launch special training or simulator development for it.

Preserve original experimental spectra, independently supported crystal-system labels, provenance, misclassification outputs and unresolved uncertainties. Do not relabel pseudocubic materials as cubic merely because peaks appear unsplit. Eligible samples remain in formal evaluation; report a separate pseudocubic subset where labels and sample counts permit, without removing difficult cases to inflate accuracy.

Small lattice distortions and unresolved diagnostic peak splitting may limit physical identifiability. This is a hypothesis to distinguish from model failure, not proof that any particular spectrum is unidentifiable. Report in Failure Case Analysis / Limitations and retain resolution-aware symmetry identification and lattice-distortion inversion as Future Work for subsequent researchers.
