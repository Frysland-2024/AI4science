# GEN4.2 final freeze decision — 2026-12-13

## Decision

**GEN4.2 V3.1 is accepted as the frozen phase-final baseline. Active GEN4.2 development is closed. No further dedicated MD repair training was planned at that stage. Owner update (2026-12-17): GEN4.2 development is terminated; V3.1 remains frozen and usable.**

This is a project-scope and resource-allocation decision. It does **not** mean March–Dollase (MD) robustness has been fully solved.

## Frozen assets

- Preserve the GEN4.2 V3.1 checkpoint unchanged.
- Preserve the standard March–Dollase formula and its GSAS-II-consistent implementation; no formula change is justified by current evidence.
- Preserve both legacy visible-reflection and primitive lattice-axis sampling implementations for reproducibility.
- Preserve the P1 mechanism investigation, P2/P3 pilot results, and CS+SG marginal-decoder analysis as research artifacts.
- P2/P3 are not promoted. The exploratory 50/50 CS+SG decoder is not integrated into official scoring and requires a genuinely new parent-disjoint confirmation cohort before promotion.
- Do not use the consumed internal confirmation subset as a fresh holdout. Do not use formal Test or real-domain data for retrospective tuning.

## Evidence supporting closure

1. The physical MD factor implementation was checked against the local GSAS-II implementation; no formula defect was found.
2. The original V3/V3.1 training pilots did not include MD augmentation. MD sensitivity is therefore an unaddressed perturbation family in the original recipe, not evidence that V3.1 regressed from a previously MD-trained state.
3. The reflection-family audit provides a plausible, physically grounded mechanism: low-symmetry structures have fewer symmetry-equivalent reflections contributing to each observed d-spacing family, so MD orientation weighting produces greater family-level intensity redistribution. This aligns with stronger feature drift and upward-symmetry confusions, especially triclinic→monoclinic and monoclinic→orthorhombic.
4. Changing the axis sampler alone did not yield a statistically persuasive gain.
5. P2 confidence-gated KL did not materially outperform V5 (+0.78 pp versus +0.75 pp).
6. P3 used 16,384 fresh Train parents and three passes, but its best Severe-MD gain was about +1.38 pp, below the predeclared +3 pp promotion gate. No checkpoint was promoted.
7. The exploratory fixed 50/50 CS+SG marginal decoder showed promising internal results, but its purported confirmation subset was not independent of the earlier full-Validation model-development history. It remains exploratory.

## What is and is not solved

| Item | Status |
|---|---|
| MD mathematical formula | Retained; no defect identified |
| Main reciprocal-metric implementation | Cross-checked against GSAS-II |
| Axis-sampling bias | A limitation was identified and a separate primitive lattice-axis sampler added |
| Class-dependent MD failure mechanism | Strong supporting evidence found; not a universal causal proof |
| GEN4.2 MD robustness | Partially improved, not fully solved |
| P2/P3 training repair | Failed promotion gate |
| CS+SG decoder | Exploratory only; not officially promoted |
| GEN4.2 V3.1 baseline | Frozen and retained |

## Relationship to GEN4.3

GEN4.3 does not inherit an unconditional task to solve generic MD robustness. First characterize the actual texture/preferred-orientation conditions in the target PIEZO/ferroelectric measured domain. Only if that domain evidence shows MD-like intensity redistribution is a material risk should a domain-specific texture study or training experiment be proposed.

Powder March–Dollase assumptions must not be transferred uncritically to AACVD or other textured thin-film measurements. Thin-film texture requires its own geometry and measurement-context assessment.

## Reopening criteria

Reopen MD work only if at least one of the following occurs:

- A concrete GEN4.3 target-domain failure is traced to preferred orientation / texture with evidence tied to the actual measurement geometry.
- A new, genuinely parent-disjoint synthetic cohort and pre-registered confirmation protocol become available, and a materially different method (e.g. reflection-family-aware representation) has a clear testable hypothesis.
- A new physical validation identifies a defect in the simulator or its assumptions.

Do not reopen merely to add epochs, enlarge the same MD augmentation pool, or search for a small development-set gain.

## Reporting language

Recommended: “GEN4.2 V3.1 is frozen as the phase-final general-purpose baseline. MD robustness has been investigated and its principal class-dependent failure mechanism has been characterized, but full robustness has not been demonstrated. The attempted P2/P3 repairs did not meet the predeclared promotion criterion.”

Do not claim “MD has been solved” or “GEN4.2 is fully texture-invariant.”

## Scope and integrity

This record freezes the research decision and preserves existing artifacts. It does not modify model weights, benchmark labels, split assignments, the formal Test set, or the official PIEZO manifest. No new training, scoring, cloud spending, or evaluation was authorized by this closure decision.

## Closure audit: scope and diagnostic receipts

Separate A: historical cross-generation low-symmetry bias, from B: controlled Gen4 versus Gen3 width-dependent crossover. Real half-prominence widths confound intrinsic overlap and physical broadening. Do not infer causal architecture or GEMD effects from frozen heads. Gen4.1 changes architecture and SG-JS together.

GEN3 was semi-retired on 2026-12-13; superseded by the 2026-12-17 termination decision. Historical reference only. Preserve full Gen4 80/10/10 split, 15496 Test parents; normal nominal/in-range scoring replaces prospective legacy OOD. Common 2239 validation is diagnostic only. No new held-out scoring authorized; historical frozen runs remain intact.

Work packages: WP1 normal full Val/Test protocol; WP2 GEMD topology and head audit; WP3 volume/reflection density/overlap; WP4 width and entropy comparison; WP5 independent MD sensitivity test; WP6 PIEZO/ABO3 risk screen. Layer probes and gradients conditional; linear probe requires separate fitting approval. No mandatory retraining or microdeformation. Two-day diagnostic stop limit; do not block Gen4.3 for generic OPXRD optimization. Domain width thresholds require evidence, not assumed calibration.

Initial actual GEMD audit: exact production LUT, uniform all SG median SG5; all monoclinic and centrosymmetric monoclinic median SG12; noncentrosymmetric monoclinic median SG1. Example SG14/15/11/12 medians SG12/14, expected distance .75 vs P-1 1.0. Actual CE + .5 GEMD combined posterior optimum has zero off-support P1/P-1 mass for tested uniform monoclinic cases. This refutes universal P-1 hub claim, not all possible GEMD effects. Detailed receipts remain in the local research archive.
