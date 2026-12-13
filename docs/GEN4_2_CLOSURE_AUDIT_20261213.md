# GEN4.2 closure audit and ChatGPT/Gemini review (2026-12-13)

Separate A: historical cross-generation low-symmetry bias, from B: controlled Gen4 versus Gen3 width-dependent crossover. Real half-prominence widths confound intrinsic overlap and physical broadening. Do not infer causal architecture or GEMD effects from frozen heads. Gen4.1 changes architecture and SG-JS together.

GEN3 is semi-retired, historical reference only. Preserve full Gen4 80/10/10 split, 15496 Test parents; normal nominal/in-range scoring replaces prospective legacy OOD. Common 2239 validation is diagnostic only. No new held-out scoring authorized; historical frozen runs remain intact.

Work packages: WP1 normal full Val/Test protocol; WP2 GEMD topology and head audit; WP3 volume/reflection density/overlap; WP4 width and entropy comparison; WP5 independent MD sensitivity test; WP6 PIEZO/ABO3 risk screen. Layer probes and gradients conditional; linear probe requires separate fitting approval. No mandatory retraining or microdeformation. Two-day diagnostic stop limit; do not block Gen4.3 for generic OPXRD optimization. Domain width thresholds require evidence, not assumed calibration.

Initial actual GEMD audit: exact production LUT, uniform all SG median SG5; all monoclinic and centrosymmetric monoclinic median SG12; noncentrosymmetric monoclinic median SG1. Example SG14/15/11/12 medians SG12/14, expected distance .75 vs P-1 1.0. Actual CE + .5 GEMD combined posterior optimum has zero off-support P1/P-1 mass for tested uniform monoclinic cases. This refutes universal P-1 hub claim, not all possible GEMD effects. Results in _local/gen4_checkpoint_rescue_20261213/gemd_topology_audit.json.

## Final phase decision (2026-12-13)

GEN4.2 V3.1 is frozen as the phase-final general-purpose baseline. Active GEN4.2 development is closed; no further dedicated MD repair training is planned at this stage. This is not a claim that MD robustness is fully solved. The formula and GSAS-II-consistent implementation are retained; P2/P3 remain unpromoted; CS+SG marginal decoding remains exploratory and is not part of official scoring. The reflection-family audit supports a class-dependent MD intensity-redistribution mechanism, strongest in low-symmetry systems, but does not establish universal causal proof. GEN4.3 will revisit texture only if actual PIEZO-domain evidence demonstrates that it is a material failure mode. See `docs/GEN4_2_FINAL_FREEZE_DECISION_20261213.md` for the full decision, evidence, reopening criteria and reporting language.
