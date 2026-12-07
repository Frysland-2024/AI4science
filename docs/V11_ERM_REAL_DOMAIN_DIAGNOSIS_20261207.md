# V11 ERM sim-to-real diagnosis (2026-12-07)

**Decision: keep the frozen epoch-85 ERM and do not retrain or rescore before the meeting.** The audit did not find a systematic wavelength, grid, label-index, checkpoint, or scoring error that explains the gap. It did find real differences in angular support and patterns, strong class-specific failure, and a limitation of synthetic-only model selection. No formal score was rerun and no checkpoint, cohort, pipeline, or JS experiment was changed.

## Checkpoint selection: archived Validation only

The 100-epoch run contains all 14 scheduled validation observations (not 100 independent measurements); the inherited six observations through epoch 60 match byte-level contract/provenance and per-metric records. Each OOD profile covers 23,245 parent structures.

| Criterion | Best observed epoch | Result and availability |
|---|---:|---|
| Mean 6-condition Accuracy | 85 | 76.3275%; checkpoint verified |
| Mean 6-condition Macro-F1 | 85 | 78.3924%; same checkpoint |
| Worst-condition Accuracy | 20 | 72.9834% (Texture); exact checkpoint not located |
| Worst-condition Macro-F1 | 20 | 75.0331% (Texture); same missing checkpoint |
| Mean Balanced Accuracy | — | Not logged; no confusion or per-class recall to reconstruct the best epoch |

The epoch-20 results precede the prospective epoch-50 selection eligibility floor. Epochs 60, 85 and 100 have verified weights; the last epoch is 76.2623% mean Accuracy and 78.3709% mean Macro-F1. At epoch 85 the worst condition was Broadening (70.3549% Accuracy, 73.1806% Macro-F1). Changing selection from mean Macro-F1 to mean Accuracy does not change the winner. Synthetic Validation averages the two views; the real evaluation is single-view. This protocol difference and synthetic-to-real objective alignment are separate from the choice of metric.

## Input/code checks and same-source controls

The frozen checkpoint hash, model/configuration, FP32 single-view tensor shape (N by 3501, 10-80 deg 2theta at 0.02 deg), seven-class order and normalized Softmax probabilities agree across the score contracts; existing prediction file checksums and aggregate metric arithmetic were verified. The tested Cu-equivalent angle transformation applies Bragg's law to theta (half of the input 2theta), and matches analytical peak positions. Fixed-set lookups, not mineral names or predicted labels, determine evaluation labels.

| Matched source comparison, using existing predictions | Cases | Label agreement | Top-1 agreement | Input correlation (median) |
|---|---:|---:|---:|---:|
| InformedXRD RRUFF-473 vs RRUFF-1036 | 194 | 194 | 194 | 0.999999999 |
| opXRD-98 vs CNRS-461 (same raw numeric spectrum) | 78 | 78 | 75 | 0.999999923 |

In the second row, argmax peak position agrees within 0.10 deg in all 78; correct predictions differ by 2 cases (14 vs 16). These are same-source diagnostics, not independent validation. Linear sampling of the published grid versus exact 2x decimation differs by at most 1.12e-4 in normalized intensity on the three InformedXRD panels. No evidence of a global bin offset or a seven-way label swap. This does not certify the unverified per-pattern RRUFF-473 wavelength or every raw record.

- RRUFF-1036's published frozen adapter clips negatives and holds endpoints only where coverage is missing. Exactly 19 spectra have unobserved bins (up to 1,001); the missing observations are not reconstructed by Bragg transport. A Mo example reproduces the frozen input exactly but starts at 14.369 deg Cu-equivalent and has 219 held-value bins.
- The InformedXRD run used the publisher's numeric Cu-like RRUFF grid and declared Cu-equivalent opXRD grid; the official opXRD manifest reports no endpoint fill in the 98 retained records. Native doublet and weighted-average modes are not the same physical spectrum. For a waveform-matched RRUFF example, 11 of 12 strong peaks were within 0.20 deg of same-variant DIF sticks. No per-pattern wavelength proof is inferred.
- The frozen CNRS release retained one signed spectrum (356 negative bins). A short-wavelength example transported to the documented release reference (1.5406 angstrom) reproduces the saved input to about 6e-8; 9 of 12 strong peaks match an independently calculated ideal spectrum of the same structure within 0.20 deg. The CNRS release reference differs slightly from the V11 effective Cu wavelength (1.54184 angstrom); the paired control above shows it is not a general explanation of the gap.
- The original RRUFF-473/325 prediction packages contain object-dtype case IDs from HDF5. This is a portability defect, not a metric defect. The audit read numeric arrays with pickling disabled and checked case order against the pinned official label ledger. Future exports should use Unicode ID arrays. No existing scored file was rewritten.

The visualization includes four cases chosen by source/radiation, not outcome. It shows changes in line shape, background and relative intensities even when strongest peaks largely align. In the opXRD example no corresponding simulation was claimed because embedded coincident sites failed occupation checks.

## What can explain the accuracy gap?

**Observed:** ERM assigns triclinic to 245/473 InformedXRD RRUFF spectra versus 51 true triclinic cases, and predicts zero tetragonal for the 31 tetragonal opXRD spectra. Mean confidence even when wrong is 91.61% on RRUFF-473 and 81.79% on opXRD-98. Together with the same-source controls, this points to poor transfer of the learned class boundary, not a single grid bug. Relative line intensities, line shape, background, radiation modes and coupled perturbations are plausible contributors. The audit does not isolate a causal share for physics, class distribution, loss/optimization or actual coverage. Do not use held-out error directions to tune class weights.

**Not directly comparable:** [AlphaDiffract V2](https://arxiv.org/html/2603.23367v2) uses a differently curated RRUFF-734 (six represented systems, background-corrected, 675 measured / 59 curator-calculated), 20 keV 8192-bin narrower equivalent window, GSAS-II broadening, RRUFF-informed noise calibration, multi-task 1D ConvNeXt and a ten-model ensemble (roughly 6.6M updates per member). The paper describes RRUFF as a development benchmark and distinguishes structural equivalents; 449/734 have identified equivalents and its 285-row unmatched subset still reaches 76.14%. This is not evidence of a single cause or of invalid results. The paper's 81.74% is not same-cohort with our RRUFF-1036. [InformedXRD](https://arxiv.org/html/2611.01525v1) uses the 99-EG task and a distinct benchmark design, including lower-quality strata. Its six public XRDBench checkpoints use SimXRD train_1 with 597,845 profiles and SG230 targets. The local seven-system comparison was recomputed from their SG posteriors, not from the 99-EG scalar metrics. Appendix J directly shows that synthetic validation and real-domain checkpoint rankings can diverge in a different model; that does not establish a better ERM checkpoint.

**V9 is a control, not a recipe prescription:** A0 backbone and resolution remained the same, while V11 changed parent count and balance (9,842 balanced-ish versus 108,478, a 3.42x max/min class count ratio), pseudo-Voigt renderer and rendered-peak noise reference, plus AdamW learning-rate trajectory and clipping. Named OOD profiles can therefore represent different physical distortions. Historical V9 RRUFF few-shot scores used real labels for adaptation and are not a V11 zero-shot comparator. Prior V9-to-V11 synthetic validation retains a V9 JS benefit, but the V9-recipe JS recovery changed several training variables simultaneously and did not isolate an ERM effect; do not attribute the ERM gap to cosine scheduling or nominal lambda from these results.

## Synthetic Validation error persistence (completed supplementary audit)

The CPU verification probabilities of the frozen epoch-85 ERM cover the same 23,245 Validation parents under all six OOD profiles. A subsequent read-only audit reproduced the six-profile metrics and decomposed its 139,470 parent/profile decisions. This is an exploratory analysis of existing Validation predictions, not a new inference or official score replacement.

| Number of wrong profiles per parent | Parents |
|---|---:|
| 0 | 12,720 |
| 1-2 | 5,037 |
| 3-5 | 3,299 |
| 6 | 2,189 |

The 2,189 all-six-wrong parents (9.42% of the panel) account for 13,134 of 33,005 errors (39.79%). The two largest unordered class-pair counts are triclinic/monoclinic (9,205) and monoclinic/orthorhombic (9,162), together 55.65% of error decisions; counts are descriptive and are not class-normalized. Persistent error is not proof of physical non-identifiability, label errors or an irreducible accuracy ceiling.

**Incomplete:** the structural symprec, pseudo-symmetry and low-angle information-loss audits have not completed; Spglib 2.7.0 native library crashes were documented. Failed calls must be distinguished from genuine label changes. Do not claim joint structural attribution until a valid audit is finished. No new training or scoring is implied.

The [aggregate machine-readable evidence](../xrd_robustness/manifests/erm85_validation_prediction_error_audit_20261207.json) records the checkpoint, frozen panel and input hashes, class/profile confusion matrices, and exact counts. The original probability arrays and reproduction script remain in the ignored local audit directory.

## Lowest-cost next step

1. Before the meeting: keep frozen epoch 85 and all published numbers as recorded; explain that the wider gap persists on matched input across pipelines. Show one raw/adapter/reference trace and a small class-confusion summary as extra evidence only if useful.
2. If more diagnosis is needed, predeclare a small CPU-only synthetic Validation probe of the current checkpoints: report single-view and two-view metrics, per-class recall/confusion, peak width, background/peak contrast, count SNR and coupled perturbations. Preserve per-class statistics and checkpoint hashes. This can discriminate failure modes without reopening any formal test.
3. Retrain only after an independently justified physical mismatch or objective is isolated. Use one-factor, matched-exposure controls, a fixed optimizer/initialization and a separate, no-overlap development set if real information is needed; reserve an untouched confirmation set. No long run, new seeding or new scoring is warranted by this audit. If a future proven inference bug requires correction, version the adapter and preserve prior results; only rerun all affected frozen panels under separate approval.

Reproducible local artifacts: epoch-by-epoch CSV and receipt, frozen-adapter audit/JSON, representative spectrum figure/JSON, and training method comparison. Git carries aggregate findings only; no individual spectrum or prediction is published here.
