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

**2026-12-08 source-flag diagnostic:** Decomposing the existing RRUFF-473 predictions (no new inference) gives 263 explicitly calculated-powder source descriptions at 32.70% Accuracy / 28.64% supported Macro-F1, and 210 powder descriptions not explicitly calculated at 27.62% / 17.70%. The proportions predicted triclinic/monoclinic are nearly identical (86.69% and 86.19%), versus true proportions 48.67% and 43.81%. Thus the low-symmetry bias is not confined to the non-calculated-flag subset; it motivates auditing cross-simulator physics/line shape/normalization and training distribution, not attributing the whole gap to experimental noise. Source descriptions are not per-case measurement-status certification, cohorts have different class/material composition, and this is an exploratory error decomposition, not an independent validation or causal attribution. No frozen-score-driven parameter selection. [Aggregate evidence](../../xrd_robustness/manifests/erm85_rruff473_source_flag_decomposition_20261208.json).

**2026-12-08 fixed-checkpoint cross-simulator engineering smoke:** Existing spectra of 14 shared V9/V11 **Train** CIFs (two per class) were presented to frozen ERM85 on CPU. V9 and V11 each scored 112/112 draws, including both corresponding line-only controls. The pinned native SimXRD Matgen path scored 5/42 (11.90%), and 30/42 (71.43%) predictions were triclinic or monoclinic (true 12/42); averaging native draws gave 2/14 correct parents. The same structural cases and common Cu support are retained, with one final held grid bin and max normalization applied identically; native SimXRD uses three different perturbation draws vs eight shared V9/V11 draws, including different deformation, noise, background and line models. This is a deliberately tiny, class-balanced, already-seen-parent engineering control, **not** a Validation or Test score, not a proof of SimXRD realism, and not an isolated factor/causal estimate. It demonstrates severe frozen-model sensitivity to independent spectrum generation on these same structures and qualitatively reproduces the low-symmetry failure direction without measurements. Next diagnostic: predeclare a disjoint Validation subset and control one input factor at a time while retaining labels and spectral support. No formal training, held-out scoring, or simulator replacement is authorized. [Aggregate evidence](../../xrd_robustness/manifests/erm85_cross_simulator_train_smoke_20261208.json).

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

**Completed 2026-12-08:** isolated Spglib 2.5.0 audit recovered the 23,245 Validation structures after native Spglib 2.7.0 crashes. All 232,450 calls (five symprec levels, Niggli reduction and four lattice-only tolerances) completed successfully; regression/resume checks passed. At symprec 0.001 there were 1,573 label disagreements (224 persistent errors); at 0.1 all stored crystal-system labels agreed. This is tolerance sensitivity, not a proof of label errors. Structural flags are enriched among persistent errors: 1,786/2,189 (81.59%) versus 15,237/23,245 (65.55%) overall. Positive/negative mean six-profile error rates: symprec triplet disagreement 30.61/23.16%, approximate pseudo-metric candidate 27.21/21.89% (264 unknown), geometric low-angle candidate 28.63/18.89%, dense/large cell 30.77/21.21%, any flag 28.17/15.08%. Flags overlap; the geometric low-angle screen is not intensity or actual missing-peak evidence. Not a causal attribution fraction or model ceiling.

### 2026-12-08 ERM input probe

From the complete archived Validation probabilities, single-view mean OOD Macro-F1 is 76.21% / 76.39% (view 1 / 2), versus 78.40% for averaged views (CPU verification). The roughly 2 pp view difference cannot explain the much larger real-domain gap. A CPU-only exploratory fixed-weight probe regenerated ideal sticks from the verified stored structures (original per-parent cache files unavailable to this probe), using 20 randomly sampled parents per class and 20 *different* all-six-wrong parents per class, seed 20261208. All 280 succeeded. No noise/texture/shift/background added; same 10–80 degree grid.

| Clean spectrum condition | Balanced random accuracy (140) | All-six-wrong recovered (140) |
|---|---:|---:|
| Gaussian FWHM 0.08 deg | 75.00% | 1 |
| Gaussian FWHM 0.16 deg | 75.00% | 1 |
| Gaussian FWHM 0.32 deg | 45.71% | 10 |
| TCH base FWHM 0.14 deg, D=125 nm, strain=0.000105 | 74.29% | 0 |

Wider Gaussian lines substantially degrade this checkpoint on the small random panel; narrow clean lines alone do not rescue the intentionally selected persistent-error panel. TCH changes both shape and width and is not a pure shape control. This is not a representative estimate of total Validation accuracy, a theoretical identifiability ceiling, or a proof of training/real-domain causation. It motivates independent ERM development rather than solely manipulating JS or narrowing simulated peaks. [Aggregate evidence](../../xrd_robustness/manifests/erm85_validation_structure_and_input_probe_20261208.json).

The [aggregate machine-readable evidence](../../xrd_robustness/manifests/erm85_validation_prediction_error_audit_20261207.json) records the checkpoint, frozen panel and input hashes, class/profile confusion matrices, and exact counts. The original probability arrays and reproduction script remain in the ignored local audit directory.

## 2026-12-08 owner decision: ERM-first development

The immediate objective is a competitive pure-supervised PXRD classifier, independent of any additional JS gain; a strong ERM plus the existing V9 evidence may be sufficient for the undergraduate thesis deliverable, subject to the supervisor's requirements. This does not establish publication readiness or a numeric acceptance threshold. Preserve all frozen evidence and benchmark contracts. Prioritize ERM diagnosis and independently justified development: compare line-profile/intensity priors and representation/architecture/training choices with controlled Train/Validation experiments, evaluate single-view performance, and if real data are necessary establish an independent development domain (no frozen benchmark optimization). Compare with credible external methods under documented cohort/inputs/metrics. No new formal training budget or held-out scoring is authorized here; the separately approved JS12 completion is not cancelled or expanded by this priority decision.

## Lowest-cost next step (2026-12-07 historical recommendations)

1. Before the meeting: keep frozen epoch 85 and all published numbers as recorded; explain that the wider gap persists on matched input across pipelines. Show one raw/adapter/reference trace and a small class-confusion summary as extra evidence only if useful.
2. If more diagnosis is needed, predeclare a small CPU-only synthetic Validation probe of the current checkpoints: report single-view and two-view metrics, per-class recall/confusion, peak width, background/peak contrast, count SNR and coupled perturbations. Preserve per-class statistics and checkpoint hashes. This can discriminate failure modes without reopening any formal test.
3. Retrain only after an independently justified physical mismatch or objective is isolated. Use one-factor, matched-exposure controls, a fixed optimizer/initialization and a separate, no-overlap development set if real information is needed; reserve an untouched confirmation set. No long run, new seeding or new scoring is warranted by this audit. If a future proven inference bug requires correction, version the adapter and preserve prior results; only rerun all affected frozen panels under separate approval.

Reproducible local artifacts: epoch-by-epoch CSV and receipt, frozen-adapter audit/JSON, representative spectrum figure/JSON, and training method comparison. Git carries aggregate findings only; no individual spectrum or prediction is published here.
