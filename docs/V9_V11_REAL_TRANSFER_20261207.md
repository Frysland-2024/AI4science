# V9 to V11: real-domain transfer diagnostic (2026-12-07)

**Exploratory historical evaluation only.** Five frozen, full-budget V9 seed pairs selected previously on synthetic Validation; all seeds retained. ERM and JS use their archived Validation-best epochs, which need not match; the paired contrast is between historical recipes plus checkpoint selection, not a fixed-step isolated JS loss comparison. Reused the already frozen epoch-85 V11 ERM predictions. No model was selected using real-domain scores, and no formal result was replaced. The fixed cohort labels and order were checked per prediction file.

Both versions use their original 3501-point, single-view, FP32 classifier input (10 to 80 degrees 2theta; 0.02 degree); CNRS retains its original 1.5406 angstrom release, RRUFF-1036 reuses its exact frozen Cu-equivalent arrays, and InformedXRD is resampled from the official numeric Cu-like/Cu-equivalent grid. No per-row wavelength was invented. This intentionally compares the same physical patterns and compatible inputs rather than tuning any preprocessor. RRUFF-325 is nested; opXRD/CNRS, and different RRUFF releases, overlap. Do not pool these as independent validation.

## Same-cohort results

V9 cells are five-seed means; triplets are Accuracy / Macro-F1 / Balanced Accuracy (%). V11 is one seed. There is no multi-seed V11 inference estimate here.

| Cohort | V9 ERM | V9 JS | V11 ERM | V11 minus V9 ERM (ACC / F1 / bACC, pp) |
|---|---:|---:|---:|---:|
| RRUFF-1036 | 22.24 / 17.84 / 21.10 | 21.47 / 19.07 / 22.05 | 26.93 / 20.61 / 22.32 | +4.69 / +2.77 / +1.22 |
| RRUFF-473 | 27.86 / 24.12 / 26.37 | 27.86 / 23.19 / 26.40 | 30.44 / 23.35 / 25.23 | +2.58 / -0.77 / -1.14 |
| RRUFF-325 | 23.08 / 23.06 / 26.62 | 25.72 / 23.22 / 27.80 | 28.92 / 24.35 / 28.36 | +5.85 / +1.30 / +1.75 |
| opXRD-98 | 15.31 / 12.03 / 18.10 | 15.31 / 12.01 / 18.42 | 17.35 / 9.69 / 16.25 | +2.04 / -2.34 / -1.85 |
| CNRS-461 | 16.79 / 15.03 / 18.41 | 20.48 / 19.24 / 22.60 | 29.07 / 23.87 / 27.66 | +12.28 / +8.83 / +9.25 |

### V9 paired effect of adding JS

| Cohort | Delta Accuracy (pp) | Delta Macro-F1 (pp) | Delta Balanced Accuracy (pp) | Positive seeds (ACC / F1 / bACC) |
|---|---:|---:|---:|---:|
| RRUFF-1036 | -0.77 | +1.23 | +0.95 | 2/5 / 4/5 / 3/5 |
| RRUFF-473 | +0.00 | -0.93 | +0.03 | 2/5 / 3/5 / 3/5 |
| RRUFF-325 | +2.65 | +0.16 | +1.18 | 4/5 / 3/5 / 3/5 |
| opXRD-98 | -0.00 | -0.02 | +0.32 | 1/5 / 2/5 / 3/5 |
| CNRS-461 | +3.69 | +4.21 | +4.18 | 5/5 / 5/5 / 5/5 |

**Does V11 regress?** Compared with the V9 ERM seed mean, benchmarks with lower V11 scores: accuracy: none; macro f1: RRUFF-473, opXRD-98; balanced accuracy: RRUFF-473, opXRD-98. An individual V9 seed can beat V11 even where the V9 mean does not; this comparison is not a test of statistical dominance.

**Main finding:** V11 ERM improves mean Accuracy on all five panels, but not the class-balanced outcomes on RRUFF-473 and opXRD-98. On RRUFF-473 tetragonal Recall falls ~11 pp; on opXRD tetragonal Recall falls from 9.03% to zero. This direction is not universal: on CNRS tetragonal Recall actually rises ~23 pp. RRUFF triclinic overprediction is already present in V9, not created de novo by V11. V9 JS gives the clearest improvement on CNRS-461 (five of five pairs, +3.69 pp ACC and +4.21 pp F1); its behavior is mixed elsewhere.

Source strata are descriptive, confounded by materials and class composition. V11 RRUFF-1036 improvement persists in the 1,011 unmodified Cu group (27.30% versus 22.63% for V9 ERM). Both averaged ERMs reach only 5.26% on the 19 Mo cases; the sample is too small for causal attribution. On opXRD dual-line cases (n=65) both ERMs attain 13.85%; the improvement is in the weighted-average rows (n=33, 24.24% versus 18.18%). This suggests a useful stratification, not proof of a dual-line mechanism.

- **RRUFF-473 class distribution:** triclinic: truth 51, V9 ERM mean predicted 225.2, V11 predicted 245; orthorhombic: truth 123, V9 ERM mean predicted 26.4, V11 predicted 32 (n=473).
- **opXRD-98 class distribution:** tetragonal: truth 31, V9 ERM mean predicted 3.8, V11 predicted 0; triclinic: truth 4, V9 ERM mean predicted 60.8, V11 predicted 27 (n=98).
- **CNRS-461 class distribution:** triclinic: truth 24, V9 ERM mean predicted 207.0, V11 predicted 169; orthorhombic: truth 117, V9 ERM mean predicted 22.2, V11 predicted 58 (n=461).

The separately verified V9 pairing ablation weights (same-class / same-parent, two training lengths) are reported in the per-run CSV, not pooled with the five independent seed pairs. Interrupted and real-label fine-tuned assets are not complete zero-shot models.


## AlphaDiffract author-listed RRUFF-734 follow-up

The [recovered author-listed panel](ALPHADIFFRACT_734_FOLLOWUP_20261207.md) is an additional exploratory historical comparison. All five V9 full-budget seed pairs were selected on synthetic Validation as before and evaluated on the 734 ordered profiles and **the same inputs and labels used by V11**. V11 epoch-85 predictions were reused. Macro metrics on this panel average the six systems present in the reference labels.

| Model | Full-panel Accuracy | Macro-F1 | Balanced Accuracy | Fully covered 728 Accuracy |
|---|---:|---:|---:|---:|
| V9 ERM, 5 seeds (19.75%–29.70%) | 23.65% | 16.96% | 20.69% | 23.74% |
| V9 JS, 5 seeds (20.57%–24.52%) | 22.62% | 16.50% | 20.61% | 22.66% |
| V11 ERM, frozen epoch 85 | 28.34% | 19.57% | 22.44% | 28.43% |

V11 ERM versus the V9 ERM mean is +4.69 pp Accuracy and +2.61 pp Macro-F1. V9 JS versus its paired ERM mean is -1.04 pp Accuracy. The test-cohort majority-class Accuracy (29.56%) is a descriptive reference, not a deployable baseline fit independently. The truth includes 90 triclinic profiles; V9 ERM predicted triclinic 295.0 times per seed on average and V11 ERM did so 264 times. This comparison does not isolate any one simulator, training or preprocessing cause. The literature ensemble score remains a published same-membership comparison with a different model-native input window, not a rerun.

The historical V9 results are diagnostic only and do not replace the frozen V11 result or change model selection. Per-seed scores, predictions and independent verification are retained locally with hashes.


## What changed and what the evidence supports

- The reused V11 ERM and V9 A0 model share the 1D ResNet-18-GN architecture, output taxonomy and angle grid. The prior 194 same-source RRUFF predictions agreed across existing input pipelines, and the current runs use identically ordered frozen inputs. These comparisons weaken an explanation based on the tested adapters or a backbone swap. They do not measure absolute wavelength truth for every pattern.
- On the same six synthetic V11 Validation conditions, historical V9 seed-average Macro-F1 was 43.50% ERM / 47.66% JS; the selected V11 ERM was 78.39%. This confirms a much stronger fit to the current simulator/Validation distribution, not proportional transfer to a new real measurement domain. The two versions have different training exposure, parent composition and checkpoint selection histories.
- Actual parent census: 9,842 V9 training structures versus 108,478 V11 canonical parents (9,900 retained legacy, 98,578 from MP OpenData). Site-count medians are 19 vs 20, P90 62 vs 72; SG coverage 191 vs 226. V11 Train is imbalanced (monoclinic/hexagonal count ratio 3.42); neither transition isolates class priors, complexity or structural selection. Counts refer to stored cells, not normalized primitive-cell complexity. Historical V9 simulated test IDs overlap later V11 training and cannot serve as V11 independent confirmation.
- On 8,192 paired synthetic contract draws, median V9 Gaussian FWHM was about 0.139 deg. V11 pseudo-Voigt was 0.187 / 0.195 / 0.212 deg at 20 / 45 / 75 deg; changes include nonzero Lorentzian tails, size/strain and angle dependence. The paired median width ratios are 1.31x / 1.37x / 1.50x. Peak merging and weak-peak contrast are testable hypotheses, not proof of overly broad real peaks. Generator noise is referenced to a different intensity scale; equal named profiles do not imply equal count SNR. Peak shift, preferred orientation, background, detector support and noise can interact in measured data, while the seven-system classifier gets no direct wavelength metadata.
- V9 used AdamW and historical constant-LR recipes; V11 increased initial LR, applied cosine and grad-norm clipping, changed effective sample exposure through the larger training set and retained unweighted CE for ERM. Existing fixed-LR JS recovery changes a bundle and is not an ERM ablation; it does not establish that rolling back LR or restoring the entire V9 recipe helps.
- [AlphaDiffract](https://arxiv.org/html/2603.23367v2) combines instrument-fitted profiles, finer grid, cross-task supervision and ensembling. Its published RRUFF cohort now has a same-membership comparison above; the information window and model recipe still differ. [InformedXRD](https://arxiv.org/html/2611.01525v1) shows that several architectures trained on one SimXRD pipeline can remain weak on the same real panels, and Appendix J shows synthetic validation can decouple from experiment. [SimXRD](https://openreview.net/forum?id=mkuB677eMM) support for multiple physical perturbations does not identify which draw distributions transfer. [XQueryer](https://academic.oup.com/nsr/article/12/12/nwaf421/8268901) predicts reference-structure identities with a different training/label formulation; exact original NoElem weights and an equivalent assessment were not recovered, so its reported number is not used as evidence of a causal mechanism.

## Lowest-cost next experiments

1. Before the meeting, show the paired multi-seed table and class-distribution comparison; keep held-out results descriptive. Preserve V11 rather than rolling it back wholesale. No full retrain now.
2. Use a small source-independent synthetic Validation panel, precommitted parent IDs and seeds. Render each exact parent/stick list with a matched Gaussian versus TCH kernel at the same FWHM; then make a separate arm changing FWHM only. Keep shift/background/noise and normalization fixed, and test both frozen model versions. Measure weak-peak retention, per-class recall, prediction changes and Macro-F1. For count-scale hypotheses, hold profiles fixed and vary only adopted SNR calibration. Pick stress ranges from instrument standards or a separate non-benchmark development collection, not the scored cohorts.
3. Only if that uncovers a specific mechanism, a later separately approved trial could train paired short A0 ERM branches from identical initialization on the same predeclared parents, identical optimizer/data sequence and equal update counts, varying only the identified renderer parameter. At the recent V11 scale, budget about 4 min per epoch per arm plus validation (roughly 40 min for two five-epoch arms before validation overhead); stop on the preset budget. That answers an early sensitivity question, not full-training transfer. Do not use any current formal test for grading/tuning this trial.

## Reproducibility

Local archive contains pin-checked checkpoint inventory and digests; scored CPU script; all seed–panel scores, confusion matrices, class precision/recall/F1, prediction counts and probabilities; matched-case source stratification; the aggregate CSV/JSON and plots. Git records aggregate findings only. No model, data or per-case predictions are redistributed.
