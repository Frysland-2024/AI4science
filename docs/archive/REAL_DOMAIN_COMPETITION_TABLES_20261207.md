# V11 frozen ERM: dual external benchmark results (2026-12-07)

This plan supersedes the historical in-house literature leaderboard and 60/80/100 competitiveness thresholds. Preserve those records as archival evidence; do not use them as headline results.

## Table 1. Literature Comparison (seven-crystal-system accuracy)

Source: [AlphaDiffract, Table 1, arXiv:2603.23367v2](https://arxiv.org/html/2603.23367v2). [V1](https://arxiv.org/html/2603.23367v1) is historical. The table below carries over its RRUFF column in source order, including rows with no RRUFF result. Percentage values are not harmonized across studies.

| Model (source naming) | Variant | RRUFF Accuracy (%) | Source / evaluation |
|---|---|---:|---|
| Baseline | — | 26.98 | AlphaDiffract; always predicts the most frequent training class |
| Park et al. [37] | — | — | No RRUFF result in Table 1 |
| Vecsei et al. [46] | Dense | 70 | As reported by the reference study |
| Vecsei et al. [46] | Convolutional | 56 | As reported by the reference study |
| Lee et al. [28] | FCN | — | No RRUFF result in Table 1 |
| Lee et al. [27] | Large FCN | 74.24 | As reported by the reference study |
| Salgado et al. [40] | Large, NPCNN | 74 | As reported by the reference study |
| Choudhary [6] | DGPT-formula | 28.75 (26.57) | AlphaDiffract re-evaluation on its test set; parentheses retained from the source |
| Ours (AlphaDiffract) | Cls. (μ=1) | 76.70 [73.57, 79.70] | AlphaDiffract test set |
| Ours (AlphaDiffract) | Cls. + Regr. (Avg.) | 78.62 [76.02, 81.13] | Mean independent performance of ten models, AlphaDiffract test set |
| Ours (AlphaDiffract) | Cls. + Regr. Ensemble | 81.74 [78.88, 84.60] | Ten-model ensemble prediction, AlphaDiffract test set; V2 structure-level bootstrap 95% CI |
| V11 ERM (this project) | Validation-best epoch 85 | 28.34 | 208 / 734; exact author-listed RRUFF-734 membership, V11-native input |

Bracketed reference numbers are from AlphaDiffract, not citation numbers for this project. A dash is no reported result, not zero. For DGPT-formula, the source footnote explicitly describes the no-added-Poisson/Gaussian-noise condition for synthetic patterns (†); the RRUFF numbers carry its test-set marker (‡). Do not infer a new RRUFF preprocessing claim from that footnote. Keep the source's training eligibility distinction: cited variants were selected without RRUFF training, which does not mean that all studies used the same RRUFF evaluation cases or that no RRUFF statistics were used during method design. The V11 ERM and AlphaDiffract rows share the author-listed cohort but use model-native inputs; the independently reported literature rows do not constitute a same-cohort rank. Do not add other published scores to Table 1.

The [author's Issue #4 CSV](https://github.com/AdvancedPhotonSource/OpenAlphaDiffract/issues/4) identifies all 734 original cases. V11 uses the matching background-corrected profiles with its own angle grid; the original AlphaDiffract input tensors are not available for bytewise verification. See the [source follow-up](ALPHADIFFRACT_734_FOLLOWUP_20261207.md).

## Table 2. Unified Benchmark Comparison (primary)

| Official panel | Model | Correct / n | Accuracy | Macro-F1 | Balanced Accuracy |
|---|---|---:|---:|---:|---:|
| RRUFF-473 | V11 ERM | 144/473 | 30.44% | 23.35% | 25.23% |
| RRUFF-473 | Descriptive majority class | 169/473 | 35.73% | 7.52% | 14.29% |
| RRUFF-473 | CNN10 | 144/473 | 30.44% | 18.94% | 22.18% |
| RRUFF-473 | CNN11 | 130/473 | 27.48% | 11.66% | 15.48% |
| RRUFF-473 | PatchTST | 166/473 | 35.10% | 17.43% | 18.71% |
| RRUFF-473 | BiLSTM | 98/473 | 20.72% | 16.42% | 20.59% |
| RRUFF-473 | BiGRU | 118/473 | 24.95% | 15.95% | 19.38% |
| RRUFF-473 | Transformer | 131/473 | 27.70% | 8.75% | 13.81% |
| RRUFF-473 | InformedXRD physics-PE SG230 ViT lw1dbmsm | 37/473 | 7.82% | 7.56% | 13.81% |
| RRUFF-325 | V11 ERM | 94/325 | 28.92% | 24.35% | 28.36% |
| RRUFF-325 | Descriptive majority class | 104/325 | 32.00% | 6.93% | 14.29% |
| RRUFF-325 | CNN10 | 94/325 | 28.92% | 18.92% | 23.92% |
| RRUFF-325 | CNN11 | 81/325 | 24.92% | 10.52% | 16.09% |
| RRUFF-325 | PatchTST | 98/325 | 30.15% | 15.30% | 17.17% |
| RRUFF-325 | BiLSTM | 56/325 | 17.23% | 15.04% | 19.59% |
| RRUFF-325 | BiGRU | 80/325 | 24.62% | 16.76% | 21.99% |
| RRUFF-325 | Transformer | 76/325 | 23.38% | 7.08% | 13.06% |
| RRUFF-325 | InformedXRD physics-PE SG230 ViT lw1dbmsm | 32/325 | 9.85% | 9.80% | 15.29% |
| opXRD-98 | V11 ERM | 17/98 | 17.35% | 9.69% | 16.25% |
| opXRD-98 | Descriptive majority class | 34/98 | 34.69% | 7.36% | 14.29% |
| opXRD-98 | CNN10 | 23/98 | 23.47% | 9.40% | 19.12% |
| opXRD-98 | CNN11 | 32/98 | 32.65% | 14.43% | 24.16% |
| opXRD-98 | PatchTST | 25/98 | 25.51% | 12.09% | 17.69% |
| opXRD-98 | BiLSTM | 16/98 | 16.33% | 14.12% | 15.60% |
| opXRD-98 | BiGRU | 7/98 | 7.14% | 3.95% | 12.82% |
| opXRD-98 | Transformer | 18/98 | 18.37% | 7.28% | 10.71% |

Results use the full published queues and frozen seven-system labels. RRUFF-325 is nested in RRUFF-473, not a second independent validation. Public InformedXRD/XRDBench checkpoint results are newly derived from SG230 probabilities (not the paper's 99-EG scores or Bin Cao's original CNN11). The majority reference uses test class frequencies for description only. The SG230 ViT lacks the 5 to 90 degree coverage it requires on opXRD; no score is reported there. Separate PXRD-only from methods that need composition. Confusion matrices, per-class recall and calibration are supplementary. The seven-system adaptation is distinct from the original 99 extinction-group task. Keep each official input spectrum, label lineage, row order and membership; record overlap and calculated-pattern provenance without filtering. See the [protocol](INFORMEDXRD_PRIMARY_REAL_WORLD_PROTOCOL_20261207.md) and [public-model register](INFORMEDXRD_MODEL_ACQUISITION_20261207.md).

The six XRDBench rows use the publisher's exact 10 to 80 degree crop/decimation and max-100 scaling. Predictions are converted from SG230 to seven systems by summing posterior mass. Independent per-spectrum Transformer inference uses singleton batches to avoid upstream batch-axis coupling; this is not the paper's batched 99-EG result. The [aggregate result receipt](../../xrd_robustness/manifests/erm_external_competition_20261207.json) pins versions and hashes. Individual predictions and model checkpoints remain local.

## Interpretation for the December 12 meeting

- RRUFF-473 and RRUFF-325: ERM shows a better balance across crystal systems than the tested XRDBench models, not a win on raw accuracy. Its RRUFF Top-1 counts tie CNN10 on both panels and trail PatchTST. A descriptive most-common-class predictor is stronger on raw accuracy than ERM but has a much lower Macro-F1.
- opXRD-98: ERM is weak across all three metrics; the released CNN11 replication is clearly stronger on observed accuracy. This does not evaluate Bin Cao's original CNN11. Neither the nested RRUFF subset nor the opXRD overlap with historical CNRS should be described as untouched independent replication.
- On the author-listed RRUFF-734, V11 ERM scored 208/734 (28.34%) against the AlphaDiffract ensemble's reported 81.74%, with different model-native angle windows. The previous RRUFF-1036 result (26.93%) is retained as a historical cross-cohort result.
- Do not use these test outcomes for JS tuning. Differences are descriptive, not significance claims, and a broader claim requires separately designed confirmation.

## Preparation and reporting rules

- RRUFF-1036 remains frozen. The recovered RRUFF-734 now supplies the project's Table 1 row; no RRUFF-1036 rerun is needed.
- InformedXRD is the primary shared benchmark. CNRS-461 remains a local experimental domain for existing exploratory analyses, not an untouched confirmatory set.
- Continue public checkpoint and native-input verification for Table 2, including SimXRD and XQueryer, even though they are not rows in AlphaDiffract Table 1.
- The frozen epoch-85 ERM run was authorized on these panels and the conditional RRUFF-1036 fallback. No new training, no changes to frozen assets, and no raw spectra or weights in Git. Future JS evaluation needs a separately frozen checkpoint and launch decision.
