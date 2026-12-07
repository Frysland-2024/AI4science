# AlphaDiffract RRUFF-734 source audit (2026-12-07)

Exact official classification queue status: NOT_RECOVERED.

No author-published 734-row ID/pattern/label manifest or matching rruff.jsonl was located. Do not treat any independently re-curated 734-case list as the original. Use the previously frozen RRUFF-1036 as the approved cross-cohort fallback, not a same-cohort comparison.

Sources:
- arXiv v2 (2026-11-25): https://arxiv.org/html/2603.23367v2 ; v1 (2026-03-24): https://arxiv.org/html/2603.23367v1 ; journal: https://doi.org/10.1038/s41524-026-02388-0
- Official Git: https://github.com/AdvancedPhotonSource/OpenAlphaDiffract . Main ec118b9d899f57e8971a7ad4d4aa23b3f38572e0; augs a1072a35d2837ec5aaee3c65d4fd8fb2cd347a55; PR heads 1-3 also fetched. 66 accessible commits. Object/path inventory contains the infer_rruff.py code/history and two Materials Project CIF manifests, not rruff.jsonl, a RRUFF case manifest, or an exact RRUFF prediction package. GitHub releases/forks API did not return an asset. infer_rruff.py delegates to a local extra_val_file path; configs/trainer.local.yaml supplies rruff.jsonl as an example/default dependency, not a file or public URL.
- Author-linked Hugging Face model: https://huggingface.co/linked-liszt/OpenAlphaDiffract pinned to 9109b0f2f205038a024de0b7382fd02a7ddb97b1. Seven files including public MP-only single model, no evaluation manifest or predictions. Reported 60.35% single-model result is not the original ensemble. Author's dataset search returned no public dataset. Author-linked UI Space is an inference demo, not a verified public benchmark release.
- Downloaded and listed actual arXiv v2 TeX source; its 21 entries are manuscript, tables, supplementary TeX and figures, with no underlying RRUFF IDs/patterns/labels. Supplemental tables describe aggregate sizes, probabilities/statistics and stratified accuracy, not sample IDs. V2 availability directs to code GitHub for public-data weights/predictions; that statement is not an explicit release of the RRUFF-734 queue. Other indexed author/public archive searches did not yield a verified release.

V1 -> V2:
- 734-classification / 240-regression membership counts and the core background-corrected RRUFF pattern curation and Bragg transport to 20 keV are unchanged in the text. No proof of exact membership/order identity from cohort counts alone. Full point accuracies remain 81.74% crystal-system, 66.21% space-group.
- V2 Table 1 uses structure-level bootstrap 95% intervals instead of V1 combined ensemble/augmentation uncertainty. RRUFF Cls 76.70 [73.57,79.70], Cls+Regr average 78.62 [76.02,81.13], ensemble 81.74 [78.88,84.60]. Prior numbers unchanged: baseline 26.98; Park none, Vecsei Dense 70, Convolutional 56, Lee 2022 FCN none, Lee 2023 Large FCN 74.24, Salgado Large NPCNN 74, Choudhary DGPT-formula 28.75 (26.57).
- V2 adds structural-equivalence split based on composition, space group and CrystalNN (composition/SG fallback when coordinates are incomplete): 449 identified equivalents, 285 unique; unique CS 76.14 [71.23,81.05]. RRUFF composition is 675 directly measured and 59 curator-calculated profiles; six represented crystal systems. Measured-only CS 81.19, calculated-only 88.14, supplementary sensitivities only. V2 adds confusion, macro recall, timing and COD regression-only analysis; COD is not part of either formal CS cohort.
- V1 promised some author weights/predictions upon publication and full artifacts upon request. V2 gives a GitHub link for publicly sourced assets; exact 734-row queue still not located at checked endpoints.

No formal inference, reconstruction, author outreach, or redistribution was performed by this audit.
