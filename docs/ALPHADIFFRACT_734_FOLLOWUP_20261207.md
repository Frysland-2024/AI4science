# AlphaDiffract RRUFF-734 source follow-up (2026-12-07)

**D: Exact classification benchmark not recovered; request the author manifest.** A separately published regression-related list gives a verified partial identity lead, not a substitute classification panel. No scoring was run.

## Newly recovered public evidence

Hofgard et al., [Learning lattice parameters from powder X-ray diffraction data using invariants](https://journals.iucr.org/a/issues/2027/01/00/zi5012/index.html), report evaluating the same 240 AlphaDiffract regression structures. Their [released identifier file](https://raw.githubusercontent.com/atomicarchitects/bispectrum-xrd-ml/54348893752c14f2a05924ba4bbfd7f26f50a534/training/splits/rruff_alpha_ids.txt) actually contains 228 unique mineral+variant IDs (5,071 bytes; SHA-256 a1b87eabaef4bee3d7f28b5fc1de783607f5cffe1eb8f5d88be8bc669b2a1c12). The downstream README also says 228. Its code expects externally supplied CIFs and uses its own preprocessing, not an archived copy of the AlphaDiffract classification pipeline.

Local exact joins: 228/228 to background-processed XY records and 228/228 to DIF variants; 173 also have a matching raw XY variant. Of those 228, 167 are already present in frozen RRUFF-1036 by exact variant. The source list does not provide original classification labels, original preprocessing bytes, or the remaining membership. Even assuming every released ID is in the official classification queue, it identifies at most 228/734, leaving at least 506 unaccounted for.

## Publication and archive checks

- [Journal DOI](https://doi.org/10.1038/s41524-026-02388-0): journal Availability points to OpenAlphaDiffract; the article HTML lists one Supplementary Information PDF. The actual 15-page PDF was reviewed: no embedded source files, row-level RRUFF IDs, or manifest (SHA-256 1f6fc61657bac8d9bb83b486ea02d77b50739c4f66a696cd3d9032dd6d64303b). No independent Source Data or Reporting Summary link was exposed. The journal PDF download endpoint returned an HTML challenge; the publication's indexed availability text and saved landing page were checked independently.
- Crossref records no related dataset for the journal DOI. A DataCite reverse citation search for the journal DOI and Figshare's title API returned no matching queue. The [DOE OSTI software record](https://doi.org/10.11578/dc.20260529.1) registers the existing repository rather than the evaluation data. APS/Argonne software and author listings point to the paper or software, without a verified classification payload. [Hofgard's Zenodo archive metadata](https://api.datacite.org/dois/10.5281/zenodo.24091709) concerns the downstream study; direct archive access was blocked and its tarball contents are not asserted. No complete prediction or label file was found in checked public resources.
- [V1](https://arxiv.org/html/2603.23367v1) names correspondence contacts and describes author requests for larger model/prediction assets; [V2](https://arxiv.org/html/2603.23367v2) and the journal refer to the public repository. Neither verifies release of rruff.jsonl or of the 734 identities.

## Reconstruction decision

Published pipeline: 1,362 background-processed patterns, 837 with eligible paired structures, 745 after crystal-system/cell agreement, then 734 after 20 keV coverage. The full panel comprises 675 directly measured and 59 curator-calculated profiles, with six crystal systems represented. The 449 structural equivalents / 285 unique split is tied to their training structures and matching procedure, not independently recoverable from mineral IDs alone.

The current local RRUFF archives have 1,484 processed XY files and 3,013 DIF entries, versus 1,362 and 2,901 reported by the authors. The historical archive snapshot, exact pairing/exceptions and row exclusion ledger are unavailable. Matching counts or class proportions would not identify the original cases. The existing infer_rruff.py consumes a local manifest and precomputed arrays; it does not regenerate the curation. A new roughly similar cohort would not answer the same-cohort question, so no trial cohort was tuned to 734.

Even author-provided 20 keV arrays alone would not cover the V11 input: 5-20 degrees at 20 keV maps to about 12.46-51.18 degrees on the project's Cu grid, short of the 10-80-degree span. Request the original background-corrected variants (or IDs plus wavelengths), the authoritative seven-system labels, and any selection/preprocessing notes. Do not fill missing physical support silently.

## Next action

Request the classification manifest from corresponding author Nina Andrejevic (Advanced Photon Source, Argonne National Laboratory); Ming Du and Mathew J. Cherukara are also corresponding authors. Ask for the exact 734 pattern IDs, seven-system labels and native/source coordinate metadata, not training data or weights. Draft saved separately for project owner review; no contact made.

RRUFF-1036 stays frozen and its 26.93% result is retained as cross-cohort literature context. InformedXRD scores are unchanged. Do not run ERM or OpenAlphaDiffract on the partial ID list as if it were the official 734.
