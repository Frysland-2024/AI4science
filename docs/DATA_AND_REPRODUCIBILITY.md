# Data and Reproducibility

This repository keeps the **scientific contract and compact evidence** public without redistributing every external dataset, checkpoint, or large intermediate artifact.

## What is tracked

The public tree contains:

- source code;
- frozen experiment configurations;
- compact manifests and provenance records;
- result summaries;
- audit reports;
- tests that check implementation and evidence contracts;
- scripts used for data preparation, training, evaluation, and figure generation.

Authoritative headline results are summarized in:

- ../xrd_robustness/reports/RESULTS.md
- ../xrd_robustness/reports/validation_results.json
- ../xrd_robustness/reports/simulated_test_results.json
- ../xrd_robustness/reports/rruff301_fewshot_results.json
- ../xrd_robustness/reports/CNRS_318_RESULTS.md
- ../xrd_robustness/reports/CALIBRATION_ANALYSIS.md

## What is intentionally not tracked

The repository does not redistribute:

- the full Materials Project structure corpus used to build the local formal dataset;
- raw RRUFF spectra;
- raw CNRS/opXRD/COD source archives;
- trained checkpoints;
- generated spectrum caches;
- large prediction arrays and intermediate analysis tables;
- local laboratory data;
- virtual environments or machine-specific output directories.

Those assets are externally sourced, large, license-sensitive, or reproducible intermediates.

## Materials Project structures

The acquisition script is:

xrd_robustness/scripts/acquire_mp_structures.py

It reads a Materials Project API key from the environment.

~~~bash
export MP_API_KEY="..."
# or
export PMG_MAPI_KEY="..."
~~~

On Windows PowerShell:

~~~powershell
$env:MP_API_KEY="..."
~~~

Never commit API keys.

The final local structure dataset used by the experiments is ignored by Git. Frozen split/configuration logic and validation scripts remain public.

## Experimental domains

### RRUFF

RRUFF is used as an experimental PXRD domain for few-shot adaptation. Raw spectra are not redistributed here. Users should obtain source data from the original provider under its applicable terms and reproduce the local preparation/audit pipeline.

The public reports document the role and split boundaries of RRUFF-301, including the adaptation/test overlap audit.

### CNRS / opXRD / COD-derived evaluation

CNRS-318 is a zero-shot external-domain evaluation assembled through the documented audit/preparation pipeline. Raw source archives are not redistributed.

The public repository retains frozen configuration, manifest-building scripts, audit scripts and reports, run records/hashes where applicable, and aggregate evaluation results.

Labels are reconstructed from deposited crystal structures and were not manually verified spectrum by spectrum; this limitation is part of the public result contract.


### CNRS layered source release

This section describes the preserved historical reference-screened source release, not the current experimental-domain candidate eligibility rule.

The [release and SHA-256 ledger](../xrd_robustness/manifests/cnrs_layered_v1_release.json) identifies **CNRS-534-layered-v1**, with measured scans from [opXRD v11, Zenodo 15298026](https://zenodo.org/records/15298026) (CC BY 4.0; underlying COD reference CIFs CC0 where applicable). Zenodo's latest-version endpoint resolved to that same release. The v10 and v11 CNRS ZIP indexes both have 1,052 named members; member bytes changed, while six independently read-back scan arrays are unchanged. This is not a proof of byte identity for the two releases. [CrystalDB B4](https://zenodo.org/records/24652819) enabled COD links only when the archived measured intensity trace matched; no outside spectrum was added. A COD CIF was used to recover a missing label only with a unique observation link, a compatible measured cell, explicit single-phase evidence, a strict source relation and multi-tolerance pymatgen/spglib agreement. Otherwise the reference is audit evidence, not a phase label. The explicit readback found 66 compatible reference CIF links for missing opXRD bases; 5 passed the source/phase precheck but 0 passed the full symmetry criteria. This release does not fill gaps using unit-cell metrics or a model.

| Layer | Spectra | Structural parents | Intended meaning |
| --- | ---: | ---: | --- |
| A | 349 | 259 | Full measured 10–80° equivalent V11 grid; no padding and no interior step above the 0.10° QA limit |
| B | 300 | 275 | Labeled and reference-screened, but not automatically compatible with the full V11 input grid |
| C | 403 | 103 grouped | Audit-only; also includes ungrouped or unresolved source rows, duplicates and reference overlap |
| Historical overlay | 318 | historical 318 | Original evidence retained unchanged; not a claim that those records were never evaluated |

The table counts parents at their best eligible scan tier and spectra at their own tier. Each raw file is retained; duplicate files and differently measured spectra of the same parent are not counted as extra independent parents. The former funnel was independently replayed on the pinned archive: 1052 raw, 891 structurally parseable, 886 stable-label, 487 with 10–80° mapped endpoint coverage before the quality/label gate, 479 after that gate, 476 unique scans, 323 parent groups, 318 under the historic exclusion rule.

Reference screening uses the full 14,060 V9 and 154,975 V11 source records (all splits), the 1,011 locked Cu1011 raw/DIF source identities, and 35 additional distinct raw records from the older RRUFF cohorts; it never opens score outputs. Normalized composition locates candidate pairs, not a match decision. Atomic-basis StructureMatcher comparisons distinguish tested different structures from likely matches; exact raw/numeric hashes and source-ID links add evidence. Unresolved likely links are in Tier C. Some RRUFF references lack a complete atomic basis or describe a reference structure instead of the exact physical specimen; stricter independence is not claimed beyond those limits. As with CNRS-318, stable structural labels are not a manual phase-purity check.

**Reproduce locally (CPU, no model import or score; historical one-off audit scripts retired from `main` in `9ade4ea1` remain preserved in Git history at `80c57561`):**

1. Run `xrd_robustness/scripts/extract_cnrs_audit_sources.py` with `opxrd-cnrs` and the pinned opXRD ZIP, then `v11-reference-structures` and the retained historical V11 delivery ZIP. The second command extracts structure metadata only, not any held-out scores.
2. Replay `audit_opxrd_cnrs_7cs.py` into a new temporary output directory, with the existing V9 formal manifest and records. Never regenerate into the historical CNRS-318 location.
3. Use `cnrs_historical_rruff_scope.py` for the archived historical RRUFF identity links, and `cnrs_cod_reference_bridge.py` for the verified CrystalDB B4 pass. The full published B4 file remains private locally; only stable trace links and aggregate results are reported.
4. Run `audit_opxrd_cnrs_expansion.py --help` to see the required raw, reference, bridge and release-provenance inputs, then `verify_cnrs_expansion.py --audit <new-output> --raw <extracted-CNRS> --legacy-members xrd_robustness/manifests/cnrs_318_parent_manifest_v2.csv` to read back every raw and manifest hash and verify each Tier A input through the 3,501-bin float32 grid without extrapolation.
5. Fast fixtures: `python -m pytest -q xrd_robustness/scripts/test_cnrs_expansion_audit.py`. Large inputs, per-scan manifests and evidence stay in the ignored local data area; Git tracks the executable audit and compact release ledger only.

### CNRS experimental-domain zero-shot candidate

[CNRS-experimental-zeroshot-v1 release ledger](../xrd_robustness/manifests/cnrs_experimental_zeroshot_v1_release.json) is the unified source-only candidate under the current definition. It reuses the pinned opXRD v11 CNRS 1,052-scan archive and the historical source audit, independently established seven-system labels, wavelength evidence, and exact/normalized measured-spectrum duplicate checks. No new structural matching or parent-based selection/stratification is performed. Simulated database structure overlap and uncertainty about structural overlap are no longer exclusions. Distinct real observations of the same structure are eligible; a repeated measured spectrum or conflicting labels for a repeated spectrum is not. Previously confirmed approximate structure associations are not treated as proof that independently stable labels are invalid.

* 843 eligible real scans (194 restored from old Tier C); 461 pass direct V11 readback, including 112 restored scans; 382 are adaptation-needed, including 82 restored scans; 209 are excluded. Owner-confirmed closure (2026-12-05): freeze the 461 direct members for any later separately authorized supplementary CNRS evaluation. Retain the 382 adaptation-needed scans as inactive source evidence only; do not expand, adapt, or revise this frozen cohort.
* The direct input is exactly the existing 10–80 degree Cu-equivalent, 3,501-bin float32 grid; no fabricated endpoints, padding, extrapolation or gaps greater than 0.100001 degrees. Partial range, coarse sampling, unresolved wavelength and unreliable phase/label are not bypassed. Adaptation-needed scans are listed but never passed to V11.
* Historical CNRS-318 membership is retained for provenance (302 of the direct cohort were previously evaluated); it is neither overwritten nor used as a parent stratum. This candidate is not an entirely fresh test cohort. The older layered release remains frozen.
* Neither predictions nor held-out scores were used in construction. This source-only release does not authorize formal real-domain scoring, model selection, or training. InformedXRD is the primary real-world benchmark; see the [frozen protocol](archive/INFORMEDXRD_PRIMARY_REAL_WORLD_PROTOCOL_20261207.md) and [dual external benchmark results](archive/REAL_DOMAIN_COMPETITION_TABLES_20261207.md). CNRS-461 is exploratory and RRUFF-1036 is the frozen Literature Comparison Dataset (historical Cu1011 retained unchanged). Bin Cao's published metrics are cross-dataset literature comparisons, not a direct leaderboard.

Reproduction (historical build/test scripts retired from `main` in `9ade4ea1` remain preserved in Git history at `80c57561`; frozen release ledger stays tracked in `xrd_robustness/manifests/`): run the following with the existing validated Python environment containing numpy, pymatgen and spglib. Choose a fresh output path on first build, and repeat with `--verify` for deterministic byte-for-byte replay. The script verifies the historical freeze against its tracked SHA-256, all 12 historical artifacts, and all 1,052 raw source SHA-256 values.

```bash
python xrd_robustness/scripts/build_cnrs_experimental_zeroshot.py --audit <frozen_cnrs_534_v1> --raw <raw_opxrd_v11_cnrs> --output <new-output>
python xrd_robustness/scripts/build_cnrs_experimental_zeroshot.py --audit <frozen_cnrs_534_v1> --raw <raw_opxrd_v11_cnrs> --output <new-output> --verify
python -m pytest -q xrd_robustness/scripts/test_cnrs_experimental_zeroshot.py
```

The local freeze contains eligibility.csv (all measured records with reasons), direct_manifest.csv (array indices), adaptation_manifest.csv, direct_inputs.npy and release.json (counts, seven-class distributions and SHA-256). Large arrays and per-scan evidence remain local; the compact release ledger and executable reproduction code are tracked. No parent-level metrics are produced.


Any Validation/Test assignment, model prediction or score requires a separately defined research protocol. The source release did not modify the then-current V11 HPO-Lite 380-only plan; that plan is historical and the campaign was terminated on 2026-12-07.

## Installation and tests

For the main package:

~~~bash
cd xrd_robustness
python -m pip install -e ".[test]"
python -m pytest -q -m "not data_bound"
~~~

Tests marked data_bound require ignored local research assets and are not expected to run on a fresh clone.

The CI workflow runs the public non-data-bound suite on Python 3.11.

## Reproducing results

There are three distinct levels of reproducibility.

### 1. Code / contract verification

Available from a fresh clone. This checks imports, simulator and objective behavior, split/configuration interfaces, and evidence/result consistency tests.

### 2. Result re-analysis

Where compact result artifacts are tracked, analysis scripts can recompute aggregate metrics and audits without retraining.

Large intermediate outputs that can be regenerated are intentionally excluded from the public tree.

### 3. Full end-to-end rerun

A full training rerun additionally requires external structure/spectrum datasets, local formal-dataset construction, substantial compute, and the exact frozen configs and seeds.

The repository provides the code and frozen scientific contract, but does not claim that a fresh clone alone contains every byte required to reproduce all historical training runs.

## Large-artifact policy

Large arrays, predictions, checkpoints, generated spectra, and presentation/workspace artifacts belong in release assets, external storage, or local experiment directories rather than the Git working tree.

This keeps the public repository reviewable while preserving compact, inspectable evidence.
