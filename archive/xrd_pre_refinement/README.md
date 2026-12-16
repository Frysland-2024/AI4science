# XRD pre-refinement · archived local pilot record

**Status: synthetic engineering demonstration only. NOT a validated research result.**

The five bulky outputs from the local BaTiO3 pre-refinement pilot (`run_manifest.json`, `pre_refinement_report.json`, `simulated_example.csv`, `synthetic_mix_stress_report.json`, `batio3_template_comparison.png`; ~1.52 MiB total) were removed from the active working tree to reduce repository bloat and remain recoverable from Git history (commit `c365398` and earlier).

The historical manifest recorded `run_kind=simulated_engineering_demo_not_scientific_result` and `working_tree_dirty_at_run=true`.
These outputs are NOT measured spectra, quantitative scientific validation, or proven phase fractions.

**Reproducibility limitation:** The manifest named `python xrd_pre_refinement/scripts/run_batio3_pilot.py`,
but that script, source `.py` modules, tests, and configs were never present in this archive.
This directory is a provenance pointer only, NOT a runnable package.

If sources are later recovered or reimplemented, add them with provenance and validation.
This does not alter frozen V9 results or authorize GPU training.
