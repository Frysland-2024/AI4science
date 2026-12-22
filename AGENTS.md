# AGENTS.md — Research Agent Operating Rules

## 1. Repository scope & current status

- `main` is the sole maintenance branch for the PXRD classification project and the official local **PiezoAI v1.1.0** release.
- Project-level status: **RESEARCH DEVELOPMENT CLOSED / FROZEN MAINTENANCE (2026-12-17)**. Preserve existing models, software, data, simulators, and the PXRD Analysis Skill. Maintenance must not change frozen artifacts or evaluation protocols. Unfinished historical experiments are not pending work; thesis and publication are separate matters and do not authorize new experiments. See [current state](docs/CURRENT_STATE.md) and [machine-readable closure](docs/state/gen4_domain_direction.json).
- Retained baseline and campaign dispositions: Phase 1 (V9) **COMPLETE / FROZEN**; V11 paired 380-epoch campaign **TERMINATED (2026-12-07)**; GEN3, GEN4.1, GEN4.2 and GEN4.3 **TERMINATED (owner decision 2026-12-17)**; **GEN4.2 V3.1** retained as the **FROZEN PHASE-FINAL BASELINE (2026-12-13)**; **PiezoAI v1.1.0** deployed locally as the sole official 5-crystal-system (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) release (superseding retired `PiezoAI v1.0.0`, Dot Flat, `v1.1-rc1`, and `v1.2-rc1`); PAW discontinued/archived; no terminated campaign may be resumed; no new training/scoring authorized.
- PIEZO category definitions & owner-approved blind-screen revision (`2026-12-15`): Category I denotes credible **dominant crystal-system supported** targets (not certified absolute single-phase purity), and Category II denotes the **Phase-Coexistence / Phase-Boundary Regime** across three parallel subtypes: `Composition-Driven MPB`, `Temperature-Driven Phase Coexistence (PPT)`, and `Impurity / Secondary Phase`. By explicit owner approval, a one-shot label- and prediction-blind physical screen using true diffraction raw counts (`SNR = (y_max - b_med) / sqrt(max(b_med, 1))`, rejecting `.txt` `cps` step-time normalization artifacts) at locked IUPAC/ICH LOQ `X = 10` (`>= 4/6` `Pbam` $1/4\{hkl\}_c$ superlattice peaks with `SNR >= 10` and independent Cu $K\alpha_2$-stripped `(111)_R` and `(222)_R` peaks with `SNR >= 10`) migrated qualifying PPT boundary scans into Category II (`133 Cat I + 23 Cat II`), with all internal CV metrics recomputed without post-hoc threshold tuning.
- Legacy six-profile artificial OOD profiles are **RETIRED** for any future model selection, early stopping, or simulator acceptance; historical frozen scores remain preserved for reproducibility.
- Closed ceramic-XRD case-study sub-project (`2026-12-01`): permanently closed and handed off. Preserve its separate local archive only and never reopen that case-study track or upload any laboratory measurements, sample records, or case evidence to GitHub. This case-study closure is distinct from the host laboratory's own internal PIEZO powder-XRD measurements retained locally as frozen PiezoAI evidence.

<!-- DOCS_SYNC:BEGIN research_status -->
**Historical V9/V10-V11 record (2026-12-07):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **TERMINATED**; execution: **TERMINATED**. Legacy manuscript gate: **NOT_APPLICABLE**.

- V9 evidence is frozen. V10-V11 ended without completing all planned stages; no Phase 2 completion obligation or manuscript gate remains. Current publication readiness requires independent assessment.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_TERMINATED.
- Primary real-world benchmark: **InformedXRD** (seven-system protocol; new scoring locked).
- **RRUFF-1036**: frozen Literature Comparison Dataset. **CNRS-461**: local experimental evaluation domain.
- Target Stage 0: PASS; HPO: PASS; Confirmation: NOT_RUN; Final training: PARTIAL_TERMINATED; Synthetic Test: NOT_RUN; RRUFF scoring: PASS; InformedXRD scoring: PASS.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

The schema-4 generated block above reflects the legacy V10–V11 campaign. For current scientific decisions and evidence boundaries, read [docs/CURRENT_STATE.md](docs/CURRENT_STATE.md).

**Do not:** recollect the structure library, restart cancelled 9,842-parent Optuna or terminated 380-epoch V11 runs, optimize on held-out Test or real benchmarks, reopen archived inversion/DONUT/AutoLab/PAW tracks, or treat planning notes as executed experiments.

## 2. Public-repository data security & privacy rules

- **Zero leakage to Git / GitHub:** Never commit, stage, or report raw XRD scans (`.raw`, `.ras`, `.rasx`, `.xy`, `.xye`, `.xrdml`, `.brml`, `.uxd`, `.mdi`, `.rd`, `.xry`), private phase files, unpublished laboratory measurements, spectrum-level outputs, internal sample IDs, formulations/process conditions, model weights, machine-specific absolute filesystem paths, `_local/` assets, or personal academic/application records.
- **Public scope:** Public documentation and commits may include only code, methods, non-sensitive configs/manifests, and explicitly authorized anonymous aggregate metrics.
- **Local-only test libraries (`CNRS-461`, private `RRUFF-1036`):** Do not run by default and do not report or publish their results externally; run locally only on explicit request.
- **Collaborator data sharing (CUIFA):** Collaborator access to local kits via restricted channels is separate from public GitHub distribution and does not relax held-out evaluation isolation or experiment authorization gates.

## 3. Standing post-run, synchronization & pre-push gates

- **Default post-run synthetic test:** After any explicitly authorized formal training run completes and freezes its validation-selected checkpoint, run held-out Synthetic Test (with validation-only temperature calibration) automatically. Public external benchmarks remain post-freeze and require explicit owner approval.
- **Mandatory docs sync:** For owner-authorized changes to `research_state.json`, run `python scripts/sync_docs.py --write` (never edit `DOCS_SYNC` blocks manually).
- **Mandatory pre-push checks:** Before pushing to `main`, run and pass:
  1. `python scripts/check_public_report_preflight.py --ref HEAD`
  2. `python scripts/sync_docs.py --check`
  3. `python scripts/check_docs_consistency.py --root .`
  4. Affected offline tests (`python -m pytest -q tests/ xrd_robustness/tests/ -m "not data_bound"`; on local Windows where system Python lacks PyTorch, run via `.venvs/xrd_test/Scripts/python.exe -m pytest ...`)
  Never add unreviewed reports to the allowlist automatically.

## 4. Scientific ML & experiment-integrity rules

- **Domain first, AI second:** Ground design in measurement physics, data provenance, and domain-relevant baselines (e.g., matched two-view Dynamic ERM vs Dynamic JS) before adding ablations or model complexity.
- **Seek evidence, not a specific paper:** If a source is inaccessible, search for independent primary evidence; never fabricate support or claim to have read an unread source.
- **Experiment integrity:** Never modify frozen splits, checkpoints, seeds, or evaluation contracts after seeing test results; preserve negative and uncertain results; separate facts from inference; quote numbers directly from machine-readable artifacts.
- **Verify the claim before evaluating it.** Read the latest owner decision, [current state](docs/CURRENT_STATE.md) and the relevant acceptance criteria. Identify the study, version, population, comparator and metric. Assess the original question before considering stronger claims.
- **Use sources according to the question.**
  1. For results, check frozen artifacts, manifests, configs and code against the corresponding [study reports](xrd_robustness/reports/RESULTS.md) or [release acceptance record](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md). Distinguish reported figures from independently reproduced ones.
  2. For scope and status, consult the current decisions and linked state records. Use READMEs as indexes. Archived plans, manuscript notes, `docs/PROJECT_HISTORY.md` and Git history document earlier decisions. They cannot reopen terminated work or impose new acceptance criteria.
- **Before reporting an evidence gap**, name the specific claim and the required evidence, check the [evidence index](docs/CURRENT_STATE.md#evidence-by-question) and linked supplements, and cite what you found. If a source is inaccessible or a search is inconclusive, state what remains unverified. Keep known limits and optional extensions separate from unmet requirements.
- **Reassess on the merits.** When challenged, recheck sources under the same criteria. Explain any correction or why the conclusion holds. Ground publication judgments in comparable studies and the target venue. See the [review procedure](docs/archive/RESEARCH_WORKFLOW.md#reviewing-existing-work).

## 5. Execution, PR hygiene & change delivery

- **Low-interruption bounded execution:** Within an authorized scope, complete implementation, debugging, and verification continuously without pausing for routine substeps; stop only on completion, genuine blockers, resource limits, or material owner decisions. Keep one main working directory and store local artifacts under ignored `_local/`.
- **Deterministic local tasks:** For bounded multi-step local tasks, use `scripts/task_runner.py` with reviewed manifest SHA-256 and `_local/tasks/<task>/` state (`scripts/task_status.py` for inspection).
- **Code-first budget:** Default deliverable is verified code/config/tests plus concise commit/PR notes. Reuse canonical homes (`docs/CURRENT_STATE.md`, `AGENTS.md`, `README.md`, `docs/PROJECT_HISTORY.md`). Do not add narrative diaries or duplicate status docs; record a `PROJECT_HISTORY.md` entry only for genuine scientific pivots.
- **Anti-duplication & long-term cleanliness:**
  1. Search existing repository modules and scripts before writing any new script or tool.
  2. Reuse mature software, parsing, simulation, training, and evaluation components first.
  3. Maintain a single authoritative entry point for each capability; remove superseded duplicates when replacing an implementation.
  4. Clean up temporary intermediate artifacts (checkpoints, caches, scratch spectra, temp logs) promptly after temporary experiments finish.
  5. Merge phased conclusions into authoritative documents (`docs/CURRENT_STATE.md`, `docs/PROJECT_HISTORY.md`) rather than creating standalone summary files.
  6. Do not accumulate temporary `PLAN`, `SUMMARY`, `STATUS`, or `handoff` Markdown files.
  7. Never recreate or re-enable officially replaced or retired components (`PiezoAI v1.0.0`, Plan D sidehead, staging candidates, or terminated campaigns).
- **Direct edit vs PR:** Small, explicitly authorized maintenance goes directly to `main` with verification. Reserve PRs for substantial model/protocol/split/security changes or frozen-artifact updates. Automatic Codex review is disabled; arrange deliberate review when warranted.
- **Historical context:** Earlier terminated Phase 2 plans (`docs/CURRENT_STATE.md#historical-phase-2-plan-paired-jserm-380-total-cap-terminated`, `archive/server_migration/phase2_paired_plan.json`) and archived GEN4.3 protocol (`docs/archive/GEN4_3_DATA_PROTOCOL.md`) are preserved for provenance only and carry no execution authorization.

## Local PIEZO asset governance (2026-12-17)

The PIEZO structural catalogue (187 frozen + 9 verified COD CC0 monoclinic ABO₃ perovskites), verified v1.1 physics simulator (`piezo_simulator_archive_v1`), `GEN4 V3.1` base model, and official **PiezoAI v1.1.0** release are frozen for local maintenance (2026-12-17). Catalogue entries, admission decisions, and verified compiled structures are distinct. Source checks and composition-consistent pairing are build gates, not evidence of an experimentally confirmed phase boundary. No new data generation, training, scoring, or campaign resumption is authorized. All superseded v1.0.0 and staging artifacts are retired. Structure inventories, raw spectra, weights, and provenance records remain local.
