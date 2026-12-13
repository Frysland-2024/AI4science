# AGENTS.md — Research Agent Operating Rules

**2026-12-13 OWNER DECISION: GEN4.3 application-first data protocol v2.** Independently measured target-domain accuracy, stability and practical usability are primary. Independently sourced known/equivalent structures and pretraining exposure are not standalone training HOLD reasons, including exact composition/structure overlap with the final measured domain after independent-source and sample/batch review; the owner does not require structure-disjoint primary real-spectrum evaluation; known-structure fresh independent-perturbation development validation is conditionally eligible, not unseen-structure evidence. Preserve sample/batch/test-derived information isolation and all GEN4/GEN4.1 frozen protocols; see docs/GEN4_3_DATA_PROTOCOL.md. Candidate admission only; no formal split, training, scoring or large-scale rendering authorization.


**2026-12-13 closure update:** GEN3 semi-retired; full GEN4 split retained for normal Val/Test; legacy OOD historical only; independent MD diagnostic retained. See docs/GEN4_2_CLOSURE_AUDIT_20261213.md. No new held-out scoring or training authorized.

**2026-12-13 OWNER DECISION: LEGACY SIX-PROFILE OOD RETIRED.** Supersedes all earlier prospective selection and optimization instructions. The six artificial OOD profiles have zero weight in new model selection, early stopping, simulator acceptance and optimization. No routine new legacy OOD campaigns. Preserve historical code, frozen scores and protocols for reproducibility; the already running Gen4.1 legacy campaign is not hot-patched. Its independent retrospective selection uses fixed normal train-law validation spectra, pooled single-spectrum crystal-system Macro-F1, lower NLL then earlier step for ties; nominal is diagnostic. This is a mid-run exploratory revision, not preregistered evidence or instrument calibration. No held-out Test or real test data for selection. Gen4.2 must not optimize legacy OOD scores. Future training must explicitly implement the new validation contract before launch. No extra training epochs or new test scoring authorized by this decision.


## Current research status

**Repository scope (owner-confirmed 2026-12-04):** `main` is the sole active branch for the PXRD recognition/classification project and its two research phases. The YIXIN ceramic-XRD collaboration and its working materials belong to the separate completed collaboration branch; do not merge that branch into main or treat its work as PXRD phase progress. Keep existing closure references for provenance only. Routine PXRD documentation maintenance goes directly to main; no persistent auxiliary worktree or branch is needed by default. The GPU-native engineering candidates remain isolated on their own branches until formal Stage 0: Gen 1 pinned at 169e3f0 on perf/v11-gpu-native-20261205 (fallback), and Gen 2 (owner-accepted 2026-12-05 as the primary engineering backend candidate) on perf/v11-gen2-20261205. Do not merge them into main merely to record an execution preference.

<!-- DOCS_SYNC:BEGIN research_status -->
**Research status (2026-12-07):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **INCOMPLETE**; execution: **TERMINATED**. Manuscript status: **BLOCKED_PENDING_PHASE2**.

- Phase 1 establishes method effectiveness and is interim evidence only, insufficient for a standalone paper. The complete research contribution requires Phase 2 scale-up, optimization and competitive real-domain evaluation.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_TERMINATED.
- Primary real-world benchmark: **InformedXRD** (seven-system protocol; new scoring locked).
- **RRUFF-1036**: frozen Literature Comparison Dataset. **CNRS-461**: local experimental evaluation domain.
- Target Stage 0: PASS; HPO: PASS; Confirmation: NOT_RUN; Final training: PARTIAL_TERMINATED; Synthetic Test: NOT_RUN; RRUFF scoring: PASS; InformedXRD scoring: PASS.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

**2026-12-12 OWNER DECISION: TARGET-DOMAIN PRIORITY (supersedes conflicting earlier roadmap priorities).** See [advisor feedback and scope decision](docs/GEN4_DOMAIN_SCOPE_DECISION_20261212.md) and `gen4_domain_direction.json` at repository root. PIEZO/ABO3 measured crystal-system recognition is the final goal; OPXRD-98 and extreme OOD are not dedicated optimization targets. Gen4.2 is a conditional closure audit, not mandatory retraining. Space-group recognition and lattice-parameter prediction remain optional independent domain extensions, not mandatory thesis deliverables. Gen4.1 existing authorization and frozen protocols remain unchanged. No new execution authorization.



Current campaign status (2026-12-12): V11 paired campaign TERMINATED; Gen3 completed and frozen; Gen4 LK aggregate results recorded on the isolated research branch; Gen4.1 MP9 owner-authorized resumption SCHEDULED_NOT_STARTED for 2026-12-13 01:00 Beijing time (2026-12-14 fallback, 01:00-12:00 windows). Only the previously approved 35-epoch Gen4.1 campaign, default post-freeze Synthetic Test and its previously approved public external comparisons are authorized; Gen4.2 remains a future simulator-improvement candidate only; Gen4.3 is the owner-confirmed domain-specific direction (planning/data preparation only). The schema-4 generated block above describes the legacy V10-V11 campaign, not the later generations. See docs/CURRENT_STATE.md for the current decision and evidence boundaries.

**Gen4 roadmap (owner-confirmed 2026-12-12):** Gen4.2 is reserved for the existing simulator-improvement direction; Gen4.3 is the functional-electroceramics/ABO3 domain-specific crystal-system classification direction. Follow the [Gen4.3 scope and evidence boundaries](docs/CURRENT_STATE.md). This is a research-direction record, not permission for new training, formal scoring, or changes to frozen evaluation sets.

For structured status changes, edit `research_state.json` only after owner approval and evidence review, then run `python scripts/sync_docs.py --write`. Do not edit generated blocks manually. Scientific interpretation remains in `docs/CURRENT_STATE.md`; frozen artifacts remain authoritative for results. Use `docs/PXRD_SUPERVISION_FRAMING.md` for manuscript framing.

**Do not:** recollect the existing structure library, restart owner-cancelled legacy 9,842-parent Optuna, optimize against held-out synthetic test or real RRUFF, reopen archived parameter inversion/DONUT/AutoLab tasks, or treat planning as executed experiments.

**Historical:** earlier V11 HPO, training and benchmark plans below preserve their original context and evidence. They are not current execution instructions unless a new owner decision explicitly reactivates them.

## Milly Sc-XRD sample identity: owner-confirmed interpretation (2026-11-19)

- **Sc-1**: nominal Na0.5Sc0.5TiO3, calcined at 1000°C and sintered at **1175°C**. **Sc-2**: same nominal composition, calcined at 1000°C and sintered at **1200°C**. Treat these as **two distinct sintered samples / conditions**, as the owner has expressly directed.
- Both Rigaku exports contain the instrument field `*FILE_SAMPLE "SC54-260915C1"`. This is **not** a basis for questioning whether they are distinct samples: the La/Eu/Ho/Lu exports also reuse a single instrument sample field across different compositions. Keep original metadata intact; do not infer physical sample identity from an operator-entered label.
- **Standing owner correction:** Do **not** revisit, speculate about, or ask the owner/Milly/YIXIN to re-prove whether Sc-1 and Sc-2 are different sintered samples. Previous agent claims that identical instrument IDs created a sample-identity blocker were an overinterpretation and are **superseded**.
- **2026-12-01 owner decision: Milly/YIXIN ceramic-XRD assistance is CLOSED / HANDED OFF.** Do not initiate further literature searches, CIF screening, fitting, experiments or proactive follow-up. Reopen only on a new explicit owner decision. Preserve the sample-identity rule above and uncertainty about phase assignments. See [evidence and handoff](docs/MILLY_SC_XRD_NEGATIVE_RESULTS_2026-11-19.md#2026-12-01-closure-and-handoff). The separate two-phase PXRD project is unchanged: Phase 1 evidence is preserved; Phase 2 is deferred.

**Phase 1 narrative rule (2026-12-04):** use [the scientific narrative](docs/PXRD_SUPERVISION_FRAMING.md) and frozen results: known parent provenance as extra supervision, controlled two-view ERM vs JS, gains with limitations. Schopmans 2023 and Xing 2025 are methodology/interpretation references only, not Phase 2 scoring targets; no new experiments to reproduce them. Do not equate percentage gains with publication criteria.

## Phase 2 operating principle (2026-12-05 paired revision — TERMINATED 2026-12-07)

**Owner termination decision (2026-12-07):** The 380-epoch paired V11 JS/ERM campaign below was partially executed (19.93 active GPU hours; 4×2 HPO-Lite PASS selecting `A0 / λ=12`; paired final training stopped at ERM epoch 60 / JS epoch 70) and is now **TERMINATED** — do **not** resume it. The entire Phase 2 JS plan is being redesigned from scratch. Preserve all completed receipts, frozen Phase 1 results, standalone epoch-85 ERM evaluations, and 2026-12-07 diagnostic/forensic audits as historical evidence; any new Phase 2 training requires a fresh redesigned plan and separate owner authorization.

Historical 380-epoch campaign authority (terminated, retained for provenance): [paired scientific plan](docs/CURRENT_STATE.md#phase-2-current-plan-paired-jserm-380-total-cap-execution-deferred) and [machine plan](server_migration/phase2_paired_plan.json). The fixed 4×2 HPO-Lite retains 180 epochs; JS and matched two-view CE-only Dynamic ERM receive up to 100 each at the same predeclared seed. **The historical campaign cap was 380 epochs; it is not an active budget.** The previously discussed 200-epoch follow-on allocation, extra seeds and follow-on decision rules are removed from current scope; future training requires a new owner decision and revised plan. No independent ERM HPO, no held-out score/seed-driven decisions. Preserve frozen Phase 1 and documented earlier RRUFF use.

RTX 4060 / Gen 2 remains the local preparation target; Gen 1 fallback, CUIFA/cloud contingency only. Scope has changed since the historical 480 local/overnight preparation. Old Stage 0 or approval must not be reused, and old run/scoring launch routes fail closed. The legacy plan can be inspected with `python server_migration/phase2_campaign.py --plan`; it is not active. The paired Gen 2 Stage 0 PASS is scoped to the exact accepted candidate identified in CURRENT_STATE.md; it does not certify a different checkout. Follow its separately authorized Windows schedule only through the matching source-bound gates. No cloud spend or held-out scoring is authorized by this plan.

## Research collaboration and data sharing (owner-confirmed 2026-12-04)

- CUIFA is an authorized research collaborator, not merely an external compute provider. The owner permits sharing the complete AI4science research execution kit with CUIFA, including source code, datasets, caches, model checkpoints, and private RRUFF evaluation inputs and labels, via restricted sharing.
- Do not remove, redact, split, or otherwise restrict the RRUFF payload solely because a kit is being delivered to CUIFA. Preserve existing checksum manifests when the payload is unchanged.
- Collaborator access and experimental data isolation are distinct. Continue to enforce the existing held-out evaluation protocol: RRUFF must not be used for training, HPO, confirmation-based selection, or model selection. Access permission does not authorize formal experiment execution or alter evidence gates, frozen protocols, or research status.
- This authorization does not extend to public distribution or other third parties, and does not override applicable third-party data licenses or confidentiality obligations.

## Standing post-run evaluation, local-test privacy, and GitHub sync (owner-confirmed 2026-12-09)

- **Default post-run synthetic test:** Once any authorized formal training run completes and freezes its best synthetic-validation checkpoint, automatically run held-out **Synthetic Test** evaluation (with validation-only temperature calibration) by default, without requiring a separate repeat approval.
- **Local experimental test libraries (`CNRS-461` and private `RRUFF-1036`):** Treat the owner's own local `CNRS` and private `RRUFF` collections strictly as **local-only experimental test libraries**. Do **not** run them by default, and do **not** report, reference, or publish their results in external documentation, manuscripts, public reports, or GitHub result summaries. Run them locally only when explicitly requested for a specific check.
- **Public external benchmarks:** External public comparisons (such as InformedXRD and OpenAlphaDiffract `RRUFF-734`) remain strictly post-freeze and require explicit owner approval per campaign/run.
- **Post-run GitHub sync:** After every completed formal run and post-freeze evaluation, sync sanitized, public-safe aggregate results (strictly excluding private `CNRS`/`RRUFF-1036` domains, local filesystem paths, raw weights, and `_local/` assets) to GitHub after passing `python scripts/check_public_report_preflight.py --ref HEAD`, `python scripts/sync_docs.py --check`, and `python scripts/check_docs_consistency.py --root .`.

## Mandatory documentation synchronization

Every agent working on this repository must read the latest main-branch `research_state.json` and `docs/CURRENT_STATE.md` before changing research status. For material, evidence-backed and owner-authorized status changes, update the JSON source, run `python scripts/sync_docs.py --write`, then `python scripts/sync_docs.py --check` and `python scripts/check_docs_consistency.py --root .`. Include the source and all changed generated documents in the same commit. Verify CI when available; report any unexecuted or failed checks explicitly. Never hand-edit generated blocks, infer authorization from a status change, or rewrite frozen evidence. Routine code changes and brainstorming do not justify changing research status. If execution tools are unavailable, render the exact managed blocks deterministically and disclose which checks could not be run; do not claim validation.

## AI+X / Scientific ML research design (ACTIVE; owner-confirmed 2026-11-27)

**Domain first, AI second; compare existing methods before decomposing a model.** For AI+X and Scientific ML, prioritize a real domain question and the value of solving it over the appearance of a complete ML experiment template.

- Understand the physical phenomenon, measurement process, data, target task and domain requirements before choosing an architecture. Read relevant primary literature and, when material, inspect its actual inputs, processing, outputs, evaluation and limitations.
- **Seek evidence, not a specific paper (owner-confirmed 2026-12-01).** If a target source is inaccessible, identify the exact scientific information needed and search for independent, relevant primary or equivalent evidence through alternative terminology, citations, languages or historical studies. Verify what each accessible source actually establishes; do not claim to have read the missing source or assume equivalence. If evidence is still insufficient, state the gap and stop rather than inventing support. See the ceramic-XRD methodological retrospective in [PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md#2026-12-01-陶瓷-xrd-协作结项与科研方法复盘).
- Establish domain-relevant existing methods as the primary comparison (Baseline Comparison). Select credible conventional or ML methods appropriate to the same scientific task, available information, evaluation units and metrics; explain what a comparison can establish. Keep conditions comparable and distinguish changes in input information from changes in processing strategy.
- Use ablation studies as optional, question-driven supporting evidence for mechanism or component contribution, not a default experiment structure. Do not invent Only/Full groups simply because a proposed model has multiple branches or modules; ablation does not replace comparison with existing methods.
- Require physical and methodological meaning: distinct algorithmic branches do not necessarily receive independent physical information. For example, multi-channel SRS images already encode chemical contrast as well as spatial context; a 2D network is not a physically pure spatial-only control. Compare well-defined data-processing strategies instead.
- For research proposals, prioritize WHAT and WHY, with HOW in support: articulate the domain problem, precedents, proposed method and meaningful evaluation. Define feasible inputs and prediction targets, and defer unnecessary architectural or experimental details until the data and question justify them.
- Historical lesson from the owner's PXRD and SRS discussions: the useful comparison is between scientifically meaningful methods or learning strategies (e.g., matched Dynamic ERM vs Dynamic JS consistency for PXRD), not merely splitting modules into Aug-only / Cons-only or Spectral-only / Spatial-only groups. This is a prospective design principle, not a claim that historical ablations were invalid.

This standing principle complements UNDERSTAND → PLAN → EXECUTE in `docs/RESEARCH_WORKFLOW.md`. It does not alter the frozen PXRD results, existing protocols, evidence boundaries, current status, or execution authorization.

## Low-interruption execution and local organization (2026-12-04)

- Infer discussion versus bounded execution from the owner request. Complete authorized implementation, debugging and verification without asking about routine substeps; retain all scientific, evidence, budget and execution gates. Report material exceptions and results, not repetitive waiting notices. A completed discussion or deferred task need not create another experiment.
- Keep one main working directory; store completed collaboration material and historical local receipts inside the ignored local area, not in additional sibling folders or the public repository. Preserve existing historical commits and files rather than merging obsolete research plans or confidential collaboration data into main. Do not create new persistent worktrees by default.

## Long-horizon autonomous execution and termination (2026-12-05, owner-confirmed)

For authorized research, coding, debugging, testing and local computation:

- Default to continuous execution rather than progress-only reporting. After each successful tool call, determine and execute the next authorized step.
- Monitor long-running processes using process state, logs and result files. Fix independently resolvable errors and revalidate.
- Intermediate success, a running process, or a single tool wait timeout is not task completion. Progress updates do not end execution; continue when the runtime permits.
- End only when the task is complete, a genuine unresolved blocker exists, an explicit resource limit is reached, or a material owner decision is required. Do not require repeated continue or take-over prompts for routine steps.
- If platform or tool limits prevent continuation, preserve completed steps, current state, remaining steps and a concrete recovery entry point; report the actual blocker and never represent unfinished work as complete. Do not claim unattended background monitoring unless an actual supported execution mechanism has been started.
- Preserve scientific integrity, budget and formal experiment authorization boundaries; do not expand scope or bypass gates.

For bounded deterministic local workflows, use `scripts/task_runner.py` with an explicitly reviewed manifest SHA256 and ignored `_local/tasks/<task>/` state. Query with `scripts/task_status.py`; inspect failures or stale locks before recovery. This is not an authorization or sandbox mechanism, and does not replace scientific gates or AI judgment.

## Minimal operating protocol

- Before pushing changes to main, run the dependency-free public-report preflight against the exact commit: `python scripts/check_public_report_preflight.py --ref HEAD`. The local pre-push hook (`.githooks/pre-push`) enforces this for main when installed; remote/API writers must perform equivalent commit validation. Never automatically add unreviewed reports to the allowlist. Retain all normal CI checks and run affected offline tests before pushing.

1. Read `docs/CURRENT_STATE.md`, current issues #61/#55, relevant code, and machine-readable evidence; check for newer conflicting execution decisions.
2. Execute only the specifically authorized, smallest necessary change. Protect frozen results, dataset splits, checkpoints and local worktrees.
3. Verify tests/logs before claiming completion. Distinguish code merged, data collected, data ready, model trained and benchmark validated.
4. Update `docs/CURRENT_STATE.md` only for **material** scientific or execution changes. Add a concise decision entry to `docs/PROJECT_HISTORY.md` only for genuine direction changes, not routine brainstorming.
5. Keep public README focused on present method, verified results and reproducibility. Preserve detailed historical evidence in reports, archived documents and Git history.

## Code-first PR and documentation budget (ACTIVE)

- **Default deliverable:** changed executable code/configuration, scoped tests, and a concise PR description. Routine work does **not** create a Markdown plan, status recap, technical memoir, agent handoff or experiment diary.
- **Reuse canonical homes:** current scientific/execution truth → `docs/CURRENT_STATE.md`; agent instructions → `AGENTS.md`; public overview → root `README.md`; **genuine** research pivots, rejected hypotheses or material interpretation corrections → `docs/PROJECT_HISTORY.md`; reproducible scientific evidence → existing experiment reports, manifests and logs. Do not repeat one status across several files; link to the authority.
- **History is not a task log.** Preserve meaningful FerroAI → PXRD → V11 reasoning, failed experiments and uncertainty, but leave routine engineering chronology in commits and PRs. Do not append a new `PROJECT_HISTORY.md` entry for each attempt, fix or conversation. A history edit requires a brief `Research decision:` explanation in the PR body.
- **New narrative docs are exceptional:** first consider an existing file; a PR adding a new narrative Markdown needs `Docs rationale:` explaining why existing homes are insufficient. Multiple new documents or unusually large prose additions require `Docs exception:` justification. These strings are PR-review contracts, not a request to produce another report.
- **Never hide evidence to meet a budget:** scientific result JSON/CSV, frozen protocols, final experiment reports and archived negative evidence remain available and may be added when necessary; do not rewrite or delete them to satisfy document-count thresholds.
- **Implementation must be real:** a `feat:`/implementation PR must contain source/config/test changes, not merely plans, Issues, summaries or prose. Do not claim training/benchmark completion without execution evidence. Docs-only changes should have a docs-oriented PR title.
- **Review, do not autonomously consolidate:** PR Hygiene + Docs Consistency produce deterministic errors/warnings; potential near-duplicates and research semantics need human review. Never automatically delete history or rewrite scientific claims to make the checks green.

## Change delivery policy (ACTIVE)

- **Default for small, explicitly authorized maintenance:** edit `main` directly and verify the narrow change. This covers routine CI/config tidying, documentation corrections, minor tests, housekeeping and other low-risk repairs. Do not create a new branch, PR, handoff issue or narrative document merely to carry out these tasks. Record the change with a concise Git commit.
- **Code review delivery:** automatic Codex review is disabled for this repository to avoid repeated credit-exhaustion notifications. For material-risk PRs, arrange one deliberate independent review of the ready diff after CI passes; request Codex review only when useful and quota is available. This does not waive review or any CI gate.
- **Reserve PRs for material risk or review:** substantial research/model code changes, new or changed experimental protocols, dataset/split or benchmark contracts, changes to frozen artifacts, security-sensitive changes, or any modification that requires independent review. A PR is not a substitute for scientific evidence or owner approval.
- **Verification and transparency:** read the latest repository authority before changing anything; make only the requested diff, run applicable automated checks, verify the resulting commit and report any test/permission limits honestly. Do not claim an Action or local task was stopped without checking its actual runtime state.
- **Preserve history without clutter:** Git commits and existing issues/PRs provide the engineering audit trail. Keep genuine scientific changes and negative findings in existing canonical evidence; do not generate a new PR or Markdown history record for mundane maintenance.

## Historical full agent policy and enduring safeguards

The following is retained for provenance and technical safeguards. **Any superseded historical execution instruction is non-operative. ACTIVE/NEXT labels in dated historical sections refer only to their original dates; current execution authority is docs/CURRENT_STATE.md.** The current section above and newly authorized work take precedence.

---

## 1. Source-of-truth hierarchy

When sources disagree, use the following order unless a new scientific decision explicitly supersedes it:

1. Frozen configs, machine-readable results, run records, manifests, and code relevant to the claim.
2. `docs/CURRENT_STATE.md` for the current project state and scientific framing.
3. Current evidence / reporting / framing documents, especially:
   - `docs/PXRD_SUPERVISION_FRAMING.md`
   - `docs/PXRD_EVIDENCE_CLOSURE.md`
   - `docs/PXRD_METHOD_DETAIL_EVIDENCE_CLOSURE.md`
   - `docs/PXRD_RESULT_REPORTING_STANDARD.md`
4. `xrd_robustness/reports/RESULTS.md` and linked machine-readable result artifacts.
5. Package and repository READMEs.
6. `docs/PROJECT_HISTORY.md` and Git history for why the project changed.
7. Conversational summaries or recollection.

Historical documents explain evolution; they do not override current state.

## 2. Mandatory first step for project questions

For questions about progress, current method, results, next steps, project identity, or historical decisions:

1. inspect the latest relevant commits;
2. read `docs/CURRENT_STATE.md`;
3. read only the evidence files needed for the question;
4. for historical questions, consult `docs/PROJECT_HISTORY.md` and relevant commits;
5. do not answer from conversational memory alone.

A recent commit does not automatically change the scientific state; inspect what changed.

## 3. Evidence-routing rules

### Project state / implementation / provenance
Start from the repository and tracked evidence.

### Local-only assets
If the question depends on local checkpoints, ignored datasets, running jobs, or machine-specific outputs, inspect an authorized local environment. Do not infer local state from Git alone.

### Literature novelty / related work
First define the exact repository claim, then search primary literature. When important, inspect the paper, supplement, code, and dataset rather than relying on titles or snippets.

Separate:
- what a source explicitly claims;
- what its implementation/data demonstrate;
- and what is an interpretation.

### Experimental results
Read the underlying CSV/JSON/result record before quoting exact numbers. Recompute or aggregate when needed; do not reconstruct exact values from memory.

### Mathematical checks
Use exact symbolic or numerical verification when precision materially affects the conclusion.

### Public communication
Ground figures, reports, manuscripts, and summaries in repository evidence. Presentation convenience must not alter scientific claims.

## Historical thesis restart proposal (2026-11-03; execution instructions superseded by 2026-11-21 results freeze)

**The project lead explicitly restarted the undergraduate thesis.** This newer decision supersedes the 2026-10-26 *no new research* execution instruction below, which remains historical evidence only. Active project: PXRD seven-system classification, retained same-parent Dynamic JS consistency, improving absolute RRUFF experimental classification performance. **Phase 1 deliverable is a runnable versioned new simulator integrated and tested in `xrd_robustness/`, not a literature-only report** (implementation task [Issue #53](https://github.com/Frysland-2024/AI4science/issues/53)). Inspect/reuse SimXRD/Pysimxrd, GSAS-II, ML4pXRDs and selected equivalents; do not copy broken or label-changing operators. Retain old simulator, frozen configs, datasets and old outputs. **Only after simulator implementation passes tests, compare architectures** (ResNet-18-GN+JS vs CNN11+JS). No architecture training as part of Phase 1. The separate `research_bridge` code lane still has an old protected-path allowlist and cannot autonomously modify `xrd_robustness/`; do not misrepresent a GitHub Issue as executed code. For current truth read [CURRENT_STATE](docs/CURRENT_STATE.md) and [simulator candidates](docs/PXRD_SIMULATOR_CANDIDATES_2026-11-03.md).

---

## Historic thesis scope — decision dated 2026-10-26 (superseded for execution on 2026-11-03)

The sole current undergraduate thesis line is to write up and defend the completed PXRD seven-crystal-system classification study. Its scientific question is whether simulator-known same-parent measurement equivalence, used as relationship supervision, improves classification over matched Dynamic ERM. The controlled ResNet-18-GN Dynamic JS vs Dynamic ERM study is complete and frozen; **no new experiments are in current thesis scope**.

Report the frozen evidence with its limits: simulated OOD Macro-F1 gain +5.46 percentage points across five matched seeds; RRUFF-301 K=1/2/5 as few-shot evidence; CNRS-318 with its low absolute accuracy and uncertainty; and the parent-budget result as post-main supplementary evidence that does not support a numeric structure-saving claim.

PR #46 is a **partial, archived synthetic parameter-inversion exploration**, not evidence for the classification method. It scored 42 models and 8,085 records; the q-accuracy gate passed 0/42 and the per-DOF cell-MAE constraint passed 41/42. Its PR43 held-out parents had already been evaluated; new-architecture stress and real RRUFF validation were not run. Do not claim inversion superiority, real-domain validity, independent confirmation, or exact reproduction of XQueryer, SimXRD-4M, CPICANN, or PyWPEM.

Parameter inversion, lattice recovery, Forward Loss, DONUT-related workflows, automatic refinement, and the ferroelectric pre-refinement proposal remain **Archived / Inactive**. The 2026-10-23 classification scale-up plan and Issue #49 are **DEFERRED**, not current tasks or thesis acceptance gates. PR #46 is closed unmerged; Issue #44 is closed as not planned. A historical plan, issue, code directory, or earlier authorization does not reactivate work. Reopen a direction only after a new explicit decision is recorded in [docs/CURRENT_STATE.md](docs/CURRENT_STATE.md) and [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md).

## 5. Current PXRD framing guardrail

The current hierarchy is:

- **Project and thesis:** supervised learning / PXRD seven-crystal-system classification; Phase 1 through V9 is completed interim evidence; Phase 2 V10-V11 is incomplete and deferred. Only completion of Phase 2 and evidence review enables a full manuscript; Phase 1 alone is insufficient.
- **Research question:** whether simulator-retained same-parent identity can provide additional relationship supervision beyond class labels.
- **Method core:** structured / relational supervision from simulator provenance.
- **Concrete realization:** JS consistency regularization.
- **Completed Phase 1 evidence:** simulated OOD, RRUFF few-shot adaptation, CNRS zero-shot, and the supplementary parent-budget study, each described with its task-specific limits.
- **Archived / inactive:** quantitative parameter inversion, Forward Loss, DONUT-related work, and automatic refinement.
- **Phase 2 (deferred execution):** scale-up, simulator upgrade, training retuning, architecture comparison and a same-cohort InformedXRD seven-system evaluation. RRUFF-1036 is frozen for literature comparison only; CNRS-461 is experimental only. Preserve completed preparation; resume only by explicit authorization.

Do not casually relabel the whole project as robustness research, representation learning, domain adaptation, computer vision, or physics-informed ML. See `docs/PXRD_SUPERVISION_FRAMING.md`.

## 6. Experiment-integrity rules

- Do not reopen a CLOSED evidence question without a changed scientific claim or new contradictory evidence.
- Do not alter frozen test data, selected checkpoints, seeds, metrics, or hyperparameters after seeing final results.
- Do not add a new loss/model/experiment merely to make the story look stronger.
- Preserve negative, uncertain, and cross-zero statistical results.
- Distinguish headline performance, supporting reliability evidence, and strict statistical audit according to `docs/PXRD_RESULT_REPORTING_STANDARD.md`.
- A local engineering change is not automatically a scientific change.

## 7. Repository write-back rule

Important scientific discussion must not remain only in chat.

Update the repository when a discussion changes:

- project identity or scientific framing;
- active vs archived method;
- experiment protocol, frozen configuration, or evaluation role;
- interpretation of a major result;
- evidence status;
- next-step research direction;
- the public explanation of how the project evolved.

Write-back destinations:

- **Current truth:** `docs/CURRENT_STATE.md`
- **Major research evolution:** `docs/PROJECT_HISTORY.md`
- **Result change:** relevant report + machine-readable artifact + `CURRENT_STATE.md`
- **Framing change:** relevant framing/evidence document + `CURRENT_STATE.md`
- **Workflow change:** this file and/or `docs/RESEARCH_WORKFLOW.md`

Minor tutoring, brainstorming, and wording alternatives do not require repository write-back.

## 8. Decision-record format

For a material project decision, preserve:

```text
Date
Question / previous assumption
New evidence or reasoning
Decision
What changes now
What does NOT change
Status: ACTIVE / ARCHIVED / CLOSED / FUTURE
Relevant files / commits
```

The purpose is to preserve the real research path, including false starts and corrections, for scientific and retrospective writing.

## 9. Default working loop

```text
Read current state
      ↓
Inspect relevant evidence
      ↓
Research / analyze / execute
      ↓
Separate fact from inference
      ↓
Make the smallest justified change
      ↓
Validate
      ↓
Write material decisions/results back to the repository
```

The goal is a reproducible chain from question → evidence → decision → repository record.
