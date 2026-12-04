# AI4science 2026-11-03 — Linux GPU migration + bounded one-command V11 Optuna

<!-- DOCS_SYNC:BEGIN research_status -->
**Research status (2026-12-04):** PXRD seven-crystal-system classification. Phase 1 (through V9): **COMPLETE**; Phase 1 evidence: **FROZEN**. Phase 2 (V10-V11): **INCOMPLETE**; execution: **DEFERRED**. Manuscript status: **BLOCKED_PENDING_PHASE2**.

- Phase 1 establishes method effectiveness and is interim evidence only, insufficient for a standalone paper. The complete research contribution requires Phase 2 scale-up, optimization and competitive real-domain evaluation.
- Issue #61: CLOSED_LOCAL_SCOPE; local preflight: PASS. Issue #55: OPEN_DEFERRED.
- Prospective benchmark: **RRUFF-Cu1011**.
- Target Stage 0: NOT_RUN; HPO: NOT_RUN; Confirmation: NOT_RUN; Final training: NOT_RUN; Synthetic Test: NOT_RUN; RRUFF scoring: NOT_RUN.
- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.
<!-- DOCS_SYNC:END research_status -->

This launcher guide is a technical reference, not authorization to execute. See [CURRENT_STATE.md](../docs/CURRENT_STATE.md).

**2026-12-04 delivery-first direction (design only):** reuse the JS-only HPO/final path for a single final real-domain literature comparison; no mandatory ERM or data-budget experiments. V11 matched ERM is optional if surplus compute and separate approval permit; current runner is JS-only and the optional path is not implemented or run. CUIFA is optional. The current hardware-specific HPO approval gate, final budget enforcement and locked scoring/export require implementation/verification before cloud execution. See the [current Phase 2 plan](../docs/CURRENT_STATE.md#phase-2-delivery-first-plan-2026-12-04-owner-confirmed-direction-execution-deferred). Older launch instructions are historical, not cloud authorization.

## Phase 2 cloud readiness (implementation candidate, execution still deferred)

The target Stage 0 schema supports the actual host/GPU; the legacy Cuifa schema remains restricted to its original hardware. Run/final require a cloud budget JSON and separate stage approval containing `cloud_budget_config_sha256` for its exact bytes. The ledger tracks estimated instance wall-clock charges across process restarts; `hourly_rate` is the total instance tariff, not a per-GPU tariff. HPO independently caps cumulative billed GPU-hours at the approved HPO limit even if the overall study budget is larger. Validation panel creation checks the budget between profiles and rendered batches. Budget pause saves the last complete optimizer state; long Validation or setup can overrun a soft deadline. The Windows dispatcher reserves up to five minutes before its hard process timeout. Neither a process exit nor a simulated stop confirms that provider billing ended.

`phase2_delivery.py` provides model freeze, RRUFF contract/preflight, separately approved RRUFF scoring and archive export. Independent V11 synthetic Test uses prepare-test (contract only, no held-out inputs) and score-test (separate owner approval bound to the contract and model freeze). The proposed Test protocol mirrors the six OOD profiles and paired-softmax aggregation, fixed render seed 20260721, FP32 and first frozen final seed; all 23,245 distinct Test parents, frozen shard and cache-index hashes, no Test-driven selection. Review and authorize the exact contract before scoring. RRUFF scoring also requires the completed Test receipt, with synthetic_test_score_sha256 pinned in its independent owner approval. No scientific score has been produced. No real held-out evaluation, provider API integration, target Stage 0 or cloud execution has been performed. Do not use the historical launch examples below as current authorization.

### Single campaign entry point (owner decision 2026-12-04)

After target Stage 0 and real RRUFF evidence dispositions, use phase2_campaign.py --campaign PATH --output PATH. The single campaign JSON has schema v11-phase2-campaign-v1, approved=true, approved_by, date, stages=[hpo_confirmation, final, synthetic_test, rruff, export], and files entries (path, sha256) for budget, stage0, source_snapshot, manifest, inputs, provenance and labels. Stage receipts derive automatically from this exact owner authorization, not separate manual approvals. Lower-level CLI commands retain their evidence gates. Missing evidence, changed inputs, exhausted budget or incomplete stages stop the campaign; no score-driven branching. The provider stop adapter remains simulated, and a mid-scoring interruption requires integrity review, not automatic rescoring. No campaign approval is supplied by this repository.

### Provider-neutral preparation (2026-12-04)

No cloud provider is selected. No vendor-specific shutdown implementation is enabled. Target Stage 0 is available via bash start_server.sh --stage0 --output ABSOLUTE_PATH --max-minutes N (after authorizing rental/preflight cost); it checks actual CUDA, full cache integrity, bounded physical training throughput, checkpoint/prefetch replay and all 23,245 Validation parents over six profiles. This is a target-only acceptance tool; no local synthetic fixture can issue its real PASS. The duration cap is not a provider billing cap.

The newer 2026-11-09 Validation panel index (payload .7), not the incompatible 2026-11-03 archive, is eligible for reuse: all twelve array SHA256 checks passed locally; the three differing renderer file hashes are newline-only. The existing version allow-list plus exact remaining identity fields and source-byte normalization check are required; never bypass array hashes.

Cu1011 source replay reproduced all 1,011 frozen float32 spectra exactly from original RAW/DIF bytes, 0 mismatches, 19 repaired rows, one duplicate-theta group. Gemmi 0.7.5 and spglib 2.7.0 independently resolved the crystal-system family of all 134 nonstandard symbols (24 distinct symbols). All RAW wavelengths are inferred Cu from DIF/physical evidence; 34 RAW-DIF cell differences and four mixture/impurity flags remain, two explicit mixture ratios unknown. This is reference-label/source verification, not independent structural refinement or direct wavelength measurement. Reviewed-with-limitations receipts are accepted only through the single owner campaign with exact evidence hashes (include source_review in files). No scores or owner authorization were created by the audit.

### Final local integration acceptance (2026-12-04)

Local RTX 4060 engineering-only probe passed: actual V11 paired physical Train batches (16 parents), exact model/optimizer/loss checkpoint replay, and six cached Validation profiles on 16 canonical Validation parents each. No formal Stage 0 or held-out scoring was run. Scheduled Validation interrupted by budget is now explicitly pending in the optimizer checkpoint; resume completes the same scheduled evaluation without an extra optimizer update, including at the final step. A fixture regression test exercises that exact case.

Cloud operator sequence (provider undecided): select a single CUDA GPU and adequate CPU/RAM/disk; transfer the private kit and verify SHA256SUMS.txt; confirm provider-side billing stop/cap; execute bounded target Stage 0; prepare the one campaign authorization with actual tariff, total cap, source review and receipt hashes; run phase2_campaign.py on the prepared target; retrieve and SHA-check the delivery archive before releasing storage. No actual target PASS, provider stop confirmation, or spending approval is implied by this guide. A local GPU receipt is not a cloud target receipt.

## Historical cuifa launch safety — 2026-11-10 (NOT_RUN, fail closed)

**Latest source-only transfer:** After committing the exact code, run
`python server_migration/create_migration_bundles.py --source-only` in the existing
`E:\\AI4science` worktree. The code-only archive
`_local/server_migration_20261103/source_snapshot_current.zip` and its
`source_snapshot_current_receipt.json` are rebuilt and SHA-verified from
the **current Git commit**. Both immutable Train gradient JSON reports are
required members. This operation **does not** package or change any 154,975
PeakTables or structure shards. Existing older `source_snapshot.zip` files
are **stale, do not transfer them as current code**. To use the source-only ZIP,
the target host still needs the separately authorized/prepared full data cache.
Verify a copy with
`python server_migration/verify_source_snapshot.py --archive <path-to-current-zip>`.

The two frozen Train-report SHA pins refer to the original Windows CRLF evidence
bytes. Git may check these JSON files out with LF endings, so the runner normalizes
line endings to CRLF only for those two provenance checks. It does not rewrite the
reports; source-manifest, package, and Stage 0 log hashes remain raw-byte SHA256s.

**Stage 0 approval is mandatory before any HPO** even if invoking Python
directly rather than the PowerShell launcher. Stage 0 is completed on **cuifa's
machine**, not this laptop. A PASS JSON receipt must be generated there using
actual evidence for five distinct checks: `peak_cache`, `cuda_train`,
`full_validation`, `resume_parity`, `throughput`. Each has
`{"status":"PASS","path":"<existing log>","sha256":"<log SHA256>"}`.
The receipt must contain:
`schema="ai4science-cuifa-stage0-v1"`, `status="PASS"`, cuifa
`hostname`, actual `gpu_name` matching PyTorch CUDA device 0,
`completed_at_utc` with timezone and age <=30 days,
`batch_size_parents=16`, `validation_parent_count=23245`,
`validation_profile_count=6`, `runner_sha256` matching
the current code in the experiment contract, `source_manifest_sha256`
and `simulator_config_sha256` from the contract, plus
`science_identity_sha256` from the complete gradient science identity,
and **measured**
`train_parents_per_second` and `validation_profile_parents_per_second`
(the latter counts one parent evaluated under one profile). The receipt
is rejected on wrong host/GPU, missing logs, changed hashes or stale timestamp.
Do not manufacture a PASS: `-Mode smoke` alone is **not** full Stage 0.

A **separate, explicit owner approval JSON** must contain
`schema="ai4science-v11-hpo-approval-v1"`,
`decision="APPROVE_CUIFA_V11_HPO"`, `approved_by`,
`runner_sha256`, `stage0_receipt_sha256` (SHA256 of the entire finished
Stage0 receipt), and `approved_gpu_hours`. The gate estimates total HPO
plus two confirmation-seed GPU hours from actual measured throughputs:
8 x 50 full Train-parent epochs + 2 x 100 confirmation epochs, six-profile
Validation every 10 epochs, **plus 30% planning buffer**.
It rejects insufficient approved hours. Estimates are not guarantees;
owner must review real metrics and any overhead beyond the model.

Only after Stage0 and explicit human review:
```powershell
powershell -ExecutionPolicy Bypass -File server_migration/start_windows.ps1 -Mode hpo -Stage0Receipt "C:\\path\\stage0_receipt.json" -HpoApproval "C:\\path\\hpo_approval.json"
```
Both files must be present on **cuifa**, not generated automatically by plan
mode; direct `one_click_v11.py --mode run` requires the same two flags.
The default `--max-gpu-hours 12` is a **per-invocation session limit**,
not the total-HPO approval and not a preemptive guarantee to the millisecond.
The training loop checks the deadline between each *completed optimizer step*,
atomically saves `last.pt` and retains the Optuna trial as RUNNING for exact
resume on renewed authorization. A full Validation computation in progress
cannot be interrupted at optimizer-step boundaries and may overrun the
deadline. On resume, use the frozen same science options and new authorized
session; never report a paused trial as COMPLETE. Final training remains a
separate authorization step.

> **ACTIVE 2026-11-10 — R-FIRST V11 HPO; LAPTOP GRADIENT WORK CLOSED; AWAIT CUIFA STAGE 0/HPO.** The authoritative Train gradient scale is the FIRST [108,478-parent whole-Train audit](gradient_gate_v11_train_108478.json), with A0 r=0.0681726422271 (6,780 batches, fingerprint pinned). Rather than copying V9's numeric lambda=60, transfer the historical Validation-winning **R=1.754115** as a reference: lambda=R/r≈25.73 on V11 A0. Main HPO SEARCH FOCUS is **R=lambda*r_A0** (nominal target 0.05..2, actual after lambda minimum R≈0.20452..2), corresponding to **lambda 3..29.33728156**. R=2 is a design limit, NOT a universal safety threshold. The [second 704-parent Train-only combined-gradient report](gradient_gate_v11_v9style_train_108478.json) is immutable **supplementary safety evidence**, not the primary lambda-range selector. The cuifa runner reconstructs its portable gradient_gate.json from BOTH SHA-pinned JSONs (no laptop GPU run or repeated 108,478-parent sweep). Four A0–A3 architecture comparisons use a COMMON reference lambda≈25.73, then multivariate TPE jointly searches lambda log-float / middle stride {2,4} / kernel {5,9} on frozen 23,245-parent six-profile Validation; default **8 trials**, not 12. Using the same A0 reference R does NOT imply equal actual R across different architectures. Tests, data, physics, batch16/micro16 and fixed optimizer remain unchanged; cuifa Stage0, formal HPO, independent-seed confirmation, final training, synthetic Test and RRUFF remain NOT_RUN. Stage0 budget approval is still required. Prior discussions of copying V9 lambda [0.3,60] or hard-cutting at R=2 are historical; neither is the current HPO protocol.

> **2026-11-10 measured laptop Batch default (ACTIVE):** Effective `--batch-size 16` plus `--microbatch-size 16` (no accumulation) is already the unchanged `one_click_v11.py` default. Under RTX 4060 Laptop/8GiB and 12-worker/4-queue/64-cache prefetch, this ran 256 Train-only optimizer steps (4,096 independent-parent exposures) at ~162.10 parents/s with PyTorch allocated peak 0.419GiB. All four A0–A3 architectures passed short 16:16 CUDA steps. Short hardware-ceiling tests passed physical batch 384, but 448+ terminated before acceptance and 384 was NOT verified for sustained training. **Do not automatically raise effective batch**, because both the historical whole-Train gradient audit and the new V9-style safety gate are bound to effective batch16; raising it is a new science/optimizer choice, not a pure VRAM tweak. Cuifa 4070 Ti SUPER Stage0 and HPO remain NOT_RUN. Source: [CURRENT_STATE.md](../docs/CURRENT_STATE.md), [Issue #55](https://github.com/Frysland-2024/AI4science/issues/55). The historical `.10` descriptions below predate the completed `.11` gradient run; use current-state evidence for execution.

> **HISTORICAL FIRST R GATE — R-based design restored above (this exact original report is still authoritative evidence). V11 TRAIN-ONLY GRADIENT GATE COMPLETED ON LAPTOP (2026-11-10; HPO NOT_RUN).** The current, independently verified, Git-published [whole-Train gradient evidence](gradient_gate_v11_train_108478.json) is the required input for cuifa's automatic Optuna HPO. Source/Train fingerprints are frozen; the 20,480-stratified-parent, 20-epoch A0 ERM **warmup** is distinct from the complete **108,478-Train-parent, 6,780-batch gradient scan**. Unweighted trunk JS/CE gradient-norm median **0.0681726422** and alignment cosine median **-0.0204393** yield a frozen **lambda_js ∈ [3.0, 29.337281564301204]** design prior: weak [3,4.4005922], medium [4.4005922,14.6686408], strong [14.6686408,29.3372816]. This is a *gradient-effect calibration*, **not** Validation-selected optimum. At lambda=60 the chosen bound is exceeded, but no conclusion about real-domain relative performance follows. Final evidence SHA256: `7f6c759f5c6fea7fe855ab579ce2d0dd6771f7edbab815db9339c4e25eb1d020` (Git commit `8d7c7a6`).

> **HISTORICAL .10 cuifa HPO integration (superseded):** pull the same source commit/manifest, run target-machine Stage 0, then the existing authorized V11 `--mode run` automatically reads the Git-tracked evidence, verifies the portable scientific fingerprint, imports it as immutable `gradient_gate.json` and runs fully automatic multivariate Optuna on **lambda_js ∈ [3,29.3372815643]**, **middle_stride ∈ {2,4}**, **kernel_size ∈ {5,9}**. **No Train gradient warmup/sweep is repeated on cuifa.** HPO trials still require ≥50 complete 108,478-parent epochs. This entry supersedes older `.10` statements below claiming the laptop gradient scan was NOT_RUN; cuifa HPO, confirmation, final, Test and RRUFF remain NOT_RUN. Previous local failed attempts (overstrict CE plateau; confusing 1,280 warmup versus 6,780 gradient steps) are recorded and fixed in [Issue #55](https://github.com/Frysland-2024/AI4science/issues/55).
> **HISTORICAL V11 .10 — Fully automatic, TRAIN-gradient-guided 3D Optuna TPE (2026-11-10; CODE/TEST PASS, GPU HPO NOT_RUN).** The previous .9 fixed six-trial design is superseded. Fixed: AdamW LR=2e-4, cosine-to-5%-floor over the same 100-parent-epoch horizon, WD=1e-4; ResNet-18-GN blocks/channels/head; effective batch=16. Exactly THREE freely optimized scientific parameters: JS lambda (log-float, constrained by a TRAIN gradient-derived window within the absolute safety bounds [3,120]), middle stage stride (categorical 2/4, outer transitions 4/4), and residual kernel (categorical 5/9). These form the A0–A3 2x2 peak-preservation hypotheses inspired by SimXRD-4M; Bin Cao did NOT directly establish our optimum ResNet stride/kernel combination.

> **HISTORICAL .10 norm-ratio-only gradient gate (superseded):** Train-only A0 Dynamic ERM learns with at least FIVE and at most TEN complete shuffled 108,478-parent epochs. Require learned-state sampled Train accuracy >=0.30 and CE <=1.85, or stop HPO. On that learned model, visit ALL 108,478 unique Train parents exactly once and measure FP32 full-backbone gradients for unweighted CE and paired-view JS, preserving batchwise ratios plus whole-Train aggregate gradient norms. The median ratio defines a weak-to-strong relative gradient-influence search window (weighted JS/CE 0.05–2.0), clipped to lambda [3,120]; reject windows narrower than 2x. Historical lambda60 is only an anchor if inside the independently derived range. The training-only gate is hashed, versioned and required at confirmation/final/handoff; it is not a Validation score and does not touch held-out Test/RRUFF.

> **HISTORICAL .10 Optuna design (superseded candidate range/trial count):** enqueue the four A0–A3 matched-lambda architecture controls first, to report effects of stride, kernel and their interaction at equal exposure. Then multivariate TPE freely proposes the remaining THREE-parameter combinations within the frozen gradient/architecture bounds. Default EIGHT candidates; allowed 6–12. No predetermined lambda30/90 second stage. Every HPO candidate trains at least FIFTY full parent epochs (339,000 steps at batch16), with full six-profile Validation every TEN and ranking based on checkpoints from epoch50 onward. Confirmation uses 2 independent seeds and final uses 3 seeds, each with a 100-epoch maximum and min50/patience3 checks/min_delta0.002. All three stages share the 100-epoch cosine horizon so 50-epoch trials do not decay LR to floor prematurely. Earlier .8 5/10/10 budgets and .9 six fixed combinations are historical. No model, simulator or TEST/RRUFF performances are claimed by this code change; full gradient Gate/HPO on GPU is NOT_RUN.

> **CPU engineering:** user-selected cross-platform default 12 prefetch workers / 4 batches / 64 cached PeakTables / native threads1 (Windows, direct Python and Linux), with explicit overrides. This profile was measured only on the Windows Ryzen 9 7945HX; cuifa/cloud CPU throughput and RAM must still pass Stage 0 before heavy HPO. Effective batch16 remains fixed as scientific optimizer choice; microbatch/accumulation are engineering knobs. Existing 3.64GiB frozen Validation arrays from .7/.8/.9 may be reused under v11-gradient-gated-optuna-20261110.10 only after identity and file-SHA audits. Isolated code checkout: 45 server_migration tests + 2 subtests PASS; the full 108,478-parent CUDA gradient sweep has NOT been executed.
> **CURRENT EXECUTION STATUS (2026-11-09): LOCAL PREFLIGHT PASS; GPU GATE TRANSFERRED.** The `.3` source snapshot passed local package verification, `start_server.sh --plan`, merged-shard/parent-isolation and cache readiness, current manifest reconstruction, one-batch CPU ResNet/CE+JS smoke, `--records-path` adapter smoke, and deterministic prefetch parity. Follow-up CPU and local CUDA interrupted-vs-uninterrupted synthetic training regressions also pass through the trainer's shared checkpoint save/restore helpers; the CUDA regression used this laptop's RTX 4060 with PyTorch `2.13.0+cu126`. The source payload contract is now `v11-prefetch-validation-20261109.5`; the already verified `.3` kit does not contain these follow-up changes and must be regenerated before transfer. These small laptop CPU/CUDA checks do **not** establish target Linux CUDA readiness. Target Linux GPU smoke, throughput/resource measurement, full Validation GPU access, and real trainer/prefetch checkpoint-resume/RNG acceptance remain **BLOCKED / NOT_RUN and assigned as Stage 0 of [Issue #55](https://github.com/Frysland-2024/AI4science/issues/55)**. HPO remains separately gated by GPU/budget approval. **Do not execute the `--run` / HPO / final-training launch commands below.** See [`docs/ISSUE61_LOCAL_PREFLIGHT_20261109.md`](../docs/ISSUE61_LOCAL_PREFLIGHT_20261109.md).

> **Historical implementation reference below:** commands and local receipts describe the 2026-11-03 migration proposal, not current execution approval. Target-GPU readiness is tracked in Issue #55 Stage 0; do not launch without its current receipt and separate authorization. Issue #61 records the local package/CPU preflight only.

2026-11-03 HISTORICAL LOCAL STATE: 154,975 MP-ID structures split 108,483 train / 23,246 Validation / 23,246 Test, with complete ideal PeakTables. ResNet-18-GN A0_R1 won the previous V10/14,060 single-seed architecture study, but it is NOT a V11/154,975 checkpoint.

## Private files
- source_snapshot.zip: V11 source/config/tests + ResNet code + new one_click_v11.py.
- structure_shards.zip: all 154,975 source parent structures and provenance.
- peak_cache_bundle.zip: all 154,975 precomputed ideal PeakTables plus 131,729 train/validation runner records.
- a0_reference_checkpoint.zip: historical V10 single-seed A0_R1 checkpoint and run evidence. REFERENCE ONLY, not a ready V11 model.
- `source_snapshot.zip` includes a versioned member manifest with SHA256 for every source file. `start_server.sh` rejects missing, stale, altered, or incomplete snapshots and verifies an extracted staging tree before copying it into `~/research/AI4science`.
- bundle_manifest.json / SHA256SUMS.txt: archive and launcher SHA256s. Transfer `start_server.sh`, `verify_source_snapshot.py`, and `payload_contract.py` beside the four ZIPs and SHA256SUMS.txt.
- `create_migration_bundles.py` resolves project files from its own Git worktree and restricts the bundle destination to that worktree; it does not source code from the main checkout or a separately staged project tree.

Keep private source data/checkpoints OFF public GitHub. Obey Materials Project and XQueryer terms.

## On rented Linux GPU server
Choose a GPU-enabled Linux image with Python 3.11 and CUDA-compatible PyTorch. Transfer all four ZIPs, SHA256SUMS.txt, start_server.sh, verify_source_snapshot.py, and payload_contract.py together by private SCP/SFTP. From the transfer directory run:

    bash start_server.sh --plan

This unpacks archives into ~/research/AI4science, checks ZIP SHA256, original 154,975 structure IDs/parent isolation, PeakTable manifests/sizes, and prints the frozen HPO design. It DOES NOT run training.

When the above passes and GPU budget is approved, run exactly one command:

    bash start_server.sh --run

This rechecks data, installs scientific requirements into the selected Python environment, runs CPU one-batch V11/ResNet-A0/JS smoke, then automatically searches using Optuna TPE:
- Fixed architecture: original ResNet-18-GN A0, 13,008,839 parameters (not an unproven CNN11 replacement).
- Dynamic same-parent JS. V11 TCH pseudo-Voigt online rendering from pretrained ideal-reflection PeakTables.
- Formal training pool: all 108,478 unique TRAIN parent groups (108,483 MP IDs; five aliases deduplicated). Full HPO Validation: all 23,245 independent parent groups (23,246 MP IDs, one alias deduplicated), six OOD profiles. No 896-parent sampling for formal model selection. Frozen seed 20260721. Locked Test/RRUFF inaccessible.
- Executable `.8` CLI defaults (NOT_RUN): six HPO trials x five parent epochs (33,900 steps per trial at effective batch16), two confirmations x ten epochs (67,800 steps per seed), and three final seeds x ten epochs. Complete six-profile Validation every parent epoch. The later **performance-first v2 active research plan** (NOT YET IMPLEMENTED) instead proposes matched JS/ERM 50-epoch convergence pilots and 12 HPO candidates per method. Neither plan is a finished experiment; see Issue #55.
- Parameters: LR 5e-5 to 3e-4, JS lambda 15 to 120, AdamW weight decay 1e-6 to 1e-3, cosine-vs-constant schedule. First Optuna trial is the old A0_R1 recipe, reevaluated on the NEW data and V11, not treated as a prior score.
- Deterministic full-Validation paired spectra are generated ONCE per profile, cached as immutable memory-mapped .npy arrays (~3.64 GiB total for 6 profiles x 2 views x 23,245 x 3,501 float32 samples), SHA256-indexed and reused across every candidate/seed. Half-written profiles are rebuilt; mismatching completed profiles fail closed. SQLite study, frozen trial contract, checksummed checkpoint, validation history, final JSON and safe resume.
- max_gpu_hours default 12 is a soft stop before new trials, NOT a hard spending cap or a background shutdown.

Output: ~/research/AI4science/server_runs/v11_a0_js_optuna/

## Scientific / implementation boundaries
The local package test verified ZIP integrity, 154,975 source records/parent isolation, and V11 two-view ResNet A0 one-batch forward+backprop on CPU. Full 155k PeakTable cache file count, hashes and manifest were separately audited on the laptop. FULL OPTUNA EXPERIMENT HAS NOT RUN ON A RENTED LINUX GPU.

The existing generic xrd_robustness.training.runner does not implement the full architecture-conditioned cosine HPO. New server_migration/one_click_v11.py implements a separate bounded A0 trainer with validation and checkpoint recovery. It must pass Linux CUDA + memory + throughput smoke before formal unattended operation can be considered production proven.

Do NOT claim the old V10 validation 0.7318 has been achieved under V11/new data. Do NOT use the frozen Test or real RRUFF to tune. Final RRUFF paper-aligned protocol remains a later stage; full unique-parent Validation is now mandatory for HPO selection; independent seeds on the same Validation still do not constitute external real-domain evidence.

Recommend inspecting 32+ GiB RAM, 16+ GiB GPU memory, and at least 20 GiB spare disk (including ~3.64 GiB for frozen Validation panels) as initial planning targets; actual machine sizing and cloud runtimes have not been measured. Original Windows E-drive scripts are in source_snapshot under reference_windows_resnet_joint and are NOT used by this workflow.

Changing HPO budget/search parameters after starting a study triggers an immutable-contract error. Use a separately named new study rather than silently overwriting old trials.

**Scope verified (2026-11-03):** The actual 131,729-record train/validation manifest was checked row-by-row: train 108,478 unique parents, Validation 23,245 unique parents, all 7 systems, alias exclusions 5/1, no overlap. Four automated regression tests pass; direct V11 simulated-vs-cached scores matched exactly on a seven-parent six-profile smoke fixture. This does NOT mean full validation GPU scoring or Linux cloud HPO has run.


## Unified prefetch and GPU training path (draft update, PR #67)

The same deterministic pipeline is now selected for **all V11 GPU stages**, not
only Validation:

- TRAIN: a bounded set of 4 `spawn` CPU workers (defaults: `--prefetch-workers 4
  --prefetch-batches 3 --native-threads 1 --worker-peak-cache 512`) lazily
  load ideal-peak NPZ into per-worker LRU caches and render same-parent dynamic
  pairs concurrently with the GPU forward/backward pass. SHA256 material-ID
  worker sharding and native thread policy are reused from the earlier
  `training_prefetch.py`.
- GPU: pinned CPU input buffers, asynchronous H2D transfers, BF16 forward
  when supported, stable FP32 CE + JS arithmetic, finite-gradient assertion,
  and periodic last/best checkpoints.
- VALIDATION: the same V11 prefetch workers render all **23,245 parent-disjoint
  groups** over six fixed OOD profiles exactly once. The paired float32 spectra
  are SHA-indexed and memory-mapped for repeated batched GPU evaluation.
  FP32 inference is the default for consistent HPO ranking. Optional
  `--validation-bf16` requires separate parity verification.
- RESUME: CPU can schedule ahead, but the checkpoint saves the RNG state
  *after the last completed optimizer step*, never the later prefetched RNG
  state; resumed experiments can reproduce parent selection.
- OPTUNA: `bash start_server.sh --run` uses this shared loop for six trial
  configurations plus two-seed confirmation.
- FINAL: after a completed HPO study, a separate explicit
  `bash start_server.sh --final` runs three predetermined independent seeds
  (default 49,280 optimizer steps each) with the **same optimized pipeline**.
  It saves `final_training_summary.json` but does not evaluate RRUFF/Test.
  The final stage is NOT automatically started before confirmation.
- Do **not** transfer or run an older four-ZIP kit unchanged. Regenerate the
  private snapshot from the reviewed worktree so its versioned manifest and
  all member hashes match the current `payload_contract.py`; update
  `SHA256SUMS.txt` with the launcher and verifier files too.

**Validation level:** integration code and regression tests are committed
to GitHub, but the authorized laptop is offline. The new pipeline has NOT yet
been executed through the full GPU parity/throughput/resume tests or the rented
Linux server. Do not claim it is a fully tested production runner.


### Optional portable precomputed full Validation panels (2026-11-03)

On the local RTX 4060 laptop, all 23,245 independent Validation parents under
all six V11 OOD profiles were rendered and SHA-indexed successfully. A separate
GPU FP32 engineering scoring pass evaluated all six profiles with UNTRAINED
model weights; these are NOT scientific model performance results. The data
contains 3,906,277,296 bytes in 12 paired-view .npy arrays.

The package_validation_panels.py script can generate optional integrity-checked
validation_panel_bundle.zip. If this fifth ZIP is present and SHA256SUMS.txt
includes its checksum, start_server.sh --run automatically extracts it into
~/research/AI4science/server_runs/v11_a0_js_optuna/validation_panels_v11 once.
The HPO runner rechecks exact renderer/source/parent identity and every array
SHA before reuse. Without the optional ZIP, the original four-ZIP one-click
workflow still works and regenerates frozen Validation panels on the server.
Never treat the simulated Validation data as held-out Test or RRUFF evidence.

This optional cache remains private; do not upload it to public GitHub.


## Native Windows HPO → Linux final training (2026-11-09)

The **same** V11 simulator, ResNet-A0, same-parent JS loss, frozen 108,478
training parents and 23,245 Validation parents are used on both platforms.
This is an *execution split*, not a new research protocol or a second model.

**cuifa Windows desktop candidate:** RTX 4070 Ti SUPER 16 GiB VRAM,
32 GiB RAM. CPU/SSD not yet measured. CUDA PyTorch, Optuna and the Python
package must be installed in a suitable Windows Python 3.11 environment.
The complete private `xrd_robustness/data/merged_154975_v11` source/cache,
frozen manifest and matching source snapshot must be present, and remain
outside public GitHub. Do not restart old 9,842-parent Optuna.

**2026-11-09 V11 scaled parent-epoch training budget (source contract `.8`, NOT_RUN):** To avoid selecting hyperparameters after only one parent pass, the **new CLI defaults** for the active `epoch_shuffle` mode are **5 full TRAIN-parent epochs per HPO trial**, **10 per confirmation seed**, and **10 per final seed**; full six-profile Validation is checked every parent epoch by default. At effective parent batch **16**, one epoch is `ceil(108478/16)=6,780` optimizer steps, therefore HPO **33,900 steps/trial** (6 trials), confirmation **67,800 steps/seed** (2 seeds), and final **67,800 steps/seed** (3 seeds). At other effective batches, each stage recomputes steps from `ceil(108478/batch)`. A parent draws *two* independently disturbed XRD views for the same-parent CE+JS objective; a parent epoch is **not** the same unit as a SimXRD spectral epoch. Existing `--hpo-steps`, `--confirm-steps`, `--final-steps` and `--eval-every` explicit CLI overrides remain available, but experiments must freeze and report their actual choices. This change scales the planned optimizer updates from **215,640** to **542,400** across the full default 6+2+3 run sequence (about **2.52×**, excluding Validation and simulator overhead), not a measured duration or a claim of equal compute with SimXRD-4M. No target-GPU HPO has started or been authorized. The default 12-hour `max_gpu_hours` is a **soft stop between trials/seeds**, not a hard mid-trial cap; obtain representative cuifa Stage-0 measurements and explicit budget authorization first. An existing `.7` private source kit is stale; regenerate/hash-verify the `.8` payload, and do not resume an already-created study with a mismatching experiment contract. See [Issue #55](https://github.com/Frysland-2024/AI4science/issues/55).

**SimXRD-4M hardware reference (literature; checked 2026-11-09, not a V11 measurement):** Bin Cao et al., *SimXRD-4M* (ICLR 2025), §4.2 p.7, explicitly report PyTorch training on **GeForce RTX 3090 (24 GB VRAM)**, **not RTX 3070**; their shared settings were batch size **128**, learning rate **2.5e-4**, up to **50 epochs**, and early-stopping patience **3**. The paper does **not** establish how many 3090 cards were used or any V11 runtime/compatibility result. The cuifa **4070 Ti SUPER (16 GB)** has less VRAM and the V11 same-parent paired-view workload/batch meaning differs, so do **not** transfer the paper's batch size, throughput, or feasibility assumptions; use the Stage-0 measured batch/microbatch, peak VRAM, CPU-prefetch/RAM, full Validation and resume gates in Issue #55. Primary source: [ICLR 2025 official PDF, §4.2](https://proceedings.iclr.cc/paper_files/paper/2025/file/b04843d76c9f090beca55f335c4ea6bf-Paper-Conference.pdf).

From the repository root, using native PowerShell (no WSL/Ubuntu required):

```powershell
powershell -ExecutionPolicy Bypass -File server_migration/start_windows.ps1 -Mode plan
powershell -ExecutionPolicy Bypass -File server_migration/start_windows.ps1 -Mode smoke
# Only after explicit owner approval and complete Stage-0 hardware / resource /
# full-Validation / resume acceptance; plan/smoke do not authorize formal HPO:
powershell -ExecutionPolicy Bypass -File server_migration/start_windows.ps1 -Mode hpo
# Once all 6 trials + 2 independent confirmation seeds really complete:
powershell -ExecutionPolicy Bypass -File server_migration/start_windows.ps1 -Mode export
```

`smoke` checks CUDA two-view forward/backprop and two-worker rendering parity,
but is **only a bounded smoke**, not a completed Stage 0. With 16/32 GiB,
measure GPU peak memory, Windows RAM/commit, SSD free space, full six-profile
Validation accessibility, GPU/CPU throughput and interrupted resume *before*
authorizing HPO. If batch or prefetch settings change, keep the contract and
optimization exposure fixed across trial comparisons and record the change.

The native launcher defaults to two prefetch workers, two queued batches and
256 cached PeakTables per worker on the candidate 16/32 GiB desktop. Non-default
runner options may be forwarded via `-RunnerArgs` and must then be repeated
for final training.

Export creates private `_local/v11_hpo_handoff.zip`: verified Optuna database,
trial JSON evidence, selected and confirmation checkpoints and their hashes,
original experiment contract, and a compact Validation index. It intentionally
excludes frozen Test / RRUFF and the large simulated Validation `.npy` arrays.

For **cloud Linux final training**, rebuild the full private source kit using
the current source snapshot contract (not the old `.5` kit), transfer the
HPO ZIP into the same kit directory, and add its SHA256 to
`SHA256SUMS.txt` as `<64-hex-sha>  hpo_handoff.zip`.
Run `bash start_server.sh --plan` first (handoff ZIP may already be present),
then **only with separate final-training authorization** run:

```bash
bash start_server.sh --final
```

The final launcher imports the hash-verified handoff, regenerates full
Validation panels if they were not separately supplied, checks every paired
panel SHA against the frozen HPO identity, then revalidates Optuna trial scores,
the selected checkpoint, both confirmation checkpoints and the full
contract before starting three final seeds. If cross-OS rendering is not
bitwise identical, the correct response is **BLOCKED**, not to weaken hashes:
transfer the existing separately SHA-verified `validation_panel_bundle.zip`
as an optional kit asset, with its own line in `SHA256SUMS.txt`.

As of V11 payload contract `.8`, Windows HPO and Linux final may vary
only CPU prefetch workers, queued batches, worker-cache size, native threads
and the local GPU-hours soft stop. All differences are audited. The scientific
effective/micro batch, sampling mode, training budgets, source, simulator,
model, validation and selected hyperparameters remain frozen. Worker-count
rendering parity is tested. Test/RRUFF scoring remains separate.


### V11 parent coverage and batch profiling (.8 current; .7 historical tests)

- Default `epoch_shuffle` makes every complete train epoch cover each of the
  **108,478** independent parents once, including a possibly short last batch.
  Restarting at any optimizer step deterministically recovers the permutation.
  `random_batch` is retained only as an explicit alternative; it does not
  guarantee coverage across steps.
- Default effective `--batch-size 16` processes 16 parents / 32 XRD views
  per optimizer step. The **currently implemented .8 CLI default (NOT_RUN; superseded by the separate v2 research plan)** is
  **33,900 steps** (5 parent epochs); confirmation and final are both
  **67,800 steps** (10 epochs) per seed. Validation runs every **6,780 steps**.
  These planned defaults rescale with batch size using `ceil(108478 / batch)`.
  Legacy .7 one/two-epoch figures describe historical engineering tests only.
- `--microbatch-size 8 --batch-size 16` performs two backward passes with
  parent-count-weighted CE + JS and only one clip/optimizer step; it reduces
  activation memory without changing effective parent batch or exposure.
  Microbatch size is still recorded in the frozen experiment contract.
- Stage 0 can run a bounded Train-only, non-HPO batch check:
  `powershell -ExecutionPolicy Bypass -File server_migration/start_windows.ps1
  -Mode benchmark -Python path\to\python.exe`.
  For an 8GB laptop, direct command example:
  `python server_migration/benchmark_windows_v11.py
  --cases 4:4,8:8,16:8 --warmup 1 --steps 2`.
  Output gives parent/s, measured-step latency, CUDA allocated/reserved
  memory and disk free. Tiny smokes do not certify cuifa's 4070 Ti SUPER.


### Unified CPU prefetch default — Windows, Linux and future cloud

Owner decision (2026-11-09): **12 prefetch workers / 4 queued batches /
64 cached PeakTables per worker / native_threads=1** is the universal
engineering starting point. This applies to the native Windows launcher,
`python server_migration/one_click_v11.py` directly, and the Linux
`bash start_server.sh --plan|--run|--final` launcher on rented cloud
servers. There is no automatic worker downgrade based on CPU model/RAM;
explicit `--prefetch-workers`, `--prefetch-batches`,
`--worker-peak-cache`, `--native-threads` overrides remain available.
The Linux prefetch smoke also follows an explicitly overridden worker
count instead of hardcoding four. HPO/final study contracts record the
actual choices, and resumed jobs must remain scientifically consistent.

The **12/4/64/1 performance numbers come only from the Ryzen 9 7945HX
Windows laptop**. Linux/cloud throughput and memory stability are not
yet demonstrated; measure the target machine in Stage 0 before
authorizing full-duration training. Rebuild the private source snapshot
and associated SHA256SUMS after this default change. Neither an
untested cloud deployment nor a `--plan` is a completed GPU training run.

### CPU prefetch tuning — local Ryzen 9 7945HX (2026-11-09)

Only **engineering resource settings** changed. TCH pseudo-Voigt rendering,
the fixed 108,478-parent Train pool, deterministic epoch shuffle, two views,
ResNet-A0, CE+JS and the frozen six-profile Validation are unchanged.

On the user's **Ryzen 9 7945HX (16 cores/32 threads), Windows, 32 GiB RAM,
RTX 4060 Laptop**, Train-only CPU paired-render sweeps with identical
SHA256 outputs measured 2/2: **52.83**, 4/2: **84.82**, 6/3: **116.54**,
8/4: **140.15** parents/s (48 batches; 64-item caches); additional
80-batch sweeps yielded 8/4: **144.60**, 10/4: **165.50**,
12/4: **181.49** parents/s. Short measurements are not HPO estimates.

More importantly, actual **CPU+GPU paired ResNet-A0/JS optimizer** comparisons
at effective/microbatch=16, native_threads=1 and deterministic
`epoch_shuffle` yielded 4/2/128: **82.43** parents/s (128 measured steps);
8/4/64: **136.64**, 10/4/64: **149.14**, 12/4/64:
**168.08** parents/s (160 measured steps). GPU step compute was about
0.036–0.048 seconds; most overhead was waiting for the CPU renderer.
12 workers' minimum sampled available RAM was **10.25 GiB** in the 160-step GPU benchmark. A later 12-worker 512-step + complete six-profile Validation acceptance **PASS** took 129.88s for training+scoring (earlier 4-worker full-Validation acceptance: ~183.17s, not load-matched); the lowest available RAM was only **5.80 GiB**, with GPU temperature at most 58°C and total VRAM usage at most 2,594MiB. The launcher warns when startup free RAM is below 14 GiB; close heavy background apps before HPO.
Paired-view hashes matched exactly across every CPU comparison; no Test or
RRUFF data were used. Rates can vary with thermals, background load and
the parent mix; full multi-hour durability is not established by these sweeps.

`start_windows.ps1 -CpuProfile auto` now selects the **conservative
12-worker / 4 queued batches / 64 cached PeakTables per worker /
native_threads=1** profile on **all Windows hosts**, including cuifa's desktop, without CPU-model,
core-count or installed-RAM branches. `-CpuProfile conservative` explicitly
forces this laptop-validated setting; `-CpuProfile ryzen7945hx` and
`-CpuProfile performance12` remain equivalent aliases. There is no
automatic low-memory worker fallback; current free RAM is still checked
and warned about at launch.

For cuifa's stronger but as-yet unmeasured CPU, the **optional,
experimental** `-CpuProfile aggressive16` enables **16 workers /
4 queued batches / cache 32 / native_threads=1**. It is not assumed faster
or approved for formal HPO until cuifa-host CPU+GPU benchmark, complete
six-profile Validation and restart/memory checks. On 16 workers the
HPO launcher refuses startup with <18 GiB free RAM; the conservative
12-worker profile warns below 14 GiB free RAM. Any
individual `-RunnerArgs` resource flags take precedence without resetting
the other flags. These exact settings are frozen on HPO start/resume; Linux
final may override only already-authorized runtime CPU-resource settings.

To profile a *different* Windows host without GPU training or Optuna:
```powershell
& .\.venvs\xrd_test\Scripts\python.exe server_migration/benchmark_windows_v11.py --cpu-only --worker-cases 4:2,8:4,12:4,16:4 --steps 80 --batch 16 --cache 32 --output _local/v11_cpu_host_profile.json
powershell -ExecutionPolicy Bypass -File server_migration/start_windows.ps1 -Mode plan -Python .\.venvs\xrd_test\Scripts\python.exe
```
The real `plan` confirms the resolved profile and effective experiment
contract; neither command authorizes or starts HPO. If moving to cuifa,
run this CPU-only benchmark **on cuifa itself**, then compare 12 vs
16 workers under GPU load and select a fixed resource profile before
starting her HPO study. The user reports that cuifa's CPU is faster than
the local Ryzen 9 7945HX, but a faster CPU alone does not guarantee
16-worker superiority with the same 32GiB RAM. Recreate the private source snapshot after changing
the launcher or benchmark script; old kit hashes cannot be reused.


### Approved unattended HPO dispatch (interface only; not a launch authorization)

The existing server_migration/controlled_dispatcher.py now consumes the **same** private Stage 0 schema used by one_click_v11.py: ai4science-cuifa-stage0-v1. A separate, manually authored ai4science-v11-hpo-approval-v1 JSON is required; its receipt SHA, runner SHA, approver and approved GPU hours must match. The dispatcher locks the source commit and host, verifies five Stage 0 evidence files, and forwards both approval paths to the native PowerShell launcher. The V11 runner performs the stricter scientific identity, timestamp and measured-hours checks before any Optuna work. A bounded dispatcher timeout is an additional stop, not a promise of checkpoint completeness.

The following is only a **future example after cuifa Stage 0**. Do not execute on the laptop or fabricate PASS evidence:

~~~powershell
python server_migration/controlled_dispatcher.py approve-v11-hpo --sha FULL_40_CHARACTER_COMMIT --stage0-receipt _local\cuifa_stage0.json --hpo-approval _local\cuifa_hpo_owner_approval.json --max-gpu-hours APPROVED_HOURS
python server_migration/controlled_dispatcher.py status
~~~

Approval requires the owner to perform that explicit local action. The dispatcher is not registered on cuifa by the laptop's read-only scheduled task. No Stage 0, HPO, final, Test or RRUFF job is launched as part of this compatibility change.


### Native Windows, zero-rental local campaign

The kit launcher defaults to local execution for individual run/final commands. Copy
\`prepare_windows_kit.py\`, \`start_windows_kit.ps1\` and \`START_kit.bat\` to the
delivery root as \`prepare_windows.py\`, \`start_windows.ps1\` and \`START.bat\`.
Use the existing CUDA Python environment, run plan, then obtain a real Stage 0
receipt under an owner-approved duration. For a single campaign, the owner JSON
uses schema \`v11-phase2-campaign-v1\`, the existing five stages, actual hashed
files, \`execution_target: "local"\` and positive \`approved_gpu_hours\`; omit
the cloud budget file and cloud rental fields. Launch
\`start_windows.ps1 -Mode campaign -Campaign <approved.json> -Python <python.exe>\`.
The local time ledger conservatively counts elapsed wall hours including gaps
between invocations, shared by HPO, final and locked scoring. Cloud remains the
default for direct runner CLI and existing Linux cloud launcher. No fake prices,
no synthetic Stage 0 receipts, no implicit owner approval. Held-out scores may
only be produced after frozen model selection and evidence gates. No formal
execution is authorized by this documentation.


### Experimental V11 GPU-native backend (2026-12-05; engineering only)

This branch isolates a candidate backend; the released kit and production
runner remain unchanged. It is not a Stage 0 receipt or execution approval.
The candidate packs **only canonical Train ideal peak invariants**, verifies
each source NPZ against the frozen Train manifest, and uses read-only mmap
arrays. CUDA NVRTC kernels render the original FP64 pseudo-Voigt profile with
bounded scratch and original peak order; CPU NumPy parameter sampling,
background and detector noise keep their existing RNG sequence. The packed
backend retains the original float32 spectrum boundary before noise. Do not
replace this with CUDA RNG or FP32 raw profiles without new scientific
compatibility evidence.

The optional CUDA Graph captures the original two separate BF16 forwards and
backward, not a concatenated forward. It leaves finite checks, clipping and
AdamW eager. One ordered future overlaps physical preparation with training.
The final short batch must retain the eager original optimizer step; drain
prefetch before graph recreation, validation or checkpoint transitions.
Validation uses the frozen cached spectra and original FP32 metric semantics.
Checkpoint writes remain synchronous: measured cost is negligible compared
with training. No official checkpoint contract or source hash is bypassed.

Measured laptop engineering probes (RTX 4060 Laptop, 8 GB, batch16):
- Original 12-worker baseline: 161.54 parents/s; 128 measured steps.
- Generic tensorized renderer: 82.96 parents/s, rejected for overhead.
- Specialized FP64 kernel: 294.57 parents/s. FP32 kernel: 313.16 parents/s,
  rejected because noise realization changes despite tiny raw error.
- Packed FP64 and optimized CPU finish: 323.51 parents/s; graph version:
  429.51 parents/s. Ordered overlapping candidate: 564.04 parents/s
  (128 measured steps, 2,176-parent prepacked subset; 0.514 GiB peak allocated).
  Original throughput used engineering lambda60; pipeline used reference
  lambda25.7305. Ratio 3.49x is indicative, not a matched full-campaign result.
- Packed candidate preserved parameters/seeds and all 512 tested complete
  spectra bitwise. Eight real Train steps using original checkpoint helpers
  (4+4 interrupted) reproduced model, optimizer, and history exactly.
  Overlap vs serial reproduced all 136 steps exactly. Joint forward was
  rejected because BF16 gradient differences were significant. An initial
  graph capture with AMP weight caching disabled failed; restoring original
  cache semantics passed.
- Full six-profile cached Validation (139,470 profile-parent exposures):
  63.77 s original vs 62.35 s candidate; probabilities and selection metrics
  bitwise identical; no scores retained. Original synchronous checkpoint
  save/restore ~0.111/0.069 s for 156 MB.
- Regression: 164 passed, 2 skipped, 6 subtests passed; document checks passed
  before the additional epoch-boundary test. Test skips are not PASS evidence.

For reproducibility, execute from this worktree using its CUDA-enabled Python,
with the original immutable manifest path and private outputs outside Git:

~~~powershell
python server_migration/benchmark_gpu_native_v11.py --help
python server_migration/build_v11_train_pack.py --data <training_records.v1.jsonl> --destination <private_train_pack> --max-seconds 1800
python server_migration/benchmark_gpu_pipeline.py --data <training_records.v1.jsonl> --pack <private_train_pack> --output <private_json> --steps 128
python server_migration/benchmark_gpu_sustained.py --data <training_records.v1.jsonl> --pack <private_train_pack> --output <private_json> --steps 512 --parity-batches 32
python server_migration/benchmark_gpu_validation.py --help
python -m pytest -q server_migration/tests/test_gpu_native_v11.py
~~~

The full-pack sustained and matched adapter checks are reported below.
The candidate runner hook is available for isolated bounded engineering tests;
the native CLI exposes plan only and hard-locks formal run/final/gradient.
Do not use it for formal execution until the runner/source identity,
checkpoint/seed continuity, epoch remainder and target-host gates have been
reviewed and the owner authorizes the new execution contract. No benchmark
in this section certifies either machine for a formal campaign.


Additional checks: the 14-parent epoch remainder followed by graph recreation
passed bitwise against the eager optimizer (9/9 focused tests). The pinned
A0 learned-state checkpoint SHA256 was verified. Four independent Train
batches (128 complete spectra) were compared with the original FP32
trunk CE/JS gradient calculation, including original-vs-original repeats.
All spectra matched bitwise; relative gradient L2 differences were
approximately 3e-5 to 1.3e-4, comparable to the original CUDA repeat
variation. Absolute ratio and cosine differences were below 3e-6.
This is a small compatibility probe, not a substitute for the frozen
108,478-parent sweep or a new lambda gate.

~~~powershell
python server_migration/benchmark_gpu_learned_gradient.py --data <training_records.v1.jsonl> --pack <private_train_pack> --checkpoint <pinned_gradient_gate_warmup.pt> --output <private_json>
~~~


**2026-12-05 closure of prototype optimization (engineering candidate only).**
Full canonical Train pack: 108,478 source hashes/shapes verified, 2,875,890,292
bytes, 844.125 s. The immutable pack and raw receipts remain private under
\`_local\`. Full-pack parity: 1,024/1,024 complete spectra bitwise equal.
The four 512-step probes (8,192 parent exposures each) used commit
\`a17c199f3538d2e35dbcb5101daa5e6ad9430b4e\`:

| Architecture | Prototype parents/s | Matched CPU parents/s | Matched native adapter parents/s | Matched speedup |
| --- | ---: | ---: | ---: | ---: |
| A0 | 570.43 | 157.77 | 528.33 | 3.35x |
| A1 | 513.64 | 168.46 | 473.51 | 2.81x |
| A2 | 586.44 | 154.78 | 553.96 | 3.58x |
| A3 | 627.51 | 153.23 | 590.12 | 3.85x |

The matched comparisons used 128 measured steps plus eight warmup, the same
Train order/seed, initial model, lambda25.7305, original batch16 and cosine
schedule, and original pinned transfers. All four model/optimizer states and
loss histories matched bitwise. Prototype first/second-half rates changed
by less than 1.4%; whole GPU telemetry maximum 57.17 C and 2,295 MiB.
Validation retains the original frozen FP32 path and synchronous checkpoint
writes (little remaining benefit from the alternatives). Using the more
conservative matched adapter rates, the 900-epoch planning scenario is
47.05–55.85 Train hours plus 1.59 hours of A0-proxy Validation, or
48.64–57.45 hours total before other costs, with 30% illustrative reserve
63.24–74.68 hours. Actual HPO choices, early stopping, outliers, validation
architectures, final scoring and target hardware can change this estimate.
No new scientific results or held-out scoring.

The largest four Train structures (23,272 / 22,028 / 10,648 / 9,241 peaks)
passed 24 complete spectra across three Train contexts, with explicit
original-CPU fallback on the bounded virtual-grid exception. Forced fallback
also passed. A conservative upper bound using all 108,478 parents and
the frozen maximal line width/shift/strain/minimal size indicates only
5 parents can exceed the 12M single-view bin cap; this is not a measured
frequency. Keep the conservative cap; do not silently catch unrelated
CUDA/geometry failures. Fallback verifies original source SHA256 and logs
every affected batch. The rare fallback overhead is not fully included in
short benchmark throughput.

The new runner adapter uses the existing epoch-shuffle/lookahead and
committed-RNG logic; drains the GPU queue before capture/validation,
recreates graphs after a 14-parent epoch remainder, and keeps original
budget and checkpoint helpers. It is not authorized to execute a formal
campaign. Native identity binds pack receipt and seven implementation hashes.
Old Stage0 and frozen gradient gate import are deliberately rejected for
the native identity. Existing CPU remains default. Native plan can read the
exact original manifest from the separate worktree without copying it.
Bounded adapter tests include CPU fixture budget pause during pending
Validation and resume without another optimizer update. The earlier GPU
checkpoint tests are prototype evidence, not a full native formal runner
acceptance. Latest scoped regression: 168 passed, 2 skipped, 6 subtests;
docs checks PASS. Target-specific Stage0, native gradient evidence review,
payload/launcher integration and a long real runner acceptance remain open.
No original deliverable has been replaced.

~~~powershell
python server_migration/one_click_v11.py --mode plan --train-backend gpu-native --native-source-manifest <frozen_manifest> --native-train-pack <full_private_pack>
python server_migration/benchmark_gpu_matched.py --data <frozen_manifest> --pack <full_private_pack> --output <new_private_json> --steps 128 --warmup 8
python server_migration/benchmark_gpu_extreme.py --data <frozen_manifest> --pack <full_private_pack> --output <new_private_json>
python server_migration/audit_native_scratch_bound.py --pack <full_private_pack> --output <new_private_json>
python -m pytest -q server_migration/tests/test_native_runner_adapter.py
~~~

Local evidence: \`gpu_native_resume_audit_20261205/final_receipt.json\` (prototype),
\`gpu_native_matched_20261205.json\`, \`gpu_native_extreme_20261205.json\`,
\`gpu_native_scratch_bound_20261205.json\`. Source pack manifest SHA256:
\`910e8ea3d5dc879df4ef934e96b380b278caae18b59d69f385f25daaa518431b\`.
