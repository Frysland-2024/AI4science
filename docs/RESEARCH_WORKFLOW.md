# AI4science Research Workflow

**Effective date:** 2026-10-02  
**Purpose:** Keep literature review, experimentation, result interpretation, and project history reproducible instead of relying on conversational memory.

This document expands the operating rules in [`../AGENTS.md`](../AGENTS.md).

## 1. Four canonical entry points

### A. "Where is the project now?"

Read, in order:

1. latest relevant commits;
2. `CURRENT_STATE.md`;
3. the relevant result / evidence-closure document;
4. older history only if needed.

Separate completed, active, archived, and future/optional work.

### B. "Why did we do/change this?"

Read:

1. `CURRENT_STATE.md` for today's interpretation;
2. `PROJECT_HISTORY.md` for the research evolution;
3. relevant commits around the transition.

Do not flatten the history into a tidy post-hoc story. Preserve uncertainty, failed attempts, and changed assumptions.

### C. "Has anyone done this before?"

```text
Current repository claim
        ↓
Define the exact novelty question
        ↓
Search peer-reviewed literature
        ↓
Read primary papers
        ↓
Check code / supplement / dataset when material
        ↓
Compare claim-by-claim with this repository
        ↓
Classify: established / close precedent / partial overlap / unsupported / unknown
```

For the current PXRD study, distinguish:

- online simulation;
- physical perturbation augmentation;
- consistency regularization;
- same-parent / provenance relations;
- measurement-equivalence supervision;
- real-domain evaluation.

### D. "What do the results say?"

```text
Machine-readable result
        ↓
Check run / seed / split identity
        ↓
Recompute or aggregate if needed
        ↓
Compare against the frozen baseline
        ↓
Report community-standard performance
        ↓
Add reliability / strict audit as supporting layers
        ↓
Write only supported claims
```

Do not quote an exact metric from memory when a result artifact exists.

## 2. PXRD evidence set

For a general project question, start from:

- `CURRENT_STATE.md`
- `PXRD_SUPERVISION_FRAMING.md`
- `PXRD_EVIDENCE_CLOSURE.md`
- `../xrd_robustness/reports/RESULTS.md`

Add:

- `PXRD_METHOD_DETAIL_EVIDENCE_CLOSURE.md` for implementation/fairness/history questions;
- `PXRD_RESULT_REPORTING_STANDARD.md` for metric/statistics questions;
- `PXRD_NOVELTY_LITERATURE_LINEAGE.md` for novelty/related-work questions;
- `PROJECT_HISTORY.md` and Git history for research-evolution questions.

## 3. Literature-review protocol

For each important precedent, record:

- citation / DOI;
- exact task;
- data source and split;
- simulated vs experimental data;
- model and objective;
- what physical information is used;
- whether parent provenance or paired views are used;
- evaluation domain;
- what overlaps with this project;
- what does not overlap;
- confidence level.

A title or abstract alone is insufficient for a strong novelty claim.

## 4. Experiment protocol

Before a scientific experiment:

1. state the question in one sentence;
2. identify the intended changing factor;
3. freeze data, split, backbone, optimizer, budget, seeds, and metrics as appropriate;
4. record whether the run is exploratory, validation, confirmatory, diagnostic, or final;
5. define stopping/selection rules before opening final results when feasible;
6. store machine-readable outputs;
7. retain failed or negative runs when scientifically relevant;
8. update current state/history only after interpreting the evidence.

If a question is already marked CLOSED, do not reopen it merely because another analysis could be run.

## 5. Result-reporting protocol

Use the project reporting hierarchy in `PXRD_RESULT_REPORTING_STANDARD.md`.

At minimum distinguish:

1. **community-standard performance** — Macro-F1, balanced accuracy, accuracy, learning curves, per-class results as appropriate;
2. **supporting evidence** — multi-seed consistency, failure analysis, ECE/NLL/Brier, mechanism diagnostics;
3. **strict audit / reproducibility** — paired/bootstrap uncertainty, leakage checks, manifests, hashes, run records.

Strict audit strengthens or limits interpretation; it does not silently replace the community's normal performance-reporting language.

## 6. Repository write-back protocol

Update `CURRENT_STATE.md` when:

- the active method changes;
- a major result is finalized;
- an evidence question changes status;
- the current next step changes materially;
- the official project framing changes.

Update `PROJECT_HISTORY.md` when:

- a plausible route is rejected or archived;
- a new idea changes the research question;
- a methodological correction changes how earlier evidence is interpreted;
- a major project transition should remain visible to future readers.

Lower-level engineering history can remain in Git commits.

## 7. Public artifact workflow

For a README, manuscript, technical report, figure, or presentation:

```text
CURRENT_STATE + RESULTS
        ↓
select supported claims
        ↓
choose the simplest evidence for each claim
        ↓
draft the narrative/figure
        ↓
fact-check against repository evidence
```

Do not let the communication layer create a stronger claim than the evidence layer.

## 8. Definition of "done"

A research task is complete at the relevant level when:

- **question answered:** an evidence-backed answer exists;
- **analysis done:** a reproducible artifact/result exists;
- **decision done:** current state/history is updated if material;
- **engineering done:** implementation is validated;
- **communication done:** the artifact is fact-checked against current repository state.

A material scientific result that exists only in a chat is not a durable project decision.

## 9. Healthy Vibe Research — human handoff (2026-11-10)

**Goal:** Eliminate the project owner as a real-time relay among ChatGPT, Codex, GitHub, and GPU. Separate the *scientific decision* from the *approved execution*. This policy does not authorize tasks currently blocked.

### The wild-bison problem: protect time to think (2026-11-10 owner-confirmed principle)

**Two-sided capability, not just a metaphor:** The owner explicitly described Vibe Research as granting the power to carry out work one does not yet know or understand, calling it both “the best thing” and “the worst thing.” It enables cross-disciplinary, otherwise inaccessible exploration; it also allows the execution queue to outrun human interpretation. **Cheap trials can create expensive reflection debt.** Machine throughput is not scientific understanding.

**Two distinct timescales:** Machine time should be fast for already authorized searches, coding, experiments, and evidence packaging. Human time should be protected and deliberately slower for reading, doubt, causal interpretation, research direction, and decisions to stop or defer. A user-chosen interval with **no new AI task dispatch** is legitimate scientific work, not idle time. The goal is not to make the owner match AI speed, but to stop AI speed from interrupting thought.

The owner described the core Vibe Research tension as **“Vibe research 第一次让人有了‘自己不知道’的能力”**: AI enables action on methods and experiments before the human has fully learned how they work. Rapid exploration may become **“像野牛一样横冲直撞”** unless time for scientific understanding and deliberate choice is protected. These are researcher reflections, not new experimental findings. The original missing chat is not claimed to be recovered; the metaphor's meaning was explicitly confirmed in a later conversation.

**Default loop: Human question and hypothesis → bounded, approved AI/Codex/GPU execution → evidence digest with uncertainties → protected human interpretation and decision → only then authorize the next stage.**

- **Thinking is research, not idle time.** Schedule uninterrupted periods for reading results, challenging mechanisms, choosing among alternatives, and deciding what *not* to run. Routine status notices should not interrupt this work.
- **Decision gate, not automatic expansion.** After an approved research stage concludes, stop at `NEEDS_DECISION`; do not autonomously create follow-on experiments, new branches/PRs/issues, spending commitments or broader hypotheses. Existing scoped recovery and explicitly authorized multi-trial HPO may continue within their frozen budget and contract.
- **One research map, not a document factory.** Reuse `CURRENT_STATE.md` for current truth, `PROJECT_HISTORY.md` for meaningful pivots, and this workflow for human/AI roles. A map should expose (a) current question, (b) evidence and uncertainty, (c) active / waiting / candidate / archived paths, (d) why paths were chosen or dropped, (e) the **one next human decision**. Do not create a per-thought MD or infer progress solely from commits.
- **Decision digest.** At the owner review window, report: what was actually verified; what remains unknown; why it matters scientifically; proposed choices including **stop / defer**; which choice requires owner approval. Do not mistake recommendations for approvals.
- **Understanding threshold.** The owner need not read every generated code line, but must understand the scientific assumption, key controls, credible evidence, limitations, and consequences before approving a change to the research direction.

This is a **human-deliberation safeguard**, not a mandate to slow approved machines, add bureaucracy or run a new experiment. Current V11 source of truth and compute authorization still reside in `CURRENT_STATE.md` and Issue #55.

### Three-stage research rule: UNDERSTAND → PLAN → EXECUTE (owner-confirmed, 2026-11-10)

**Division of labor (owner clarification, 2026-11-10): UNDERSTAND and PLAN are interactive discussions between the researcher and ChatGPT.** GPT's role is to help explain, question assumptions, compare evidence and alternatives, and make tradeoffs explicit. The owner retains scientific judgment and decides when their understanding is sufficient. Do **not** treat an AI-authored plan, a finished implementation, or silence as evidence of user comprehension or approval. **EXECUTE** is the separately authorized stage delegated to Codex, controlled runners, GPUs, or other execution tools; GPT may inspect and review resulting evidence, but does not silently turn conversation into execution.

**For every new research stage, use this order and do not skip ahead:**

1. **UNDERSTAND / 理解：** The owner first understands the scientific goal, why this stage is needed, the existing scheme and underlying methods, evidence gaps, plausible alternatives, and expected value of success/failure. GPT explains and checks against current repository evidence; understanding, not the volume of completed tasks, is the first milestone.
2. **PLAN / 规划：** Compare technical routes, tradeoffs, data/compute/time budget, validation criteria, expected outcomes, and explicit stop/deferral conditions; the owner chooses the intended route. A draft plan is not approval to run.
3. **EXECUTE / 执行：** Only after explicit stage authorization, let AI/Codex/GPU perform the bounded approved work and supply verifiable evidence. Once the agreed stage is complete, return to **UNDERSTAND** before authorizing the next stage.

**Applies across all future AI4science research stages**, not only V11 HPO. Do not equate "the implementation is ready" or "the GPU is available" with a scientific decision. Existing authorized routine operations can continue within their prior scope; this rule is not a requirement to interrupt an in-progress approved step or demand repeated approvals for mundane maintenance.

**Concrete current example:** At future V11 HPO resumption, first explain and review the present HPO purpose, Optuna/TPE and gradient-ratio logic, alternative search routes and potential evidence; then plan and approve a route; **only then** arrange Stage 0 and any separately approved GPU HPO run. See CURRENT_STATE.md for current resource/priorities, not a timer-based auto-resume.

### Pre-task purpose gate (owner-confirmed, 2026-11-10)

**First understand why a task should be done; only then decide what to ask AI to do and how.** Vibe Research makes it easy to launch work before understanding the problem. Before authorizing a *new scientific or scope-changing* task, GPT should first help the owner clarify five concise questions, in conversation rather than generating a new form or document:

1. **Purpose — What scientific question or concrete decision does this task serve?**
2. **Motivation — Why now? What limitation, unknown, or evidence gap makes it necessary?**
3. **Expected interpretations — What plausible outcomes could occur, including negative or inconclusive results, and what would each imply?**
4. **Decision value — How will the evidence change what we choose to do, stop, or defer?**
5. **Stopping condition — What is sufficient evidence, what is the resource boundary, and when must execution stop?**

**Decision rule:** If the owner cannot yet explain the task's purpose or how the result will inform a decision, keep the idea at `CANDIDATE / NEEDS_THINKING`; discuss, read or inspect existing evidence first. **Choosing not to run a task is a valid research decision.** Only move to `APPROVED_EXECUTION` after the owner understands the science-relevant assumptions and explicitly approves the bounded scope. This supplements, not replaces, the existing approval requirements for GPU, HPO, final, Test/RRUFF, protocol or budget changes.

**Proportionate application:** Routine authorized fixes, read-only status checks, and mechanical upkeep do not require a five-question ceremony or separate sign-off per step. The purpose gate is for new scientific experiments, research-direction changes and substantial resource commitments. Do not block an already authorized frozen multi-trial run to re-approve every internal trial, and do not create extra Issues, PRs, Markdown files or busywork checklists.

**One-line handoff:** `Question / Why now / Possible outcomes / Decision unlocked / Stop boundary`. If this cannot be stated clearly, prefer `THINK / READ / DEFER` over `EXECUTE`.

### Low-interruption delivery (2026-12-04)

Identify the owner intent from the conversation: discussion, literature discovery, bounded execution, or reflection. Resolve routine implementation and verification autonomously within the authorized scope. Deliver the material evidence, limitations and decisions, without repeatedly prompting for routine progress. Phase 2 is delivery-first under CURRENT_STATE, and no historical workflow authorizes new scientific tasks or GPU spending. A closed, deferred or negative outcome is a valid stopping point.

The local status CLI separates runtime evidence from owner attention (phase and attention); its optional --digest --state-file mode records observations in a private cursor and suppresses routine unchanged output. It sends no notifications and launches no jobs. No scheduler or automation is newly installed or enabled by this change. A local status summary does not certify experimental results or authorize scoring.

### Ownership and permissions

- **Owner (L3):** research hypothesis, protocol/dataset/split changes, Test/RRUFF release, publication claims, extra GPU rental or compute budget, and permission to enter the next major stage. Always require explicit approval.
- **GPT (planning/review):** consult AGENTS.md, CURRENT_STATE and actual evidence; prepare bounded tasks with acceptance/stop conditions. Conversational plans do not authorize GPU runs.
- **Codex/execution runner (L1/L2):** perform only approved maintenance and SHA-frozen steps within the resource budget. Existing HPO proposal/recovery rules apply; retries must be bounded, logged and must not silently change scientific contracts.
- **Reporting:** put routine updates in existing Issue #55 and canonical evidence; do not create new Issues, PRs, branches or narrative Markdown just to record progress. Follow AGENTS.md risk-based change delivery.
- **Retired path:** research_bridge is not an active job manager. Do not reinstall its worker/supervisor or scheduled tasks.

### Status handoff

| Owner-facing state | Meaning | Action |
| --- | --- | --- |
| COMPLETED | Scope-specific outputs exist, not necessarily scientifically certified | Review once, then close or approve next stage |
| RUNNING | A live V11 runner lock is confirmed on that same machine | No routine intervention |
| BLOCKED | Malformed/inconsistent evidence or an explicit gate failure | Investigate; no automatic science changes |
| NEEDS_DECISION | Awaiting approval or execution cannot be confirmed | Decide at the next review window unless safety/cost risk is urgent |

Read-only local commands:

~~~powershell
cd E:\AI4science
python server_migration/research_status.py
python server_migration/research_status.py --json
~~~

The script reads only local server_runs/v11_a0_js_optuna metadata and probes an *existing* process lock. It never touches Test/RRUFF, launches or resumes GPU work, or assumes that a file's existence means a live process. It does not monitor another computer. A local metadata-complete status is not a substitute for hash-verifying checkpoints and scientific acceptance via the V11 runner's strict validators.

### Review cadence — no notification flood

- Recommended owner review windows: **10:00 and 20:30** in the owner's chosen local timezone. Between those windows, capture ideas without altering a running approved protocol.
- One brief digest: completed/running/blocked/needs approval, one next decision, evidence URL, and observable budget status. Suppress unchanged messages wherever the scheduling system supports it.
- No automatic phase expansion: complete HPO and independent confirmation, then stop for separate final-training approval. Complete final training, then stop before held-out synthetic Test and real RRUFF.
- Distinguish *the project is unfinished* from *today's research decisions are complete*. Outside review windows, an authorized runner may continue without owner attention.

### V11 transition (dated, not a live heartbeat)

As of 2026-11-10, laptop Train-only gradient evidence is closed. Cuifa Stage 0/HPO, final training and Test/RRUFF have not run and are not newly authorized by this workflow. See CURRENT_STATE.md and Issue #55 for current authority; cross-check live host logs before reporting execution.

### Controlled local task dispatch (Codex review / bounded V11 preflight)

Source: server_migration/controlled_dispatch.py; tests:
server_migration/tests/test_controlled_dispatch.py. This is a limited
execution helper, NOT a new scientific protocol or an old-Bridge revival.

- Allowlisted lanes: codex_review (read-only ephemeral Codex CLI),
  v11_plan, v11_smoke (fixed Windows launcher commands). HPO, final,
  Test/RRUFF, arbitrary shell, Codex write/PR, and GPU rental are blocked.
- Private tasks, approvals and journals live inside the existing Git common
  directory: controlled_dispatch_v1/tasks, approvals, runs.
  Do NOT commit prompts, logs or local data.
- Every task requires exact source SHA, hostname, explicit local approval
  binding the entire task JSON SHA256, and a clean working tree. Failed,
  stale or inconsistent jobs do not auto-retry; a new task ID and renewed
  approval are needed. A single-instance lock and bounded subprocess
  timeouts prevent duplicate launch. Uncertainty is not reported as live.
- Current laptop may have uncommitted work; NEVER reset/pull over it
  merely to satisfy a dispatch preflight. No work is queued by default.
- Separate human approval for cuifa Stage 0, full HPO, final training and
  opening held-out Test/RRUFF still applies (Issue #55).

Read-only inspection:

~~~powershell
cd E:\AI4science
python server_migration/controlled_dispatch.py --status
python server_migration/controlled_dispatch.py --dry-run
~~~

A *private* task under .git/controlled_dispatch_v1/tasks/review_001.json
uses this schema, with values filled from the approved actual machine:

~~~json
{
  "version": 1,
  "task_id": "review_001",
  "lane": "codex_review",
  "source_sha": "REPLACE_WITH_40_LOWERCASE_GIT_SHA",
  "expected_hostname": "REPLACE_WITH_COMPUTERNAME",
  "prompt": "Review V11 code and AGENTS.md for reproducible bugs. Do not modify files."
}
~~~

Once reviewed, the owner explicitly authorizes this task:

~~~powershell
python server_migration/controlled_dispatch.py --approve review_001
python server_migration/controlled_dispatch.py --dry-run
~~~

A local Windows Scheduled Task named AI4science-Controlled-Dispatch may
check the approved queue every 30 minutes using --once and IgnoreNew.
An empty or unapproved queue launches NOTHING. It works only while the
authorized machine is available; it cannot remotely check cuifa or report
private logs through GitHub. The 10:00/20:30 ChatGPT summaries are
independent read-only checks and must never claim access to a disconnected
host. Disable the named task before uninstalling it. No public Issues/PRs
should be created for normal dispatcher polls.

### Controlled dispatcher deployment (2026-11-10)

**Active on the owner laptop:** Windows scheduled task **AI4science-Controlled-Dispatch**
runs every 30 minutes. Its private source and one-shot task records are under
.git/controlled_dispatch_v1/. It supports only explicitly approved, pinned
read-only Codex review and bounded V11 plan/smoke preflight; it cannot
launch HPO/final or create a PR. Read its status on the same laptop:

~~~powershell
python E:\AI4science\.git\controlled_dispatch_v1\controlled_dispatch.py --root E:\AI4science --status
~~~

**No duplicate scheduler:** an experimental second Windows task,
**AI4science-Controlled-Dispatcher**, was briefly installed and has been
**disabled** so only one active laptop task consumes approvals.
Neither task reinstates the retired research_bridge or October PhaseRouter.

**Deferred cuifa GPU lane:** source-controlled
server_migration/controlled_dispatcher.py and its tests offer a bounded
one-shot HPO dispatch route, but this is **not installed on cuifa**.
Future activation requires actual target-machine Stage0 proof, including
CUDA, sufficient resources, full six-profile frozen Validation,
cache integrity and checkpoint/restart checks; hash-pinned private
artifacts; matching source SHA; and separate budget approval. Its
max-gpu-hours budget is a **soft stop between HPO trials**, not a hard
wall-time or cloud-spending guarantee. No real cuifa Stage0 or HPO
can be inferred from this implementation.

**Human-facing review cadence:** use the two existing ChatGPT morning/evening
summaries, preferably with read-only local state if the authorized machine
is online; otherwise explicitly say local state is unknown. Never push
idle heartbeats, open routine PRs/Issues or auto-expand scientific scope.
## 10. Optional personal scientific toolchain (2026-11-20)

**Owner decision:** Preserve the idea of a public, general-purpose autonomous scientific research agent as an **inactive future concept**. **Current use is personal and on demand:** reuse proven literature, structure/CIF and scientific Python tools in an *explicitly requested*, bounded investigation. This inventory is a **reference/catalog, not evidence of installation, API access, working integrations, a deployed Skill, or an authorized autonomous research run**. Do not create a second project dashboard, issues, PRs or unattended pipelines for this idea.

### Reusable tools and canonical links

| Need | Tool | Canonical reference | Practical boundary |
| --- | --- | --- | --- |
| Discover papers / metadata | OpenAlex | https://help.openalex.org/api/ | Works/search API; basic requests are possible without a key, account/API key and usage limits matter at scale; verify DOI and original source. |
| Verify DOI / publication metadata | Crossref | https://www.crossref.org/documentation/retrieve-metadata/rest-api/ | Bibliographic metadata is not necessarily paper full text. |
| Read supplied PDFs with citations | PaperQA2 | https://github.com/Future-House/paper-qa | Optional, requires environment and configured model/retrieval dependencies; inspect quotations against primary PDFs. |
| Retrieve computed crystal structures | Materials Project API / \`mp-api\` | https://docs.materialsproject.org/downloading-data/using-the-api/getting-started | Needs a valid personal API key; computed structures are not automatically the observed phase in a sample. |
| Retrieve deposited CIFs | Crystallography Open Database (COD) | https://wiki.crystallography.net/RESTful_API/ | Known COD ID: \`https://www.crystallography.net/cod/<COD-ID>.cif\`; track record ID, revision, metadata and occupancy. Respect rate limits and cache results. |
| Read CIF / inspect structure / simulate powder lines | pymatgen | https://pymatgen.org/pymatgen.analysis.diffraction.html | \`Structure.from_file(...)\`, \`XRDCalculator(...)\`; confirm wavelength, symmetry, occupancy and instrumental effects before comparison. |
| Numerical checks / fitting | NumPy, SciPy | https://numpy.org/doc/stable/ ; https://docs.scipy.org/doc/scipy/ | Fit and candidate ranking are diagnostic, not automatic proof of phase identity. |
| Optional atomistic calculations | ASE | https://docs.ase-lib.org/ | Calculator/back-end and compute cost are separate requirements; not a prerequisite for basic CIF/XRD analysis. |
| Optional multi-step simulation | atomate2 | https://materialsproject.github.io/atomate2/user/index.html | May require external calculators/software and computational resources; **not** installed or authorized here. |
| Reuse existing agent skill instructions | K-Dense Scientific Agent Skills | https://github.com/K-Dense-AI/scientific-agent-skills | Inspect external skill code/dependencies and license, pin a reviewed revision before installing or executing it. |

### Minimum personal-use sequence (not an autonomous job)

1. **Read existing context** (sample information, raw spectrum, known composition, instrument wavelength); do not invent sample identity or silently change existing study protocols.
2. **Research:** search OpenAlex; cross-check DOI via Crossref; read authorized primary texts or supplied PDFs (PaperQA2 is optional). Preserve URLs/DOIs and separate abstract-level information from full-text evidence.
3. **Structure:** source CIF from COD or Materials Project with identifiers and provenance; inspect metadata, chemistry, possible disorder and duplicate structures. Treat experimentally deposited and computed CIFs distinctly.
4. **Compute:** load with pymatgen, simulate with an explicit X-ray wavelength and compared \`2theta\` range; use NumPy/SciPy for comparisons with instrument/background/width limitations declared.
5. **Audit:** export inputs, identifiers, environment/package versions, parameters, code, scores, failed candidates and unresolved peaks. Multiple matches or unidentified peaks mean **unresolved**, not inferred new phase or confirmed mixture. Human decides whether to search further.

**Tiny offline CIF smoke example (only after installing pymatgen into a separate environment):**

~~~python
from pymatgen.core import Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator

structure = Structure.from_file("example.cif")
pattern = XRDCalculator(wavelength="CuKa").get_pattern(structure)
for two_theta, relative_intensity in zip(pattern.x, pattern.y):
    print(f"{two_theta:.3f} deg: {relative_intensity:.1f}")
~~~

Keep API keys in environment variables/local secrets, never commit them. Retrieval or simulation does not authorize writing new scientific conclusions, running GPUs/HPO, changing PXRD frozen evidence, posting messages or expanding the task. Begin with a single user-provided CIF or one known structure and verify an actual run before marking any integration **WORKING**.


### Codex Skills: source installed in this repository (2026-11-20)

Three pinned K-Dense specialist Skills with all bundled scripts and references are now versioned under `../.agents/skills/`: `paper-lookup`, `database-lookup`, `pymatgen`. The small project-specific `materials-investigation` Skill orchestrates them. Upstream version commit `ec59a29a03d5c40f73ab40878df04860bc00e876`; attribution in `../THIRD_PARTY_NOTICES.md`.

From Codex opened at the locally cloned AI4science root, invoke `$materials-investigation` or one of the three specialist Skills. Read `../.agents/skills/materials-investigation/SKILL.md` for dependency setup, read-only examples, and safety limits. **The Git-backed Skill source is installed; the offline personal laptop has not been updated or tested, and pymatgen/mp-api, `MP_API_KEY`, PaperQA2, ASE and atomate2 are not automatically provisioned.** Run a bounded CIF/XRD smoke on an authorized device before saying scientific execution works. No changes to PXRD evidence or research authorization are implied.

## 11. Origin of the domain-first, baseline-first principle (2026-11-27; owner-confirmed)

**Nature of record:** a methodological reflection from the owner's Tokyo University Ozeki-lab master's research-proposal discussion, not a new AI4science experimental result or a change of the frozen PXRD project. The operational rule is in [AGENTS.md](../AGENTS.md#ai+x--scientific-ml-research-design-active-owner-confirmed-2026-11-27).

### How the insight emerged

- The SRS proposal asks how spectral-spatial feature fusion could improve tumor tissue identification from hyperspectral stimulated Raman scattering (SRS) microscopy. During drafting sections 3.1–3.3, GPT repeatedly proposed Spectral-only / Spatial-only / Fusion groups, treating the two model branches as if they were independent physical information sources.
- The owner challenged the actual inputs: what does each network receive, how did Yang Ma input data into 2D networks, and how do hyperspectral remote-sensing methods construct their inputs? The owner then questioned the premise of the controls themselves: “因为很简单，你怎么可能做到spatial only和spetral only呢？”
- The key correction: a pointwise Raman spectrum can omit explicit spatial context, but an SRS image obtains contrast from molecular vibrational signals; a single-band, multiband, or spectrally compressed SRS image is not physically free of chemical information. A 2D CNN can process multiple channels. Distinguish physical information content from the inductive bias or processing strategy of a network branch. Branch ablations can still be meaningful for architecture questions; they cannot by themselves establish independent contributions of physical information.
- The discussion moved to explicit local spectral learning and neighborhood-image learning from the same hyperspectral data, with fusion as the proposed method and credible existing high-spectral image-analysis methods as potential comparators. Define comparable inputs, target labels, evaluation units and conditions before selecting baselines. Do not assert that the candidate fusion method is novel or superior, or that labeled tumor data are already available.

### Literature that prompted the reconsideration

- **Ma, Mizuguchi, Spratt & Ozeki (2025)**, *Label-Free organelle image prediction using deep learning and large-scale hyperspectral stimulated Raman imaging*, Proc. SPIE 13332, 133320E, [DOI](https://doi.org/10.1117/12.3041987). Methods 2.1–2.2 of the supplied paper describe hyperspectral SRS / fluorescence pairs and a modified UwU-Net: two 1×1 convolutions mix the spectral channels into five feature maps, which are processed by five U-Nets and combined for fluorescence prediction. The paper reports 91 acquired wavenumbers and 90 model channels; the discrepancy is not resolved in this record. This is a concrete example of spectral processing followed by spatial learning, not a pure spatial control.
- **Manifold, Men, Hu & Fu (2021)**, *A versatile deep learning architecture for classification and label-free prediction of hyperspectral images*, Nature Machine Intelligence 3, 306–315, [DOI](https://doi.org/10.1038/s42256-021-00309-y), [open full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8528004/). The discussion identified UwU-Net as the methodological predecessor linking hyperspectral remote sensing and SRS; it prompted the distinction between comparing available spectral information and comparing how networks process that information. Its organelle prediction task is not identical to tumor tissue identification; adapting it as a baseline would require a matched task and data contract.
- **Wang et al. (2020)**, *Dual-branch dense residual network for hyperspectral imagery classification*, [DOI](https://doi.org/10.1080/01431161.2019.1693078). The remote-sensing dual-branch approach prompted the parallel spectral/spatial architecture idea. Only abstract-level evidence was available for its specific architecture in this discussion; exact inputs and experimental controls remain unverified. Other remote-sensing examples discussed neighborhood image inputs and center-position spectra; they were methodological analogies, not validated SRS protocols.

These are inspiration and literature leads, not an exhaustive review or a claim of reproduced results.

### Link to the owner's earlier PXRD experience

The owner spontaneously recalled: “我想起来了，一开始搞XRD的时候也是，搞所谓aug only consist only，后来才拉出DYNAMIC和CONSIST的比较”。

The parallel is important: a module-first experimental template can obscure the actual scientific comparison. In PXRD, the established matched Dynamic ERM versus Dynamic JS consistency comparison asks whether simulator-known same-parent measurement relations add useful supervision beyond class labels under matched dynamic data generation. This is more directly connected to the scientific question than simply enumerating augmentation/consistency switches. The historical ablations are not retroactively invalidated; their role is determined by the claims they can support. Consult [PXRD_SUPERVISION_FRAMING.md](archive/PXRD_SUPERVISION_FRAMING.md) for the current scientific framing.

The owner's explicit generalization was: “我发现你提方案总是喜欢搞消融实验，很AI，但是实际上在AI+X的领域真正重要的不是消融实验，而是与现有方法的对比”。

### Decision and practical consequence

**Domain first, AI second; compare existing methods before decomposing a model.** A future AI-assisted research plan should begin with the domain problem, the actual measurement data and credible current methods, then formulate the proposed approach and a meaningful comparison. Only then consider targeted ablations if a mechanism or component question warrants them. The primary question is whether and in what respects the proposed method helps solve the domain problem; component attribution is a distinct question.

This is a research-design preference, not a universal claim that ablation is unimportant. Apply it together with UNDERSTAND → PLAN → EXECUTE and owner approval. No PXRD result, protocol, frozen artifact, execution status, or authorization changes; no SRS experiment or new project is authorized by this record.

### Follow-up: chemically meaningful spectral information as the SRS research hypothesis (2026-11-27)

The owner identified the following idea before leaving for an exam and explicitly requested that it be recorded in Git:

> 比起之前搞消融实验的想法，真正的创新点，就是，多通道二维图像的ML，是否遗漏了光谱本身带来的化学信息？

**Core research question:** Do existing multichannel 2D image-based machine-learning methods fully exploit the chemically meaningful information encoded in Raman spectra, including peak shapes and relationships across Raman wavenumbers?

**Candidate hypothesis:** Explicit spectral feature learning may complement conventional multichannel image-based learning by better capturing chemically relevant spectral signatures in hyperspectral SRS data. Explore spectral-spatial feature fusion as a means of combining explicit local spectral learning with spatial-context learning, and evaluate its value for tumor tissue identification against appropriate existing analysis methods.

The distinction from the earlier ablation-first proposal is that the scientific question concerns how effectively existing approaches use the spectral information already present in their inputs, rather than whether two supposedly independent physical information sources can be separated. Multichannel 2D networks can learn chemical information; incomplete exploitation of it is a hypothesis, not an established deficiency. A credible comparison should control available input information and prediction targets so that an improvement is not automatically attributed to spectral learning when it could arise from additional data or model capacity.

**Status: CANDIDATE / NEEDS_THINKING.** This is the owner's candidate innovation idea, not a verified novelty claim or experimental finding. On resuming RP discussion, examine existing spectral-learning methods and their treatment of Raman signatures, then develop Chapter 3 around this question, with any necessary alignment of the motivation and expected outcomes. No architecture, experimental protocol, dataset availability or performance conclusion is fixed. The v7 RP and frozen PXRD research state are unchanged; no execution is authorized.
