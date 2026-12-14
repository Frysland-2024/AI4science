# AI4science Research Workflow

**Purpose:** Keep literature review, experimentation, result interpretation, and repository history reproducible instead of relying on conversational memory. Expands the rules in [`../AGENTS.md`](../AGENTS.md).

## 1. Canonical entry points

1. **Current state:** inspect recent commits → [`CURRENT_STATE.md`](CURRENT_STATE.md) → relevant frozen result artifact → older history only when needed.
2. **Research evolution:** [`CURRENT_STATE.md`](CURRENT_STATE.md) for current interpretation; [`PROJECT_HISTORY.md`](PROJECT_HISTORY.md) and commits for why assumptions changed. Preserve uncertainty and negative results.
3. **Novelty / related work:** state the exact repository claim → read primary papers, supplements, code, and datasets → classify overlap (`established` / `close precedent` / `partial overlap` / `unsupported` / `unknown`).
4. **Experimental results:** read the underlying CSV/JSON artifact → verify run/seed/split identity → report community-standard metrics alongside reliability and audit caveats. Never quote exact numbers from memory.

## 2. Core evidence map

- Current state and deployment: [`CURRENT_STATE.md`](CURRENT_STATE.md), [`state/piezoai_current.json`](state/piezoai_current.json), [`GEN4_2_FINAL_FREEZE_DECISION_20261213.md`](GEN4_2_FINAL_FREEZE_DECISION_20261213.md)
- Phase 1 frozen evidence: [`../xrd_robustness/reports/RESULTS.md`](../xrd_robustness/reports/RESULTS.md), [`archive/PXRD_SUPERVISION_FRAMING.md`](archive/PXRD_SUPERVISION_FRAMING.md), [`archive/PXRD_EVIDENCE_CLOSURE.md`](archive/PXRD_EVIDENCE_CLOSURE.md)
- Methodology, reporting standard, and lineage: [`archive/PXRD_METHOD_DETAIL_EVIDENCE_CLOSURE.md`](archive/PXRD_METHOD_DETAIL_EVIDENCE_CLOSURE.md), [`archive/PXRD_RESULT_REPORTING_STANDARD.md`](archive/PXRD_RESULT_REPORTING_STANDARD.md), [`archive/PXRD_NOVELTY_LITERATURE_LINEAGE.md`](archive/PXRD_NOVELTY_LITERATURE_LINEAGE.md)
- Chronology: [`PROJECT_HISTORY.md`](PROJECT_HISTORY.md)

## 3. Experiment & reporting protocol

Before starting a scientific experiment:

1. State the question and the single intended varying factor.
2. Freeze data, split, backbone, optimizer, budget, seeds, and selection criteria.
3. Label the run role (`exploratory`, `validation`, `confirmatory`, `diagnostic`, or `final`).
4. Save machine-readable outputs and preserve negative or inconclusive runs.

When reporting results (per [`archive/PXRD_RESULT_REPORTING_STANDARD.md`](archive/PXRD_RESULT_REPORTING_STANDARD.md)), distinguish:

1. **Community-standard performance** (Macro-F1, balanced accuracy, accuracy, per-class metrics);
2. **Supporting reliability evidence** (multi-seed consistency, failure analysis, ECE/NLL/Brier);
3. **Strict audit / reproducibility** (bootstrap uncertainty, leakage checks, manifests, SHA-256 hashes).

## 4. Three-stage research loop: UNDERSTAND → PLAN → EXECUTE

Separate scientific judgment from automated execution for every new research stage:

1. **UNDERSTAND:** clarify the scientific question, underlying physics/methods, evidence gaps, and plausible alternatives before writing plans or launching runs.
2. **PLAN:** compare routes, resource budgets, validation rules, and stopping conditions; a draft plan is not launch authorization.
3. **EXECUTE:** run only the explicitly approved, bounded scope and return verifiable evidence, then return to **UNDERSTAND**.

### Pre-task purpose gate (for new scientific or scope-changing work)

Before authorizing a non-routine experiment, answer concisely in conversation:

1. What concrete scientific question or decision does this serve?
2. Why is it needed now?
3. What plausible outcomes (including negative ones) could occur, and what would each imply?
4. What decision will the evidence change?
5. What is the stopping boundary and resource cap?

Routine authorized fixes, read-only checks, and repository maintenance do not require this ceremony.

## 5. Repository write-back & verification

- Update [`CURRENT_STATE.md`](CURRENT_STATE.md) only for material changes to active baselines, frozen protocols, or evidence status.
- Update [`PROJECT_HISTORY.md`](PROJECT_HISTORY.md) only for genuine scientific pivots or rejected hypotheses; routine engineering stays in Git commits.
- Before pushing to `main`, run `scripts/sync_docs.py --check`, `scripts/check_docs_consistency.py --root .`, `scripts/check_public_report_preflight.py --ref HEAD`, and affected offline tests.
- Historical V11 dispatch/scheduler notes (`research_bridge`, `controlled_dispatcher`) are retired and archived under [`../archive/`](../archive/README.md).
