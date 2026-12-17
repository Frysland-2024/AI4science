#!/usr/bin/env python3
"""Synchronize explicitly managed status blocks; never launch experiments."""
import argparse
import difflib
import json
import re
from datetime import date
from pathlib import Path

DOCS = ["README.md","docs/CURRENT_STATE.md","AGENTS.md","docs/README.md","docs/START_HERE_FOR_SUPERVISORS.md","docs/REVIEWER_GUIDE.md"]
BEGIN = "<!-- DOCS_SYNC:BEGIN research_status -->"
END = "<!-- DOCS_SYNC:END research_status -->"
LABELS = {"target_stage0":"Target Stage 0","hpo":"HPO","confirmation":"Confirmation","final_training":"Final training","synthetic_test":"Synthetic Test","rruff_scoring":"RRUFF scoring"}
PRIMARY_REAL_DOMAIN_LABEL = {"informedxrd_scoring": "InformedXRD scoring"}
SOURCE = "research_state.json"

def load(root):
    s = json.loads((root / SOURCE).read_text(encoding="utf-8"))
    expected = {"schema", "date", "direction", "phase1_status", "phase1_results", "phase2_status", "manuscript_status",
                "execution", "local_preflight", "issue61", "issue55", "benchmark", "stages"}
    if not isinstance(s, dict) or type(s.get("schema")) is not int or s["schema"] not in (3,4):
        raise ValueError("invalid state schema")
    if s["schema"] == 4:
        expected.add("real_domain_roles")
    if set(s) != expected:
        raise ValueError("invalid state schema")
    labels = LABELS | (PRIMARY_REAL_DOMAIN_LABEL if s["schema"] == 4 else {})
    date.fromisoformat(s["date"])
    for key, allowed in {
        "phase1_status": {"COMPLETE"},
        "phase1_results": {"FROZEN"},
        "phase2_status": {"INCOMPLETE", "COMPLETE", "TERMINATED"},
        "manuscript_status": {"BLOCKED_PENDING_PHASE2", "READY_FOR_WRITING", "NOT_APPLICABLE"},
        "execution": {"DEFERRED", "ACTIVE", "PAUSED", "TERMINATED"},
        "local_preflight": {"PASS", "NOT_RUN", "FAIL"},
        "issue61": {"CLOSED_LOCAL_SCOPE", "OPEN"},
        "issue55": {"OPEN_DEFERRED", "OPEN_ACTIVE", "OPEN_PAUSED", "OPEN_TERMINATED", "CLOSED"},
    }.items():
        if s[key] not in allowed:
            raise ValueError("invalid " + key)
    if s["schema"] == 4:
        if (s["benchmark"] != "InformedXRD"
                or s["real_domain_roles"] != dict(primary="InformedXRD", literature_comparison="RRUFF-1036",
                                                experimental_local="CNRS-461", formal_scoring_authorized=False)
                or s["real_domain_roles"]["formal_scoring_authorized"] is not False):
            raise ValueError("InformedXRD preparation requires the locked, owner-defined roles")
        if (not isinstance(s["stages"], dict) or s["stages"].get("informedxrd_scoring") not in {"NOT_RUN", "PASS"}
                or s["stages"].get("rruff_scoring") not in {"NOT_RUN", "PASS"}):
            raise ValueError("Real-domain stages record verified results only; this state cannot launch scoring")
        if any(s["stages"][k] == "PASS" for k in ("rruff_scoring", "informedxrd_scoring")):
            receipt_file = root / "xrd_robustness/manifests/erm_external_competition_20261207.json"
            if not receipt_file.is_file():
                raise ValueError("verified external scoring receipt required for PASS")
            receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
            scopes = {"RRUFF-1036": 1036, "RRUFF-473": 473, "RRUFF-325": 325, "opXRD-98": 98}
            runs = receipt["erm"]
            if (len(runs) != len(scopes) or {r["cohort"]: r["n"] for r in runs} != scopes
                    or receipt["selected_epoch"] != 85
                    or any(not re.fullmatch(r"[0-9a-f]{64}", r["predictions_sha256"])
                           or not (0 <= r["correct"] <= r["n"])
                           or abs(r["correct"] / r["n"] - r["accuracy"]) > 1e-10 for r in runs)):
                raise ValueError("external scoring receipt does not match frozen cohort results")
    elif not re.fullmatch(r"RRUFF-(?:Cu)?[0-9]+", s["benchmark"]):
        raise ValueError("legacy benchmark requires an RRUFF identifier")
    if s["direction"] != "PXRD seven-crystal-system classification":
        raise ValueError("research direction requires explicit schema review")
    if not isinstance(s["stages"], dict) or set(s["stages"]) != set(labels) or any(v not in ({"NOT_RUN", "PASS", "FAIL", "RUNNING", "PARTIAL_PAUSED", "PARTIAL_TERMINATED"} if k == "final_training" else {"NOT_RUN", "PASS", "FAIL", "RUNNING"}) for k, v in s["stages"].items()):
        raise ValueError("invalid stage status")
    if s["phase2_status"] == "COMPLETE" and (any(v != "PASS" for v in s["stages"].values()) or s["execution"] != "DEFERRED"):
        raise ValueError("Phase 2 completion requires all execution gates PASS and no active execution")
    if (s["phase2_status"] == "TERMINATED") != (s["execution"] == "TERMINATED") or (s["phase2_status"] == "TERMINATED") != (s["manuscript_status"] == "NOT_APPLICABLE"):
        raise ValueError("Terminated legacy campaign requires terminated execution and non-applicable manuscript gate")
    if s["phase2_status"] != "TERMINATED" and (s["phase2_status"] == "COMPLETE") != (s["manuscript_status"] == "READY_FOR_WRITING"):
        raise ValueError("Manuscript readiness requires completed Phase 2")
    if s["execution"] != "ACTIVE" and "RUNNING" in s["stages"].values():
        raise ValueError("inactive execution cannot contain running stages")
    if s["stages"]["final_training"] == "PARTIAL_PAUSED" and (
            s["execution"] != "PAUSED" or s["stages"]["hpo"] != "PASS"):
        raise ValueError("partially completed paused training requires paused execution and completed HPO")
    if s["stages"]["final_training"] == "PARTIAL_TERMINATED" and (
            s["execution"] != "TERMINATED" or s["stages"]["hpo"] != "PASS"):
        raise ValueError("partially completed terminated training requires terminated execution and completed HPO")
    if s["issue55"] == "OPEN_PAUSED" and s["execution"] != "PAUSED":
        raise ValueError("paused issue conflicts with execution status")
    if s["issue55"] == "OPEN_TERMINATED" and s["execution"] != "TERMINATED":
        raise ValueError("terminated issue conflicts with execution status")
    if s["issue61"] == "CLOSED_LOCAL_SCOPE" and s["local_preflight"] != "PASS":
        raise ValueError("closed local scope requires preflight PASS")
    if s["issue55"] == "OPEN_ACTIVE" and s["execution"] != "ACTIVE":
        raise ValueError("active issue conflicts with deferred execution")
    if any(s["stages"][k] != "NOT_RUN" for k in labels if k != "target_stage0") and s["stages"]["target_stage0"] != "PASS":
        raise ValueError("downstream execution requires Stage 0 PASS")
    return s

def render(s):
    labels = LABELS | (PRIMARY_REAL_DOMAIN_LABEL if s["schema"] == 4 else {})
    stages = "; ".join(f"{label}: {s['stages'][key]}" for key, label in labels.items())
    if s["schema"] == 4:
        benchmark = ("- Primary real-world benchmark: **InformedXRD** (seven-system protocol; new scoring locked)." + chr(10)
                     + "- **RRUFF-1036**: frozen Literature Comparison Dataset. **CNRS-461**: local experimental evaluation domain." + chr(10))
    else:
        benchmark = f"- Prospective benchmark: **{s['benchmark']}**." + chr(10)
    terminated = s["phase2_status"] == "TERMINATED"
    scope = "Historical V9/V10-V11 record" if terminated else "Research status"
    narrative = ("- V9 evidence is frozen. V10-V11 ended without completing all planned stages; no Phase 2 completion obligation or manuscript gate remains. Current publication readiness requires independent assessment." if terminated else "- Phase 1 establishes method effectiveness and is interim evidence only, insufficient for a standalone paper. The complete research contribution requires Phase 2 scale-up, optimization and competitive real-domain evaluation.")
    return (f"**{scope} ({s['date']}):** {s['direction']}. Phase 1 (through V9): **{s['phase1_status']}**; Phase 1 evidence: **{s['phase1_results']}**. Phase 2 (V10-V11): **{s['phase2_status']}**; execution: **{s['execution']}**. Legacy manuscript gate: **{s['manuscript_status']}**.\n\n"
            f"{narrative}\n"
            f"- Issue #61: {s['issue61']}; local preflight: {s['local_preflight']}. Issue #55: {s['issue55']}.\n"
            f"{benchmark}"
            f"- {stages}.\n"
            "- This status is not experiment authorization. Separate owner approval and applicable evidence gates are required.")

def changes(root):
    body = render(load(root))
    result = []
    for name in DOCS:
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"unsafe managed path: {name}")
        raw = path.read_bytes()
        old = raw.decode("utf-8")
        newline = "\r\n" if "\r\n" in old else "\n"
        if old.count(BEGIN) != 1 or old.count(END) != 1 or old.index(BEGIN) > old.index(END):
            raise ValueError(f"missing, duplicate or reversed markers: {name}")
        start = old.index(BEGIN) + len(BEGIN)
        stop = old.index(END)
        new = old[:start] + newline + body.replace("\n", newline) + newline + old[stop:]
        if old != new:
            result.append((path, old, new))
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    modes = p.add_mutually_exclusive_group(required=True)
    for mode in ("check", "write", "diff"):
        modes.add_argument("--" + mode, action="store_true")
    args = p.parse_args()
    try:
        pending = changes(args.root)
        for path, old, new in pending:
            if args.write:
                path.write_bytes(new.encode("utf-8"))
            elif args.diff:
                print("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile=str(path), tofile=str(path))))
            else:
                print(f"::error::{path}: generated status drift; run python scripts/sync_docs.py --write")
        print(f"Docs Sync: {len(pending)} changed or drifting document(s)")
        return int(args.check and bool(pending))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Docs Sync error: {exc}")
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
