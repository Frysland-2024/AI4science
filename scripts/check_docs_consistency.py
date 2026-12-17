#!/usr/bin/env python3
"""Deterministic, offline checks of active AI4science documentation.

Uses AGENTS.md and docs/CURRENT_STATE.md as canonical inputs. This is not a
semantic AI reviewer. Historical archives are explicitly excluded.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

PUBLIC_DOCS = ("README.md", "docs/README.md",
               "docs/START_HERE_FOR_SUPERVISORS.md", "docs/REVIEWER_GUIDE.md")
SOURCES = ("AGENTS.md", "docs/CURRENT_STATE.md")
OPTIONAL_ACTIVE_DOCS = ("docs/RESEARCH_WORKFLOW.md", "deployments/PiezoAI_v1.0.0/ACCEPTANCE.md")
PIEZOAI_METRIC_DOCS = ("README.md", "docs/CURRENT_STATE.md", "deployments/PiezoAI_v1.0.0/ACCEPTANCE.md")
SUPERSEDED_PIEZOAI_PATTERNS = (
    (r"\b132/135\b", "Superseded PiezoAI full-fit resubstitution count 132/135"),
    (r"\b97\.78%", "Superseded PiezoAI full-fit resubstitution accuracy 97.78%"),
    (r"\b130/135\b", "Superseded pre-PPT-blind-screen PiezoAI Category I count 130/135"),
    (r"\b96\.30%", "Superseded pre-PPT-blind-screen PiezoAI Category I accuracy 96.30%"),
    (r"\b18/21\b", "Superseded pre-PPT-blind-screen PiezoAI Category II count 18/21"),
    (r"Group-equalized legacy metrics are retired", "Superseded statement retiring grouped CV metrics"),
    (r"\b12/16\b", "Superseded un-held-out PiezoAI Category II impurity count 12/16"),
    (r"\b9/13\b.{0,20}69\.23%", "Superseded un-held-out PiezoAI Category II sensitivity 9/13 (69.23%)"),
)
LOCAL_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z])(?:[A-Za-z]:\\[^\s`\"'<>]+|[A-Za-z]:/(?!/)[^\s`\"'<>]+|/Users/[^\s`\"'<>]+|/home/[^\s`\"'<>]+)",
    re.I,
)
STALE_CLAIMS = (
    (r"\bno new experiments are (?:in scope|in the current thesis scope)\b",
     "Old write-up-only freeze presented as current"),
    (r"\bonly current undergraduate thesis line\b",
     "Outdated thesis freeze presented as current"),
    (r"\bunder the current thesis scope, no new evaluation is planned\b",
     "Outdated no-evaluation claim"),
    (r"\bcurrent thesis work is reporting and writing\b",
     "Outdated write-up-only scope"),
    (r"\bno (?:simulator|data),? (?:data,? )?training,? calibration,? or RRUFF benchmark work is being started\b",
     "Outdated no-experiment claim"),
    (r"\b(?:new RRUFF zero-shot evaluation|larger-parent training),? .*\b(?:are|is) deferred\b",
     "Old deferred scope presented as current"),
    (r"(?:当前|现阶段).{0,30}(?:仅写论文|只写论文|不再(?:做|进行)实验)",
     "Old current-only write-up claim"),
)
PHASE1_PAPER_CLAIMS = (
    re.compile(r"\b(?:Phase 1|V9)\b.{0,45}\b(?:is sufficient for|is ready for|can support|can be written as)\b.{0,35}\b(?:standalone|independent|paper|manuscript)\b", re.I),
    re.compile(r"\b(?:whole|entire|overall) (?:PXRD )?(?:research )?project (?:is complete|is finished|is in closure)\b", re.I),
)
POSITIVE_UNRUN = (
    re.compile(r"\bV11\s+(?:full-scale\s+|large-scale\s+)?(?:HPO|training)\s+(?:has\s+)?(?:completed|finished|succeeded|is\s+complete)\b", re.I),
    re.compile(r"\b(?:154,975|108,478)[ -]?(?:parent\s+)?(?:HPO|training)\s+(?:has\s+)?(?:completed|finished|succeeded|is\s+complete)\b", re.I),
    re.compile(r"V11.{0,25}(?:调参|训练).{0,15}(?:已经完成|已完成|成功完成)", re.I),
)
PRIMARY_ID_CLAIM = re.compile(
    r"(?i)(?:(?:primary|official|current)\s+(?:real-domain\s+|zero-shot\s+)?"
    r"(RRUFF[-–](?:Cu)?\d{2,5})\b|"
    r"(RRUFF[-–](?:Cu)?\d{2,5})\b.{0,25}\b(?:is|as)\s+(?:our\s+|the\s+)?(?:primary|official|current)\b|"
    r"(?:正式|当前|主要)(?:的)?\s*(RRUFF[-–](?:Cu)?\d{2,5})\s*(?:主基准|测试集|真实域基准))"
)
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

def read(root: Path, name: str) -> str:
    return (root / name).read_text(encoding="utf-8")

def active_agent_section(agents: str) -> str:
    match = re.search(r"(?m)^## Current research direction[^\n]*\n", agents)
    if not match:
        raise ValueError("AGENTS.md lacks current research heading")
    return re.split(r"(?m)^##\s", agents[match.end():], maxsplit=1)[0]

def current_facts(agents: str, state: str) -> tuple[str, bool, tuple[str, str]]:
    active = active_agent_section(agents)
    if not re.search(r"\*\*Active:\*\*.*\bPXRD\b", active):
        raise ValueError("Active research direction changed: review checker")
    benchmark = re.search(
        r"(?i)\*\*Decision:\s*(RRUFF[-–](?:Cu)?\d{2,5})\s+is\s+the\s+official\s+prospective\s+PRIMARY", state)
    if not benchmark:
        raise ValueError("CURRENT_STATE lacks an explicit official primary RRUFF benchmark")
    # Both stages are legitimate: while #61 was pending it had to precede
    # #55; since local #61 closed, #55 Stage 0 must precede *authorized* HPO.
    old_order = re.search(
        r"First complete\s*\[Issue\s*#(\d+)\].{0,260}?only then consider\s*\[Issue\s*#(\d+)\]",
        active, re.I | re.S)
    if old_order:
        ready, hpo = old_order.groups()
    else:
        local_done = re.search(
            r"\bIssue\s*#(\d+)\s+local\s+preflight\b.{0,65}\b(?:complete|passed|closed)\b",
            active, re.I | re.S)
        next_gate = re.search(
            r"\bnext execution gate is\s*\[Issue\s*#(\d+)\](?:\([^)]*\))?",
            active, re.I)
        stage0_before_hpo = (
            re.search(
                r"^\s*:\s*first\s+(?:validate|verify|check)\b[^.;]{0,250}"
                r"\bthen\s+(?:separately\s+)?(?:authorize|approve)\b[^.;]{0,120}\bHPO\b",
                active[next_gate.end():], re.I)
            if next_gate else None
        )
        if not (local_done and next_gate and local_done.start() < next_gate.start()
                and stage0_before_hpo):
            raise ValueError(
                "AGENTS.md must document completed local preflight, "
                "target-GPU Stage 0 before separately authorized HPO"
            )
        ready, hpo = local_done.group(1), next_gate.group(1)
    unrun = "没有启动 HPO" in state[:6000] or "HPO 仍" in state[:6000]
    return benchmark.group(1), unrun, (ready, hpo)

def markdown_link_targets(text: str):
    text = re.sub(r"(?ms)^(\x60{3}|~~~).*?^\1[^\n]*$", "", text)
    for match in MARKDOWN_LINK.finditer(text):
        target = match.group(1).strip().split(' "', 1)[0].strip("<>")
        if not target or target.startswith(("https://", "http://", "mailto:", "#")):
            continue
        parts = target.split("#", 1)
        path_part = unquote(parts[0])
        anchor = unquote(parts[1]) if len(parts) > 1 and parts[1] else None
        yield path_part, anchor


def markdown_links(text: str):
    for path_part, _ in markdown_link_targets(text):
        yield path_part


def _heading_slugs(path: Path) -> set[str]:
    slugs: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            heading = re.sub(r"^#+\s*", "", line).strip().lower()
            heading = re.sub(r"[^\w\s\u4e00-\u9fff-]", "", heading)
            heading = re.sub(r"\s+", "-", heading)
            slugs.add(heading)
    return slugs


def _check_doc_links_and_paths(root: Path, doc: str, content: str) -> list[str]:
    errs: list[str] = []
    base = root / doc.rsplit("/", 1)[0] if "/" in doc else root
    for target, anchor in markdown_link_targets(content):
        resolved = base / target
        if not resolved.exists():
            errs.append(f"{doc}: broken local link {target}")
        elif anchor and resolved.is_file() and resolved.suffix.lower() == ".md":
            if anchor.lower() not in _heading_slugs(resolved):
                errs.append(f"{doc}: broken local anchor {target}#{anchor}")
    stripped = re.sub(r"(?ms)^(\x60{3}|~~~).*?^\1[^\n]*$", "", content)
    for number, line in enumerate(stripped.splitlines(), 1):
        for m in LOCAL_ABS_PATH_RE.finditer(line):
            val = m.group(0)
            if val.lower().startswith(("c:\\path", "c:/path")):
                continue
            errs.append(f"{doc}:{number}: machine-specific absolute path {val}")
    return errs


def _check_piezoai_metadata(root: Path) -> list[str]:
    pointer_path = root / "docs/state/piezoai_current.json"
    if not pointer_path.is_file():
        return []
    errs: list[str] = []
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    cfg_rel = pointer.get("deployment_config")
    if not cfg_rel:
        return ["docs/state/piezoai_current.json: missing deployment_config"]
    cfg_path = root / cfg_rel
    if not cfg_path.is_file():
        return [f"docs/state/piezoai_current.json: missing {cfg_rel}"]
    cfg_lf_sha = hashlib.sha256(
        cfg_path.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if cfg_lf_sha != pointer.get("deployment_config_sha256"):
        errs.append(
            "docs/state/piezoai_current.json: deployment_config_sha256 does not match LF-normalized deployment.json"
        )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for key in ("encoder_sha256", "head_sha256"):
        if cfg.get(key) != pointer.get(key):
            errs.append(f"PiezoAI metadata mismatch for {key} between deployment.json and piezoai_current.json")
    if "optional_sidehead_sha256" in cfg or "optional_sidehead_sha256" in pointer:
        if cfg.get("optional_sidehead_sha256") != pointer.get("optional_sidehead_sha256"):
            errs.append("PiezoAI metadata mismatch for optional_sidehead_sha256 between deployment.json and piezoai_current.json")
        if cfg.get("optional_sidehead_path") != pointer.get("optional_sidehead_path"):
            errs.append("PiezoAI metadata mismatch for optional_sidehead_path between deployment.json and piezoai_current.json")

    hashes_path = cfg_path.parent / "artifact_hashes.json"
    if hashes_path.is_file():
        hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
        for p_key, h_key in (
            ("encoder_path", "encoder_sha256"),
            ("head_path", "head_sha256"),
            ("optional_sidehead_path", "optional_sidehead_sha256"),
        ):
            if p_key in cfg and h_key in cfg:
                if hashes.get(cfg[p_key]) != cfg[h_key]:
                    errs.append(
                        f"artifact_hashes.json mismatch for {cfg[p_key]} vs deployment.json"
                    )

    entry_rel = pointer.get("entrypoint")
    if entry_rel and not (root / entry_rel).is_file():
        errs.append(f"docs/state/piezoai_current.json: missing entrypoint {entry_rel}")

    bundle_path = cfg_path.parent / "models" / "model_bundle.json"
    if bundle_path.is_file():
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        artifacts = bundle.get("artifacts", {})
        for bundle_key, cfg_key in (
            ("head_npz", "head_sha256"),
            ("encoder_pt", "encoder_sha256"),
            ("sidehead_pt", "optional_sidehead_sha256"),
        ):
            if bundle_key in artifacts and cfg_key in cfg:
                if artifacts[bundle_key].get("sha256") != cfg[cfg_key]:
                    errs.append(
                        f"models/model_bundle.json mismatch for {bundle_key}.sha256 vs deployment.json:{cfg_key}"
                    )
        for bundle_t, cfg_t in (
            ("default_entropy_threshold", "entropy_default_threshold"),
            ("default_sidehead_threshold", "optional_sidehead_default_threshold"),
        ):
            if bundle_t in bundle and cfg_t in cfg and bundle[bundle_t] != cfg[cfg_t]:
                errs.append(
                    f"models/model_bundle.json mismatch for {bundle_t} vs deployment.json:{cfg_t}"
                )
    return errs


def _check_piezoai_authoritative_metrics(root: Path) -> list[str]:
    errs: list[str] = []
    acceptance_present = (root / "deployments/PiezoAI_v1.0.0/ACCEPTANCE.md").is_file()
    for doc in PIEZOAI_METRIC_DOCS:
        path = root / doc
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), 1):
            for pat, reason in SUPERSEDED_PIEZOAI_PATTERNS:
                if re.search(pat, line):
                    errs.append(f"{doc}:{number}: {reason}")
        if acceptance_present:
            for required in ("129/133", "96.99%", "4/5", "2/2", "11/16", "68.75%"):
                if required not in text:
                    errs.append(f"{doc}: missing authoritative PiezoAI lineage-CV metric {required!r}")
    return errs

def inspect(root: Path) -> list[str]:
    errors = []
    for name in SOURCES + PUBLIC_DOCS:
        if not (root / name).is_file():
            errors.append(f"{name}: required current document missing")
    if errors:
        return errors
    agents, state = (read(root, name) for name in SOURCES)
    terminated = False
    try:
        if (root / 'research_state.json').exists() or 'DOCS_SYNC:BEGIN' in agents:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from sync_docs import load, changes
            facts = load(root)
            terminated = facts['execution'] == 'TERMINATED'
            errors.extend(f'{path}: generated status drift' for path, _, _ in changes(root))
            benchmark = facts['benchmark']
            unrun = facts['stages']['hpo'] == 'NOT_RUN' or facts['stages']['final_training'] == 'NOT_RUN'
            ready, hpo = '61', '55'
        else:
            benchmark, unrun, (ready, hpo) = current_facts(agents, state)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        return [f"Canonical source failure: {exc}"]
    for doc in PUBLIC_DOCS:
        content = read(root, doc)
        if benchmark.casefold() not in content.casefold():
            errors.append(f"{doc}: official benchmark {benchmark} absent")
        for number, line in enumerate(content.splitlines(), 1):
            for pattern, reason in STALE_CLAIMS:
                if re.search(pattern, line, re.I):
                    errors.append(f"{doc}:{number}: {reason}")
            if not terminated and unrun and any(pattern.search(line) for pattern in PHASE1_PAPER_CLAIMS):
                errors.append(f"{doc}:{number}: Phase 1 or project completion overclaimed while Phase 2 is incomplete")
            if unrun and any(pattern.search(line) for pattern in POSITIVE_UNRUN):
                errors.append(f"{doc}:{number}: V11 HPO/training claimed complete despite canonical unrun state")
            for claim in PRIMARY_ID_CLAIM.finditer(line):
                found = next(value for value in claim.groups() if value)
                if found.casefold() != benchmark.casefold():
                    prefix = line[max(0, claim.start() - 20):claim.start()]
                    if not re.search(r"historical|former|previous|superseded|旧|历史|曾经", prefix, re.I):
                        errors.append(f"{doc}:{number}: {found} presented as primary, expected {benchmark}")
            if unrun and re.search(r"\bRRUFF[-–](?:Cu)?\d{2,5}\b.{0,80}\b(?:accuracy|Macro-F1|ECE)\s*[:=]\s*\d", line, re.I):
                errors.append(f"{doc}:{number}: unrun benchmark appears to have final numeric score")
            if re.search(r"\b(?:first|before|then|after)\b|先.*再|首先|之后", line, re.I) and f"#{hpo}" in line and f"#{ready}" in line:
                if re.search(rf"\bfirst\s+.*#{hpo}|先.*#{hpo}.*再.*#{ready}", line, re.I):
                    errors.append(f"{doc}:{number}: issue order reversed; #{ready} must precede #{hpo}")
        errors.extend(_check_doc_links_and_paths(root, doc, content))
    if terminated:
        for doc in SOURCES + PUBLIC_DOCS:
            for number, line in enumerate(read(root, doc).splitlines(), 1):
                if re.search(r"BLOCKED_PENDING_PHASE2|Phase 2 current plan|requires Phase 2|Phase 2.*(?:execution deferred|are necessary|\*\*INCOMPLETE\*\*)", line, re.I):
                    errors.append(f"{doc}:{number}: terminated Phase 2 presented as active obligation")
    for doc in SOURCES:
        errors.extend(_check_doc_links_and_paths(root, doc, read(root, doc)))
    for doc in OPTIONAL_ACTIVE_DOCS:
        if (root / doc).is_file():
            errors.extend(_check_doc_links_and_paths(root, doc, read(root, doc)))
    errors.extend(_check_piezoai_metadata(root))
    errors.extend(_check_piezoai_authoritative_metrics(root))
    return errors

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    problems = inspect(parser.parse_args().root.resolve())
    if problems:
        for problem in problems:
            print(f"::error::{problem}")
        print(f"Docs Consistency FAILED ({len(problems)} checks). Semantic review is still required.")
        return 1
    print("Docs Consistency PASS: deterministic checks only, not semantic proof.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
