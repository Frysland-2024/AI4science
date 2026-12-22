#!/usr/bin/env python3
"""Lightweight offline checks for public Markdown links, local paths, and key metrics."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

PUBLIC_DOCS = (
    "README.md",
    "docs/DATA_AND_REPRODUCIBILITY.md",
    "xrd_robustness/README.md",
    "xrd_robustness/reports/RESULTS.md",
    "xrd_robustness/reports/CNRS_318.md",
    "xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md",
    "xrd_robustness/reports/CALIBRATION_ANALYSIS.md",
    "deployments/PiezoAI_v1.1.0/README_DEPLOY.md",
    "deployments/PiezoAI_v1.1.0/ACCEPTANCE.md",
)
PIEZOAI_METRIC_DOCS = ("README.md", "deployments/PiezoAI_v1.1.0/ACCEPTANCE.md")
SUPERSEDED_PIEZOAI_PATTERNS = (
    (r"\b132/135\b", "Superseded PiezoAI count 132/135"),
    (r"\b97\.78%", "Superseded PiezoAI accuracy 97.78%"),
    (r"\b130/135\b", "Superseded PiezoAI count 130/135"),
    (r"\b96\.30%", "Superseded PiezoAI accuracy 96.30%"),
    (r"\b18/21\b", "Superseded PiezoAI count 18/21"),
)
LOCAL_ABS_PATH_RE = re.compile(
    r'''(?<![A-Za-z])(?:[A-Za-z]:\\[^\s`"'<>]+|[A-Za-z]:/(?!/)[^\s`"'<>]+|/Users/[^\s`"'<>]+|/home/[^\s`"'<>]+)''',
    re.I,
)
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _heading_slugs(path: Path) -> set[str]:
    slugs: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            heading = re.sub(r"^#+\s*", "", line).strip().lower()
            heading = re.sub(r"[^\w\s\u4e00-\u9fff-]", "", heading)
            heading = re.sub(r"\s+", "-", heading)
            slugs.add(heading)
    return slugs


def _check_doc(root: Path, doc: str) -> list[str]:
    path = root / doc
    if not path.is_file():
        return [f"Missing expected public doc: {doc}"]
    content = path.read_text(encoding="utf-8")
    stripped = re.sub(r"(?ms)^(\x60{3}|~~~).*?^\1[^\n]*$", "", content)
    errs: list[str] = []
    base = path.parent
    for match in MARKDOWN_LINK.finditer(stripped):
        target = match.group(1).strip().split(' "', 1)[0].strip("<>")
        if not target or target.startswith(("https://", "http://", "mailto:", "#")):
            continue
        parts = target.split("#", 1)
        rel = unquote(parts[0])
        anchor = unquote(parts[1]) if len(parts) > 1 and parts[1] else None
        resolved = (base / rel).resolve()
        if not resolved.exists():
            errs.append(f"{doc}: broken local link {rel}")
        elif anchor and resolved.is_file() and resolved.suffix.lower() == ".md":
            if anchor.lower() not in _heading_slugs(resolved):
                errs.append(f"{doc}: broken local anchor {rel}#{anchor}")
    for lineno, line in enumerate(stripped.splitlines(), 1):
        for m in LOCAL_ABS_PATH_RE.finditer(line):
            val = m.group(0)
            if val.lower().startswith(("c:\\path", "c:/path")):
                continue
            errs.append(f"{doc}:{lineno}: machine-specific absolute path {val}")
    if doc in PIEZOAI_METRIC_DOCS:
        for lineno, line in enumerate(content.splitlines(), 1):
            for pat, reason in SUPERSEDED_PIEZOAI_PATTERNS:
                if re.search(pat, line):
                    errs.append(f"{doc}:{lineno}: {reason}")
        for required in ("130/133", "97.74%", "0.9902", "19/19", "96.67%"):
            if required not in content:
                errs.append(f"{doc}: missing PiezoAI v1.1.0 metric {required!r}")
    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    errors: list[str] = []
    for doc in PUBLIC_DOCS:
        errors.extend(_check_doc(root, doc))
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"Docs Consistency PASS ({len(PUBLIC_DOCS)} public docs checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
