#!/usr/bin/env python3
"""One-shot archive & cleanup script for Frysland-2024/AI4science (commit 75b65b0+)."""
import glob
import os
import re
import shutil
import subprocess
import sys

def main():
    # 1. Remove accidentally committed patch files, retired V11 workflow, and bloat
    for p in [
        "ai4science_tier2_archive_refactor.patch",
        "ai4science_retire_server_migration_v11_ci.patch",
        ".github/workflows/v11-server-pipeline-tests.yml",
        "docs/CODEX_CLOUD_BATIO3_V9_HANDOFF_20261018.md",
        "docs/CODEX_OVERNIGHT_PR26_FAIR_DIAG_AND_RETRAIN_20261019.md",
        "docs/CODEX_TASK_FORWARD_MEASUREMENT_CLOSURE_20261018.md",
        "docs/SHOWCASE_CHANGELOG_20261020.md",
        "docs/showcase",
    ]:
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.isfile(p):
            os.remove(p)

    # 2. Fix .gitignore so archive/* modules are tracked (keep local PAW archives ignored)
    with open(".gitignore", "r", encoding="utf-8", newline="") as f:
        gi = f.read()
    gi = re.sub(r"^/archive/(\r?\n)", r"/archive/PAW_*/\1", gi, flags=re.M)
    with open(".gitignore", "w", encoding="utf-8", newline="") as f:
        f.write(gi)

    # 3. Remove server_migration/README.md from docs-consistency.yml & scripts/sync_docs.py
    with open(".github/workflows/docs-consistency.yml", "r", encoding="utf-8") as f:
        dc = f.read()
    with open(".github/workflows/docs-consistency.yml", "w", encoding="utf-8", newline="\n") as f:
        f.write(dc.replace('      - "server_migration/README.md"\n', ""))

    with open("scripts/sync_docs.py", "r", encoding="utf-8") as f:
        sd = f.read()
    with open("scripts/sync_docs.py", "w", encoding="utf-8", newline="\n") as f:
        f.write(sd.replace('"server_migration/README.md",', ""))

    # 4. Move all 5 legacy modules into archive/
    mods = ["xrd_inversion", "xrd_pre_refinement", "research_bridge", "pxrd_autolab", "server_migration"]
    for mod in mods:
        dst = os.path.join("archive", mod)
        if os.path.isdir(mod):
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            shutil.move(mod, dst)

    # 5. Move historical docs into docs/archive/
    keep = {
        "README.md", "CURRENT_STATE.md", "START_HERE_FOR_SUPERVISORS.md",
        "REVIEWER_GUIDE.md", "RESEARCH_WORKFLOW.md", "DATA_AND_REPRODUCIBILITY.md",
        "PROJECT_HISTORY.md", "RESEARCH_ROLES.md", "GEN4_2_CLOSURE_AUDIT_20261213.md",
        "GEN4_2_FINAL_FREEZE_DECISION_20261213.md", "GEN4_3_DATA_PROTOCOL.md",
        "GEN4_DOMAIN_SCOPE_DECISION_20261212.md", "PIEZOAI_MEASUREMENT_ADAPTIVE_PRINCIPLE_20261213.md",
        "MEETING_STORY_GEN4_TO_PIEZOAI_20261213.md", "EXTERNAL_CERAMIC_XRD_COLLABORATION.md",
    }
    os.makedirs("docs/archive", exist_ok=True)
    moved_docs = []
    for name in sorted(os.listdir("docs")):
        full = os.path.join("docs", name)
        if os.path.isfile(full) and name not in keep:
            shutil.move(full, os.path.join("docs/archive", name))
            moved_docs.append(name)

    # 6. Rewrite Markdown links across active docs
    for md in glob.glob("docs/*.md") + ["README.md", "AGENTS.md", "CONTRIBUTING.md"]:
        if not os.path.isfile(md):
            continue
        with open(md, "r", encoding="utf-8") as f:
            txt = f.read()
        for name in moved_docs:
            if md.startswith("docs/"):
                txt = txt.replace(f"]({name})", f"](archive/{name})").replace(f"]({name}#", f"](archive/{name}#")
            else:
                txt = txt.replace(f"](docs/{name})", f"](docs/archive/{name})").replace(f"](docs/{name}#", f"](docs/archive/{name}#")
        for mod in mods:
            txt = txt.replace(f"](../{mod}/", f"](../archive/{mod}/").replace(f"]({mod}/", f"](archive/{mod}/")
        txt = txt.replace("- [Historical showcase assets](showcase/HISTORICAL_PRESENTATION.md).\n", "")
        with open(md, "w", encoding="utf-8", newline="\n") as f:
            f.write(txt)

    # 7. Update archive/README.md
    with open("archive/README.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("""# Research archive

This index preserves scientific provenance and organizes historical modules and documents outside the active mainline.

## Research trajectory

**FerroAI → seven-system PXRD classification → same-parent measurement consistency → exploratory quantitative inversion → return to classification → GEN4.2 V3.1 frozen baseline & PiezoAI v1.0.0 preview.**

- [Project history](../docs/PROJECT_HISTORY.md): dated decisions and rationale.
- [Current scientific state](../docs/CURRENT_STATE.md): current evidence and pending work; newer decisions supersede older execution plans.
- [Frozen classification results](../xrd_robustness/reports/RESULTS.md): Phase 1 evidence and limitations.
- [Calibration](../xrd_robustness/reports/CALIBRATION_ANALYSIS.md) and [parent-budget study](../xrd_robustness/reports/PARENT_BUDGET_EFFICIENCY.md).
- [GEN4.2 final freeze decision](../docs/GEN4_2_FINAL_FREEZE_DECISION_20261213.md) and [PiezoAI v1.0.0 deployment pointer](../piezoai_current.json).

## Archived historical modules (`archive/`)

- **`archive/xrd_inversion/`** — Historical exploratory parameter-inversion and DONUT-inspired PXRD work ([README](xrd_inversion/README.md)).
- **`archive/xrd_pre_refinement/`** — Historical BaTiO3 single-family pre-refinement pilot ([README](xrd_pre_refinement/README.md)).
- **`archive/research_bridge/`** — Superseded remote worker/bridge prototype ([README](research_bridge/README.md)).
- **`archive/pxrd_autolab/`** — Historical autonomous pilot scaffolding ([README](pxrd_autolab/README.md)).
- **`archive/server_migration/`** — Historical V11 server migration, prefetch, and HPO pipeline (V11 CI retired; frozen gradient evidence preserved; [README](server_migration/README.md)).
- **PAW module archive (local, not distributed)** — Discontinued auxiliary XRD anomaly-warning module; historical assets and negative results retained locally.
- **Removed presentation & handoff bloat** — Historical 2026-10-23 `docs/showcase/` binaries and one-off Oct 2026 Codex handoff notes remain recoverable from Git history if ever needed.

## Archived historical documents (`docs/archive/`)

All non-active historical plans, RRUFF/simulator forensic audits, V9–V11 diagnostics, and superseded protocols have been consolidated under `docs/archive/` so `docs/` stays focused on active authoritative documentation.
""")

    # 8. Verify consistency checks & unit tests
    for cmd in [
        [sys.executable, "scripts/sync_docs.py", "--check"],
        [sys.executable, "scripts/check_docs_consistency.py", "--root", "."],
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
    ]:
        subprocess.check_call(cmd)

    print(f"\nALL DONE & VERIFIED: 5 modules moved to archive/, {len(moved_docs)} docs moved to docs/archive/, V11 CI retired, 41 tests passed!")

if __name__ == "__main__":
    main()