"""Check the existing public-report allowlist against an exact commit before push."""
from __future__ import annotations

import argparse
import io
import runpy
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

TEST_PATH = "xrd_robustness/tests/core/test_project_state_contract.py"
REPORTS_PATH = "xrd_robustness/reports"
TEST_NAME = "test_public_report_directory_matches_positive_allowlist"


def check(ref: str) -> None:
    if not __debug__:
        raise RuntimeError("Preflight cannot run with Python assertions disabled.")
    # Inspect the actual object being pushed, not possibly dirty working-tree files.
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], text=True
    ).strip()
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", commit, TEST_PATH, REPORTS_PATH]
    )
    with tempfile.TemporaryDirectory(prefix="xrd-report-preflight-") as temp:
        root = Path(temp)
        with zipfile.ZipFile(io.BytesIO(archive)) as snapshot:
            snapshot.extractall(root)
        namespace = runpy.run_path(str(root / TEST_PATH))
        try:
            namespace[TEST_NAME]()
        except AssertionError as err:
            reports = sorted(p.name for p in (root / REPORTS_PATH).iterdir() if p.is_file())
            raise RuntimeError(
                f"{commit[:12]}: public reports differ from the reviewed positive allowlist. "
                "Check whether a new report is intended and safe to publish; "
                "update the existing allowlist only after review. "
                f"Tracked top-level reports: {', '.join(reports)}"
            ) from err
    print(f"PASS {commit[:12]}: public report directory matches its positive allowlist.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD", help="Commit/ref to validate (default HEAD)")
    args = parser.parse_args()
    try:
        check(args.ref)
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile) as err:
        print(f"XRD public-report preflight failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
