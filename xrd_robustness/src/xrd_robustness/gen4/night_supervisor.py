"""Gen4 overnight window supervisor: exact Gen3 Beijing 01:00-12:00 clock gate + default post-freeze scoring.

Enforces:
  - Exact two consecutive 01:00-12:00 Asia/Shanghai overnight windows (graceful save at 11:58,
    hard stop at 12:00, no third window, no delayed catch-up).
  - Prebound Stage 0 PASS receipt, TRAINING_AUTH.json, and packed reflection cache SHA-256 lock.
  - Standing policy: once training freezes FROZEN_BEST.json, automatically runs post-freeze
    Synthetic Test by default, plus any real-domain benchmarks explicitly authorized in TRAINING_AUTH.json,
    and writes a Gen4 vs Gen3 comparison report.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from .post_freeze_scoring import require_gen4_frozen_best

BEIJING = timezone(timedelta(hours=8), "Asia/Shanghai")


@dataclass(frozen=True)
class Gen4WindowDecision:
    window: int | None
    action: str
    save_cutoff: datetime | None
    hard_limit: datetime | None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def gen4_decide_clock(
    now: datetime,
    first_day: date,
    *,
    model_frozen: bool,
    owner_stop: bool = False,
) -> Gen4WindowDecision:
    """Exact Gen3-equivalent Beijing 01:00-12:00 two-window clock policy."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("require timezone-aware wall clock")
    local = now.astimezone(BEIJING)
    d = (local.date() - first_day).days
    if owner_stop:
        return Gen4WindowDecision(None, "owner_hard_stop", None, None)
    if d < 0:
        return Gen4WindowDecision(None, "wait_for_first_window", None, None)
    if d > 1:
        return Gen4WindowDecision(None, "no_third_window", None, None)

    begin = datetime.combine(local.date(), dtime(1, 0), BEIJING)
    save_cutoff = datetime.combine(local.date(), dtime(11, 58), BEIJING)
    hard_limit = datetime.combine(local.date(), dtime(12, 0), BEIJING)

    if local < begin:
        return Gen4WindowDecision(d + 1, "wait_for_window", save_cutoff, hard_limit)
    if local >= hard_limit:
        return Gen4WindowDecision(d + 1, "hard_stop", save_cutoff, hard_limit)
    if local >= save_cutoff:
        return Gen4WindowDecision(d + 1, "save_and_exit", save_cutoff, hard_limit)
    return Gen4WindowDecision(d + 1, "score" if model_frozen else "train", save_cutoff, hard_limit)


def verify_gen4_binding(
    run_dir: Path,
    auth_path: Path,
    stage0_receipt_path: Path,
    cache_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], date]:
    """Fail-closed binding check verifying TRAINING_AUTH.json, Stage 0 PASS, and cache index hash."""
    auth = _read_json(auth_path)
    stage0 = _read_json(stage0_receipt_path)
    packed = _read_json(cache_dir / "PACKED_RECEIPT.json")

    if auth.get("schema") != "ai4science.gen4.training_auth.v1":
        raise ValueError("unexpected Gen4 TRAINING_AUTH schema")
    if auth.get("run_id") != run_dir.name:
        raise ValueError(f"run_dir name {run_dir.name!r} != auth run_id {auth.get('run_id')!r}")
    if stage0.get("schema") != "ai4science.gen4.stage0.v1" or stage0.get("status") != "PASS":
        raise ValueError("Gen4 Stage 0 receipt is not PASS")
    if stage0.get("backbone") != auth.get("backbone"):
        raise ValueError("Stage 0 backbone does not match TRAINING_AUTH backbone")
    if auth.get("stage0_receipt_sha256") != _file_sha256(stage0_receipt_path):
        raise ValueError("Stage 0 receipt SHA-256 mismatch")
    if stage0.get("packed_index_hash") != packed.get("index_hash"):
        raise ValueError("packed reflection cache index_hash differs from Stage 0")
    if auth.get("packed_index_hash") != packed.get("index_hash"):
        raise ValueError("TRAINING_AUTH packed_index_hash mismatch")
    if auth.get("default_synthetic_test") is not True:
        raise ValueError("standing Gen4 policy requires default_synthetic_test=true")

    first_day = date.fromisoformat(str(auth["first_window_beijing"]))
    second_day = date.fromisoformat(str(auth["second_window_beijing"]))
    if second_day != first_day + timedelta(days=1):
        raise ValueError("two consecutive Beijing window dates are required")
    return stage0, auth, first_day


def _owner_stopped(run_dir: Path, project_root: Path) -> bool:
    return (
        (run_dir / "HALT_GEN4").exists()
        or (run_dir / "STOP_BY_OWNER").exists()
        or (project_root / "_local" / "gen4_multitask_physics_20261209" / "STOP_BY_OWNER").exists()
    )


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    subprocess.run(
        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
        timeout=10,
    )
    if proc.poll() is None:
        proc.kill()


def _lead_child(
    name: str,
    cmd: list[str],
    *,
    day: date,
    run_dir: Path,
    project_root: Path,
    env: dict[str, str],
    expected_action: str,
) -> dict[str, Any]:
    t0 = time.monotonic()
    st = gen4_decide_clock(
        datetime.now(BEIJING),
        day,
        model_frozen=(run_dir / "FROZEN_BEST.json").is_file(),
        owner_stop=_owner_stopped(run_dir, project_root),
    )
    if st.action != expected_action:
        return {"started": False, "stage": name, "action": st.action}

    stamp = datetime.now(BEIJING).strftime("%Y%m%dT%H%M%S")
    prefix = run_dir / f"night{st.window}_{name}_{stamp}"
    out_path = prefix.with_suffix(".out")
    err_path = prefix.with_suffix(".err")

    with out_path.open("wb") as fout, err_path.open("wb") as ferr:
        proc = subprocess.Popen(
            cmd,
            stdout=fout,
            stderr=ferr,
            env=env,
            cwd=str(project_root),
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        why = "completed"
        while proc.poll() is None:
            cur = gen4_decide_clock(
                datetime.now(BEIJING),
                day,
                model_frozen=(run_dir / "FROZEN_BEST.json").is_file(),
                owner_stop=_owner_stopped(run_dir, project_root),
            )
            if cur.action in ("hard_stop", "no_third_window", "owner_hard_stop"):
                why = cur.action
                _kill_tree(proc)
                break
            time.sleep(0.5)
        rc = proc.wait(timeout=20)

    info = {
        "started": True,
        "stage": name,
        "pid": proc.pid,
        "window": st.window,
        "exit_code": rc,
        "why": why,
        "wall_s": round(time.monotonic() - t0, 2),
        "log": out_path.name,
        "error": err_path.name,
    }
    _atomic_write_json(prefix.with_suffix(".json"), info)
    return info


PRIVATE_LOCAL_DOMAINS = frozenset({"cnrs_461", "rruff_1036"})


def sanitize_public_comparison(comp: dict[str, Any]) -> dict[str, Any]:
    """Strip local filesystem paths and assert no private local-only domains leak to GitHub."""
    domains = comp.get("domains", {})
    leaked = sorted(set(domains.keys()) & PRIVATE_LOCAL_DOMAINS)
    if leaked:
        raise ValueError(f"refusing to publish private local-only domains to GitHub: {leaked}")
    clean = json.loads(json.dumps(comp))
    ref = clean.get("gen3_reference_run")
    if isinstance(ref, str) and ref:
        clean["gen3_reference_run"] = Path(ref).name
    clean["private_local_domains_excluded"] = sorted(PRIVATE_LOCAL_DOMAINS)
    return clean


def sync_gen4_results_to_github(
    *,
    run_dir: Path,
    project_root: Path,
    python_exe: str,
) -> dict[str, Any]:
    """Safely commit & push sanitized aggregate Gen4 comparison JSON to the active research branch.

    Guardrails:
      - Refuses to auto-push directly to main or detached HEAD.
      - Refuses to commit if unrelated tracked files are dirty.
      - Strictly strips local paths and blocks private local-only CNRS/RRUFF-1036 domains.
      - Runs check_public_report_preflight.py --ref HEAD, sync_docs.py --check, and
        check_docs_consistency.py --root . before git push.
    """
    sync_receipt_path = run_dir / "GITHUB_SYNC_RECEIPT.json"
    comp_src = run_dir / "GEN4_VS_GEN3_COMPARISON.json"
    run_complete = run_dir / "RUN_COMPLETE.json"
    if not (comp_src.is_file() and run_complete.is_file()):
        return {"status": "skipped", "reason": "run_not_complete"}

    comp_sha = _file_sha256(comp_src)
    if sync_receipt_path.is_file():
        prev = _read_json(sync_receipt_path)
        if prev.get("status") == "pushed" and prev.get("source_comparison_sha256") == comp_sha:
            return prev

    def _git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(project_root),
            text=True,
            capture_output=True,
            timeout=60,
        )

    branch_cp = _git("rev-parse", "--abbrev-ref", "HEAD")
    branch = branch_cp.stdout.strip()
    if branch_cp.returncode != 0 or not branch.startswith("research/gen4-"):
        rec = {"status": "skipped", "reason": f"unsafe_branch:{branch}", "source_comparison_sha256": comp_sha}
        _atomic_write_json(sync_receipt_path, rec)
        return rec

    dirty = _git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    if dirty:
        rec = {"status": "skipped", "reason": "dirty_tracked_worktree", "source_comparison_sha256": comp_sha}
        _atomic_write_json(sync_receipt_path, rec)
        return rec

    raw_comp = _read_json(comp_src)
    clean_comp = sanitize_public_comparison(raw_comp)
    run_id = str(clean_comp["run_id"])
    rel_dest = Path("xrd_robustness/results/gen4") / f"{run_id}_comparison.json"
    abs_dest = project_root / rel_dest
    abs_dest.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(abs_dest, clean_comp)

    add_cp = _git("add", str(rel_dest).replace("\\", "/"))
    if add_cp.returncode != 0:
        rec = {"status": "failed", "stage": "git_add", "stderr": add_cp.stderr.strip()}
        _atomic_write_json(sync_receipt_path, rec)
        return rec

    # If file content is unchanged vs HEAD, no new commit needed
    diff_cp = _git("diff", "--cached", "--quiet")
    if diff_cp.returncode != 0:
        commit_cp = _git("commit", "-m", f"results(gen4): record verified aggregate comparison for {run_id}")
        if commit_cp.returncode != 0:
            rec = {"status": "failed", "stage": "git_commit", "stderr": commit_cp.stderr.strip()}
            _atomic_write_json(sync_receipt_path, rec)
            return rec

    # Run all 3 mandatory repository pre-push gates against exact HEAD
    for gate_cmd in (
        [python_exe, "scripts/check_public_report_preflight.py", "--ref", "HEAD"],
        [python_exe, "scripts/sync_docs.py", "--check"],
        [python_exe, "scripts/check_docs_consistency.py", "--root", "."],
    ):
        gcp = subprocess.run(gate_cmd, cwd=str(project_root), text=True, capture_output=True, timeout=60)
        if gcp.returncode != 0:
            rec = {
                "status": "blocked_by_gate",
                "gate": gate_cmd[1],
                "stdout": gcp.stdout.strip(),
                "stderr": gcp.stderr.strip(),
                "source_comparison_sha256": comp_sha,
            }
            _atomic_write_json(sync_receipt_path, rec)
            return rec

    push_cp = _git("push", "origin", branch)
    head_sha = _git("rev-parse", "--short", "HEAD").stdout.strip()
    rec = {
        "status": "pushed" if push_cp.returncode == 0 else "push_failed",
        "branch": branch,
        "commit": head_sha,
        "published_file": str(rel_dest).replace("\\", "/"),
        "source_comparison_sha256": comp_sha,
        "stderr": push_cp.stderr.strip() if push_cp.returncode != 0 else "",
    }
    _atomic_write_json(sync_receipt_path, rec)
    return rec


def supervise_gen4_night(
    *,
    run_dir: Path,
    auth_path: Path,
    stage0_receipt_path: Path,
    cache_dir: Path,
    project_root: Path,
) -> dict[str, Any]:
    """Run one Gen4 overnight window: Train -> Freeze -> Default Synthetic Test -> Authorized Real Comparison."""
    _, auth, first_day = verify_gen4_binding(run_dir, auth_path, stage0_receipt_path, cache_dir)
    if (run_dir / "RUN_COMPLETE.json").is_file():
        return {"status": "already_complete", "run_id": auth["run_id"]}

    st = gen4_decide_clock(
        datetime.now(BEIJING),
        first_day,
        model_frozen=(run_dir / "FROZEN_BEST.json").is_file(),
        owner_stop=_owner_stopped(run_dir, project_root),
    )
    if st.action not in ("train", "score"):
        return {"status": "skipped", "action": st.action, "window": st.window}

    local = project_root / "_local"
    gen4_root = local / "gen4_multitask_physics_20261209"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(project_root / "xrd_robustness" / "src"),
            str(local / "informedxrd_primary_20261207" / "official" / "deps"),
        ]
    )

    py = str(Path(sys.executable))
    nominal_cache = Path(auth["nominal_cache_dir"])
    fixed_val_cache = Path(auth["fixed_val_cache_dir"])

    train_info = None
    if st.action == "train":
        assert st.save_cutoff is not None
        stop_file = gen4_root / "STOP_BY_OWNER"
        cmd_train = [
            py,
            "-B",
            "-u",
            "-m",
            "xrd_robustness.gen4.trainer",
            "--cache",
            str(cache_dir),
            "--nominal-cache",
            str(nominal_cache),
            "--fixed-val-cache",
            str(fixed_val_cache),
            "--run-training",
            "--run-id",
            str(auth["run_id"]),
            "--run-dir",
            str(run_dir),
            "--backbone",
            str(auth["backbone"]),
            "--seed",
            str(auth["seed"]),
            "--max-epochs",
            str(auth["max_epochs"]),
            "--cutoff-iso",
            st.save_cutoff.isoformat(),
            "--stop-file",
            str(stop_file),
        ]
        train_info = _lead_child(
            "train",
            cmd_train,
            day=first_day,
            run_dir=run_dir,
            project_root=project_root,
            env=env,
            expected_action="train",
        )
        if train_info.get("exit_code") != 0:
            return {"status": "train_interrupted", "train": train_info}

    # Re-evaluate clock after training; if FROZEN_BEST.json exists and window still open, run post-freeze scoring.
    st2 = gen4_decide_clock(
        datetime.now(BEIJING),
        first_day,
        model_frozen=(run_dir / "FROZEN_BEST.json").is_file(),
        owner_stop=_owner_stopped(run_dir, project_root),
    )
    if st2.action != "score":
        return {"status": "paused_for_next_window", "action": st2.action, "train": train_info}

    frozen_row, _ = require_gen4_frozen_best(run_dir, run_id=str(auth["run_id"]))
    scoring_auth_path = run_dir / "SCORING_AUTH.json"
    scoring_payload = {
        "schema": "ai4science.gen4.scoring_auth.v1",
        "scope": "gen4_post_freeze_default_synthetic_and_approved_real",
        "run_id": frozen_row["run_id"],
        "backbone": frozen_row["backbone"],
        "checkpoint_sha256": frozen_row["checkpoint_sha256"],
        "default_synthetic_test": True,
        "approved_real_domains": list(auth.get("approved_real_domains", [])),
        "owner_approval_date_beijing": str(auth.get("owner_approval_date_beijing", "2026-12-09")),
    }
    if scoring_auth_path.is_file():
        existing_auth = _read_json(scoring_auth_path)
        if existing_auth != scoring_payload:
            raise ValueError("conflicting existing Gen4 SCORING_AUTH.json")
    else:
        _atomic_write_json(scoring_auth_path, scoring_payload)

    cmd_score = [
        py,
        "-B",
        "-u",
        "-m",
        "xrd_robustness.gen4.post_freeze_scoring",
        "--run-dir",
        str(run_dir),
        "--cache",
        str(cache_dir),
        "--fixed-val-cache",
        str(fixed_val_cache),
        "--split-dir",
        str(auth["split_dir"]),
        "--gen3-trainval-pack",
        str(auth["gen3_trainval_pack_dir"]),
        "--gen3-test-cache",
        str(auth["gen3_test_cpu_cache_dir"]),
        "--gen3-run-dir",
        str(auth["gen3_reference_run_dir"]),
        "--project-root",
        str(project_root),
        "--scoring-auth",
        str(scoring_auth_path),
    ]
    score_info = _lead_child(
        "post_freeze_score",
        cmd_score,
        day=first_day,
        run_dir=run_dir,
        project_root=project_root,
        env=env,
        expected_action="score",
    )
    sync_info = None
    if (run_dir / "RUN_COMPLETE.json").is_file() and auth.get("auto_sync_github", True):
        sync_info = sync_gen4_results_to_github(
            run_dir=run_dir,
            project_root=project_root,
            python_exe=py,
        )
    return {
        "status": "complete" if (run_dir / "RUN_COMPLETE.json").is_file() else "scoring_incomplete",
        "train": train_info,
        "score": score_info,
        "github_sync": sync_info,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gen4 overnight Beijing 01:00-12:00 supervisor.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--auth", type=Path, required=True)
    parser.add_argument("--stage0", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
    )
    args = parser.parse_args(argv)
    res = supervise_gen4_night(
        run_dir=args.run,
        auth_path=args.auth,
        stage0_receipt_path=args.stage0,
        cache_dir=args.cache,
        project_root=args.project_root,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
