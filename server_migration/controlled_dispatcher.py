"""Bounded, owner-approved Codex review / V11 HPO dispatcher.

Private queue lives only under E:/AI4science/_local/controlled_dispatcher.
It does not read GitHub Issues for executable instructions, auto-create PRs,
approve research stages, invoke the retired research_bridge, or launch final,
Test, RRUFF, cloud rental, or other arbitrary shell commands.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "_local" / "controlled_dispatcher"
QUEUE = PRIVATE / "queue"
RUNS = PRIVATE / "runs"
SHA = re.compile(r"^[a-f0-9]{40}$")
TERMINAL = {"COMPLETED", "BLOCKED", "NEEDS_DECISION"}


def utc():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return obj


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def git(*args):
    process = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                             text=True, timeout=20, check=True)
    return process.stdout.strip()


def check_source(sha, *, clean=True):
    if not isinstance(sha, str) or not SHA.fullmatch(sha):
        raise ValueError("Expected an explicitly pinned 40-character commit SHA")
    if git("rev-parse", "HEAD") != sha:
        raise RuntimeError("Local HEAD differs from owner-approved source SHA")
    if clean and git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked working-tree changes present; do not run Codex/GPU over a dirty source")
    return sha


def stage0_receipt(path, sha, hours):
    """Pre-check the SAME target receipt format as one_click_v11.py; runner is final authority."""
    p = Path(path).resolve(strict=True)
    private = (ROOT / "_local").resolve()
    if not p.is_relative_to(private) or not p.is_file():
        raise ValueError("Stage0 receipt must be a private local file")
    receipt = read_json(p)
    if (receipt.get("schema") not in {"ai4science-target-stage0-v1", "ai4science-cuifa-stage0-v1"}
            or receipt.get("status") != "PASS"):
        raise ValueError("Unrecognized or unpassed Stage0 evidence schema")
    if receipt.get("hostname", "").lower() != socket.gethostname().lower():
        raise ValueError("Stage0 receipt belongs to a different computer")
    gpu = receipt.get("gpu_name")
    if (not isinstance(gpu, str) or not gpu.strip()
            or (receipt["schema"] == "ai4science-cuifa-stage0-v1"
                and "4070 ti super" not in gpu.lower())):
        raise ValueError("Receipt has an invalid target GPU")
    if (receipt.get("batch_size_parents") != 16
            or receipt.get("validation_parent_count") != 23245
            or receipt.get("validation_profile_count") != 6
            or not isinstance(receipt.get("runner_sha256"), str)
            or len(receipt["runner_sha256"]) != 64):
        raise ValueError("Incomplete Stage0 scientific contract")
    checks = receipt.get("checks")
    required = {"peak_cache", "cuda_train", "full_validation", "resume_parity", "throughput"}
    if not isinstance(checks, dict) or set(checks) != required:
        raise ValueError("Stage0 has not passed all required validation/restart gates")
    seen = set()
    for name, record in checks.items():
        if not isinstance(record, dict) or record.get("status") != "PASS":
            raise ValueError("Stage0 has not passed all required validation/restart gates")
        rel = record.get("path")
        expected = record.get("sha256")
        if (not isinstance(rel, str) or not isinstance(expected, str)
                or len(expected) != 64):
            raise ValueError("Stage0 evidence metadata missing")
        evidence = (p.parent / rel).resolve(strict=True)
        if (not evidence.is_relative_to(private) or not evidence.is_file()
                or evidence in seen or hashlib.sha256(evidence.read_bytes()).hexdigest() != expected):
            raise ValueError("Stage0 evidence path/hash/uniqueness mismatch")
        seen.add(evidence)
    if not isinstance(hours, (int, float)) or isinstance(hours, bool) or not 0 < hours <= 24:
        raise ValueError("Explicit finite owner-approved GPU budget required (0-24 hours)")
    try:
        name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=15, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as err:
        raise RuntimeError("Cannot verify target GPU") from err
    if name != receipt["gpu_name"]:
        raise RuntimeError("Actual GPU differs from frozen Stage0 machine receipt")
    # The runner additionally verifies freshness, parent counts, gradient science
    # identity, manifest SHA, simulator SHA and measured-duration budget.
    return hashlib.sha256(p.read_bytes()).hexdigest()


def owner_hpo_approval(path, receipt_path, hours):
    """A separate owner-supplied JSON; never infer consent from Stage0 PASS."""
    p = Path(path).resolve(strict=True)
    if not p.is_relative_to((ROOT / "_local").resolve()) or not p.is_file():
        raise ValueError("HPO owner approval must be a private local file")
    obj = read_json(p)
    stage = read_json(Path(receipt_path).resolve(strict=True))
    if (obj.get("schema") != "ai4science-v11-hpo-approval-v1"
            or obj.get("decision") != ("APPROVE_CUIFA_V11_HPO"
                                       if stage.get("schema") == "ai4science-cuifa-stage0-v1"
                                       else "APPROVE_V11_HPO")
            or obj.get("stage0_receipt_sha256") != hashlib.sha256(Path(receipt_path).read_bytes()).hexdigest()
            or obj.get("runner_sha256") != stage.get("runner_sha256")
            or not isinstance(obj.get("approved_by"), str)
            or not obj["approved_by"].strip()
            or not isinstance(obj.get("approved_gpu_hours"), (int, float))
            or isinstance(obj["approved_gpu_hours"], bool)
            or obj["approved_gpu_hours"] < hours):
        raise ValueError("Missing separately approved SHA-bound HPO budget")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def approve(kind, sha, *, hours=None, receipt=None, hpo_approval=None, cloud_budget_config=None):
    """A locally invoked explicit approval. Never inferred from Issues or repo text."""
    if kind not in ("codex_review", "v11_hpo"):
        raise ValueError("Task type is not allowlisted")
    check_source(sha)
    obj = {
        "schema": "ai4science-controlled-task-v1", "id": uuid4().hex,
        "kind": kind, "source_sha": sha, "hostname": socket.gethostname(),
        "approved_at_utc": utc(), "approved_by": "explicit_local_owner_action",
    }
    if kind == "v11_hpo":
        if receipt is None or hours is None or hpo_approval is None or cloud_budget_config is None:
            raise ValueError("Owner must supply Stage0 receipt, separate HPO approval and cloud budget config")
        obj["stage0_receipt"] = str(Path(receipt).resolve(strict=True))
        obj["stage0_sha256"] = stage0_receipt(receipt, sha, hours)
        obj["hpo_approval"] = str(Path(hpo_approval).resolve(strict=True))
        obj["hpo_approval_sha256"] = owner_hpo_approval(hpo_approval, receipt, hours)
        obj["max_gpu_hours"] = hours
        budget = Path(cloud_budget_config).resolve(strict=True)
        if not budget.is_relative_to((ROOT / "_local").resolve()) or not budget.is_file():
            raise ValueError("Cloud budget config must be a private local file")
        read_json(budget)
        obj["cloud_budget_config"] = str(budget)
        obj["cloud_budget_config_sha256"] = hashlib.sha256(budget.read_bytes()).hexdigest()
    elif receipt is not None or hours is not None or hpo_approval is not None or cloud_budget_config is not None:
        raise ValueError("Codex review accepts no GPU options")
    write_json(QUEUE / (obj["id"] + ".json"), obj)
    return obj


def _task_state(job):
    return RUNS / job["id"] / "status.json"


def _run_command(argv, log_path, *, timeout=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    process = None
    with log_path.open("ab", buffering=0) as out:
        try:
            process = subprocess.Popen(argv, cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=out, stderr=subprocess.STDOUT,
                                       creationflags=flags)
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            else:
                process.kill()
            process.wait(timeout=30)
            raise RuntimeError("Approved task exceeded its hard time budget")


def _validate_job(job):
    if job.get("schema") != "ai4science-controlled-task-v1":
        raise ValueError("Unknown task contract")
    if job.get("kind") not in ("codex_review", "v11_hpo"):
        raise ValueError("Unsupported task")
    if not isinstance(job.get("id"), str) or not re.fullmatch(r"[a-f0-9]{32}", job["id"]):
        raise ValueError("Unsafe job ID")
    if job.get("hostname", "").lower() != socket.gethostname().lower():
        raise ValueError("Job was approved on a different host")
    check_source(job.get("source_sha"))
    if job["kind"] == "v11_hpo":
        receipt_hash = stage0_receipt(job["stage0_receipt"], job["source_sha"], job["max_gpu_hours"])
        if receipt_hash != job["stage0_sha256"]:
            raise ValueError("Stage0 receipt has been changed after approval")
        approval_hash = owner_hpo_approval(job["hpo_approval"], job["stage0_receipt"], job["max_gpu_hours"])
        if approval_hash != job.get("hpo_approval_sha256"):
            raise ValueError("Separate owner HPO approval changed since task creation")
        budget = Path(job["cloud_budget_config"]).resolve(strict=True)
        if (not budget.is_relative_to((ROOT / "_local").resolve()) or not budget.is_file()
                or hashlib.sha256(budget.read_bytes()).hexdigest() != job.get("cloud_budget_config_sha256")):
            raise ValueError("Cloud budget config changed since task creation")
    return True


def _execute(job):
    check_source(job["source_sha"])
    if job["kind"] == "codex_review":
        cli = shutil.which("codex.cmd") or shutil.which("codex")
        if not cli:
            raise RuntimeError("Codex CLI not found")
        cmd = [cli, "exec", "review", "--commit", job["source_sha"],
               "--ignore-user-config", "--ephemeral"]
        return _run_command(cmd, RUNS / job["id"] / "codex_review.log", timeout=1800)
    if job["kind"] == "v11_hpo":
        if os.name != "nt":
            raise RuntimeError("Cuifa V11 HPO dispatcher currently supports native Windows only")
        # Give the checkpoint-aware runner a reserve before the outer hard kill.
        # The hard deadline is a last-resort process guard, not a billing stop.
        hard_seconds = float(job["max_gpu_hours"]) * 3600
        reserve_seconds = min(300.0, hard_seconds * 0.05)
        soft_hours = (hard_seconds - reserve_seconds) / 3600
        cmd = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
               "-File", str(ROOT / "server_migration" / "start_windows.ps1"),
               "-Mode", "hpo",
               "-Stage0Receipt", job["stage0_receipt"],
               "-HpoApproval", job["hpo_approval"],
               "--max-gpu-hours", str(soft_hours),
               "--cloud-budget-config", job["cloud_budget_config"]]
        # Never exceed the separate owner GPU-hour cap. Runner also has
        # a checkpoint-aware soft stop; interrupted jobs do not auto-retry.
        return _run_command(cmd, RUNS / job["id"] / "v11_hpo.log",
                            timeout=hard_seconds)
    raise ValueError("Unsupported task")


def _exclusive_lock():
    """Fail-closed cross-process lock; no new job if lock cannot be taken."""
    PRIVATE.mkdir(parents=True, exist_ok=True)
    lock = PRIVATE / ".dispatch.lock"
    stream = lock.open("a+b")
    if os.name == "nt":
        import msvcrt
        if stream.seek(0, os.SEEK_END) == 0:
            stream.write(b"\0"); stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as err:
            stream.close()
            raise RuntimeError("Another dispatcher invocation is active") from err
        def unlock():
            stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            stream.close()
            raise RuntimeError("Another dispatcher invocation is active") from err
        def unlock():
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    return stream, unlock


def tick():
    """Execute at most ONE queued, previously approved task; never retry failures."""
    lock, unlock = _exclusive_lock()
    try:
        QUEUE.mkdir(parents=True, exist_ok=True)
        for file in sorted(QUEUE.glob("*.json")):
            try:
                job = read_json(file)
                if file.stem != job.get("id"):
                    raise ValueError("Queue filename does not match job ID")
            except (ValueError, KeyError) as err:
                return {"status": "BLOCKED", "reason": str(err), "task": file.name}
            state_file = _task_state(job)
            if state_file.exists():
                continue  # Every attempt is one-shot; even a crash NEVER silently retries.
            try:
                _validate_job(job)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as err:
                result = {"status": "BLOCKED", "id": job["id"], "kind": job["kind"],
                          "reason": str(err), "at_utc": utc()}
                write_json(state_file, result)
                return result
            write_json(state_file, {"status": "RUNNING", "id": job["id"], "kind": job["kind"], "at_utc": utc()})
            try:
                code = _execute(job)
                if code != 0:
                    raise RuntimeError(f"Task exited with code {code}; check local logs")
                if job["kind"] == "v11_hpo":
                    from research_status import summarize
                    snapshot = summarize(ROOT / "server_runs" / "v11_a0_js_optuna")
                    if snapshot["stage"] != "HPO_CONFIRMED":
                        result_status = "NEEDS_DECISION"
                        note = "HPO process exited, but independent confirmation is not proven complete; do not auto-retry"
                    else:
                        result_status = "COMPLETED"
                        note = "HPO and confirmation metadata exist; scientific evidence still needs independent acceptance"
                else:
                    result_status = "COMPLETED"
                    note = "Codex read-only review exited; inspect output; no code changes or PR"
                result = {"status": result_status, "id": job["id"], "kind": job["kind"],
                          "reason": note, "at_utc": utc()}
            except Exception as err:
                result = {"status": "BLOCKED", "id": job["id"], "kind": job["kind"],
                          "reason": str(err)[:400], "at_utc": utc()}
            write_json(state_file, result)
            return result
        return {"status": "IDLE", "reason": "No new approved work. No Codex or GPU run launched."}
    finally:
        unlock()
        lock.close()


def status():
    """Inspect approvals/results without invoking Codex, GPU or shell."""
    jobs = []
    for file in sorted(QUEUE.glob("*.json")):
        try:
            job = read_json(file)
            s = _task_state(job)
            state = read_json(s) if s.exists() else {"status": "QUEUED"}
            jobs.append({"id": job["id"], "kind": job["kind"], "source_sha": job["source_sha"],
                         "status": state.get("status"), "reason": state.get("reason")})
        except (OSError, ValueError, KeyError) as err:
            jobs.append({"status": "BLOCKED", "reason": str(err), "task": file.name})
    return {"schema": "ai4science-controlled-dispatch-v1", "jobs": jobs,
            "retired_bridge": "NOT_USED",
            "gpu_training_authorized": any(j.get("kind") == "v11_hpo" and j.get("status") in ("QUEUED", "RUNNING") for j in jobs),
            "note": "Local-only queue; no remote host inference. RUNNING can be stale after crash: no automatic retry."}


def configure_root(path):
    """Use a fixed local repository root when the executable is staged in _local."""
    global ROOT, PRIVATE, QUEUE, RUNS
    root = Path(path).resolve(strict=True)
    if not (root / ".git").exists():
        raise ValueError("Configured root is not a Git working copy")
    ROOT = root
    PRIVATE = ROOT / "_local" / "controlled_dispatcher"
    QUEUE = PRIVATE / "queue"
    RUNS = PRIVATE / "runs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "tick", "approve-codex-review", "approve-v11-hpo"))
    parser.add_argument("--repo-root", type=Path, help="Explicit local repository, for staged private dispatcher copy")
    parser.add_argument("--sha", help="40-character pinned local HEAD")
    parser.add_argument("--stage0-receipt", type=Path)
    parser.add_argument("--hpo-approval", type=Path)
    parser.add_argument("--cloud-budget-config", type=Path)
    parser.add_argument("--max-gpu-hours", type=float)
    args = parser.parse_args()
    if args.command == "approve-v11-hpo":
        from phase2_paired_plan import LEGACY_BLOCK
        parser.error(LEGACY_BLOCK)
    if args.repo_root is not None:
        configure_root(args.repo_root)
    if args.command == "status":
        result = status()
    elif args.command == "tick":
        result = tick()
    else:
        kind = "codex_review" if args.command == "approve-codex-review" else "v11_hpo"
        result = approve(kind, args.sha, hours=args.max_gpu_hours,
                         receipt=args.stage0_receipt, hpo_approval=args.hpo_approval,
                         cloud_budget_config=args.cloud_budget_config)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
