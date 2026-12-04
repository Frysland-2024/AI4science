"""V11 status and optional quiet digest; never modifies or launches research runs.

Run on the *same host/filesystem* as V11. GitHub alone cannot verify a local
process; checking for an existing lock is not equivalent to probing that lock.
Only --digest writes, and only to an explicitly selected private summary cursor.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import tempfile
from pathlib import Path

STUDY_RELATIVE = Path("server_runs/v11_a0_js_optuna")
DIGEST_SCHEMA = "ai4science-research-digest-v1"


def _fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"unreadable JSON: {path.name}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"JSON object expected: {path.name}")
    return data


def _lock_held(path: Path) -> bool | None:
    """True: another process holds the lock; False: confirmed free; None: unknown.

    Never create the lock: merely testing the existence of .study.lock would
    produce false positives after a process has exited.
    """
    if not path.is_file():
        return False
    try:
        with path.open("r+b") as stream:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    return True if exc.errno in (errno.EACCES, errno.EAGAIN) else None
                else:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                    return False
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                return True if exc.errno in (errno.EACCES, errno.EAGAIN) else None
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                return False
    except OSError:
        return None


def summarize(study: Path) -> dict:
    """No Test/RRUFF, GPU, Optuna import, network, or write operations."""
    output = {
        "schema": "ai4science-v11-human-handoff-v1",
        "study": str(study),
        "status": "NEEDS_DECISION",
        "stage": "TARGET_STAGE0",
        "completed_hpo_trials": 0,
        "expected_hpo_trials": None,
        "confirmation_results": 0,
        "live_runner_lock": "NOT_OBSERVED",
        "next_action": "No local study is active. Target-machine readiness is a separate future step; no response is needed now.",
        "boundary": "Local read-only summary; never certifies scientific results or Test/RRUFF execution.",
    }
    metadata = {}

    def read(path: Path) -> dict | None:
        key = path.relative_to(study).as_posix()
        try:
            value = _load(path)
        except (OSError, ValueError):
            try:
                metadata[key] = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                metadata[key] = "UNREADABLE"
            raise
        if value is not None:
            metadata[key] = _fingerprint(value)
        return value

    try:
        contract = read(study / "contract.json")
        count = None
        if contract is not None:
            count = contract.get("max_new_trials")
            if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                raise ValueError("invalid HPO trial budget")
            output["expected_hpo_trials"] = count
        trials = study / "trials"
        if trials.is_dir():
            for path in sorted(trials.glob("hpo_*/result.json")):
                row = read(path)
                if row is None or row.get("status") != "completed":
                    raise ValueError(f"incomplete HPO result: {path.parent.name}")
                output["completed_hpo_trials"] += 1
            for path in sorted(trials.glob("confirm_*/result.json")):
                row = read(path)
                if row is None or row.get("status") != "completed":
                    raise ValueError(f"incomplete confirmation: {path.parent.name}")
                output["confirmation_results"] += 1
        if contract and output["completed_hpo_trials"] > count:
            raise ValueError("more HPO results than frozen contract permits")
        recommendation = read(study / "final_recommendation.json")
        final = read(study / "final_training_summary.json")
        if contract is None and (output["completed_hpo_trials"] or output["confirmation_results"]
                                 or recommendation is not None or final is not None):
            raise ValueError("result artifacts exist without frozen study contract")
        if final is not None:
            seeds = final.get("runs")
            if (final.get("status") != "final_three_seed_training_completed"
                    or not isinstance(seeds, list) or len(seeds) != 3
                    or len({r.get("seed") for r in seeds if isinstance(r, dict)}) != 3):
                raise ValueError("final summary missing valid three-seed completion evidence")
            if recommendation is None or recommendation.get("status") != "hpo_and_confirmation_completed":
                raise ValueError("final summary exists without completed HPO recommendation")
            if (recommendation.get("hpo_trial_count") != count
                    or output["completed_hpo_trials"] != count
                    or output["confirmation_results"] != 2):
                raise ValueError("final summary exists without complete HPO and confirmation evidence")
            output.update(status="COMPLETED", stage="FINAL_TRAINING_EVIDENCE",
                          next_action="Final-training metadata is ready to reflect on when convenient. A valid bounded campaign may continue only through its actual evidence gates; this status tool never grants authorization.")
        elif recommendation is not None:
            if (recommendation.get("status") != "hpo_and_confirmation_completed"
                    or recommendation.get("hpo_trial_count") != count
                    or output["completed_hpo_trials"] != count
                    or output["confirmation_results"] != 2):
                raise ValueError("HPO recommendation is inconsistent with local completion evidence")
            output.update(status="NEEDS_DECISION", stage="HPO_CONFIRMED",
                          next_action="HPO evidence is ready to discuss when convenient. A valid pre-authorized bounded campaign may proceed automatically; this status tool never authorizes execution.")
        elif contract is not None:
            output.update(stage="HPO_NOT_CONFIRMED",
                          next_action="A local study exists, but execution is not confirmed. Inspect host logs when convenient; no automatic continuation.")
        lock = _lock_held(study / ".study.lock")
        output["live_runner_lock"] = "HELD" if lock is True else "FREE" if lock is False else "UNKNOWN"
        if lock is True and output["status"] != "COMPLETED":
            output.update(status="RUNNING", next_action="Active V11 runner lock detected on this host; check logs only at the next review window.")
        elif lock is None and output["status"] != "COMPLETED":
            output.update(status="NEEDS_DECISION", next_action="Runner lock could not be probed: check host, do not assume RUNNING.")
    except (OSError, ValueError, TypeError) as exc:
        output.update(status="BLOCKED", stage="EVIDENCE_INCONSISTENT",
                      next_action=f"Inspect locally before any continuation: {exc}")
    if output["status"] == "BLOCKED":
        phase, attention = "EVIDENCE_CHECK", "CHECK_WHEN_READY"
    elif output["status"] == "RUNNING":
        phase, attention = "EXECUTING", "NONE"
    elif output["live_runner_lock"] == "UNKNOWN":
        phase, attention = "RUNTIME_UNKNOWN", "CHECK_WHEN_READY"
    elif output["stage"] in {"HPO_CONFIRMED", "FINAL_TRAINING_EVIDENCE"}:
        phase, attention = "READY_FOR_REFLECTION", "REVIEW_WHEN_READY"
    elif output["stage"] == "HPO_NOT_CONFIRMED":
        phase, attention = "EXECUTION_UNCONFIRMED", "CHECK_WHEN_READY"
    else:
        phase, attention = "WAITING_FOR_EXECUTION", "NONE"
    output.update(phase=phase, attention=attention, metadata_fingerprints=metadata)
    return output


def digest(result: dict, state_file: Path) -> dict:
    """One sequential consumer per cursor; records observation, not message delivery.

    Fingerprints describe parsed metadata, not checkpoint authenticity. A cursor
    never approves anything or hides evidence from ordinary read-only status.
    """
    state_file = state_file.absolute()
    if any(path.is_symlink() for path in (state_file, *state_file.parents)):
        raise ValueError("digest cursor must not use symlinks")
    study = Path(result["study"]).resolve()
    target = state_file.resolve()
    if target == study or study in target.parents:
        raise ValueError("digest cursor must be outside the study/evidence directory")
    previous = _load(target)
    if previous is not None and (
        previous.get("schema") != DIGEST_SCHEMA
        or previous.get("study") != str(study)
        or not isinstance(previous.get("signal"), dict)
        or not isinstance(previous.get("metadata"), dict)
    ):
        raise ValueError("refusing to overwrite a nonmatching digest cursor")
    signal = {key: result[key] for key in
              ("status", "stage", "phase", "attention", "live_runner_lock", "expected_hpo_trials")}
    if result["status"] == "BLOCKED":
        signal["reason"] = result["next_action"]
    metadata = result["metadata_fingerprints"]
    cursor = {"schema": DIGEST_SCHEMA, "study": str(study),
              "signal": signal, "metadata": metadata}
    if previous is None:
        notify = result["attention"] != "NONE"
        reason = "FIRST_REVIEWABLE_STATE" if notify else "NO_ATTENTION_NEEDED"
    else:
        # New completed trials during a live run are ordinary progress. Revisions
        # or removals of already observed evidence must still remain visible.
        revised = any(metadata.get(key) != value for key, value in previous["metadata"].items())
        added = metadata.keys() - previous["metadata"].keys()
        material_addition = bool(added) and (
            result["phase"] != "EXECUTING"
            or any(not key.startswith("trials/") for key in added))
        notify = previous["signal"] != signal or revised or material_addition
        reason = "MATERIAL_CHANGE" if notify else "UNCHANGED_OR_ROUTINE_PROGRESS"
    if cursor != previous:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                             prefix=target.name + ".", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(cursor, stream, ensure_ascii=False, indent=2)
            os.replace(temporary, target)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return {"schema": DIGEST_SCHEMA, "notify": notify, "reason": reason, "summary": result}


def format_summary(result: dict) -> str:
    return (f"AI4science V11 | {result['phase']} | attention: {result['attention']}\n"
            f"Evidence: HPO {result['completed_hpo_trials']}/{result['expected_hpo_trials'] or '?'}; "
            f"confirmations {result['confirmation_results']}/2; local lock {result['live_runner_lock']}\n"
            f"{result['next_action']}\n{result['boundary']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parents[1] / STUDY_RELATIVE)
    parser.add_argument("--json", action="store_true", help="Machine-readable output")
    parser.add_argument("--digest", action="store_true", help="Suppress unchanged/routine output using a private cursor; sends no notifications")
    parser.add_argument("--state-file", type=Path, help="Explicit private digest cursor outside the study; one sequential consumer")
    args = parser.parse_args()
    if args.digest != (args.state_file is not None):
        parser.error("--digest and --state-file must be used together")
    result = summarize(args.study_dir)
    if args.digest:
        try:
            message = digest(result, args.state_file)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.json:
            print(json.dumps(message, ensure_ascii=False, indent=2))
        elif message["notify"]:
            print(format_summary(result))
        return
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_summary(result))


if __name__ == "__main__":
    main()
