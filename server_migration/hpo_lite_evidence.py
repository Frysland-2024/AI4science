"""Validation score and checkpoint receipt helpers for 4x2 rung replay."""
from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from hpo_lite_4x2 import next_stage

SHA256 = re.compile(r"[0-9a-f]{64}")
SCHEMA = "v11-hpo-lite-4x2-rung-ledger-v1"


def exact_rung_score(history, step, profile_ids):
    if len(profile_ids) != 6 or len(set(profile_ids)) != 6:
        raise ValueError("expected all six distinct frozen profiles")
    matches = [row for row in history if row.get("step") == step]
    if len(matches) != 1:
        raise ValueError("expected one score at exact rung boundary")
    scores = matches[0].get("profiles")
    if not isinstance(scores, dict) or set(scores) != set(profile_ids):
        raise ValueError("wrong validation profile membership")
    values = [scores[key].get("macro_f1") if isinstance(scores[key], dict) else None
              for key in profile_ids]
    if any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("invalid validation score")
    return sum(values) / 6.0


def _valid_sha(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _validate_checkpoint(path, row):
    digest = row.get("checkpoint_sha256")
    if not _valid_sha(digest):
        raise ValueError("checkpoint digest is missing")
    root = path.parent.resolve()
    relative = Path(row["checkpoint"])
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError("checkpoint must be confined to the study")
    checkpoint = (root / relative).resolve()
    if not checkpoint.is_relative_to(root) or not checkpoint.is_file():
        raise ValueError("missing or out-of-study checkpoint")
    with checkpoint.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("checkpoint digest changed")


def read_ledger(path, source_sha256):
    path = Path(path)
    if not _valid_sha(source_sha256):
        raise ValueError("source identity must be a SHA-256")
    if not path.exists():
        return []
    record = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("schema") != SCHEMA
            or record.get("source_sha256") != source_sha256
            or not isinstance(record.get("rows"), list)):
        raise ValueError("ledger source or schema differs")
    rows = record["rows"]
    next_stage(rows)  # reject malformed, premature and overbudget schedules
    for row in rows:
        _validate_checkpoint(path, row)
    return rows


def append_result(path, source_sha256, row):
    path = Path(path)
    lock = path.with_name(path.name + ".lock")
    # Exclusive writer; orphan lock requires explicit inspection, never blind clearing.
    with lock.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    scratch = None
    try:
        rows = read_ledger(path, source_sha256)
        for existing in rows:
            if (existing["candidate"], existing["target"]) == (row["candidate"], row["target"]):
                if existing != row:
                    raise ValueError("conflicting completion")
                return False
        rows.append(row)
        next_stage(rows)
        _validate_checkpoint(path, row)
        with NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".partial",
                                mode="w", encoding="utf-8", delete=False) as stream:
            scratch = Path(stream.name)
            json.dump(dict(schema=SCHEMA, source_sha256=source_sha256, rows=rows),
                      stream, allow_nan=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(scratch,path)
        return True
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)
        lock.unlink()
