"""Gen4 post-freeze scoring: Validation temperature fit, default Synthetic Test, and authorized real-domain comparison.

Policy & isolation guarantees:
  1. Cannot unlock unless FROZEN_BEST.json exists with valid synthetic-validation-only provenance
     and matching best_macro_f1.pt SHA-256.
  2. Scalar temperature T is fitted strictly on the frozen model's synthetic Validation predictions
     (6 x 15,496 rows), never on Test or real benchmarks.
  3. Standing policy: Synthetic held-out Test (15,496 Gen4 80/10/10 Test parents across all 6
     canonical OOD profiles) runs BY DEFAULT after every completed formal training run.
  4. Real-domain benchmarks (InformedXRD: RRUFF-473, RRUFF-325, opXRD-98; OpenAlphaDiffract:
     RRUFF-734) execute ONLY when explicitly listed in SCORING_AUTH.json, using the exact same
     SHA-256-verified source arrays, case IDs, labels, and 3,500-bin [0, 100] alignment as Gen3.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from xrd_robustness.gen3.cu_candidate_profiles import PROFILES
from xrd_robustness.gen3.health_reports import CLASSES, VAL_PROFILES, evaluate_with_frozen_temperature

from .fast_cuda import Gen4FixedValidationCache
from .model import Gen4ModelConfig
from .objective import load_gemd_distance_matrix
from .panel import Gen4Panel, Gen4Row
from .physics import DEFAULT_PHYSICS, GRID_BINS, GRID_LO, GRID_STEP
from .split_80_10_10 import Gen4CachedStore, REFLECTION_DTYPE
from .step import Gen4Step, Gen4TrainConfig
from .trainer import compute_contract_hash

GRID_3500 = GRID_LO + GRID_STEP * np.arange(GRID_BINS, dtype=np.float64)

INFORMED_COHORTS: dict[str, str] = {
    "informed_rruff_473": "RRUFF-473",
    "informed_rruff_325": "RRUFF-325",
    "informed_opxrd_98": "opXRD-98",
}
REAL_EXPECTED: dict[str, tuple[int, int]] = {
    "informed_rruff_473": (473, 7),
    "informed_rruff_325": (325, 7),
    "informed_opxrd_98": (98, 7),
    "alphadiffract_rruff_734": (734, 6),
}
ALPHA_INPUT_SHA = "a246315405d7f38c0a60b4078964bd43aa76c5ecb74d400697464905650cb88c"
ALPHA_MEMBERSHIP_SHA = "e41355d20dcd84ab711ce61dcd3ff386678bf64f7a9afa338292acfbf5f9037b"
ALPHADIFFRACT_PUBLIC_SINGLE_TOP1 = 0.6022  # Published OpenAlphaDiffract single-model reference on RRUFF-734


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _store_npz(path: Path, **content) -> str:
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return _file_sha256(path)


def _csv_read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _verified(path: Path, expected_sha: str) -> Path:
    if _file_sha256(path) != expected_sha:
        raise ValueError(f"frozen artifact SHA-256 mismatch: {path}")
    return path


def _scale_probs(p: np.ndarray, alpha: float) -> np.ndarray:
    logp = np.log(np.clip(p, 1e-300, 1.0)) * alpha
    logp -= logp.max(axis=1, keepdims=True)
    pp = np.exp(logp)
    return pp / pp.sum(axis=1, keepdims=True)


def fit_temperature_gen4_validation(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    expected_val_n: int,
    run_id: str,
    checkpoint_sha256: str,
    predictions_sha256: str,
) -> dict[str, Any]:
    """Exact 45-step bisection NLL temperature fit on frozen 6-profile Gen4 synthetic Validation."""
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    expected_rows = len(VAL_PROFILES) * int(expected_val_n)
    if p.ndim != 2 or p.shape != (expected_rows, 7) or y.shape != (expected_rows,):
        raise ValueError(f"expected full {expected_rows}x7 frozen Gen4 Validation predictions, got {p.shape}")
    if not np.isfinite(p).all() or np.any(p < 0.0) or not np.allclose(p.sum(axis=1), 1.0, atol=2e-5, rtol=0.0):
        raise ValueError("invalid probability matrix for Validation temperature fit")
    if any(len(np.unique(yy)) != 7 for yy in y.reshape(len(VAL_PROFILES), int(expected_val_n))):
        raise ValueError("each Validation profile must contain all 7 crystal systems")

    a = np.log(np.clip(p, 1e-300, 1.0))
    truth = a[np.arange(len(y)), y]
    lo, hi = 0.05, 20.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        d = float((np.sum(_scale_probs(p, mid) * a, axis=1) - truth).mean())
        if d > 0.0:
            hi = mid
        else:
            lo = mid
    alpha = 0.5 * (lo + hi)
    temp = 1.0 / alpha
    scaled = _scale_probs(p, alpha)
    raw_nll = -float(truth.mean())
    fitted_nll = -float(np.log(np.clip(scaled[np.arange(len(y)), y], 1e-300, 1.0)).mean())
    return {
        "schema": "ai4science.gen4.temperature_frozen.v1",
        "fit_scope": "synthetic_validation_only",
        "run_id": run_id,
        "checkpoint_sha256": checkpoint_sha256,
        "predictions_sha256": predictions_sha256,
        "profiles": list(VAL_PROFILES),
        "fit_rows": int(len(y)),
        "temperature": float(temp),
        "nll_before": raw_nll,
        "nll_after": fitted_nll,
        "scaling": "softmax(log(two-view mean probability)/T)",
        "fitted_utc": _utc_now(),
    }


def score_metrics_with_temp(
    prob: np.ndarray,
    truth: np.ndarray,
    temp: float,
    *,
    macro_supported_only: bool = False,
) -> dict[str, Any]:
    """Compute exact Gen3-comparable Top-1/Top-2/Macro-F1/Balanced-Acc/Raw & Calibrated ECE."""
    out = evaluate_with_frozen_temperature(prob, truth, temp)
    cm = np.asarray(out["confusion"])
    true_n = cm.sum(axis=1)
    pred_n = cm.sum(axis=0)
    sel = (true_n > 0) if macro_supported_only else np.ones(7, dtype=bool)
    f1 = 2.0 * np.diag(cm) / np.maximum(true_n + pred_n, 1)
    rec = np.diag(cm) / np.maximum(true_n, 1)
    out.update(
        macro_f1=float(f1[sel].mean()),
        balanced_accuracy=float(rec[sel].mean()),
        macro_class_support=[k for k, x in zip(CLASSES, sel, strict=True) if x],
        correct=int(cm.trace()),
        n=int(cm.sum()),
        predicted_counts=pred_n.tolist(),
        macro_supported_only=macro_supported_only,
    )
    return out


def require_gen4_frozen_best(run_dir: Path, run_id: str | None = None) -> tuple[dict[str, Any], Path]:
    """Fail-closed gate verifying FROZEN_BEST.json and best_macro_f1.pt SHA-256."""
    d = Path(run_dir)
    if (d / "HALT_GEN4").exists() or (d / "HALT_FINAL_SCORING").exists():
        raise ValueError("run is halted by owner stop marker")
    frozen_path = d / "FROZEN_BEST.json"
    if not frozen_path.is_file():
        raise ValueError(f"missing FROZEN_BEST.json in {d}; training has not frozen an eligible checkpoint")
    row = _read_json(frozen_path)
    if run_id is not None and row.get("run_id") != run_id:
        raise ValueError(f"FROZEN_BEST run_id mismatch: {row.get('run_id')} != {run_id}")
    if (
        row.get("schema") != "ai4science.gen4.frozen_best.v1"
        or row.get("scope") != "synthetic_validation_only"
        or row.get("reason") not in ("early_stop", "max_epochs")
        or not isinstance(row.get("epoch"), int)
        or not isinstance(row.get("stop_epoch"), int)
        or not (10 <= row["epoch"] <= row["stop_epoch"] <= int(row.get("max_epochs", 60)))
    ):
        raise ValueError("invalid or ineligible Gen4 FROZEN_BEST.json contract")
    ckpt = d / str(row["checkpoint"])
    if ckpt.name != row["checkpoint"] or not ckpt.is_file():
        raise ValueError(f"missing frozen checkpoint: {ckpt}")
    if _file_sha256(ckpt) != row["checkpoint_sha256"]:
        raise ValueError("frozen checkpoint SHA-256 mismatch")
    return row, ckpt


def load_frozen_gen4_trainer(
    run_dir: Path,
    store: Gen4CachedStore,
    *,
    device: str = "cuda:0",
    run_id: str | None = None,
) -> tuple[dict[str, Any], Gen4Step]:
    row, ckpt = require_gen4_frozen_best(run_dir, run_id=run_id)
    mcfg = Gen4ModelConfig(backbone=str(row["backbone"]))
    tcfg = Gen4TrainConfig(
        seed=int(row["seed"]),
        train_n=len(store.rows["train"]),
        batch_size=16,
        max_epochs=int(row["max_epochs"]),
        model=mcfg,
    )
    expected_contract = compute_contract_hash(str(row["run_id"]), tcfg, store.index_hash)
    if expected_contract != row["contract_sha256"]:
        raise ValueError("frozen contract_sha256 does not match current Gen4 store/code")
    trainer = Gen4Step(device=device, cfg=tcfg)
    trainer.restore(ckpt, str(row["run_id"]), expected_contract)
    return row, trainer


@torch.inference_mode()
def ensure_frozen_validation_temperature(
    run_dir: Path,
    store: Gen4CachedStore,
    trainer: Gen4Step,
    frozen_row: dict[str, Any],
    *,
    fixed_val: Gen4FixedValidationCache | None = None,
    panel: Gen4Panel | None = None,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Fit and persist scalar Validation-only temperature T (idempotent if already bound)."""
    dst = run_dir / "TEMPERATURE_FROZEN.json"
    pred_npz = run_dir / "frozen_val_predictions.npz"
    if dst.is_file() and pred_npz.is_file():
        existing = _read_json(dst)
        if (
            existing.get("run_id") == frozen_row["run_id"]
            and existing.get("checkpoint_sha256") == frozen_row["checkpoint_sha256"]
            and existing.get("fit_scope") == "synthetic_validation_only"
            and existing.get("predictions_sha256") == _file_sha256(pred_npz)
        ):
            return existing

    val_meta = store.rows["validation"]
    n_val = len(val_meta)
    y_one = np.array([r["label_cs"] for r in val_meta], dtype=np.int64)
    probs_all = []
    labels_all = []
    for prof in VAL_PROFILES:
        chunks = []
        for start in range(0, n_val, batch_size):
            stop = min(start + batch_size, n_val)
            if fixed_val is not None:
                views = fixed_val.get(prof, start, stop, trainer.device)
            else:
                assert panel is not None
                views = panel.validation_batch(store.get("validation", range(start, stop)), prof).views
            chunks.append(trainer.predict(views)["cs_probs"].cpu().numpy())
        probs_all.append(np.concatenate(chunks, axis=0))
        labels_all.append(y_one)

    p_cat = np.concatenate(probs_all, axis=0).astype(np.float32)
    y_cat = np.concatenate(labels_all, axis=0).astype(np.int64)
    pred_sha = _store_npz(pred_npz, probabilities=p_cat, labels=y_cat, profiles=np.asarray(VAL_PROFILES))
    temp_rec = fit_temperature_gen4_validation(
        p_cat,
        y_cat,
        expected_val_n=n_val,
        run_id=str(frozen_row["run_id"]),
        checkpoint_sha256=str(frozen_row["checkpoint_sha256"]),
        predictions_sha256=pred_sha,
    )
    _atomic_write_json(dst, temp_rec)
    return temp_rec


def resolve_gen4_test_rows(
    split_dir: Path,
    gen3_trainval_pack_dir: Path,
    gen3_test_cpu_cache_dir: Path,
    *,
    dry_run_count_only: bool = False,
) -> tuple[list[Gen4Row] | dict[str, Any], str]:
    """Resolve all 15,496 Gen4 Test parents from verified GSAS-II reflection stores (post-freeze only)."""
    receipt = _read_json(split_dir / "SPLIT_RECEIPT.json")
    manifest_path = split_dir / str(receipt["manifest_file"])
    manifest_sha = _file_sha256(manifest_path)
    if manifest_sha != receipt["manifest_sha256"]:
        raise ValueError("Gen4 split manifest SHA-256 mismatch")

    test_meta: list[dict[str, Any]] = []
    trainval_pids: set[str] = set()
    with gzip.open(manifest_path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "test":
                test_meta.append(r)
            else:
                trainval_pids.add(r["parent_id"])
    test_meta.sort(key=lambda r: r["material_id"])

    expected_test = int(receipt["counts"]["test"])
    if len(test_meta) != expected_test:
        raise ValueError(f"expected {expected_test} Gen4 Test rows, found {len(test_meta)}")
    test_pids = {r["parent_id"] for r in test_meta}
    if len(test_pids) != expected_test or (test_pids & trainval_pids):
        raise ValueError("Gen4 Test parent duplication or Train/Val overlap detected")

    # Index Gen3 packed Train+Val GSAS-II reflections
    gen3_index: dict[str, dict[str, Any]] = {}
    with (gen3_trainval_pack_dir / "index.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            gen3_index[q["parent_id"]] = q

    if dry_run_count_only:
        from_pack = 0
        from_test_cache = 0
        missing = 0
        for r in test_meta:
            if r["parent_id"] in gen3_index:
                from_pack += 1
            else:
                npz = gen3_test_cpu_cache_dir / "outputs" / r["material_id"] / "reflections.npz"
                chk = gen3_test_cpu_cache_dir / "outputs" / r["material_id"] / "checked.json"
                if npz.is_file() and chk.is_file():
                    from_test_cache += 1
                else:
                    missing += 1
        return {
            "total_gen4_test": len(test_meta),
            "from_gen3_trainval_pack": from_pack,
            "from_gen3_test_cpu_cache": from_test_cache,
            "missing": missing,
            "manifest_sha256": manifest_sha,
        }, manifest_sha

    shards: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def _from_pack(q: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        s = int(q["shard"])
        pair = shards.pop(s, None)
        if pair is None:
            base = gen3_trainval_pack_dir / f"{s:04d}"
            pair = (
                np.load(base.with_suffix(".reflections.npy"), mmap_mode="r", allow_pickle=False),
                np.load(base.with_suffix(".metrics.npy"), mmap_mode="r", allow_pickle=False),
            )
        shards[s] = pair
        if len(shards) > 64:
            shards.popitem(last=False)
        arr, met = pair
        return np.array(arr[q["begin"] : q["stop"]], copy=True), np.array(met[q["metric_row"]], copy=True)

    def _from_npz(mid: str, pid: str) -> tuple[np.ndarray, np.ndarray]:
        chk = gen3_test_cpu_cache_dir / "outputs" / mid / "checked.json"
        npz = gen3_test_cpu_cache_dir / "outputs" / mid / "reflections.npz"
        meta = _read_json(chk)
        if meta.get("status") != "ok" or meta.get("parent_id") != pid:
            raise ValueError(f"invalid native reflection record for {mid}")
        with np.load(npz, allow_pickle=False) as a:
            n_r = len(a["d"])
            refl = np.empty(n_r, dtype=REFLECTION_DTYPE)
            refl["hkl"] = a["hkl"]
            refl["mult"] = a["multiplicity"]
            refl["fsq"] = a["fsq"]
            refl["d"] = a["d"]
            G = np.array(a["reciprocal_metric"], dtype=np.float64, copy=True)
        return refl, G

    rows: list[Gen4Row] = []
    for r in test_meta:
        q = gen3_index.get(r["parent_id"])
        refl, G = _from_pack(q) if q is not None else _from_npz(r["material_id"], r["parent_id"])
        rows.append(
            Gen4Row(
                material_id=r["material_id"],
                parent_id=r["parent_id"],
                label_cs=int(r["label_cs"]),
                label_sg=int(r["label_sg"]),
                lattice_params=np.asarray(r["lattice_params"], dtype=np.float32),
                split="test",
                reflections=refl,
                metric=G,
            )
        )
    return rows, manifest_sha


@torch.inference_mode()
def score_gen4_synthetic_test(
    run_dir: Path,
    trainer: Gen4Step,
    panel: Gen4Panel,
    frozen_row: dict[str, Any],
    temp: float,
    *,
    split_dir: Path,
    gen3_trainval_pack_dir: Path,
    gen3_test_cpu_cache_dir: Path,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Score Gen4 held-out 15,496 Test parents across all 6 canonical OOD profiles (DEFAULT post-freeze)."""
    out_dir = run_dir / "synthetic_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    complete_path = out_dir / "SCORE_COMPLETE.json"
    pred_all_path = out_dir / "synthetic_test_predictions.npz"
    if complete_path.is_file() and pred_all_path.is_file():
        existing = _read_json(complete_path)
        if (
            existing.get("status") == "complete"
            and existing.get("domain") == "synthetic_test"
            and existing.get("checkpoint_sha256") == frozen_row["checkpoint_sha256"]
            and existing.get("temperature") == temp
            and existing.get("prediction_file_sha256") == _file_sha256(pred_all_path)
        ):
            return existing

    t0 = time.perf_counter()
    rows_or_summary, manifest_sha = resolve_gen4_test_rows(
        split_dir, gen3_trainval_pack_dir, gen3_test_cpu_cache_dir, dry_run_count_only=False
    )
    assert isinstance(rows_or_summary, list)
    rows = rows_or_summary
    n = len(rows)
    y_cs = np.asarray([r.label_cs for r in rows], dtype=np.int64)
    y_sg = np.asarray([r.label_sg for r in rows], dtype=np.int64)
    y_lp = np.asarray([r.lattice_params for r in rows], dtype=np.float32)
    ids = np.asarray([r.material_id for r in rows])
    gemd_np = load_gemd_distance_matrix().numpy()

    per_profile: dict[str, dict[str, Any]] = {}
    ps_list: list[np.ndarray] = []

    for prof in PROFILES:
        cs_chunks = []
        sg_top1_hits = 0
        sg_top5_hits = 0
        sg_gemd_sum = 0.0
        lp_len_abs = 0.0
        lp_ang_abs = 0.0
        for lo in range(0, n, batch_size):
            hi = min(lo + batch_size, n)
            sub = rows[lo:hi]
            vb = panel.render_views(sub, [(1, prof), (2, prof)], 0, 0, seed=20260721)
            pred = trainer.predict(vb.views)
            cs_p = pred["cs_probs"].cpu().numpy()
            sg_p = pred["sg_probs"].cpu().numpy()
            lp_p = pred["lp_physical"].cpu().numpy()
            cs_chunks.append(cs_p)

            yt_sg = y_sg[lo:hi]
            yt_lp = y_lp[lo:hi]
            top5 = np.argpartition(sg_p, -5, axis=1)[:, -5:]
            sg_top1_hits += int((sg_p.argmax(axis=1) == yt_sg).sum())
            sg_top5_hits += int((top5 == yt_sg[:, None]).any(axis=1).sum())
            sg_gemd_sum += float((sg_p * gemd_np[yt_sg]).sum())
            lp_len_abs += float(np.abs(lp_p[:, :3] - yt_lp[:, :3]).sum())
            lp_ang_abs += float(np.abs(lp_p[:, 3:] - yt_lp[:, 3:]).sum())

        prob = np.concatenate(cs_chunks, axis=0)
        ps_list.append(prob)
        m = score_metrics_with_temp(prob, y_cs, temp)
        m.update(
            sg_top1=round(sg_top1_hits / n, 6),
            sg_top5=round(sg_top5_hits / n, 6),
            sg_gemd=round(sg_gemd_sum / n, 6),
            lp_length_mae_A=round(lp_len_abs / (3 * n), 6),
            lp_angle_mae_deg=round(lp_ang_abs / (3 * n), 6),
        )
        per_profile[prof] = m
        print(
            f"[Gen4 TEST] {prof}: top1={100*m['top1_acc']:.2f}% f1={100*m['macro_f1']:.2f}% "
            f"sg_top1={100*m['sg_top1']:.2f}% lp_len_mae={m['lp_length_mae_A']:.3f}A",
            flush=True,
        )

    pooled_p = np.concatenate(ps_list, axis=0)
    pooled_y = np.tile(y_cs, len(PROFILES))
    pred_sha = _store_npz(
        pred_all_path,
        probabilities=np.stack(ps_list, axis=0).astype(np.float32),
        labels=y_cs,
        labels_sg=y_sg,
        lattice_params=y_lp,
        material_ids=ids,
        profiles=np.asarray(PROFILES),
    )
    pooled_metrics = score_metrics_with_temp(pooled_p, pooled_y, temp)
    result = {
        "status": "complete",
        "domain": "synthetic_test",
        "run_id": frozen_row["run_id"],
        "backbone": frozen_row["backbone"],
        "n": n,
        "split_protocol": "gen4_80_10_10_held_out_test",
        "manifest_sha256": manifest_sha,
        "checkpoint_sha256": frozen_row["checkpoint_sha256"],
        "temperature_fitted_on": "synthetic_validation_only",
        "temperature": float(temp),
        "pooled": pooled_metrics,
        "mean_macro_f1": float(np.mean([q["macro_f1"] for q in per_profile.values()])),
        "worst_macro_f1": float(min(q["macro_f1"] for q in per_profile.values())),
        "mean_sg_top1": float(np.mean([q["sg_top1"] for q in per_profile.values()])),
        "mean_sg_top5": float(np.mean([q["sg_top5"] for q in per_profile.values()])),
        "mean_sg_gemd": float(np.mean([q["sg_gemd"] for q in per_profile.values()])),
        "mean_lp_length_mae_A": float(np.mean([q["lp_length_mae_A"] for q in per_profile.values()])),
        "mean_lp_angle_mae_deg": float(np.mean([q["lp_angle_mae_deg"] for q in per_profile.values()])),
        "profiles": per_profile,
        "prediction_file_sha256": pred_sha,
        "wall_s": round(time.perf_counter() - t0, 2),
        "completed_utc": _utc_now(),
    }
    _atomic_write_json(complete_path, result)
    return result


def _to_gen3_aligned(x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Gen3 real-domain alignment: omit 80.00 endpoint (3501->3500) & [0, 100] observed scaling."""
    x = np.asarray(x)
    mask = np.asarray(mask)
    if x.ndim != 2 or x.shape[1] != 3501 or mask.shape != x.shape or mask.dtype != np.bool_ or not np.isfinite(x).all():
        raise ValueError("corrupt protected 3501 native real input")
    y = x[:, :3500].astype(np.float64)
    m = mask[:, :3500].copy()
    if not m.any(axis=1).all():
        raise ValueError("no usable observations on an entire case")
    lo = np.min(np.where(m, y, np.inf), axis=1, keepdims=True)
    hi = np.max(np.where(m, y, -np.inf), axis=1, keepdims=True)
    if not np.all(hi > lo):
        raise ValueError("flat observed signal")
    result = np.where(m, 100.0 * (y - lo) / (hi - lo), 0.0).astype(np.float32)
    return result, m


def _load_real_domain(domain: str, project_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load exact SHA-256-verified InformedXRD or OpenAlphaDiffract real cohort (identical to Gen3)."""
    local = project_root / "_local"
    if domain in INFORMED_COHORTS:
        import h5py

        cohort = INFORMED_COHORTS[domain]
        base = local / "informedxrd_primary_20261207"
        prep = _read_json(project_root / "xrd_robustness/manifests/informedxrd_7cs_preparation_20261207.json")
        meta = prep["published_arrays"][cohort]
        rel = meta["publisher_url"].split("benchmark_payloads/", 1)[1]
        f = _verified(base / "official/release/benchmark_payloads" / rel, meta["sha256"])
        ledger = _verified(base / "official/benchmark_label_map_recommended.csv", prep["verified_label_ledger_sha256"])
        rows = [r for r in _csv_read(ledger) if r["cohort"] == cohort]
        if cohort.startswith("RRUFF"):
            with h5py.File(f, "r") as h:
                ids = h["case_ids"].asstr()[:]
                raw = h["X_test"][:]
                grid = h["two_theta"][:]
        else:
            with np.load(f, allow_pickle=False) as h:
                ids, raw, grid = (h[k] for k in ("record", "intensity", "two_theta"))
        n = REAL_EXPECTED[domain][0]
        if len(rows) != n or list(ids) != [r["case_id"] for r in rows]:
            raise ValueError(f"official case IDs/order differ for {domain}")
        if grid.ndim == 1:
            grid = np.broadcast_to(grid, raw.shape)
        if (
            grid.shape != raw.shape
            or not np.isfinite(raw).all()
            or not (np.diff(grid, axis=1) > 0).all()
            or (grid[:, 0] > 10.0 + 1e-6).any()
            or (grid[:, -1] < 79.98 - 1e-6).any()
        ):
            raise ValueError(f"official released arrays do not cover model grid for {domain}")
        score_grid = np.append(GRID_3500, 80.0)
        values = np.stack([np.interp(score_grid, g, r) for r, g in zip(raw, grid, strict=True)])
        x, m = _to_gen3_aligned(values, np.ones(values.shape, dtype=bool))
        y = np.asarray([CLASSES.index(r["qualified_system_for_7way"]) for r in rows], dtype=np.int64)
        info = {
            "spectrum_sha256": meta["sha256"],
            "label_ledger_sha256": prep["verified_label_ledger_sha256"],
            "input_protocol": "Exact Gen3-aligned 3,500-bin [0,100] protocol over official InformedXRD released arrays.",
            "mixed_calculated_and_measured": cohort.startswith("RRUFF"),
            "nested_view": cohort == "RRUFF-325",
        }
        return np.asarray(ids), x, m, y, info

    if domain == "alphadiffract_rruff_734":
        base = local / "informedxrd_primary_20261207/alpha734/issue4_recovered"
        f = _verified(base / "reconstructed_inputs.npz", ALPHA_INPUT_SHA)
        tab = _csv_read(_verified(base / "cohort.csv", ALPHA_MEMBERSHIP_SHA))
        with np.load(f, allow_pickle=False) as q:
            ids, x_raw, m_raw, labels = (q[k] for k in ("ids", "v11_x", "v11_observed", "labels"))
            y = np.asarray([CLASSES.index(s) for s in labels], dtype=np.int64)
            if not np.allclose(q["v11_grid"][:3500], GRID_3500, rtol=0.0, atol=1e-8):
                raise ValueError("Alpha734 prepared angles differ")
        if list(ids) != [r["variant"] for r in tab] or list(labels) != [r["processed_rruff_system"] for r in tab]:
            raise ValueError("Alpha734 author membership or prepared labels changed")
        x, m = _to_gen3_aligned(x_raw, m_raw)
        info = {
            "spectrum_sha256": ALPHA_INPUT_SHA,
            "source_manifest_sha256": ALPHA_MEMBERSHIP_SHA,
            "input_protocol": "Exact Gen3-aligned 3,500-bin [0,100] protocol over author-listed RRUFF-734 cohort (6 supported classes).",
        }
        return np.asarray(ids), x, m, y, info

    raise ValueError(f"unsupported or unapproved real domain: {domain}")


@torch.inference_mode()
def score_gen4_real_domains(
    run_dir: Path,
    trainer: Gen4Step,
    frozen_row: dict[str, Any],
    temp: float,
    approved_domains: list[str],
    *,
    project_root: Path,
    batch_size: int = 64,
) -> dict[str, dict[str, Any]]:
    """Score ONLY explicitly approved real-domain cohorts after Synthetic Test completes."""
    syn_done = run_dir / "synthetic_test" / "SCORE_COMPLETE.json"
    if not syn_done.is_file() or _read_json(syn_done).get("status") != "complete":
        raise ValueError("Synthetic Test must complete before scoring real-domain benchmarks")

    results: dict[str, dict[str, Any]] = {}
    for domain in approved_domains:
        if domain not in REAL_EXPECTED:
            raise ValueError(f"unrecognized real benchmark domain: {domain}")
        out_dir = run_dir / domain
        out_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = out_dir / "SCORE_COMPLETE.json"
        pred_path = out_dir / "predictions.npz"
        if receipt_path.is_file() and pred_path.is_file():
            existing = _read_json(receipt_path)
            if (
                existing.get("status") == "complete"
                and existing.get("domain") == domain
                and existing.get("checkpoint_sha256") == frozen_row["checkpoint_sha256"]
                and existing.get("temperature") == temp
                and existing.get("prediction_file_sha256") == _file_sha256(pred_path)
            ):
                results[domain] = existing
                continue

        ids, x, m, y, info = _load_real_domain(domain, project_root)
        n, support = REAL_EXPECTED[domain]
        if (
            x.shape != (n, GRID_BINS)
            or m.shape != x.shape
            or y.shape != (n,)
            or ids.shape != (n,)
            or len(np.unique(ids)) != n
            or len(np.unique(y)) != support
        ):
            raise ValueError(f"unexpected real cohort shape/support for {domain}")

        cs_chunks = []
        sg_top5_idx_chunks = []
        sg_top5_prob_chunks = []
        lp_chunks = []
        for lo in range(0, n, batch_size):
            hi = min(lo + batch_size, n)
            v = torch.as_tensor(x[lo:hi], device=trainer.device).unsqueeze(0)  # [1, B, 3500]
            pred = trainer.predict(v)
            cs_chunks.append(pred["cs_probs"].cpu().numpy())
            sg_p = pred["sg_probs"].cpu()
            vals5, idx5 = torch.topk(sg_p, k=5, dim=1)
            sg_top5_idx_chunks.append(idx5.numpy().astype(np.int16))
            sg_top5_prob_chunks.append(vals5.numpy().astype(np.float32))
            lp_chunks.append(pred["lp_physical"].cpu().numpy().astype(np.float32))

        cs_probs = np.concatenate(cs_chunks, axis=0)
        q0 = score_metrics_with_temp(
            cs_probs, y, temp, macro_supported_only=(domain == "alphadiffract_rruff_734")
        )
        pred_sha = _store_npz(
            pred_path,
            probabilities=cs_probs.astype(np.float32),
            labels=y,
            ids=ids,
            observation_mask=m,
            sg_top5_idx=np.concatenate(sg_top5_idx_chunks, axis=0),
            sg_top5_prob=np.concatenate(sg_top5_prob_chunks, axis=0),
            lp_physical=np.concatenate(lp_chunks, axis=0),
        )
        rec = {
            "status": "complete",
            "domain": domain,
            "run_id": frozen_row["run_id"],
            "backbone": frozen_row["backbone"],
            "checkpoint_sha256": frozen_row["checkpoint_sha256"],
            "temperature": float(temp),
            "observation_missing_bins": int((~m).sum()),
            "prediction_file_sha256": pred_sha,
            "source_protocol": info,
            "completed_utc": _utc_now(),
            **{k: v for k, v in q0.items() if k != "temperature"},
        }
        _atomic_write_json(receipt_path, rec)
        results[domain] = rec
        print(
            f"[Gen4 REAL] {domain} (n={n}): top1={100*rec['top1_acc']:.2f}% "
            f"top2={100*rec['top2_acc']:.2f}% macro_f1={100*rec['macro_f1']:.2f}% "
            f"ece_cal={100*rec['ece_calibrated']:.2f}%",
            flush=True,
        )
    return results


def write_gen4_comparison_report(
    run_dir: Path,
    frozen_row: dict[str, Any],
    temp_rec: dict[str, Any],
    synthetic_rec: dict[str, Any],
    real_recs: dict[str, dict[str, Any]],
    *,
    gen3_run_dir: Path,
) -> dict[str, Any]:
    """Generate structured JSON + Markdown Gen4 vs Gen3 vs OpenAlphaDiffract comparison report."""
    domains_order = ["synthetic_test"] + list(real_recs.keys())
    gen3_map: dict[str, dict[str, Any]] = {}
    for dom in domains_order:
        p = gen3_run_dir / dom / "SCORE_COMPLETE.json"
        if p.is_file():
            gen3_map[dom] = _read_json(p)

    rows_json: dict[str, Any] = {}
    md = [
        f"# Gen4 ({frozen_row['backbone']}) vs Gen3 最终对比汇总",
        "",
        f"- **Run ID**: `{frozen_row['run_id']}` | **Backbone**: `{frozen_row['backbone']}`",
        f"- **训练停止**: 第 **{frozen_row['stop_epoch']}** 轮（`{frozen_row['reason']}`）；最佳合成 Validation 选模点：第 **{frozen_row['epoch']}** 轮（Macro-F1 = `{100*frozen_row['score']:.2f}%`，最佳 NLL 轮次 = `{frozen_row.get('best_nll_epoch')}`）",
        f"- **冻结模型**: `{run_dir / frozen_row['checkpoint']}`（SHA-256: `{frozen_row['checkpoint_sha256']}`）",
        f"- **温度校准（仅在合成 Validation 拟合）**: `T = {temp_rec['temperature']:.4f}`（NLL `{temp_rec['nll_before']:.4f}` → `{temp_rec['nll_after']:.4f}`）",
        "",
        "## 1. 晶系分类核心对比（Gen4 vs Gen3）",
        "",
        "| 评价队列 | n | Gen4 Top-1 | Gen4 Top-2 | Gen4 Macro-F1 | Gen3 Top-1 | Gen3 Macro-F1 | Δ Top-1 (Gen4−Gen3) | Δ Macro-F1 | Gen4 原始 / 校准 ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for dom in domains_order:
        g4_raw = synthetic_rec if dom == "synthetic_test" else real_recs[dom]
        g4 = g4_raw["pooled"] if dom == "synthetic_test" else g4_raw
        g3_raw = gen3_map.get(dom)
        g3 = (g3_raw["pooled"] if (g3_raw is not None and dom == "synthetic_test") else g3_raw)

        g4_t1, g4_t2, g4_f1 = g4["top1_acc"], g4["top2_acc"], g4["macro_f1"]
        g3_t1 = g3["top1_acc"] if g3 is not None else None
        g3_f1 = g3["macro_f1"] if g3 is not None else None
        d_t1 = (g4_t1 - g3_t1) if g3_t1 is not None else None
        d_f1 = (g4_f1 - g3_f1) if g3_f1 is not None else None

        rows_json[dom] = {
            "n_gen4": g4_raw["n"],
            "n_gen3": g3_raw["n"] if g3_raw is not None else None,
            "same_cohort": dom != "synthetic_test",
            "gen4": {
                "top1_acc": g4_t1,
                "top2_acc": g4_t2,
                "macro_f1": g4_f1,
                "balanced_accuracy": g4["balanced_accuracy"],
                "ece_raw": g4["ece_raw"],
                "ece_calibrated": g4["ece_calibrated"],
            },
            "gen3": (
                {
                    "top1_acc": g3_t1,
                    "top2_acc": g3["top2_acc"],
                    "macro_f1": g3_f1,
                    "ece_calibrated": g3["ece_calibrated"],
                }
                if g3 is not None
                else None
            ),
            "delta_gen4_minus_gen3": (
                {"top1_pp": round(100.0 * d_t1, 2), "macro_f1_pp": round(100.0 * d_f1, 2)}
                if d_t1 is not None and d_f1 is not None
                else None
            ),
        }

        fmt = lambda v: "N/A" if v is None else f"{100.0 * v:.2f}%"
        fmt_d = lambda v: "N/A" if v is None else f"{100.0 * v:+.2f} pp"
        md.append(
            f"| {dom} | {g4_raw['n']} | {fmt(g4_t1)} | {fmt(g4_t2)} | {fmt(g4_f1)} | "
            f"{fmt(g3_t1)} | {fmt(g3_f1)} | {fmt_d(d_t1)} | {fmt_d(d_f1)} | "
            f"{fmt(g4['ece_raw'])} / {fmt(g4['ece_calibrated'])} |"
        )

    if "alphadiffract_rruff_734" in real_recs:
        a4 = real_recs["alphadiffract_rruff_734"]["top1_acc"]
        gap_pp = 100.0 * (a4 - ALPHADIFFRACT_PUBLIC_SINGLE_TOP1)
        rows_json["alphadiffract_rruff_734"]["alphadiffract_public_single_top1"] = ALPHADIFFRACT_PUBLIC_SINGLE_TOP1
        rows_json["alphadiffract_rruff_734"]["delta_vs_alphadiffract_pp"] = round(gap_pp, 2)
        md.extend(
            [
                "",
                f"- **OpenAlphaDiffract 公开单模型对照（RRUFF-734）**: `60.22%` Top-1；Gen4 为 `{100.0 * a4:.2f}%`（差距 `{gap_pp:+.2f} pp`，Gen3 原为 `50.27%` / `-9.95 pp`）。",
            ]
        )

    md.extend(
        [
            "",
            "## 2. Gen4 多任务辅助能力（合成 Held-Out Test，6 档 OOD 均值）",
            "",
            f"- **Space Group (230 类)**: Top-1 = `{100*synthetic_rec['mean_sg_top1']:.2f}%` | Top-5 = `{100*synthetic_rec['mean_sg_top5']:.2f}%` | Expected GEMD = `{synthetic_rec['mean_sg_gemd']:.3f}`",
            f"- **常规晶胞参数回归 (spglib)**: 晶轴 `(a,b,c)` MAE = `{synthetic_rec['mean_lp_length_mae_A']:.4f} Å` | 晶角 `(α,β,γ)` MAE = `{synthetic_rec['mean_lp_angle_mae_deg']:.3f}°`",
            "",
            "## 3. 口径与证据边界说明",
            "",
            "- **真实域 4 个队列（`informed_rruff_473`、`informed_rruff_325`、`informed_opxrd_98`、`alphadiffract_rruff_734`）与 Gen3 为 100% 同卷、同标签、同 3,500 点 `[0,100]` 归一化协议对比**；`RRUFF-325` 是 `RRUFF-473` 的子集，非独立验证。",
            "- **`synthetic_test` 非同卷直接对照**：Gen4 合成测试集为新 80/10/10 划分的 `15,496` 个独立父结构，Gen3 为旧划分的 `23,245` 个父结构（模拟器物理核完全相同）。",
            "- 温度校准参数 $T$ 仅在冻结模型的合成 Validation 集上拟合，未触碰任何 Test 或真实域标签。",
        ]
    )

    comp_json = {
        "schema": "ai4science.gen4.comparison_vs_gen3.v1",
        "run_id": frozen_row["run_id"],
        "backbone": frozen_row["backbone"],
        "best_epoch": frozen_row["epoch"],
        "stop_epoch": frozen_row["stop_epoch"],
        "reason": frozen_row["reason"],
        "checkpoint_sha256": frozen_row["checkpoint_sha256"],
        "temperature": temp_rec["temperature"],
        "gen3_reference_run": str(gen3_run_dir),
        "domains": rows_json,
        "synthetic_multitask": {
            "mean_sg_top1": synthetic_rec["mean_sg_top1"],
            "mean_sg_top5": synthetic_rec["mean_sg_top5"],
            "mean_sg_gemd": synthetic_rec["mean_sg_gemd"],
            "mean_lp_length_mae_A": synthetic_rec["mean_lp_length_mae_A"],
            "mean_lp_angle_mae_deg": synthetic_rec["mean_lp_angle_mae_deg"],
        },
        "generated_utc": _utc_now(),
    }
    comp_json_path = run_dir / "GEN4_VS_GEN3_COMPARISON.json"
    _atomic_write_json(comp_json_path, comp_json)

    report_path = run_dir / "最终对比汇总.md"
    tmp_md = report_path.with_suffix(".md.tmp")
    tmp_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    tmp_md.replace(report_path)

    complete_manifest = {
        "schema": "ai4science.gen4.run_complete.v1",
        "status": "complete",
        "run_id": frozen_row["run_id"],
        "backbone": frozen_row["backbone"],
        "best_epoch": frozen_row["epoch"],
        "stop_epoch": frozen_row["stop_epoch"],
        "checkpoint_sha256": frozen_row["checkpoint_sha256"],
        "report": report_path.name,
        "report_sha256": _file_sha256(report_path),
        "comparison_json": comp_json_path.name,
        "comparison_json_sha256": _file_sha256(comp_json_path),
        "scored_domains": {
            dom: _file_sha256(run_dir / dom / "SCORE_COMPLETE.json") for dom in domains_order
        },
        "completed_utc": _utc_now(),
    }
    _atomic_write_json(run_dir / "RUN_COMPLETE.json", complete_manifest)
    return comp_json


def run_post_freeze_pipeline(
    *,
    run_dir: Path,
    cache_dir: Path,
    fixed_val_dir: Path | None,
    split_dir: Path,
    gen3_trainval_pack_dir: Path,
    gen3_test_cpu_cache_dir: Path,
    gen3_run_dir: Path,
    project_root: Path,
    scoring_auth_path: Path | None = None,
    skip_synthetic_test: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Execute complete post-freeze evaluation: Val temp fit -> default Synthetic Test -> authorized real domains."""
    store = Gen4CachedStore(cache_dir, verify_shards=False)
    fixed_val = (
        Gen4FixedValidationCache(fixed_val_dir, store, verify_sha256=False)
        if fixed_val_dir is not None
        else None
    )
    frozen_row, trainer = load_frozen_gen4_trainer(run_dir, store, device=device)
    panel = Gen4Panel(device=device, cfg=DEFAULT_PHYSICS)

    # 1. Fit Validation-only temperature calibration
    temp_rec = ensure_frozen_validation_temperature(
        run_dir, store, trainer, frozen_row, fixed_val=fixed_val, panel=None if fixed_val is not None else panel
    )
    temp = float(temp_rec["temperature"])

    # 2. Default post-freeze Synthetic Test (enabled by default unless explicitly skipped)
    if skip_synthetic_test:
        raise ValueError("skip_synthetic_test is disabled for standard Gen4 post-freeze evaluation")
    synthetic_rec = score_gen4_synthetic_test(
        run_dir,
        trainer,
        panel,
        frozen_row,
        temp,
        split_dir=split_dir,
        gen3_trainval_pack_dir=gen3_trainval_pack_dir,
        gen3_test_cpu_cache_dir=gen3_test_cpu_cache_dir,
    )

    # 3. Authorized real-domain benchmarks (strictly scoped to SCORING_AUTH.json)
    approved_real: list[str] = []
    if scoring_auth_path is not None and scoring_auth_path.is_file():
        auth = _read_json(scoring_auth_path)
        if (
            auth.get("schema") != "ai4science.gen4.scoring_auth.v1"
            or auth.get("run_id") != frozen_row["run_id"]
            or auth.get("checkpoint_sha256") != frozen_row["checkpoint_sha256"]
        ):
            raise ValueError("SCORING_AUTH.json does not match frozen run_id or checkpoint_sha256")
        approved_real = [d for d in auth.get("approved_real_domains", []) if d in REAL_EXPECTED]

    real_recs = score_gen4_real_domains(
        run_dir,
        trainer,
        frozen_row,
        temp,
        approved_real,
        project_root=project_root,
    )

    return write_gen4_comparison_report(
        run_dir,
        frozen_row,
        temp_rec,
        synthetic_rec,
        real_recs,
        gen3_run_dir=gen3_run_dir,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gen4 post-freeze scoring and Gen3 comparison report.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fixed-val-cache", type=Path, default=None)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--gen3-trainval-pack", type=Path, required=True)
    parser.add_argument("--gen3-test-cache", type=Path, required=True)
    parser.add_argument("--gen3-run-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--scoring-auth", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args(argv)

    comp = run_post_freeze_pipeline(
        run_dir=args.run_dir,
        cache_dir=args.cache,
        fixed_val_dir=args.fixed_val_cache,
        split_dir=args.split_dir,
        gen3_trainval_pack_dir=args.gen3_trainval_pack,
        gen3_test_cpu_cache_dir=args.gen3_test_cache,
        gen3_run_dir=args.gen3_run_dir,
        project_root=args.project_root,
        scoring_auth_path=args.scoring_auth,
        device=args.device,
    )
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
