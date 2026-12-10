"""Gen4 resumable formal trainer, 6-profile multi-task validator, and Stage 0 acceptance gate.

Strict data-isolation contract:
  - Opens ONLY the Gen4 Train+Validation packed reflection cache (which physically excludes
    all 15,496 Gen4 Test parents), Train nominal cache, and synthetic fixed Validation cache.
  - Never opens Test or any real-domain benchmark (InformedXRD, RRUFF, CNRS).
  - Requires explicit invocation (--stage0-only or --run-training); importing never trains.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import torch

from xrd_robustness.gen3.batch_geometry import batch_parameters as gen3_batch_parameters
from xrd_robustness.gen3.cu_candidate_profiles import POL, PROFILES, SHL, WAVE, draw as gen3_draw
from xrd_robustness.gen3.ragged import RaggedCudaFCJ

from .fast_cuda import (
    FastRaggedCudaFCJ,
    Gen4FixedValidationCache,
    Gen4NominalCache,
    Gen4TrajectoryPrefetch,
    build_gen4_fixed_validation_cache,
    build_gen4_nominal_cache,
    gen3_physics_binding,
)
from .model import Gen4ModelConfig
from .objective import load_gemd_distance_matrix
from .panel import Gen4Panel
from .physics import DEFAULT_PHYSICS
from .split_80_10_10 import Gen4CachedStore
from .step import Gen4ParentOrder, Gen4Step, Gen4TrainConfig, state_hash


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def query_gpu_telemetry() -> dict[str, Any] | None:
    """Query local GPU temperature, VRAM, and utilization via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu,pstate",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "temp_c": float(parts[0]),
            "used_mib": float(parts[1]),
            "total_mib": float(parts[2]),
            "util_pct": float(parts[3]),
            "pstate": parts[4],
        }
    except Exception:
        return None


def compute_contract_hash(
    run_id: str,
    tcfg: Gen4TrainConfig,
    packed_index_hash: str,
) -> str:
    payload = {
        "schema": "ai4science.gen4.formal_contract.v1",
        "run_id": run_id,
        "train_config": asdict(tcfg),
        "loss_config": asdict(tcfg.make_loss_config()),
        "packed_index_hash": packed_index_hash,
        "physics_binding": gen3_physics_binding(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _macro_f1_from_confusion(conf: np.ndarray) -> float:
    f1s = []
    for c in range(conf.shape[0]):
        tp = float(conf[c, c])
        fp = float(conf[:, c].sum() - tp)
        fn = float(conf[c, :].sum() - tp)
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s))


@torch.inference_mode()
def evaluate_validation_profiles(
    trainer: Gen4Step,
    store: Gen4CachedStore,
    *,
    fixed_val: Gen4FixedValidationCache | None = None,
    panel: Gen4Panel | None = None,
    batch_size: int = 128,
    max_parents: int | None = None,
) -> dict[str, Any]:
    """Evaluate all 6 canonical Gen3 OOD profiles across Crystal System, Space Group, and Lattice."""
    val_meta = store.rows["validation"]
    n_total = len(val_meta) if max_parents is None else min(len(val_meta), int(max_parents))
    if fixed_val is None and panel is None:
        raise ValueError("either fixed_val or panel must be supplied for validation")

    y_cs_all = np.array([r["label_cs"] for r in val_meta[:n_total]], dtype=np.int64)
    y_sg_all = np.array([r["label_sg"] for r in val_meta[:n_total]], dtype=np.int64)
    y_lp_all = np.array([r["lattice_params"] for r in val_meta[:n_total]], dtype=np.float32)
    gemd_np = load_gemd_distance_matrix().numpy()

    t0 = time.perf_counter()
    per_profile: dict[str, dict[str, float]] = {}

    for prof in PROFILES:
        conf = np.zeros((7, 7), dtype=np.int64)
        nll_sum = 0.0
        sg_top1_hits = 0
        sg_top5_hits = 0
        sg_gemd_sum = 0.0
        lp_len_abs_sum = 0.0
        lp_ang_abs_sum = 0.0

        for start in range(0, n_total, batch_size):
            stop = min(start + batch_size, n_total)
            if fixed_val is not None:
                views = fixed_val.get(prof, start, stop, trainer.device)
            else:
                assert panel is not None
                sub_rows = store.get("validation", range(start, stop))
                views = panel.validation_batch(sub_rows, prof).views

            pred = trainer.predict(views)
            cs_p = pred["cs_probs"].cpu().numpy()
            sg_p = pred["sg_probs"].cpu().numpy()
            lp_p = pred["lp_physical"].cpu().numpy()

            yt_cs = y_cs_all[start:stop]
            yt_sg = y_sg_all[start:stop]
            yt_lp = y_lp_all[start:stop]

            yp_cs = cs_p.argmax(axis=1)
            for t_i, p_i in zip(yt_cs.tolist(), yp_cs.tolist()):
                conf[t_i, p_i] += 1
            p_true = np.clip(cs_p[np.arange(stop - start), yt_cs], 1e-12, 1.0)
            nll_sum += float(-np.log(p_true).sum())

            top5 = np.argpartition(sg_p, -5, axis=1)[:, -5:]
            yp_sg = sg_p.argmax(axis=1)
            sg_top1_hits += int((yp_sg == yt_sg).sum())
            sg_top5_hits += int((top5 == yt_sg[:, None]).any(axis=1).sum())
            sg_gemd_sum += float((sg_p * gemd_np[yt_sg]).sum())

            lp_len_abs_sum += float(np.abs(lp_p[:, :3] - yt_lp[:, :3]).sum())
            lp_ang_abs_sum += float(np.abs(lp_p[:, 3:] - yt_lp[:, 3:]).sum())

        cs_acc = float(np.trace(conf) / max(1, n_total))
        cs_f1 = _macro_f1_from_confusion(conf)
        per_profile[prof] = {
            "cs_macro_f1": round(cs_f1, 6),
            "cs_accuracy": round(cs_acc, 6),
            "cs_nll": round(nll_sum / max(1, n_total), 6),
            "sg_top1": round(sg_top1_hits / max(1, n_total), 6),
            "sg_top5": round(sg_top5_hits / max(1, n_total), 6),
            "sg_gemd": round(sg_gemd_sum / max(1, n_total), 6),
            "lp_length_mae_A": round(lp_len_abs_sum / max(1, 3 * n_total), 6),
            "lp_angle_mae_deg": round(lp_ang_abs_sum / max(1, 3 * n_total), 6),
        }

    wall_s = time.perf_counter() - t0
    agg = {
        k: round(float(np.mean([per_profile[p][k] for p in PROFILES])), 6)
        for k in (
            "cs_macro_f1",
            "cs_accuracy",
            "cs_nll",
            "sg_top1",
            "sg_top5",
            "sg_gemd",
            "lp_length_mae_A",
            "lp_angle_mae_deg",
        )
    }
    return {
        "evaluated_parents": n_total,
        "used_fixed_val_cache": fixed_val is not None,
        "wall_s": round(wall_s, 3),
        "profiles_per_s": round((len(PROFILES) * n_total) / max(1e-6, wall_s), 2),
        "mean": agg,
        "per_profile": per_profile,
    }


def _verify_warp_ballot_parity(store: Gen4CachedStore, panel: Gen4Panel) -> dict[str, Any]:
    """Verify FastRaggedCudaFCJ produces bit-identical output to Gen3 RaggedCudaFCJ on real cached parents."""
    if not panel.is_cuda:
        return {"skipped": True, "reason": "cpu_mode"}
    rows = store.get("train", range(8))
    gen3_rend = RaggedCudaFCJ(str(panel.dev))
    fast_rend = FastRaggedCudaFCJ(str(panel.dev))
    refl_list = []
    counts = []
    for r in rows:
        hkl = torch.tensor(r.reflections["hkl"], device=panel.dev, dtype=torch.float64)
        d = torch.tensor(r.reflections["d"], device=panel.dev, dtype=torch.float64)
        mult = torch.tensor(r.reflections["mult"], device=panel.dev, dtype=torch.float64)
        fsq = torch.tensor(r.reflections["fsq"], device=panel.dev, dtype=torch.float64)
        G = torch.tensor(r.metric, device=panel.dev, dtype=torch.float64).unsqueeze(0)
        vid = torch.zeros(len(d), device=panel.dev, dtype=torch.long)
        opt = gen3_draw(
            torch.zeros((1, 16), device=panel.dev),
            torch.ones((1, 16, 3), device=panel.dev, dtype=torch.float64),
            torch.ones(1, device=panel.dev, dtype=torch.long),
            "nominal",
        )
        rf = gen3_batch_parameters(
            hkl, d, mult, fsq, G, vid, opt.sample,
            wavelength=WAVE, polarization=POL, azimuth=0.0,
            U=opt.U, V=opt.V, W=opt.W, X=opt.X, Y=opt.Y, Z=opt.Z,
        ).float().contiguous()
        refl_list.append(rf)
        counts.append(len(rf))
    refl_cat = torch.cat(refl_list, dim=0)
    y_ref = gen3_rend.render_ragged(panel.grid32, refl_cat, counts, SHL)
    y_fast = fast_rend.render_ragged(panel.grid32, refl_cat, counts, SHL)
    max_diff = float((y_ref - y_fast).abs().max().item())
    return {"checked_parents": len(rows), "bitwise_identical": bool(torch.equal(y_ref, y_fast)), "max_abs_diff": max_diff}


def run_stage0_acceptance(
    *,
    cache_dir: Path,
    nominal_cache_dir: Path,
    fixed_val_dir: Path | None,
    out_dir: Path,
    backbone: str = "convnext_mt",
    steps: int = 128,
    device: str = "cuda:0",
    seed: int = 20261209,
    max_epochs: int = 60,
    verify_cache_sha256: bool = True,
) -> dict[str, Any]:
    """Run formal Gen4 Stage 0 engineering acceptance (Train+Val only; zero Test/real access)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    t_prep0 = time.perf_counter()
    store = Gen4CachedStore(cache_dir, verify_shards=True)
    prep_s = time.perf_counter() - t_prep0

    nominal_cache = Gen4NominalCache(nominal_cache_dir, store, verify_sha256=verify_cache_sha256)
    fixed_val = (
        Gen4FixedValidationCache(fixed_val_dir, store, verify_sha256=verify_cache_sha256)
        if fixed_val_dir is not None
        else None
    )

    train_n = len(store.rows["train"])
    val_n = len(store.rows["validation"])
    mcfg = Gen4ModelConfig(backbone=backbone)
    tcfg = Gen4TrainConfig(seed=seed, train_n=train_n, batch_size=16, max_epochs=max_epochs, model=mcfg)
    lcfg = tcfg.make_loss_config()
    lcfg_stage0 = replace(lcfg, js_warmup_steps=4, js_probe_every=100)

    panel = Gen4Panel(device=device, cfg=DEFAULT_PHYSICS)
    parity = _verify_warp_ballot_parity(store, panel)
    if not parity.get("bitwise_identical", True):
        raise RuntimeError(f"warp-ballot CUDA parity failed: {parity}")

    # Verify nominal cache matches live View-0 nominal bit-for-bit on first 8 real Train parents
    rows8 = store.get("train", range(8))
    live_nom8 = panel.render_views(rows8, [(0, "nominal")], 0, 0, seed=seed).views[0].cpu()
    cached_nom8 = nominal_cache.slice_pinned(rows8)
    nominal_bitwise_match = bool(torch.equal(live_nom8, cached_nom8))
    if not nominal_bitwise_match:
        raise RuntimeError("Train nominal cache does not match live Gen3 nominal rendering bit-for-bit")

    trainer = Gen4Step(device=device, cfg=tcfg, loss_cfg=lcfg_stage0)
    order = Gen4ParentOrder(train_n=train_n, batch_size=tcfg.batch_size, seed=tcfg.seed)
    prefetch = Gen4TrajectoryPrefetch(store, nominal_cache=nominal_cache)
    is_cuda = trainer.device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(trainer.device)

    try:
        warmup = 8
        idxs0, _ = order.get(0)
        prefetch.offer(0, idxs0)
        for s in range(warmup):
            idxs, ep = order.get(s)
            rows, pack, nom = prefetch.feed(s, idxs)
            nxt_idxs, _ = order.get(s + 1)
            prefetch.offer(s + 1, nxt_idxs)
            b = panel.train_batch(rows, epoch=ep, step=s, seed=tcfg.seed, cpu_pack=pack, nominal=nom)
            trainer.train_step(b.views, b.labels_cs, b.labels_sg, b.lattice_targets, prevalidated=True)

        if is_cuda:
            torch.cuda.synchronize(trainer.device)
        t0 = time.perf_counter()
        parent_total = 0
        probes = 0
        for s in range(warmup, warmup + steps):
            idxs, ep = order.get(s)
            rows, pack, nom = prefetch.feed(s, idxs)
            if s + 1 < warmup + steps:
                nxt_idxs, _ = order.get(s + 1)
                prefetch.offer(s + 1, nxt_idxs)
            b = panel.train_batch(rows, epoch=ep, step=s, seed=tcfg.seed, cpu_pack=pack, nominal=nom)
            m = trainer.train_step(b.views, b.labels_cs, b.labels_sg, b.lattice_targets, prevalidated=True)
            parent_total += len(rows)
            if m["probe"] is not None:
                probes += 1
        if is_cuda:
            torch.cuda.synchronize(trainer.device)
        train_dt = time.perf_counter() - t0
        train_rate = parent_total / train_dt
    finally:
        prefetch.close()

    # Full 6-profile synthetic validation timing (all 15,496 parents if fixed_val present, else 512)
    val_report = evaluate_validation_profiles(
        trainer,
        store,
        fixed_val=fixed_val,
        panel=None if fixed_val is not None else panel,
        batch_size=128,
        max_parents=None if fixed_val is not None else 512,
    )

    # Bit-exact GPU checkpoint save/restore parity check
    next_s = warmup + steps
    idxs_r, ep_r = order.get(next_s)
    rows_r = store.get("train", idxs_r)
    nom_r = nominal_cache.slice_pinned(rows_r)
    b_r = panel.train_batch(rows_r, epoch=ep_r, step=next_s, seed=tcfg.seed, nominal=nom_r)
    contract_hash = compute_contract_hash(f"stage0-{backbone}", tcfg, store.index_hash)
    with tempfile.TemporaryDirectory() as tmpd:
        ckpt = Path(tmpd) / "stage0_resume.pt"
        trainer.save(ckpt, f"stage0-{backbone}", contract_hash)
        m_live = trainer.train_step(b_r.views, b_r.labels_cs, b_r.labels_sg, b_r.lattice_targets, prevalidated=True)
        h_live = state_hash(trainer.model)

        replayed = Gen4Step(device=device, cfg=tcfg, loss_cfg=lcfg_stage0)
        replayed.restore(ckpt, f"stage0-{backbone}", contract_hash)
        m_rep = replayed.train_step(b_r.views, b_r.labels_cs, b_r.labels_sg, b_r.lattice_targets, prevalidated=True)
        h_rep = state_hash(replayed.model)
    resume_diff = abs(float(m_live["loss"]) - float(m_rep["loss"]))
    resume_match = h_live == h_rep and resume_diff == 0.0

    peak_alloc = float(torch.cuda.max_memory_allocated(trainer.device)) / (1024 * 1024) if is_cuda else 0.0
    peak_res = float(torch.cuda.max_memory_reserved(trainer.device)) / (1024 * 1024) if is_cuda else 0.0
    telem = query_gpu_telemetry()

    raw_train_60h = (max_epochs * train_n) / (3600.0 * train_rate)
    n_val_checks = max_epochs // 5
    raw_val_60h = (n_val_checks * 6 * val_n) / (3600.0 * val_report["profiles_per_s"])
    raw_total_60h = raw_train_60h + raw_val_60h
    guarded_60h = 1.3 * raw_total_60h

    gates = {
        "packed_cache_verified": True,
        "warp_ballot_bitwise_gen3_parity": bool(parity.get("bitwise_identical", True)),
        "nominal_cache_bitwise_match": nominal_bitwise_match,
        "fixed_validation_full_6_profiles": fixed_val is not None and val_report["evaluated_parents"] == val_n,
        "cuda_resume_bit_exact": resume_match,
        "thermal_within_limits": (telem is None or telem["temp_c"] < 80.0),
        "fits_single_overnight_12h_guarded": guarded_60h <= 12.0,
    }
    status = "PASS" if all(gates.values()) else "CHECK_GATES"
    receipt = {
        "schema": "ai4science.gen4.stage0.v1",
        "status": status,
        "scope": "train_and_synthetic_validation_only",
        "independent_test_or_real_data_read": False,
        "timestamp_utc": _utc_now(),
        "backbone": backbone,
        "parameter_count": trainer.model.parameter_count,
        "feat_dim": trainer.model.feat_dim,
        "model_config": asdict(mcfg),
        "train_config": {k: v for k, v in asdict(tcfg).items() if k != "model"},
        "packed_index_hash": store.index_hash,
        "physics_binding": gen3_physics_binding(),
        "cache_prepare_s": round(prep_s, 2),
        "warp_ballot_parity": parity,
        "train_parents_per_s": round(train_rate, 2),
        "probes_executed": probes,
        "validation_benchmark": {
            "evaluated_parents": val_report["evaluated_parents"],
            "used_fixed_val_cache": val_report["used_fixed_val_cache"],
            "wall_s": val_report["wall_s"],
            "profiles_per_s": val_report["profiles_per_s"],
        },
        "peak_vram_allocated_mib": round(peak_alloc, 1),
        "peak_vram_reserved_mib": round(peak_res, 1),
        "gpu_telemetry": telem,
        "resume_loss_abs_diff": resume_diff,
        "resume_exact_hash_match": resume_match,
        "budget": {
            "max_epochs": max_epochs,
            "raw_train_60ep_h": round(raw_train_60h, 2),
            "raw_val_60ep_h": round(raw_val_60h, 2),
            "raw_total_60ep_h": round(raw_total_60h, 2),
            "guarded_30pct_60ep_h": round(guarded_60h, 2),
            "projected_35ep_earlystop_raw_h": round(raw_total_60h * 35.0 / max_epochs, 2),
        },
        "gates": gates,
        "stage0_wall_s": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "STAGE0_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_formal_training(
    *,
    run_id: str,
    run_dir: Path,
    cache_dir: Path,
    nominal_cache_dir: Path,
    fixed_val_dir: Path | None = None,
    backbone: str = "convnext_mt",
    device: str = "cuda:0",
    seed: int = 20261209,
    max_epochs: int = 60,
    max_wall_minutes: float | None = None,
    cutoff_iso: str | None = None,
    stop_file: Path | None = None,
    thermal_pause_c: float = 82.0,
    thermal_abort_c: float = 87.0,
) -> dict[str, Any]:
    """Execute or resume a formal Gen4 Train+Validation run with atomic checkpoints & thermal guard."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_last = run_dir / "last.pt"
    ckpt_best_f1 = run_dir / "best_macro_f1.pt"
    ckpt_best_nll = run_dir / "best_nll.pt"
    epochs_log = run_dir / "train_epochs.jsonl"
    val_log = run_dir / "validations.jsonl"
    probes_log = run_dir / "js_probes.jsonl"

    t_session0 = time.monotonic()
    deadline = None if max_wall_minutes is None else (t_session0 + 60.0 * float(max_wall_minutes))
    cutoff_dt = datetime.fromisoformat(cutoff_iso) if cutoff_iso is not None else None
    if cutoff_dt is not None and cutoff_dt.tzinfo is None:
        raise ValueError("cutoff_iso must be timezone-aware")

    store = Gen4CachedStore(cache_dir, verify_shards=True)
    nominal_cache = Gen4NominalCache(nominal_cache_dir, store, verify_sha256=False)
    fixed_val = (
        Gen4FixedValidationCache(fixed_val_dir, store, verify_sha256=False)
        if fixed_val_dir is not None
        else None
    )

    train_n = len(store.rows["train"])
    mcfg = Gen4ModelConfig(backbone=backbone)
    tcfg = Gen4TrainConfig(seed=seed, train_n=train_n, batch_size=16, max_epochs=max_epochs, model=mcfg)
    contract_hash = compute_contract_hash(run_id, tcfg, store.index_hash)

    panel = Gen4Panel(device=device, cfg=DEFAULT_PHYSICS)
    trainer = Gen4Step(device=device, cfg=tcfg)
    order = Gen4ParentOrder(train_n=train_n, batch_size=tcfg.batch_size, seed=tcfg.seed)

    pending_val = False
    if ckpt_last.is_file():
        pending_val, _ = trainer.restore(ckpt_last, run_id, contract_hash)

    def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def _run_and_record_validation(epoch_done: int) -> None:
        val_res = evaluate_validation_profiles(
            trainer,
            store,
            fixed_val=fixed_val,
            panel=None if fixed_val is not None else panel,
            batch_size=128,
        )
        mean_m = val_res["mean"]
        trainer.early = trainer.early.update(epoch_done, mean_m["cs_macro_f1"], val_nll=mean_m["cs_nll"])
        val_rec = {
            "timestamp_utc": _utc_now(),
            "epoch": epoch_done,
            "step": trainer.weight.next_step,
            "js_coefficient": trainer.weight.coefficient,
            "early_stop": asdict(trainer.early),
            **val_res,
        }
        _append_jsonl(val_log, val_rec)
        if trainer.early.strict_epoch == epoch_done:
            trainer.save(ckpt_best_f1, run_id, contract_hash, pending_val=False, extra={"epoch": epoch_done, "val": mean_m})
        if trainer.early.best_nll_epoch == epoch_done:
            trainer.save(ckpt_best_nll, run_id, contract_hash, pending_val=False, extra={"epoch": epoch_done, "val": mean_m})
        trainer.save(ckpt_last, run_id, contract_hash, pending_val=False, extra={"epoch": epoch_done, "val": mean_m})

    # Complete any pending validation from a previous interrupted session before stepping further
    if pending_val:
        completed_ep = trainer.weight.next_step // tcfg.steps_per_epoch
        _run_and_record_validation(completed_ep)

    status = "RUNNING"
    steps_per_epoch = tcfg.steps_per_epoch
    total_steps = tcfg.total_steps

    if trainer.early.done or trainer.weight.next_step >= total_steps:
        status = "COMPLETED"
    else:
        prefetch = Gen4TrajectoryPrefetch(store, nominal_cache=nominal_cache)
        try:
            cur_step = trainer.weight.next_step
            ep_idx = cur_step // steps_per_epoch
            ep_t0 = time.perf_counter()
            ep_loss_sum = 0.0
            ep_sup_sum = 0.0
            ep_cs_sum = 0.0
            ep_sg_sum = 0.0
            ep_gemd_sum = 0.0
            ep_lp_sum = 0.0
            ep_js_sum = 0.0
            ep_js_cs_sum = 0.0
            ep_js_sg_sum = 0.0
            ep_steps = 0

            idxs0, _ = order.get(cur_step)
            prefetch.offer(cur_step, idxs0)

            while cur_step < total_steps and not trainer.early.done:
                # Check graceful stop triggers before starting next step
                if stop_file is not None and stop_file.exists():
                    status = "PAUSED_STOP_FILE"
                    trainer.save(ckpt_last, run_id, contract_hash, pending_val=False)
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    status = "PAUSED_BUDGET"
                    trainer.save(ckpt_last, run_id, contract_hash, pending_val=False)
                    break
                if cutoff_dt is not None and datetime.now(cutoff_dt.tzinfo) >= cutoff_dt:
                    status = "PAUSED_WINDOW_CUTOFF"
                    trainer.save(ckpt_last, run_id, contract_hash, pending_val=False)
                    break

                # Thermal guard every 500 steps
                if cur_step > 0 and cur_step % 500 == 0:
                    telem = query_gpu_telemetry()
                    if telem is not None and telem["temp_c"] >= thermal_pause_c:
                        time.sleep(20.0)
                        telem2 = query_gpu_telemetry()
                        if telem2 is not None and telem2["temp_c"] >= thermal_abort_c:
                            status = "PAUSED_THERMAL"
                            trainer.save(ckpt_last, run_id, contract_hash, pending_val=False, extra={"thermal": telem2})
                            break

                idxs, ep = order.get(cur_step)
                rows, pack, nom = prefetch.feed(cur_step, idxs)
                if cur_step + 1 < total_steps:
                    nxt_idxs, _ = order.get(cur_step + 1)
                    prefetch.offer(cur_step + 1, nxt_idxs)

                batch = panel.train_batch(rows, epoch=ep, step=cur_step, seed=tcfg.seed, cpu_pack=pack, nominal=nom)
                m = trainer.train_step(
                    batch.views, batch.labels_cs, batch.labels_sg, batch.lattice_targets, prevalidated=True
                )
                ep_loss_sum += m["loss"]
                ep_sup_sum += m["l_sup"]
                ep_cs_sum += m["l_cs"]
                ep_sg_sum += m["l_sg"]
                ep_gemd_sum += m["l_gemd"]
                ep_lp_sum += m["l_lp"]
                ep_js_sum += m["l_js"]
                ep_js_cs_sum += m["l_js_cs"]
                ep_js_sg_sum += m["l_js_sg"]
                ep_steps += 1
                if m["probe"] is not None:
                    _append_jsonl(probes_log, {"timestamp_utc": _utc_now(), "epoch": ep + 1, **m["probe"]})

                cur_step = trainer.weight.next_step
                # Epoch boundary
                if cur_step % steps_per_epoch == 0:
                    epoch_done = cur_step // steps_per_epoch
                    ep_wall = time.perf_counter() - ep_t0
                    _append_jsonl(
                        epochs_log,
                        {
                            "timestamp_utc": _utc_now(),
                            "epoch": epoch_done,
                            "step": cur_step,
                            "epoch_wall_s": round(ep_wall, 2),
                            "parents_per_s": round(train_n / max(1e-6, ep_wall), 2),
                            "loss": round(ep_loss_sum / max(1, ep_steps), 6),
                            "l_sup": round(ep_sup_sum / max(1, ep_steps), 6),
                            "l_cs": round(ep_cs_sum / max(1, ep_steps), 6),
                            "l_sg": round(ep_sg_sum / max(1, ep_steps), 6),
                            "l_gemd": round(ep_gemd_sum / max(1, ep_steps), 6),
                            "l_lp": round(ep_lp_sum / max(1, ep_steps), 6),
                            "l_js": round(ep_js_sum / max(1, ep_steps), 6),
                            "l_js_cs": round(ep_js_cs_sum / max(1, ep_steps), 6),
                            "l_js_sg": round(ep_js_sg_sum / max(1, ep_steps), 6),
                            "lr": m["lr"],
                            "js_coefficient": m["coefficient"],
                            "gpu": query_gpu_telemetry(),
                        },
                    )
                    need_val = epoch_done % trainer.early.eval_every == 0
                    print(
                        f"[Gen4] epoch={epoch_done}/{max_epochs} wall={ep_wall:.1f}s "
                        f"rate={train_n / max(1e-6, ep_wall):.1f}/s loss={ep_loss_sum / max(1, ep_steps):.4f} "
                        f"cs={ep_cs_sum / max(1, ep_steps):.4f} sg={ep_sg_sum / max(1, ep_steps):.4f} "
                        f"lp={ep_lp_sum / max(1, ep_steps):.4f} js_lam={m['coefficient']:.3f}",
                        flush=True,
                    )
                    trainer.save(ckpt_last, run_id, contract_hash, pending_val=need_val, extra={"epoch": epoch_done})
                    if need_val:
                        _run_and_record_validation(epoch_done)
                        print(
                            f"[Gen4 VAL] epoch={epoch_done} strict_best={trainer.early.strict_best} "
                            f"(ep={trainer.early.strict_epoch}) best_nll={trainer.early.best_nll} "
                            f"(ep={trainer.early.best_nll_epoch}) no_improve={trainer.early.no_improve}/{trainer.early.patience}",
                            flush=True,
                        )
                        if trainer.early.done:
                            status = "COMPLETED_EARLY_STOP"
                            break
                    # Reset epoch accumulators
                    ep_t0 = time.perf_counter()
                    ep_loss_sum = ep_sup_sum = ep_cs_sum = ep_sg_sum = ep_gemd_sum = ep_lp_sum = ep_js_sum = ep_js_cs_sum = ep_js_sg_sum = 0.0
                    ep_steps = 0

            if status == "RUNNING":
                status = "COMPLETED_MAX_EPOCHS"
        finally:
            prefetch.close()

    completed_epochs = trainer.weight.next_step // steps_per_epoch
    if status in ("COMPLETED", "COMPLETED_EARLY_STOP", "COMPLETED_MAX_EPOCHS"):
        frozen_path = run_dir / "FROZEN_BEST.json"
        if not frozen_path.is_file():
            if not ckpt_best_f1.is_file() or trainer.early.strict_epoch is None or trainer.early.strict_best is None:
                raise RuntimeError("training finished without an eligible best_macro_f1.pt checkpoint")
            reason = "early_stop" if (status == "COMPLETED_EARLY_STOP" or trainer.early.done) else "max_epochs"
            frozen_payload = {
                "schema": "ai4science.gen4.frozen_best.v1",
                "scope": "synthetic_validation_only",
                "run_id": run_id,
                "backbone": backbone,
                "seed": seed,
                "max_epochs": max_epochs,
                "contract_sha256": contract_hash,
                "packed_index_hash": store.index_hash,
                "reason": reason,
                "epoch": int(trainer.early.strict_epoch),
                "stop_epoch": int(completed_epochs),
                "best_nll_epoch": trainer.early.best_nll_epoch,
                "score": float(trainer.early.strict_best),
                "best_nll": trainer.early.best_nll,
                "checkpoint": ckpt_best_f1.name,
                "checkpoint_sha256": _file_sha256(ckpt_best_f1),
                "best_nll_checkpoint": ckpt_best_nll.name if ckpt_best_nll.is_file() else None,
                "best_nll_checkpoint_sha256": _file_sha256(ckpt_best_nll) if ckpt_best_nll.is_file() else None,
                "frozen_utc": _utc_now(),
            }
            _atomic_write_json(frozen_path, frozen_payload)

    summary = {
        "schema": "ai4science.gen4.formal_summary.v1",
        "run_id": run_id,
        "status": status,
        "backbone": backbone,
        "parameter_count": trainer.model.parameter_count,
        "contract_sha256": contract_hash,
        "next_step": trainer.weight.next_step,
        "completed_epochs": completed_epochs,
        "early_stop": asdict(trainer.early),
        "frozen_best_present": (run_dir / "FROZEN_BEST.json").is_file(),
        "session_wall_s": round(time.monotonic() - t_session0, 2),
        "updated_utc": _utc_now(),
    }
    _atomic_write_json(run_dir / "SUMMARY.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gen4 Stage 0 gate, cache builder, and formal resumable trainer.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--nominal-cache", type=Path, default=None)
    parser.add_argument("--fixed-val-cache", type=Path, default=None)
    parser.add_argument("--build-nominal-cache", type=Path, default=None)
    parser.add_argument("--build-fixed-val-cache", type=Path, default=None)
    parser.add_argument("--stage0-out", type=Path, default=None)
    parser.add_argument("--run-training", action="store_true")
    parser.add_argument("--run-id", type=str, default="gen4-formal")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--backbone", type=str, default="convnext_mt", choices=("convnext_mt", "resnet18_mt", "resnet18_mp9_mt")
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--stage0-steps", type=int, default=128)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--cutoff-iso", type=str, default=None)
    parser.add_argument("--stop-file", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.build_nominal_cache is not None:
        store = Gen4CachedStore(args.cache, verify_shards=True)
        panel = Gen4Panel(device=args.device, cfg=DEFAULT_PHYSICS)
        print(json.dumps(build_gen4_nominal_cache(args.build_nominal_cache, store, panel), indent=2))
        return

    if args.build_fixed_val_cache is not None:
        store = Gen4CachedStore(args.cache, verify_shards=True)
        panel = Gen4Panel(device=args.device, cfg=DEFAULT_PHYSICS)
        print(json.dumps(build_gen4_fixed_validation_cache(args.build_fixed_val_cache, store, panel), indent=2))
        return

    if args.stage0_out is not None:
        if args.nominal_cache is None:
            raise SystemExit("--nominal-cache is required for Stage 0 acceptance")
        res = run_stage0_acceptance(
            cache_dir=args.cache,
            nominal_cache_dir=args.nominal_cache,
            fixed_val_dir=args.fixed_val_cache,
            out_dir=args.stage0_out,
            backbone=args.backbone,
            steps=args.stage0_steps,
            device=args.device,
            seed=args.seed,
            max_epochs=args.max_epochs,
        )
        print(json.dumps(res, indent=2))
        return

    if args.run_training:
        if args.nominal_cache is None or args.run_dir is None:
            raise SystemExit("--nominal-cache and --run-dir are required for --run-training")
        res = run_formal_training(
            run_id=args.run_id,
            run_dir=args.run_dir,
            cache_dir=args.cache,
            nominal_cache_dir=args.nominal_cache,
            fixed_val_dir=args.fixed_val_cache,
            backbone=args.backbone,
            device=args.device,
            seed=args.seed,
            max_epochs=args.max_epochs,
            max_wall_minutes=args.max_wall_minutes,
            cutoff_iso=args.cutoff_iso,
            stop_file=args.stop_file,
        )
        print(json.dumps(res, indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
