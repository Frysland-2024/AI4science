"""Bounded Gen4 engineering smoke: RTX 4060 throughput, VRAM, doublet parity, and resume check.

Strictly engineering-only on the local Train+Validation packed store. Never opens Test
or any real-domain benchmark, and never starts formal multi-epoch training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .model import Gen4ModelConfig
from .panel import Gen4Panel
from .physics import DEFAULT_PHYSICS, PROFILES
from .split_80_10_10 import Gen4CachedStore
from .step import Gen4ParentOrder, Gen4Step, Gen4TrainConfig, state_hash


def run_engineering_smoke(
    cache_dir: Path,
    *,
    steps: int = 48,
    val_parents: int = 128,
    backbone: str = "convnext_mt",
    device: str = "cuda:0",
    out_json: Path | None = None,
) -> dict:
    store = Gen4CachedStore(cache_dir, verify_shards=False)
    train_n = len(store.rows["train"])
    val_n = len(store.rows["validation"])

    mcfg = Gen4ModelConfig(backbone=backbone)
    tcfg = Gen4TrainConfig(train_n=train_n, batch_size=16, max_epochs=60, model=mcfg)
    # Trigger Adaptive JS probes inside the short smoke to measure real probe overhead too.
    lcfg = tcfg.make_loss_config()
    lcfg_smoke = type(lcfg)(
        w_cs=lcfg.w_cs,
        w_sg=lcfg.w_sg,
        mu_gemd=lcfg.mu_gemd,
        w_lp=lcfg.w_lp,
        lp_huber_beta=lcfg.lp_huber_beta,
        js_warmup_steps=4,
        js_probe_every=max(16, min(100, steps)),
        js_beta=lcfg.js_beta,
        js_target_ratio=lcfg.js_target_ratio,
        js_cap=lcfg.js_cap,
        eps=lcfg.eps,
    )

    panel = Gen4Panel(device=device, cfg=DEFAULT_PHYSICS)
    trainer = Gen4Step(device=device, cfg=tcfg, loss_cfg=lcfg_smoke)
    order = Gen4ParentOrder(train_n=train_n, batch_size=tcfg.batch_size, seed=tcfg.seed)

    is_cuda = trainer.device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(trainer.device)

    # Warmup 4 steps (JIT/allocator) before timing
    for s in range(4):
        idxs, ep = order.get(s)
        rows = store.get("train", idxs)
        batch = panel.train_batch(rows, epoch=ep, step=s, seed=tcfg.seed)
        trainer.train_step(batch.views, batch.labels_cs, batch.labels_sg, batch.lattice_targets, prevalidated=True)

    if is_cuda:
        torch.cuda.synchronize(trainer.device)
    t0 = time.perf_counter()
    parent_total = 0
    doublet_views = 0
    total_views = 0
    last_metrics = None
    probe_seen = 0
    for s in range(4, 4 + steps):
        idxs, ep = order.get(s)
        rows = store.get("train", idxs)
        batch = panel.train_batch(rows, epoch=ep, step=s, seed=tcfg.seed)
        m = trainer.train_step(batch.views, batch.labels_cs, batch.labels_sg, batch.lattice_targets, prevalidated=True)
        parent_total += len(rows)
        doublet_views += int(batch.use_doublet.sum().item())
        total_views += int(batch.use_doublet.numel())
        if m["probe"] is not None:
            probe_seen += 1
        last_metrics = m
    if is_cuda:
        torch.cuda.synchronize(trainer.device)
    train_dt = time.perf_counter() - t0
    train_parents_per_s = parent_total / train_dt

    # Bounded validation inference timing across all 6 OOD profiles + ood_sharp_doublet
    val_rows = store.get("validation", range(min(val_parents, val_n)))
    if is_cuda:
        torch.cuda.synchronize(trainer.device)
    tv0 = time.perf_counter()
    val_evals = 0
    for prof in PROFILES + ("ood_sharp_doublet",):
        for start in range(0, len(val_rows), 32):
            sub = val_rows[start : start + 32]
            vb = panel.validation_batch(sub, prof)
            pred = trainer.predict(vb.views)
            assert pred["cs_probs"].shape == (len(sub), 7)
            assert pred["sg_probs"].shape == (len(sub), 230)
            assert pred["lp_physical"].shape == (len(sub), 6)
            val_evals += len(sub)
    if is_cuda:
        torch.cuda.synchronize(trainer.device)
    val_dt = time.perf_counter() - tv0
    val_profiles_per_s = val_evals / val_dt

    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(trainer.device)) / (1024 * 1024) if is_cuda else 0.0
    )
    peak_reserved_mib = (
        float(torch.cuda.max_memory_reserved(trainer.device)) / (1024 * 1024) if is_cuda else 0.0
    )

    # Real-cache checkpoint save/restore parity verification (1 extra step)
    next_s = 4 + steps
    idxs_r, ep_r = order.get(next_s)
    rows_r = store.get("train", idxs_r)
    batch_r = panel.train_batch(rows_r, epoch=ep_r, step=next_s, seed=tcfg.seed)
    with tempfile.TemporaryDirectory() as tmpd:
        ckpt_path = Path(tmpd) / "smoke_resume.pt"
        trainer.save(ckpt_path, "gen4-smoke-resume", store.index_hash)
        m_live = trainer.train_step(
            batch_r.views, batch_r.labels_cs, batch_r.labels_sg, batch_r.lattice_targets, prevalidated=True
        )
        hash_live = state_hash(trainer.model)

        replayed = Gen4Step(device=device, cfg=tcfg, loss_cfg=lcfg_smoke)
        replayed.restore(ckpt_path, "gen4-smoke-resume", store.index_hash)
        m_replay = replayed.train_step(
            batch_r.views, batch_r.labels_cs, batch_r.labels_sg, batch_r.lattice_targets, prevalidated=True
        )
        hash_replay = state_hash(replayed.model)
    resume_loss_abs_diff = abs(float(m_live["loss"]) - float(m_replay["loss"]))
    resume_exact_hash_match = hash_live == hash_replay

    # Project 60-epoch worst-case GPU hours (12 validations: every 5 epochs across 6 profiles)
    raw_train_h = (tcfg.max_epochs * train_n) / (3600.0 * train_parents_per_s)
    raw_val_h = (12 * 6 * val_n) / (3600.0 * val_profiles_per_s)
    raw_total_h = raw_train_h + raw_val_h
    guarded_total_h = 1.3 * raw_total_h

    summary = {
        "scope": "gen4_bounded_engineering_smoke_trainval_only",
        "backbone": backbone,
        "parameter_count": trainer.model.parameter_count,
        "input_length": mcfg.input_length,
        "feat_dim": trainer.model.feat_dim,
        "train_parents": train_n,
        "val_parents": val_n,
        "timed_steps": steps,
        "timed_parents": parent_total,
        "train_wall_s": round(train_dt, 3),
        "train_parents_per_s": round(train_parents_per_s, 2),
        "doublet_view_fraction": round(doublet_views / max(1, total_views), 3),
        "probes_executed": probe_seen,
        "val_profiles_per_s": round(val_profiles_per_s, 2),
        "peak_vram_allocated_mib": round(peak_vram_mib, 1),
        "peak_vram_reserved_mib": round(peak_reserved_mib, 1),
        "projected_60ep_raw_h": round(raw_total_h, 2),
        "projected_60ep_guarded_30pct_h": round(guarded_total_h, 2),
        "resume_loss_abs_diff": resume_loss_abs_diff,
        "resume_exact_hash_match": resume_exact_hash_match,
        "last_step_metrics": last_metrics,
        "final_model_state_hash": hash_live,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run bounded Gen4 engineering smoke on local Train+Val cache.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--val-parents", type=int, default=128)
    parser.add_argument("--backbone", type=str, default="convnext_mt", choices=("convnext_mt", "resnet18_mt"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    res = run_engineering_smoke(
        args.cache,
        steps=args.steps,
        val_parents=args.val_parents,
        backbone=args.backbone,
        device=args.device,
        out_json=args.out,
    )
    print(json.dumps(res, indent=2))
