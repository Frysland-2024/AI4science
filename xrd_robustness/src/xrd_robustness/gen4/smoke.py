"""Bounded Gen4 engineering smoke: RTX 4060 accelerated throughput, VRAM, and exact resume check.

Uses exact mature Gen3 physics + all zero-loss Gen3 engineering speedups:
  - upfront store.prepare() shard verification outside steady-state timing,
  - warp-ballot parallel CUDA FCJ kernel + reusable GPU workspace,
  - optional lossless precomputed Train View-0 nominal cache,
  - persistent single-thread CPU prefetch + pinned memory,
  - CUDA fused AdamW optimizer.

Strictly engineering-only on the local Train+Validation packed store. Never opens Test
or any real-domain benchmark, and never starts formal multi-epoch training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import torch

from .fast_cuda import Gen4NominalCache, Gen4TrajectoryPrefetch, build_gen4_nominal_cache
from .model import Gen4ModelConfig
from .panel import Gen4Panel
from .physics import DEFAULT_PHYSICS, PROFILES
from .split_80_10_10 import Gen4CachedStore
from .step import Gen4ParentOrder, Gen4Step, Gen4TrainConfig, state_hash


def run_engineering_smoke(
    cache_dir: Path,
    *,
    nominal_cache_dir: Path | None = None,
    steps: int = 128,
    val_parents: int = 256,
    backbone: str = "convnext_mt",
    device: str = "cuda:0",
    out_json: Path | None = None,
) -> dict:
    t_prep0 = time.perf_counter()
    store = Gen4CachedStore(cache_dir, verify_shards=True)
    prep_s = time.perf_counter() - t_prep0

    nominal_cache = (
        Gen4NominalCache(nominal_cache_dir, store, verify_sha256=False)
        if nominal_cache_dir is not None
        else None
    )
    train_n = len(store.rows["train"])
    val_n = len(store.rows["validation"])

    mcfg = Gen4ModelConfig(backbone=backbone)
    tcfg = Gen4TrainConfig(train_n=train_n, batch_size=16, max_epochs=60, model=mcfg)
    lcfg = tcfg.make_loss_config()
    lcfg_smoke = type(lcfg)(
        w_cs=lcfg.w_cs,
        w_sg=lcfg.w_sg,
        mu_gemd=lcfg.mu_gemd,
        w_lp=lcfg.w_lp,
        lp_huber_beta=lcfg.lp_huber_beta,
        js_warmup_steps=4,
        js_probe_every=100,
        js_beta=lcfg.js_beta,
        js_target_ratio=lcfg.js_target_ratio,
        js_cap=lcfg.js_cap,
        eps=lcfg.eps,
    )

    panel = Gen4Panel(device=device, cfg=DEFAULT_PHYSICS)
    trainer = Gen4Step(device=device, cfg=tcfg, loss_cfg=lcfg_smoke)
    order = Gen4ParentOrder(train_n=train_n, batch_size=tcfg.batch_size, seed=tcfg.seed)
    prefetch = Gen4TrajectoryPrefetch(store, nominal_cache=nominal_cache)

    is_cuda = trainer.device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(trainer.device)

    try:
        # Warmup 8 steps (JIT/allocator + prefetcher) before steady-state timing
        warmup = 8
        idxs0, _ = order.get(0)
        prefetch.offer(0, idxs0)
        for s in range(warmup):
            idxs, ep = order.get(s)
            rows, pack, nom = prefetch.feed(s, idxs)
            nxt_idxs, _ = order.get(s + 1)
            prefetch.offer(s + 1, nxt_idxs)
            batch = panel.train_batch(rows, epoch=ep, step=s, seed=tcfg.seed, cpu_pack=pack, nominal=nom)
            trainer.train_step(batch.views, batch.labels_cs, batch.labels_sg, batch.lattice_targets, prevalidated=True)

        if is_cuda:
            torch.cuda.synchronize(trainer.device)
        t0 = time.perf_counter()
        parent_total = 0
        last_metrics = None
        probe_seen = 0
        for s in range(warmup, warmup + steps):
            idxs, ep = order.get(s)
            rows, pack, nom = prefetch.feed(s, idxs)
            if s + 1 < warmup + steps:
                nxt_idxs, _ = order.get(s + 1)
                prefetch.offer(s + 1, nxt_idxs)
            batch = panel.train_batch(rows, epoch=ep, step=s, seed=tcfg.seed, cpu_pack=pack, nominal=nom)
            m = trainer.train_step(
                batch.views, batch.labels_cs, batch.labels_sg, batch.lattice_targets, prevalidated=True
            )
            parent_total += len(rows)
            if m["probe"] is not None:
                probe_seen += 1
            last_metrics = m
        if is_cuda:
            torch.cuda.synchronize(trainer.device)
        train_dt = time.perf_counter() - t0
        train_parents_per_s = parent_total / train_dt
    finally:
        prefetch.close()

    # Bounded validation timing across all 6 canonical Gen3 OOD profiles
    val_rows = store.get("validation", range(min(val_parents, val_n)))
    if is_cuda:
        torch.cuda.synchronize(trainer.device)
    tv0 = time.perf_counter()
    val_evals = 0
    for prof in PROFILES:
        for start in range(0, len(val_rows), 64):
            sub = val_rows[start : start + 64]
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

    peak_vram_mib = float(torch.cuda.max_memory_allocated(trainer.device)) / (1024 * 1024) if is_cuda else 0.0
    peak_reserved_mib = float(torch.cuda.max_memory_reserved(trainer.device)) / (1024 * 1024) if is_cuda else 0.0

    # Real-cache GPU checkpoint save/restore bit-exact parity check
    next_s = warmup + steps
    idxs_r, ep_r = order.get(next_s)
    rows_r = store.get("train", idxs_r)
    nom_r = nominal_cache.slice_pinned(rows_r) if nominal_cache is not None else None
    batch_r = panel.train_batch(rows_r, epoch=ep_r, step=next_s, seed=tcfg.seed, nominal=nom_r)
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

    # Project 60-epoch and E35-early-stop GPU hours (live validation upper bound)
    raw_train_60h = (tcfg.max_epochs * train_n) / (3600.0 * train_parents_per_s)
    raw_val_60h = (12 * 6 * val_n) / (3600.0 * val_profiles_per_s)
    raw_total_60h = raw_train_60h + raw_val_60h
    guarded_total_60h = 1.3 * raw_total_60h

    summary = {
        "scope": "gen4_bounded_engineering_smoke_gen3_physics_accelerated",
        "simulator": "exact_gen3_gsas2_cu_3500",
        "nominal_cache_used": nominal_cache is not None,
        "prefetch_used": True,
        "warp_ballot_cuda_used": is_cuda,
        "fused_adamw_used": is_cuda,
        "backbone": backbone,
        "parameter_count": trainer.model.parameter_count,
        "input_length": mcfg.input_length,
        "feat_dim": trainer.model.feat_dim,
        "cache_prepare_s": round(prep_s, 2),
        "train_parents": train_n,
        "val_parents": val_n,
        "timed_steps": steps,
        "timed_parents": parent_total,
        "train_wall_s": round(train_dt, 3),
        "train_parents_per_s": round(train_parents_per_s, 2),
        "probes_executed": probe_seen,
        "val_profiles_per_s": round(val_profiles_per_s, 2),
        "peak_vram_allocated_mib": round(peak_vram_mib, 1),
        "peak_vram_reserved_mib": round(peak_reserved_mib, 1),
        "projected_60ep_raw_h": round(raw_total_60h, 2),
        "projected_60ep_guarded_30pct_h": round(guarded_total_60h, 2),
        "projected_35ep_earlystop_raw_h": round(raw_total_60h * 35.0 / 60.0, 2),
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
    parser = argparse.ArgumentParser(description="Gen4 accelerated engineering smoke / nominal cache builder.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--nominal-cache", type=Path, default=None)
    parser.add_argument("--build-nominal-cache", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--val-parents", type=int, default=256)
    parser.add_argument("--backbone", type=str, default="convnext_mt", choices=("convnext_mt", "resnet18_mt"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.build_nominal_cache is not None:
        store = Gen4CachedStore(args.cache, verify_shards=True)
        panel = Gen4Panel(device=args.device, cfg=DEFAULT_PHYSICS)
        receipt = build_gen4_nominal_cache(args.build_nominal_cache, store, panel)
        print(json.dumps(receipt, indent=2))
    else:
        res = run_engineering_smoke(
            args.cache,
            nominal_cache_dir=args.nominal_cache,
            steps=args.steps,
            val_parents=args.val_parents,
            backbone=args.backbone,
            device=args.device,
            out_json=args.out,
        )
        print(json.dumps(res, indent=2))
