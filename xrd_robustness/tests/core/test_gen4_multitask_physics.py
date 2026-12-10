"""Unit and GPU-parity regression tests for Gen4 (exact Gen3 physics + speedups + P1 multi-task + 80/10/10 split)."""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest
import torch

from xrd_robustness.gen3.batch_geometry import batch_parameters as gen3_batch_parameters
from xrd_robustness.gen3.cu_candidate_profiles import POL, PROFILES, SHL, WAVE, draw as gen3_draw
from xrd_robustness.gen3.fcj_nvrtc import lib as cuda_lib
from xrd_robustness.gen3.ragged import RaggedCudaFCJ
from xrd_robustness.gen4.fast_cuda import FastRaggedCudaFCJ, fast_batch_parameters
from xrd_robustness.gen4.model import Gen4ModelConfig, Gen4MultiTaskModel
from xrd_robustness.gen4.objective import (
    EarlyStopGen4,
    Gen4LossConfig,
    load_gemd_distance_matrix,
)
from xrd_robustness.gen4.panel import Gen4Panel, Gen4Row
from xrd_robustness.gen4.physics import (
    BG_ORDER,
    GRID_BINS,
    GRID_STEP,
    UNIFORM_CHANNELS,
    chebyshev_basis_gen3,
    make_two_theta_grid,
)
from xrd_robustness.gen4.real_adapters import adapt_spectrum_to_gen4_grid, gen4_target_grid
from xrd_robustness.gen4.split_80_10_10 import (
    CLASSES,
    ParentRecord,
    REFLECTION_DTYPE,
    assign_stratified_parent_split,
)
from xrd_robustness.gen4.step import Gen4Step, Gen4TrainConfig, state_hash
from xrd_robustness.gen4.trainer import compute_contract_hash


def _synthetic_cubic_row(mid: str = "mp-syn-1", a: float = 5.464, split: str = "train") -> Gen4Row:
    """Create a simple fluorite-like cubic reflection set (hkl = 111, 220, 311, 400, 331, 422)."""
    hkls = [(1, 1, 1), (2, 2, 0), (3, 1, 1), (4, 0, 0), (3, 3, 1), (4, 2, 2)]
    mults = [8, 12, 24, 6, 24, 24]
    fsqs = [100.0, 95.0, 40.0, 20.0, 18.0, 35.0]
    arr = np.empty(len(hkls), dtype=REFLECTION_DTYPE)
    for i, ((h, k, l), m, f2) in enumerate(zip(hkls, mults, fsqs)):
        arr["hkl"][i] = (h, k, l)
        arr["mult"][i] = m
        arr["d"][i] = a / math.sqrt(h * h + k * k + l * l)
        arr["fsq"][i] = f2
    G = np.eye(3, dtype=np.float64) / (a * a)
    return Gen4Row(
        material_id=mid,
        parent_id="p_" + mid,
        label_cs=6,
        label_sg=224,  # SG 225 -> 0-based 224
        lattice_params=np.array([a, a, a, 90.0, 90.0, 90.0], dtype=np.float32),
        split=split,
        reflections=arr,
        metric=G,
    )


def test_gen4_physics_matches_exact_gen3_contract():
    grid = make_two_theta_grid()
    assert len(grid) == GRID_BINS == 3500
    assert float(grid[0]) == pytest.approx(10.0)
    assert float(grid[-1]) == pytest.approx(79.98)
    assert float(grid[1] - grid[0]) == pytest.approx(GRID_STEP)

    basis = chebyshev_basis_gen3(grid)
    assert basis.shape == (BG_ORDER + 1, GRID_BINS) == (4, 3500)
    a = 2.0 * (grid - 0.02) / (130.0 - 0.02) - 1.0
    expected = torch.stack((a * 0.0 + 1.0, a, 2.0 * a * a - 1.0, 4.0 * a * a * a - 3.0 * a), dim=0)
    torch.testing.assert_close(basis, expected, atol=0.0, rtol=0.0)

    # Verify fast_batch_parameters matches gen3 batch_parameters bit-for-bit on CPU
    row = _synthetic_cubic_row("mp-eq", a=5.464, split="train")
    hkl = torch.tensor(row.reflections["hkl"], dtype=torch.float64)
    d = torch.tensor(row.reflections["d"], dtype=torch.float64)
    mult = torch.tensor(row.reflections["mult"], dtype=torch.float64)
    fsq = torch.tensor(row.reflections["fsq"], dtype=torch.float64)
    G = torch.tensor(row.metric, dtype=torch.float64).unsqueeze(0)
    vid = torch.zeros(len(d), dtype=torch.long)
    u = torch.full((1, UNIFORM_CHANNELS), 0.37, dtype=torch.float32)
    opt = gen3_draw(u, torch.ones((1, 16, 3), dtype=torch.float64), torch.ones(1, dtype=torch.long), "train")

    ref = gen3_batch_parameters(
        hkl, d, mult, fsq, G, vid, opt.sample,
        wavelength=WAVE, polarization=POL, azimuth=0.0,
        U=opt.U, V=opt.V, W=opt.W, X=opt.X, Y=opt.Y, Z=opt.Z,
    )
    fast = fast_batch_parameters(
        hkl, d, mult, fsq, G, vid, opt.sample,
        wavelength=WAVE, polarization=POL, azimuth=0.0,
        U=opt.U, V=opt.V, W=opt.W, X=opt.X, Y=opt.Y, Z=opt.Z,
        metric_det_root=torch.linalg.det(G).sqrt(),
    )
    assert torch.equal(ref, fast)


def test_gen4_panel_nominal_cache_matches_live_on_cpu():
    panel = Gen4Panel(device="cpu")
    rows = [_synthetic_cubic_row(f"mp-c{i}", a=5.4 + 0.2 * i, split="train") for i in range(3)]
    live3 = panel.train_batch(rows, epoch=2, step=5, seed=20261209)
    nom0 = panel.render_views(rows, [(0, "nominal")], 0, 0, seed=20261209).views[0]
    cached3 = panel.train_batch(rows, epoch=2, step=5, seed=20261209, nominal=nom0)
    assert live3.views.shape == (3, 3, GRID_BINS)
    assert torch.equal(live3.views, cached3.views)
    assert torch.equal(live3.lattice_targets, cached3.lattice_targets)

    # All 6 canonical Gen3 validation profiles render cleanly
    val_rows = [_synthetic_cubic_row("mp-v0", a=5.464, split="validation")]
    for prof in PROFILES:
        vb = panel.validation_batch(val_rows, prof)
        assert vb.views.shape == (2, 1, GRID_BINS)
        assert bool(torch.isfinite(vb.views).all())


def test_real_adapter_preserves_gen3_3500_grid_and_masks_unobserved():
    x_raw = np.linspace(15.0, 75.0, 3001)
    y_raw = np.exp(-0.5 * ((x_raw - 30.0) / 0.08) ** 2) * 500.0 + 10.0
    out, mask = adapt_spectrum_to_gen4_grid(x_raw, y_raw)
    grid = gen4_target_grid()
    assert out.shape == (GRID_BINS,) and mask.shape == (GRID_BINS,)
    assert not mask[grid < 15.0 - 1e-6].any()
    assert not mask[grid > 75.0 + 1e-6].any()
    assert np.all(out[~mask] == 0.0)
    assert float(out[mask].min()) == pytest.approx(0.0, abs=1e-5)
    assert float(out[mask].max()) == pytest.approx(100.0, abs=1e-5)


def test_p1_multitask_models_gemd_adaptive_js_and_early_stop(tmp_path):
    gemd = load_gemd_distance_matrix()
    assert gemd.shape == (230, 230)
    assert torch.allclose(gemd, gemd.T)
    assert float(gemd.diagonal().abs().max()) == 0.0
    assert float(gemd.max()) > 1.0

    # Test convnext_mt, resnet18_mt, and resnet18_mp9_mt (all aligned at feat_dim=3584)
    for backbone, expect_dim, max_params in (
        ("convnext_mt", 3584, 14_000_000),
        ("resnet18_mt", 3584, 20_000_000),
        ("resnet18_mp9_mt", 3584, 25_000_000),
    ):
        mcfg = Gen4ModelConfig(backbone=backbone, input_length=GRID_BINS)
        model = Gen4MultiTaskModel(mcfg)
        assert model.feat_dim == expect_dim
        assert model.parameter_count < max_params
        if backbone == "resnet18_mp9_mt":
            assert any(isinstance(m, torch.nn.MaxPool1d) for m in model.stem)
            assert not any(isinstance(m, torch.nn.AvgPool1d) for m in model.stem)
            assert model.stem[0].kernel_size == (7,)
            for st in model.stages:
                for blk in st:
                    assert blk.conv1.kernel_size == (9,) and blk.conv2.kernel_size == (9,)
        x = torch.randn(2, 1, GRID_BINS)
        out = model(x)
        assert out["cs_logits"].shape == (2, 7)
        assert out["sg_logits"].shape == (2, 230)
        assert out["lp_norm"].shape == (2, 6)
        assert out["lp_physical"].shape == (2, 6)
        assert bool((out["lp_physical"][:, :3] > 0).all())
        assert bool(((out["lp_physical"][:, 3:] > 0) & (out["lp_physical"][:, 3:] < 180)).all())
        assert len(model.shared_probe_parameters()) > 0

    # Verify contract hash is deterministic and sensitive to backbone changes
    c1 = compute_contract_hash("r1", Gen4TrainConfig(model=Gen4ModelConfig(backbone="convnext_mt")), "a" * 64)
    c2 = compute_contract_hash("r1", Gen4TrainConfig(model=Gen4ModelConfig(backbone="convnext_mt")), "a" * 64)
    c3 = compute_contract_hash("r1", Gen4TrainConfig(model=Gen4ModelConfig(backbone="resnet18_mt")), "a" * 64)
    c4 = compute_contract_hash("r1", Gen4TrainConfig(model=Gen4ModelConfig(backbone="resnet18_mp9_mt")), "a" * 64)
    assert c1 == c2 and c1 != c3 and c4 != c3 and c4 != c1

    # Test Adaptive JS probe zero RNG mutation + exact gradient reuse + checkpoint replay
    mcfg = Gen4ModelConfig(
        backbone="convnext_mt",
        input_length=500,
        channels=(16, 24),
        kernel_sizes=(15, 9),
        strides=(5, 5),
        blocks_per_stage=(1, 1),
        cs_hidden=(32,),
        sg_hidden=(32,),
        lp_hidden=(32,),
    )
    tcfg = Gen4TrainConfig(train_n=64, batch_size=4, max_epochs=5, lr_warmup_epochs=1, model=mcfg)
    lcfg = Gen4LossConfig(js_warmup_steps=1, js_probe_every=1)
    step_a = Gen4Step("cpu", tcfg, lcfg)

    views = torch.randn(3, 4, 500)
    y_cs = torch.tensor([0, 2, 5, 6], dtype=torch.long)
    y_sg = torch.tensor([1, 61, 193, 224], dtype=torch.long)
    lp = torch.tensor([[5.0, 6.0, 7.0, 90.0, 90.0, 90.0]] * 4, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1)

    m0 = step_a.train_step(views, y_cs, y_sg, lp)
    assert m0["coefficient"] == 0.0 and m0["probe"] is None

    ckpt = tmp_path / "gen4.pt"
    step_a.save(ckpt, "gen4-unit", "b" * 64)

    m1 = step_a.train_step(views, y_cs, y_sg, lp)
    assert m1["probe"] is not None and m1["coefficient"] > 0.0
    assert abs(m1["probe"]["effective_ratio"] - 0.3) < 1e-4

    step_b = Gen4Step("cpu", tcfg, lcfg)
    with pytest.raises(ValueError):
        step_b.restore(ckpt, "wrong-run", "b" * 64)
    assert step_b.restore(ckpt, "gen4-unit", "b" * 64) == (False, None)
    m1_b = step_b.train_step(views, y_cs, y_sg, lp)
    assert m1_b["loss"] == pytest.approx(m1["loss"], abs=1e-6)
    assert state_hash(step_a.model) == state_hash(step_b.model)

    # Test EarlyStopGen4 starts eligibility at epoch 10 (not 50)
    es = EarlyStopGen4()
    es = es.update(5, 0.65, val_nll=1.10)
    assert es.strict_epoch is None and not es.done
    es = es.update(10, 0.70, val_nll=0.90)
    assert es.strict_epoch == 10 and es.best_nll_epoch == 10
    for ep, score, nll in ((15, 0.701, 0.95), (20, 0.7015, 1.00), (25, 0.700, 1.05), (30, 0.699, 1.10)):
        es = es.update(ep, score, val_nll=nll)
    assert es.done and es.last_epoch == 30 and es.strict_epoch == 20 and es.best_nll_epoch == 10


def test_task4_strict_parent_grouped_80_10_10_split():
    recs = []
    idx = 0
    for cs in CLASSES:
        for sg_off in range(3):
            sg = {"triclinic": 1, "monoclinic": 12, "orthorhombic": 62, "tetragonal": 139, "trigonal": 166, "hexagonal": 194, "cubic": 225}[cs] + sg_off
            for k in range(20):
                idx += 1
                recs.append(
                    ParentRecord(
                        parent_id=f"parent_{idx:05d}",
                        material_id=f"mp-{idx}",
                        crystal_system=cs,
                        spacegroup_number=sg,
                        lattice_params=(5.0, 5.0, 5.0, 90.0, 90.0, 90.0),
                        lp_source="unit",
                    )
                )
    a1 = assign_stratified_parent_split(recs, seed=20261209)
    a2 = assign_stratified_parent_split(recs, seed=20261209)
    assert a1 == a2
    tr = {r.parent_id for r in recs if a1[r.parent_id] == "train"}
    va = {r.parent_id for r in recs if a1[r.parent_id] == "validation"}
    te = {r.parent_id for r in recs if a1[r.parent_id] == "test"}
    assert len(tr) == int(round(len(recs) * 0.8))
    assert len(va) == int(round(len(recs) * 0.1))
    assert len(te) == int(round(len(recs) * 0.1))
    assert not (tr & va) and not (tr & te) and not (va & te)


@pytest.mark.skipif(
    sys.platform != "win32" or not torch.cuda.is_available() or not (cuda_lib / "nvrtc64_120_0.dll").is_file(),
    reason="requires local Windows CUDA NVRTC environment",
)
def test_cuda_warp_ballot_bitwise_gen3_parity_and_multitask_step_smoke():
    panel_gpu = Gen4Panel(device="cuda:0")
    panel_cpu = Gen4Panel(device="cpu")
    rows = [_synthetic_cubic_row(f"mp-g{i}", a=5.4 + 0.3 * i, split="train") for i in range(4)]

    # 1. Verify FastRaggedCudaFCJ (warp-ballot) is BIT-IDENTICAL to Gen3 RaggedCudaFCJ
    gen3_rend = RaggedCudaFCJ("cuda:0")
    fast_rend = FastRaggedCudaFCJ("cuda:0")
    refl_list = []
    counts = []
    for r in rows:
        hkl = torch.tensor(r.reflections["hkl"], device="cuda:0", dtype=torch.float64)
        d = torch.tensor(r.reflections["d"], device="cuda:0", dtype=torch.float64)
        mult = torch.tensor(r.reflections["mult"], device="cuda:0", dtype=torch.float64)
        fsq = torch.tensor(r.reflections["fsq"], device="cuda:0", dtype=torch.float64)
        G = torch.tensor(r.metric, device="cuda:0", dtype=torch.float64).unsqueeze(0)
        vid = torch.zeros(len(d), device="cuda:0", dtype=torch.long)
        opt = gen3_draw(torch.zeros((1, 16), device="cuda:0"), torch.ones((1, 16, 3), device="cuda:0", dtype=torch.float64), torch.ones(1, device="cuda:0", dtype=torch.long), "nominal")
        rf = gen3_batch_parameters(hkl, d, mult, fsq, G, vid, opt.sample, wavelength=WAVE, polarization=POL, azimuth=0.0, U=opt.U, V=opt.V, W=opt.W, X=opt.X, Y=opt.Y, Z=opt.Z).float().contiguous()
        refl_list.append(rf)
        counts.append(len(rf))
    refl_cat = torch.cat(refl_list, dim=0)
    y_gen3 = gen3_rend.render_ragged(panel_gpu.grid32, refl_cat, counts, SHL)
    y_fast = fast_rend.render_ragged(panel_gpu.grid32, refl_cat, counts, SHL)
    assert torch.equal(y_gen3, y_fast), "warp-ballot CUDA kernel must be bit-identical to Gen3"

    # 2. Verify CPU vs CUDA nominal parity on exact 3,500-bin grid
    b_gpu = panel_gpu.render_views(rows, [(0, "nominal")], 0, 0, seed=20261209)
    b_cpu = panel_cpu.render_views(rows, [(0, "nominal")], 0, 0, seed=20261209)
    l1_rel = (b_gpu.views.cpu() - b_cpu.views).abs().sum(-1) / b_cpu.views.abs().sum(-1).clamp_min(1e-8)
    assert float(l1_rel.max()) < 1e-4

    # 3. Verify nominal-cache fast path matches live 3-view batch bit-for-bit on GPU
    tb_live = panel_gpu.train_batch(rows, epoch=0, step=0, seed=20261209)
    tb_cached = panel_gpu.train_batch(rows, epoch=0, step=0, seed=20261209, nominal=b_gpu.views[0].cpu())
    assert torch.equal(tb_live.views, tb_cached.views)

    # 4. Verify ConvNeXt multi-task forward/backward + fused AdamW step on RTX 4060
    step = Gen4Step("cuda:0")
    out = step.train_step(tb_live.views, tb_live.labels_cs, tb_live.labels_sg, tb_live.lattice_targets)
    assert math.isfinite(out["loss"]) and out["l_cs"] > 0 and out["l_sg"] > 0 and out["l_gemd"] > 0 and out["l_lp"] > 0


def test_gen4_night_clock_temperature_fit_and_comparison_report(tmp_path):
    from datetime import date, datetime
    import json
    from xrd_robustness.gen4.night_supervisor import BEIJING, gen4_decide_clock
    from xrd_robustness.gen4.post_freeze_scoring import (
        fit_temperature_gen4_validation,
        require_gen4_frozen_best,
        write_gen4_comparison_report,
    )

    first = date(2026, 12, 10)
    assert gen4_decide_clock(datetime(2026, 12, 9, 23, 59, tzinfo=BEIJING), first, model_frozen=False).action == "wait_for_first_window"
    assert gen4_decide_clock(datetime(2026, 12, 10, 0, 59, tzinfo=BEIJING), first, model_frozen=False).action == "wait_for_window"
    d_tr = gen4_decide_clock(datetime(2026, 12, 10, 1, 0, tzinfo=BEIJING), first, model_frozen=False)
    assert d_tr.window == 1 and d_tr.action == "train"
    assert gen4_decide_clock(datetime(2026, 12, 10, 6, 30, tzinfo=BEIJING), first, model_frozen=True).action == "score"
    assert gen4_decide_clock(datetime(2026, 12, 10, 11, 58, tzinfo=BEIJING), first, model_frozen=False).action == "save_and_exit"
    assert gen4_decide_clock(datetime(2026, 12, 10, 12, 0, tzinfo=BEIJING), first, model_frozen=False).action == "hard_stop"
    d_w2 = gen4_decide_clock(datetime(2026, 12, 11, 1, 0, tzinfo=BEIJING), first, model_frozen=False)
    assert d_w2.window == 2 and d_w2.action == "train"
    assert gen4_decide_clock(datetime(2026, 12, 12, 1, 0, tzinfo=BEIJING), first, model_frozen=False).action == "no_third_window"
    assert gen4_decide_clock(datetime(2026, 12, 10, 2, 0, tzinfo=BEIJING), first, model_frozen=False, owner_stop=True).action == "owner_hard_stop"

    # Temperature calibration strictly lowers NLL on overconfident logits across 6 profiles
    rng = np.random.default_rng(7)
    n_val = 28
    y_one = np.tile(np.arange(7, dtype=np.int64), n_val // 7)
    logits = rng.normal(0.0, 2.5, size=(6 * n_val, 7))
    y_all = np.tile(y_one, 6)
    logits[np.arange(len(y_all)), y_all] += 3.0
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    t_rec = fit_temperature_gen4_validation(
        probs, y_all, expected_val_n=n_val, run_id="gen4-test", checkpoint_sha256="a" * 64, predictions_sha256="b" * 64
    )
    assert 0.05 <= t_rec["temperature"] <= 20.0
    assert t_rec["nll_after"] <= t_rec["nll_before"] + 1e-9

    # Fail closed without FROZEN_BEST.json
    with pytest.raises(ValueError):
        require_gen4_frozen_best(tmp_path)

    # Verify comparison report generation against mock Gen3 receipts
    run_dir = tmp_path / "gen4_run"
    gen3_dir = tmp_path / "gen3_run"
    for dom, n_d, acc4, acc3 in (
        ("synthetic_test", 15496, 0.78, 0.68),
        ("informed_rruff_473", 473, 0.68, 0.6258),
        ("alphadiffract_rruff_734", 734, 0.58, 0.5027),
    ):
        (run_dir / dom).mkdir(parents=True)
        (gen3_dir / dom).mkdir(parents=True)
        rec4 = {
            "n": n_d,
            "top1_acc": acc4,
            "top2_acc": min(1.0, acc4 + 0.15),
            "macro_f1": acc4 - 0.02,
            "balanced_accuracy": acc4 - 0.01,
            "ece_raw": 0.10,
            "ece_calibrated": 0.04,
        }
        rec3 = {"n": n_d, "top1_acc": acc3, "top2_acc": acc3 + 0.15, "macro_f1": acc3 - 0.03, "ece_calibrated": 0.08}
        if dom == "synthetic_test":
            rec4 = {
                "n": n_d,
                "pooled": rec4,
                "mean_sg_top1": 0.55,
                "mean_sg_top5": 0.78,
                "mean_sg_gemd": 1.15,
                "mean_lp_length_mae_A": 0.42,
                "mean_lp_angle_mae_deg": 1.85,
            }
            rec3 = {"n": 23245, "pooled": rec3}
        (run_dir / dom / "SCORE_COMPLETE.json").write_text(json.dumps(rec4), encoding="utf-8")
        (gen3_dir / dom / "SCORE_COMPLETE.json").write_text(json.dumps(rec3), encoding="utf-8")

    frozen_row = {
        "run_id": "gen4_run",
        "backbone": "resnet18_mt",
        "epoch": 30,
        "stop_epoch": 50,
        "reason": "early_stop",
        "score": 0.79,
        "best_nll_epoch": 25,
        "checkpoint": "best_macro_f1.pt",
        "checkpoint_sha256": "c" * 64,
    }
    syn_rec = json.loads((run_dir / "synthetic_test" / "SCORE_COMPLETE.json").read_text(encoding="utf-8"))
    real_recs = {
        d: json.loads((run_dir / d / "SCORE_COMPLETE.json").read_text(encoding="utf-8"))
        for d in ("informed_rruff_473", "alphadiffract_rruff_734")
    }
    comp = write_gen4_comparison_report(run_dir, frozen_row, t_rec, syn_rec, real_recs, gen3_run_dir=gen3_dir)
    assert comp["domains"]["informed_rruff_473"]["delta_gen4_minus_gen3"]["top1_pp"] == pytest.approx(5.42, abs=1e-2)
    assert comp["domains"]["alphadiffract_rruff_734"]["delta_vs_alphadiffract_pp"] == pytest.approx(-2.22, abs=1e-2)
    assert (run_dir / "最终对比汇总.md").is_file()
    assert (run_dir / "RUN_COMPLETE.json").is_file()

    # Verify GitHub public sanitizer strips local paths and blocks private CNRS/RRUFF-1036 domains
    from xrd_robustness.gen4.night_supervisor import sanitize_public_comparison

    clean = sanitize_public_comparison(comp)
    assert clean["gen3_reference_run"] == "gen3_run"
    assert clean["private_local_domains_excluded"] == ["cnrs_461", "rruff_1036"]
    bad = json.loads(json.dumps(comp))
    bad["domains"]["cnrs_461"] = {}
    with pytest.raises(ValueError):
        sanitize_public_comparison(bad)


def test_resnet18_mp9_mt_sg_js_consistency_and_replay(tmp_path):
    mcfg = Gen4ModelConfig(
        backbone="resnet18_mp9_mt",
        input_length=500,
        cs_hidden=(32,),
        sg_hidden=(32,),
        lp_hidden=(32,),
    )
    tcfg = Gen4TrainConfig(train_n=64, batch_size=4, max_epochs=35, lr_warmup_epochs=1, model=mcfg)
    assert tcfg.make_loss_config().w_sg_js == 0.5

    lcfg = Gen4LossConfig(js_warmup_steps=1, js_probe_every=1, w_sg_js=0.5)
    step_a = Gen4Step("cpu", tcfg, lcfg)

    views = torch.randn(3, 4, 500)
    y_cs = torch.tensor([0, 2, 5, 6], dtype=torch.long)
    y_sg = torch.tensor([1, 61, 193, 224], dtype=torch.long)
    lp = torch.tensor([[5.0, 6.0, 7.0, 90.0, 90.0, 90.0]] * 4, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1)

    m0 = step_a.train_step(views, y_cs, y_sg, lp)
    assert m0["l_js_sg"] > 0.0
    assert m0["l_js"] == pytest.approx(m0["l_js_cs"] + 0.5 * m0["l_js_sg"], abs=1e-6)

    ckpt = tmp_path / "mp9.pt"
    step_a.save(ckpt, "gen4-mp9-unit", "d" * 64)

    m1 = step_a.train_step(views, y_cs, y_sg, lp)
    assert m1["probe"] is not None and m1["coefficient"] > 0.0
    assert m1["probe"]["effective_ratio"] == pytest.approx(0.3, abs=1e-4)

    step_b = Gen4Step("cpu", tcfg, lcfg)
    assert step_b.restore(ckpt, "gen4-mp9-unit", "d" * 64) == (False, None)
    m1_b = step_b.train_step(views, y_cs, y_sg, lp)
    assert m1_b["loss"] == pytest.approx(m1["loss"], abs=1e-6)
    assert state_hash(step_a.model) == state_hash(step_b.model)
