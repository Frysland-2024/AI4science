"""Unit and GPU-parity regression tests for Gen4 P0/P1/P2 physics, model, objective, and 80/10/10 split."""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest
import torch

from xrd_robustness.gen3.fcj_nvrtc import lib as cuda_lib
from xrd_robustness.gen4.model import Gen4ModelConfig, Gen4MultiTaskModel
from xrd_robustness.gen4.objective import (
    EarlyStopGen4,
    Gen4LossConfig,
    Gen4WeightState,
    compute_gen4_objective,
    encode_lattice_targets,
    load_gemd_distance_matrix,
)
from xrd_robustness.gen4.panel import Gen4Panel, Gen4Row
from xrd_robustness.gen4.physics import (
    BG_ORDER,
    GRID_BINS,
    GRID_STEP,
    UNIFORM_CHANNELS,
    WAVE_CU_KA1,
    WAVE_CU_KA2,
    WAVE_CU_MEAN,
    chebyshev_basis,
    draw_gen4_views,
    make_two_theta_grid,
)
from xrd_robustness.gen4.real_adapters import adapt_spectrum_to_gen4_grid, gen4_target_grid
from xrd_robustness.gen4.split_80_10_10 import (
    CLASSES,
    ParentRecord,
    REFLECTION_DTYPE,
    assign_stratified_parent_split,
)
from xrd_robustness.gen4.step import Gen4ParentOrder, Gen4Step, Gen4TrainConfig, lr_at, state_hash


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


def test_p0_grid_and_sharp_to_broad_fwhm_and_nonnegative_bg():
    grid = make_two_theta_grid()
    assert len(grid) == GRID_BINS == 7000
    assert float(grid[0]) == pytest.approx(10.0)
    assert float(grid[-1]) == pytest.approx(79.99)
    assert float(grid[1] - grid[0]) == pytest.approx(GRID_STEP)

    # Check extreme sharp (u=0) and broad (u=1) draws keep strictly positive Caglioti variance everywhere
    u = torch.stack([torch.zeros(UNIFORM_CHANNELS), torch.ones(UNIFORM_CHANNELS)])
    axis = torch.ones((2, 16, 3))
    cnt = torch.ones(2, dtype=torch.long)
    d = draw_gen4_views(u, axis, cnt, "train")

    t_vals = torch.tan(torch.deg2rad(torch.linspace(5.0, 65.0, 50, dtype=torch.float64)))
    for row in range(2):
        s2 = d.U[row] * t_vals.square() + d.V[row] * t_vals + d.W[row]
        assert bool((s2 > 0.05).all()), "Caglioti variance must stay strictly positive"

    # Verify sharp-peak FWHM at 40 deg reaches below 0.03 deg (covering RRUFF measured 0.043 deg)
    t40 = math.tan(math.radians(20.0))
    c40 = math.cos(math.radians(20.0))
    # Construct explicitly sharp draw (r[0]=0, r[1]=0, r[2]=1 large size, r[3]=0 low strain)
    u_sharp = torch.zeros((1, UNIFORM_CHANNELS))
    u_sharp[0, 2] = 1.0
    d_sharp = draw_gen4_views(u_sharp, axis[:1], cnt[:1], "train")
    fg = 2.35482005 * math.sqrt(float(d_sharp.U[0] * t40 * t40 + d_sharp.V[0] * t40 + d_sharp.W[0]))
    fl = float(
        d_sharp.X[0] / c40
        + d_sharp.Y[0] * t40
        + 1.8 * WAVE_CU_MEAN / (math.pi * float(d_sharp.sample.size[0]) * c40)
        + 0.018 * float(d_sharp.sample.strain_eq[0]) * t40 / math.pi
    )
    fwhm_sharp = (fg**5 + 2.69269 * fg**4 * fl + 2.42843 * fg**3 * fl**2 + 4.47163 * fg**2 * fl**3 + 0.07842 * fg * fl**4 + fl**5) ** 0.2 * 0.01
    assert fwhm_sharp < 0.03, f"expected sharp FWHM < 0.03 deg, got {fwhm_sharp}"

    # Verify degree-6 Chebyshev background is strictly nonnegative across 10..80 deg
    basis = chebyshev_basis(grid, order=BG_ORDER)
    assert basis.shape == (BG_ORDER + 1, GRID_BINS)
    rng = torch.Generator().manual_seed(42)
    u_rand = torch.rand((32, UNIFORM_CHANNELS), generator=rng)
    d_rand = draw_gen4_views(u_rand, torch.ones((32, 16, 3)), torch.ones(32, dtype=torch.long), "train")
    q = d_rand.background_coeff @ basis
    assert bool((q >= -1e-9).all()), "Chebyshev degree-6 background must be nonnegative"


def test_p0_cu_ka1_ka2_doublet_and_p2_d_scale_on_cpu():
    panel = Gen4Panel(device="cpu")
    row = _synthetic_cubic_row("mp-caf2", a=5.464, split="validation")
    # Render ood_sharp_doublet (always doublet) vs nominal (always monochromatic)
    b_dbl = panel.render_views([row], [(1, "ood_sharp_doublet")], 0, 0, seed=12345)
    b_nom = panel.render_views([row], [(0, "nominal")], 0, 0, seed=12345)

    assert b_dbl.views.shape == (1, 1, GRID_BINS)
    assert bool(b_dbl.use_doublet[0, 0]) is True
    assert bool(b_nom.use_doublet[0, 0]) is False

    # Verify isotropic d_scale propagates exactly to conventional lattice length targets (a, b, c)
    ds = float(b_dbl.d_scales[0, 0])
    torch.testing.assert_close(b_dbl.lattice_targets[0, 0, :3], torch.full((3,), 5.464 * ds))
    torch.testing.assert_close(b_dbl.lattice_targets[0, 0, 3:], torch.full((3,), 90.0))

    # Check high-angle (331) reflection near 75.8 deg splits into Ka1 and Ka2 separated by ~0.21 deg!
    d_331 = (5.464 * ds) / math.sqrt(3**2 + 3**2 + 1**2)
    tth1 = math.degrees(2.0 * math.asin(WAVE_CU_KA1 / (2.0 * d_331)))
    tth2 = math.degrees(2.0 * math.asin(WAVE_CU_KA2 / (2.0 * d_331)))
    assert tth2 - tth1 > 0.18
    spec = b_dbl.views[0, 0].numpy()
    grid = panel.grid.numpy()
    # Look in a tight window around the (331) peak (including small ood zero-shift <= 0.1 deg)
    win = (grid >= tth1 - 0.15) & (grid <= tth2 + 0.15)
    sub = spec[win]
    # Main Ka1 peak and secondary Ka2 peak should produce at least 2 local maxima with intensity ratio ~0.4-0.7
    local_max = [j for j in range(1, len(sub) - 1) if sub[j] > sub[j - 1] and sub[j] >= sub[j + 1] and sub[j] > 1.0]
    assert len(local_max) >= 2, f"expected resolved Ka1/Ka2 doublet near {tth1:.2f}/{tth2:.2f} deg"

    # Verify anchor view is non-static across epochs (breaks Gen3 static bitmap memorization)
    train_row = _synthetic_cubic_row("mp-caf2-tr", a=5.464, split="train")
    a_e0 = panel.render_views([train_row], [(0, "anchor")], 0, 0, seed=20261209)
    a_e1 = panel.render_views([train_row], [(0, "anchor")], 1, 0, seed=20261209)
    assert not torch.equal(a_e0.views, a_e1.views), "anchor view must vary across epochs"


def test_real_adapter_preserves_native_001_grid_and_masks_unobserved():
    x_raw = np.linspace(15.0, 75.0, 6001)
    y_raw = np.exp(-0.5 * ((x_raw - 30.0) / 0.05) ** 2) * 500.0 + 10.0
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

    # Test both convnext_mt and resnet18_mt backbones on 7,000-bin input
    for backbone in ("convnext_mt", "resnet18_mt"):
        mcfg = Gen4ModelConfig(backbone=backbone, input_length=GRID_BINS)
        model = Gen4MultiTaskModel(mcfg)
        x = torch.randn(2, 1, GRID_BINS)
        out = model(x)
        assert out["cs_logits"].shape == (2, 7)
        assert out["sg_logits"].shape == (2, 230)
        assert out["lp_norm"].shape == (2, 6)
        assert out["lp_physical"].shape == (2, 6)
        assert bool((out["lp_physical"][:, :3] > 0).all())
        assert bool(((out["lp_physical"][:, 3:] > 0) & (out["lp_physical"][:, 3:] < 180)).all())
        assert len(model.shared_probe_parameters()) > 0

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
    assert m0["coefficient"] == 0.0 and m0["probe"] is None  # warmup step 0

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

    # Test EarlyStopGen4 starts eligibility at epoch 10 (not 50!)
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
def test_cuda_gen4_doublet_and_multitask_step_smoke():
    panel_gpu = Gen4Panel(device="cuda:0")
    panel_cpu = Gen4Panel(device="cpu")
    rows = [_synthetic_cubic_row(f"mp-g{i}", a=5.4 + 0.3 * i, split="train") for i in range(4)]

    # Verify nominal CPU vs CUDA exact parity on 7,000-bin grid
    b_gpu = panel_gpu.render_views(rows, [(0, "nominal")], 0, 0, seed=20261209)
    b_cpu = panel_cpu.render_views(rows, [(0, "nominal")], 0, 0, seed=20261209)
    l1_rel = (b_gpu.views.cpu() - b_cpu.views).abs().sum(-1) / b_cpu.views.abs().sum(-1).clamp_min(1e-8)
    assert float(l1_rel.max()) < 1e-4

    # Verify full 3-view GPU train batch + ConvNeXt multi-task forward/backward/step on RTX 4060
    tb = panel_gpu.train_batch(rows, epoch=0, step=0)
    assert tb.views.shape == (3, 4, GRID_BINS)
    assert tb.lattice_targets.shape == (3, 4, 6)
    step = Gen4Step("cuda:0")
    out = step.train_step(tb.views, tb.labels_cs, tb.labels_sg, tb.lattice_targets)
    assert math.isfinite(out["loss"]) and out["l_cs"] > 0 and out["l_sg"] > 0 and out["l_gemd"] > 0 and out["l_lp"] > 0
