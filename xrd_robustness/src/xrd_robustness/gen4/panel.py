"""GPU-native Gen4 Cu K-alpha1/K-alpha2 doublet & multi-perturbation renderer.

Reuses the GSAS-II-validated Gen3 FCJ CUDA kernels (RaggedCudaFCJ), vectorized
Bragg-Brentano PXC geometry (batch_parameters), and Philox keyed noise (KeyedCudaNoise),
extending them with:
  - Native 0.01 deg (7,000-bin) 10.00-79.99 deg rendering (configurable to 0.02 deg).
  - Exact selective Cu K-alpha1 (1.540598 A) + K-alpha2 (1.544426 A) doublet rendering
    using the already-precomputed reflection store (zero CPU reflection rebuild).
  - Exact symmetry-preserving isotropic d-spacing scaling (d_eff = d * d_scale) that
    also returns per-view scaled lattice-length targets for multi-task regression.
  - Degree-6 Chebyshev background and crystallographic March-Dollase texture on Train.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np
import torch

from xrd_robustness.gen3.alpha_noise import alpha_dynamic_noise, standardize_0_100
from xrd_robustness.gen3.batch_geometry import PXCViews, batch_parameters
from xrd_robustness.gen3.cu_candidate_profiles import POL, SHL
from xrd_robustness.gen3.fcj_reference import fcj_forward
from xrd_robustness.gen3.keyed_noise import KeyedCudaNoise, view_seed_keys
from xrd_robustness.gen3.ragged import RaggedCudaFCJ

from .physics import (
    ALL_VAL_PROFILES,
    BG_ORDER,
    DEFAULT_PHYSICS,
    Gen4Draw,
    Gen4PhysicsConfig,
    UNIFORM_CHANNELS,
    WAVE_CU_KA1,
    WAVE_CU_KA2,
    WAVE_CU_MEAN,
    chebyshev_basis,
    draw_gen4_views,
    make_two_theta_grid,
)


@dataclass(frozen=True)
class Gen4Row:
    """One parent structure loaded from the Gen4 reflection + multi-task metadata store."""

    material_id: str
    parent_id: str
    label_cs: int  # 0..6 crystal system
    label_sg: int  # 0..229 space group index (sg_number - 1)
    lattice_params: np.ndarray  # float32 [6]: conventional (a, b, c, alpha, beta, gamma)
    split: str
    reflections: np.ndarray  # structured array (hkl, d, fsq, mult)
    metric: np.ndarray  # float64 [3, 3] reciprocal metric G


@dataclass(frozen=True)
class Gen4Batch:
    """Rendered multi-view batch with aligned multi-task supervision targets."""

    views: torch.Tensor  # float32 [V, B, L]
    labels_cs: torch.Tensor  # int64 [B]
    labels_sg: torch.Tensor  # int64 [B]
    lattice_targets: torch.Tensor  # float32 [V, B, 6] (a,b,c scaled by each view's d_scale)
    d_scales: torch.Tensor  # float32 [V, B]
    use_doublet: torch.Tensor  # bool [V, B]


def texture_candidates_for_row(
    reflections: np.ndarray,
    *,
    grid_lo: float = 10.0,
    grid_hi: float = 79.99,
    wavelength: float = WAVE_CU_MEAN,
) -> tuple[np.ndarray, int]:
    """Select up to 16 low-index visible (hkl) texture axis candidates with canonical Friedel sign."""
    d = reflections["d"]
    low = wavelength / (2.0 * math.sin(math.radians(grid_hi / 2.0)))
    high = wavelength / (2.0 * math.sin(math.radians(grid_lo / 2.0)))
    pick = (d >= low) & (d <= high) & (reflections["fsq"] > 0.0)
    a = reflections["hkl"][pick]
    dp = d[pick]
    unique: list[tuple[int, int, int]] = []
    if len(a):
        first = np.argmax(a != 0, axis=1)
        a = a * np.sign(a[np.arange(len(a)), first])[:, None]
        idx = np.lexsort((a[:, 2], a[:, 1], a[:, 0], -dp, np.abs(a).max(1), np.abs(a).sum(1)))
        for i in idx:
            h = (int(a[i, 0]), int(a[i, 1]), int(a[i, 2]))
            if h not in unique:
                unique.append(h)
            if len(unique) == 16:
                break
    if not unique:
        # Fallback to [0, 0, 1] only if a degenerate cell has no reflections in window.
        unique = [(0, 0, 1)]
    padded = np.asarray(unique + [unique[0]] * (16 - len(unique)), dtype=np.int32)
    return padded, len(unique)


def _chunk_slices(counts: Sequence[int], cap: int):
    first = 0
    running = 0
    for idx, n in enumerate(counts):
        if not 0 < n <= cap:
            raise ValueError("per-parent reflection capacity exceeded; no parent dropped")
        if running + n > cap:
            yield slice(first, idx)
            first = idx
            running = 0
        running += n
    if first < len(counts):
        yield slice(first, len(counts))


def _slice_views(sample: PXCViews, sl: slice) -> PXCViews:
    return PXCViews(**{k: v[sl] for k, v in vars(sample).items()})


def _safe_wavelength_reflections(
    hkl: torch.Tensor,
    d: torch.Tensor,
    mult: torch.Tensor,
    fsq: torch.Tensor,
    metric: torch.Tensor,
    view_index: torch.Tensor,
    sample: PXCViews,
    *,
    wavelength: float,
    U: torch.Tensor,
    V: torch.Tensor,
    W: torch.Tensor,
    X: torch.Tensor,
    Y: torch.Tensor,
    Z: torch.Tensor,
    d_scale: torch.Tensor,
    metric_det_root: torch.Tensor,
) -> torch.Tensor:
    """Compute reflection parameters with isotropic d_scale and safe Bragg ratio guard.

    Isotropic lattice scaling a' = s*a scales interplanar spacing d' = s*d and reciprocal
    metric G' = s^{-2} G (so det(G')^{1/2} = s^{-3} det(G)^{1/2}); directional cosines
    for anisotropic strain and March-Dollase are invariant under uniform scaling of G.
    """
    s_per_refl = d_scale.index_select(0, view_index)
    d_eff = d * s_per_refl
    # Guard Bragg condition sin(theta) = wavelength / (2 * d_eff) < 1.
    sin_th = wavelength / (2.0 * d_eff)
    valid = sin_th < 0.9995
    d_clamped = torch.where(valid, d_eff, torch.full_like(d_eff, wavelength / 1.999))
    metric_eff = metric / d_scale.square()[:, None, None]
    refl = batch_parameters(
        hkl,
        d_clamped,
        mult,
        fsq,
        metric_eff,
        view_index,
        sample,
        wavelength=wavelength,
        polarization=POL,
        azimuth=0.0,
        U=U,
        V=V,
        W=W,
        X=X,
        Y=Y,
        Z=Z,
    )
    if not bool(valid.all()):
        refl = refl.clone()
        refl[~valid, 3] = 0.0
    return refl


def _render_chunk_doublet_aware(
    render_fn,
    grid32: torch.Tensor,
    hkl: torch.Tensor,
    d: torch.Tensor,
    mult: torch.Tensor,
    fsq: torch.Tensor,
    metric: torch.Tensor,
    view_index: torch.Tensor,
    counts: list[int],
    prefix: torch.Tensor | None,
    det_root: torch.Tensor,
    opt: Gen4Draw,
    sl: slice,
    cap: int,
) -> torch.Tensor:
    """Render monochromatic or Cu Ka1/Ka2 doublet intensities for one chunk of parents."""
    p = _slice_views(opt.sample, sl)
    u, v, w = opt.U[sl], opt.V[sl], opt.W[sl]
    x, y, z = opt.X[sl], opt.Y[sl], opt.Z[sl]
    ds = opt.d_scale[sl]
    dbl = opt.use_doublet[sl]
    ka2_w = opt.ka2_weight[sl]

    # Case 1: none use doublet -> single monochromatic WAVE_CU_MEAN pass
    if not bool(dbl.any()):
        refl = _safe_wavelength_reflections(
            hkl, d, mult, fsq, metric, view_index, p,
            wavelength=WAVE_CU_MEAN, U=u, V=v, W=w, X=x, Y=y, Z=z,
            d_scale=ds, metric_det_root=det_root,
        ).float().contiguous()
        return render_fn(grid32, refl, counts, SHL, cap, prefix)

    # Case 2: all use doublet -> Ka1 pass + weighted Ka2 pass
    if bool(dbl.all()):
        refl1 = _safe_wavelength_reflections(
            hkl, d, mult, fsq, metric, view_index, p,
            wavelength=WAVE_CU_KA1, U=u, V=v, W=w, X=x, Y=y, Z=z,
            d_scale=ds, metric_det_root=det_root,
        ).float().contiguous()
        refl2 = _safe_wavelength_reflections(
            hkl, d, mult, fsq, metric, view_index, p,
            wavelength=WAVE_CU_KA2, U=u, V=v, W=w, X=x, Y=y, Z=z,
            d_scale=ds, metric_det_root=det_root,
        ).float().contiguous()
        y1 = render_fn(grid32, refl1, counts, SHL, cap, prefix)
        y2 = render_fn(grid32, refl2, counts, SHL, cap, prefix)
        return y1 + ka2_w.float()[:, None] * y2

    # Case 3: mixed batch -> render primary line per-row (Ka1 for doublet rows, Mean for mono)
    # and run a compact Ka2 pass ONLY on the doublet subset (saves GPU work on mono rows).
    # Note: per-reflection wavelength selection is vectorized cleanly.
    n_rows = len(counts)
    dbl_refl = dbl.index_select(0, view_index)
    wave_primary = torch.where(
        dbl_refl,
        torch.full_like(d, WAVE_CU_KA1),
        torch.full_like(d, WAVE_CU_MEAN),
    )
    # Compute primary reflection parameters with per-reflection wavelength
    s_per_refl = ds.index_select(0, view_index)
    d_eff = d * s_per_refl
    sin_th = wave_primary / (2.0 * d_eff)
    valid = sin_th < 0.9995
    d_clamped = torch.where(valid, d_eff, wave_primary / 1.999)
    metric_eff = metric / ds.square()[:, None, None]
    refl_primary = batch_parameters(
        hkl,
        d_clamped,
        mult,
        fsq,
        metric_eff,
        view_index,
        p,
        wavelength=wave_primary,
        polarization=POL,
        azimuth=0.0,
        U=u, V=v, W=w, X=x, Y=y, Z=z,
    )
    if not bool(valid.all()):
        refl_primary = refl_primary.clone()
        refl_primary[~valid, 3] = 0.0
    out = render_fn(grid32, refl_primary.float().contiguous(), counts, SHL, cap, prefix)

    # Compact Ka2 pass for doublet rows only
    dbl_rows = torch.nonzero(dbl, as_tuple=False).squeeze(1)
    row_offsets = [0]
    for c in counts:
        row_offsets.append(row_offsets[-1] + c)
    sub_counts = [counts[int(r)] for r in dbl_rows.tolist()]
    sub_idx = torch.cat([
        torch.arange(row_offsets[int(r)], row_offsets[int(r) + 1], device=hkl.device, dtype=torch.long)
        for r in dbl_rows.tolist()
    ])
    sub_view = torch.repeat_interleave(
        torch.arange(len(sub_counts), device=hkl.device, dtype=torch.long),
        torch.tensor(sub_counts, device=hkl.device, dtype=torch.long),
    )
    sub_p = PXCViews(**{k: val.index_select(0, dbl_rows) for k, val in vars(p).items()})
    refl2 = _safe_wavelength_reflections(
        hkl.index_select(0, sub_idx),
        d.index_select(0, sub_idx),
        mult.index_select(0, sub_idx),
        fsq.index_select(0, sub_idx),
        metric.index_select(0, dbl_rows),
        sub_view,
        sub_p,
        wavelength=WAVE_CU_KA2,
        U=u.index_select(0, dbl_rows),
        V=v.index_select(0, dbl_rows),
        W=w.index_select(0, dbl_rows),
        X=x.index_select(0, dbl_rows),
        Y=y.index_select(0, dbl_rows),
        Z=z.index_select(0, dbl_rows),
        d_scale=ds.index_select(0, dbl_rows),
        metric_det_root=det_root.index_select(0, dbl_rows),
    ).float().contiguous()
    y2 = render_fn(grid32, refl2, sub_counts, SHL, cap, None)
    out = out.clone()
    out.index_add_(0, dbl_rows, ka2_w.index_select(0, dbl_rows).float()[:, None] * y2)
    return out


def _render_cpu_ragged(grid32: torch.Tensor, refl: torch.Tensor, counts: list[int], shl: float, _cap: int, _prefix) -> torch.Tensor:
    """Exact pure-PyTorch CPU FCJ reference renderer matching RaggedCudaFCJ."""
    rows = []
    pos = 0
    for c in counts:
        sub = refl[pos : pos + c]
        pos += c
        if c == 0:
            rows.append(torch.zeros_like(grid32))
            continue
        center, sig, gam, amp = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
        shl_t = torch.full_like(center, float(shl))
        prof = fcj_forward(grid32, center, sig, gam, shl_t)
        # Match fcj_cuda.cu support bounds [c - low, c + high)
        bound = ((2.355 * sig.clamp_min(0.0).sqrt() + gam) * 0.01).clamp_min(0.0001)
        low = 50.0 * (bound + float(shl) * torch.cos(center * 0.017453292519943).abs())
        high = 75.0 * bound
        lo_win = torch.where(center > 90.0, center - high, center - low)
        hi_win = torch.where(center > 90.0, center + low, center + high)
        in_win = (grid32[None, :] >= lo_win[:, None]) & (grid32[None, :] < hi_win[:, None])
        rows.append((prof * in_win.to(prof.dtype) * amp[:, None]).sum(dim=0))
    return torch.stack(rows, dim=0)


def _cpu_uniform_from_keys(keys: torch.Tensor, n_features: int) -> torch.Tensor:
    """Deterministic CPU fallback RNG keyed by the exact same int64 view seed keys."""
    out = np.empty((len(keys), n_features), dtype=np.float32)
    for i, k in enumerate(keys.detach().cpu().numpy().view(np.uint64).tolist()):
        rng = np.random.default_rng(int(k))
        out[i] = rng.random(n_features, dtype=np.float32)
    return torch.from_numpy(out).to(device=keys.device)


def _cpu_noise_transform(keys: torch.Tensor, signal: torch.Tensor, lam: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Deterministic CPU fallback for AlphaDiffract Poisson + Gaussian noise."""
    x = signal.clamp_min(0.0).detach().cpu().numpy()
    l_np = lam.detach().cpu().numpy()
    counts = np.empty_like(x)
    gauss = np.empty_like(x)
    for i, k in enumerate(keys.detach().cpu().numpy().view(np.uint64).tolist()):
        rng = np.random.default_rng(int(k) ^ 0x9E3779B97F4A7C15)
        peak = float(x[i].max())
        rate = x[i] / (peak if peak > 0.0 else 1.0) * float(l_np[i])
        counts[i] = rng.poisson(np.clip(rate, 0.0, 1e9)).astype(np.float32)
        gauss[i] = rng.standard_normal(x.shape[1]).astype(np.float32)
    return alpha_dynamic_noise(
        signal,
        lam,
        sigma,
        draw_counts=torch.from_numpy(counts).to(signal.device),
        draw_gaussian=torch.from_numpy(gauss).to(signal.device),
    )


class Gen4Panel:
    """End-to-end Gen4 physical multi-view simulator on CUDA (or CPU reference for tests)."""

    def __init__(
        self,
        device: str | torch.device = "cuda:0",
        cfg: Gen4PhysicsConfig = DEFAULT_PHYSICS,
        *,
        capacity: int = 196608,
    ) -> None:
        self.cfg = cfg
        self.dev = torch.device(device)
        self.is_cuda = self.dev.type == "cuda"
        self.cap = int(capacity)
        if self.is_cuda:
            self.rend = RaggedCudaFCJ(str(self.dev))
            self.noise = KeyedCudaNoise(str(self.dev))
            self.dev = self.rend.dev
        else:
            self.rend = None
            self.noise = None

        self.grid = make_two_theta_grid(
            grid_lo=cfg.grid_lo,
            grid_step=cfg.grid_step,
            grid_bins=cfg.grid_bins,
            device=self.dev,
            dtype=torch.float64,
        )
        self.grid32 = self.grid.float()
        self.basis = chebyshev_basis(self.grid, order=BG_ORDER)  # [7, L] float64

    def _to_device(self, arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr).copy()).to(dtype=dtype)
        if self.is_cuda:
            return t.pin_memory().to(self.dev, non_blocking=True)
        return t.to(self.dev)

    def _render_fn(self, grid32, refl, counts, shl, cap, _prefix):
        if self.is_cuda:
            return self.rend.render_ragged(grid32, refl, counts, shl, capacity=cap)
        return _render_cpu_ragged(grid32, refl, counts, shl, cap, _prefix)

    def render_views(
        self,
        items: Sequence[Gen4Row],
        views: Sequence[tuple[int, str]],
        epoch: int,
        step: int,
        *,
        seed: int,
    ) -> Gen4Batch:
        n = len(items)
        if not n or not views or len({r.material_id for r in items}) != n:
            raise ValueError("missing or duplicate parents in Gen4 batch")

        gathered = np.concatenate([r.reflections for r in items])
        packed = np.empty((len(gathered), 6), dtype=np.float64)
        packed[:, :3] = gathered["hkl"]
        packed[:, 3] = gathered["d"]
        packed[:, 4] = gathered["fsq"]
        packed[:, 5] = gathered["mult"]
        bulk = self._to_device(packed, torch.float64)
        hkl, d, fsq, mult = bulk[:, :3].contiguous(), bulk[:, 3], bulk[:, 4], bulk[:, 5]
        G = self._to_device(np.stack([r.metric for r in items]), torch.float64)

        lens = [len(r.reflections) for r in items]
        off = np.cumsum([0] + lens)
        labels_cs = self._to_device(np.array([r.label_cs for r in items], dtype=np.int64), torch.long)
        labels_sg = self._to_device(np.array([r.label_sg for r in items], dtype=np.int64), torch.long)
        base_lp = self._to_device(np.stack([r.lattice_params for r in items]).astype(np.float32), torch.float32)
        mids = [r.material_id for r in items]

        # Precompute low-index texture axis candidates whenever any view can apply March-Dollase.
        need_tex = any(prof in ("train", "ood_texture") for _, prof in views)
        if need_tex:
            grid_hi = self.cfg.grid_lo + (self.cfg.grid_bins - 1) * self.cfg.grid_step
            t_list, c_list = zip(
                *[texture_candidates_for_row(r.reflections, grid_lo=self.cfg.grid_lo, grid_hi=grid_hi) for r in items]
            )
            axis = self._to_device(np.stack(t_list), torch.float64)
            num = self._to_device(np.array(c_list, dtype=np.int64), torch.long)
        else:
            axis = torch.ones((n, 16, 3), device=self.dev, dtype=torch.float64)
            num = torch.ones(n, device=self.dev, dtype=torch.long)

        cap = max(self.cap, max(lens))
        if cap > 393216:
            raise MemoryError("reflection cohort exceeds verified maximum capacity; no silent rejection")

        topology = []
        for sl in _chunk_slices(lens, cap):
            rid = slice(int(off[sl.start]), int(off[sl.stop]))
            cnt = lens[sl]
            ids = torch.repeat_interleave(
                torch.arange(len(cnt), device=self.dev, dtype=torch.long),
                self._to_device(np.asarray(cnt, dtype=np.int64), torch.long),
                output_size=int(sum(cnt)),
            )
            det_root = torch.linalg.det(G[sl]).sqrt()
            prefix = self._to_device(np.cumsum([0] + list(cnt), dtype=np.int32), torch.int32)
            topology.append((sl, rid, cnt, ids, det_root, prefix))

        spectra = []
        lp_per_view = []
        d_scales = []
        doublets = []

        for v_id, prof in views:
            keys = view_seed_keys(seed, epoch, step, mids, v_id, device=self.dev)
            if prof == "nominal":
                u = torch.zeros((n, UNIFORM_CHANNELS), device=self.dev, dtype=torch.float32)
            elif self.is_cuda:
                u = self.noise.uniform(keys, UNIFORM_CHANNELS)
            else:
                u = _cpu_uniform_from_keys(keys, UNIFORM_CHANNELS)

            opt = draw_gen4_views(u, axis, num, prof, self.cfg)
            chunks_out = []
            for sl, rid, cnt, ids, det_root, prefix in topology:
                chunks_out.append(
                    _render_chunk_doublet_aware(
                        self._render_fn,
                        self.grid32,
                        hkl[rid],
                        d[rid],
                        mult[rid],
                        fsq[rid],
                        G[sl],
                        ids,
                        cnt,
                        prefix,
                        det_root,
                        opt,
                        sl,
                        cap,
                    )
                )
            phys = torch.cat(chunks_out, dim=0)
            q_bg = (opt.background_coeff @ self.basis).float()
            # Keep background strictly additive; when background_add_ratio == 0, add constant 1 baseline
            # only on non-zero profiles matching GSAS-II convention (or pure phys if ratio == 0).
            peak = phys.amax(dim=1, keepdim=True)
            y = phys + q_bg * (opt.background_add_ratio.float().unsqueeze(1) * peak)

            if opt.poisson is not None:
                if self.is_cuda:
                    y = self.noise.transform(keys, y, opt.poisson, opt.gaussian)
                else:
                    y = _cpu_noise_transform(keys, y, opt.poisson, opt.gaussian)

            spectra.append(standardize_0_100(y))

            # Scale target conventional cell lengths (a, b, c) by view's exact isotropic d_scale
            ds32 = opt.d_scale.float()
            lp_v = base_lp.clone()
            lp_v[:, :3] = lp_v[:, :3] * ds32.unsqueeze(1)
            lp_per_view.append(lp_v)
            d_scales.append(ds32)
            doublets.append(opt.use_doublet)

        values = torch.stack(spectra, dim=0)
        spreads = values.amax(dim=-1) - values.amin(dim=-1)
        if not bool((torch.isfinite(values).all() & (spreads > 0.0).all()).item()):
            bad = torch.nonzero(~torch.isfinite(values).all(dim=-1) | (spreads <= 0.0)).cpu().tolist()
            raise FloatingPointError(f"nonfinite/empty Gen4 spectrum at {[(views[i], mids[j]) for i, j in bad]}")

        return Gen4Batch(
            views=values,
            labels_cs=labels_cs,
            labels_sg=labels_sg,
            lattice_targets=torch.stack(lp_per_view, dim=0),
            d_scales=torch.stack(d_scales, dim=0),
            use_doublet=torch.stack(doublets, dim=0),
        )

    def train_batch(self, rows: Sequence[Gen4Row], epoch: int, step: int, *, seed: int = 20261209) -> Gen4Batch:
        if any(r.split != "train" for r in rows):
            raise ValueError("only Train parents permitted in Gen4 training panel")
        return self.render_views(rows, [(0, "anchor"), (1, "train"), (2, "train")], epoch, step, seed=seed)

    def validation_batch(self, rows: Sequence[Gen4Row], profile: str, *, seed: int = 20260721) -> Gen4Batch:
        if profile not in ALL_VAL_PROFILES or any(r.split != "validation" for r in rows):
            raise ValueError("only known Gen4 Validation profiles and Validation parents permitted")
        return self.render_views(rows, [(1, profile), (2, profile)], 0, 0, seed=seed)
