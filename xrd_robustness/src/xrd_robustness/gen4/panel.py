"""GPU-native Gen4 multi-view panel backed 100% by the mature Gen3 simulator.

Uses the exact GSAS-II-verified Gen3 Cu K-alpha physical profile laws
(gen3.cu_candidate_profiles.draw, 3,500-bin 0.02 deg grid, degree-3 Chebyshev basis,
AlphaDiffract dynamic noise, standardize_0_100) accelerated with Gen3's warp-ballot
CUDA FCJ kernel, reusable scratch workspace, precomputed metric_det_root, optional
precomputed Train View-0 nominal cache, and background CPU prefetching.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch

from xrd_robustness.gen3.alpha_noise import alpha_dynamic_noise, standardize_0_100
from xrd_robustness.gen3.batch_geometry import PXCViews
from xrd_robustness.gen3.fcj_reference import fcj_forward
from xrd_robustness.gen3.keyed_noise import KeyedCudaNoise, view_seed_keys

from .fast_cuda import FastRaggedCudaFCJ, cpu_pack_rows, fast_batch_parameters
from .texture_axes import lattice_texture_axis_candidates
from .physics import (
    ALL_VAL_PROFILES,
    DEFAULT_PHYSICS,
    Gen4PhysicsConfig,
    POL,
    SHL,
    UNIFORM_CHANNELS,
    WAVE,
    chebyshev_basis_gen3,
    draw as gen3_draw,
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

    views: torch.Tensor  # float32 [V, B, 3500]
    labels_cs: torch.Tensor  # int64 [B]
    labels_sg: torch.Tensor  # int64 [B]
    lattice_targets: torch.Tensor  # float32 [V, B, 6]


def texture_candidates_for_row(
    reflections: np.ndarray,
    *,
    grid_lo: float = 10.0,
    grid_hi: float = 79.98,
    wavelength: float = WAVE,
) -> tuple[np.ndarray, int]:
    """Select up to 16 low-index visible (hkl) texture axis candidates (exact Gen3 rule)."""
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


def _render_cpu_ragged(grid32: torch.Tensor, refl: torch.Tensor, counts: Sequence[int], shl: float) -> torch.Tensor:
    """Exact pure-PyTorch CPU FCJ reference renderer matching FastRaggedCudaFCJ."""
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
        bound = ((2.355 * sig.clamp_min(0.0).sqrt() + gam) * 0.01).clamp_min(0.0001)
        low = 50.0 * (bound + float(shl) * torch.cos(center * 0.017453292519943).abs())
        high = 75.0 * bound
        lo_win = torch.where(center > 90.0, center - high, center - low)
        hi_win = torch.where(center > 90.0, center + low, center + high)
        in_win = (grid32[None, :] >= lo_win[:, None]) & (grid32[None, :] < hi_win[:, None])
        rows.append((prof * in_win.to(prof.dtype) * amp[:, None]).sum(dim=0))
    return torch.stack(rows, dim=0)


def _cpu_uniform_from_keys(keys: torch.Tensor, n_features: int) -> torch.Tensor:
    out = np.empty((len(keys), n_features), dtype=np.float32)
    for i, k in enumerate(keys.detach().cpu().numpy().view(np.uint64).tolist()):
        rng = np.random.default_rng(int(k))
        out[i] = rng.random(n_features, dtype=np.float32)
    return torch.from_numpy(out).to(device=keys.device)


def _cpu_noise_transform(keys: torch.Tensor, signal: torch.Tensor, lam: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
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
    """Accelerated Gen4 physical multi-view simulator with exact Gen3 physics parity."""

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
            self.rend = FastRaggedCudaFCJ(str(self.dev))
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
        self.basis = chebyshev_basis_gen3(self.grid, lo=cfg.cheby_lo, hi=cfg.cheby_hi)  # [4, 3500] float64

    def _to_device(self, arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr).copy()).to(dtype=dtype)
        if self.is_cuda:
            return t.pin_memory().to(self.dev, non_blocking=True)
        return t.to(self.dev)

    def _render_chunk(
        self,
        refl: torch.Tensor,
        counts: list[int],
        cap: int,
        prefix: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.is_cuda:
            assert self.rend is not None
            return self.rend.render_ragged(self.grid32, refl, counts, self.cfg.shl, capacity=cap, device_offset=prefix)
        return _render_cpu_ragged(self.grid32, refl, counts, self.cfg.shl)

    def render_views(
        self,
        items: Sequence[Gen4Row],
        views: Sequence[tuple[int, str]],
        epoch: int,
        step: int,
        *,
        seed: int,
        cpu_pack=None,
    ) -> Gen4Batch:
        n = len(items)
        if not n or not views or len({r.material_id for r in items}) != n:
            raise ValueError("missing or duplicate parents in Gen4 batch")

        if cpu_pack is None:
            cpu_pack = cpu_pack_rows(items)
        t_bulk, t_met, t_cs, t_sg, t_lp, lens = cpu_pack

        bulk = t_bulk.to(self.dev, non_blocking=self.is_cuda)
        hkl, d, fsq, mult = bulk[:, :3].contiguous(), bulk[:, 3], bulk[:, 4], bulk[:, 5]
        G = t_met.to(self.dev, non_blocking=self.is_cuda)
        labels_cs = t_cs.to(self.dev, non_blocking=self.is_cuda)
        labels_sg = t_sg.to(self.dev, non_blocking=self.is_cuda)
        base_lp = t_lp.to(self.dev, non_blocking=self.is_cuda)

        off = np.cumsum([0] + lens)
        mids = [r.material_id for r in items]

        # Legacy ood_texture preserves the historical visible-reflection sampler.
        # ood_texture_lattice samples crystallographic directions independently of
        # reflection visibility/structure-factor extinction.
        has_legacy_texture = any(prof == "ood_texture" for _, prof in views)
        has_lattice_texture = any(prof == "ood_texture_lattice" for _, prof in views)
        if has_legacy_texture and has_lattice_texture:
            raise ValueError("legacy and lattice-axis texture profiles must be rendered in separate calls")
        if has_legacy_texture or has_lattice_texture:
            if has_lattice_texture:
                candidates, count = lattice_texture_axis_candidates(max_index=2, limit=16)
                t_list, c_list = [candidates] * n, [count] * n
            else:
                grid_hi = self.cfg.grid_lo + (self.cfg.grid_bins - 1) * self.cfg.grid_step
                t_list, c_list = zip(
                    *[texture_candidates_for_row(r.reflections, grid_lo=self.cfg.grid_lo, grid_hi=grid_hi, wavelength=self.cfg.wavelength) for r in items]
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
        for v_id, prof in views:
            keys = view_seed_keys(seed, epoch, step, mids, v_id, device=self.dev)
            if prof == "nominal":
                u = torch.zeros((n, UNIFORM_CHANNELS), device=self.dev, dtype=torch.float32)
            elif self.is_cuda:
                assert self.noise is not None
                u = self.noise.uniform(keys, UNIFORM_CHANNELS)
            else:
                u = _cpu_uniform_from_keys(keys, UNIFORM_CHANNELS)

            draw_profile = "ood_texture" if prof == "ood_texture_lattice" else prof
            opt = gen3_draw(u, axis, num, draw_profile)
            chunks_out = []
            for sl, rid, cnt, ids, det_root, prefix in topology:
                p = PXCViews(**{k: val[sl] for k, val in vars(opt.sample).items()})
                refl = (
                    fast_batch_parameters(
                        hkl[rid],
                        d[rid],
                        mult[rid],
                        fsq[rid],
                        G[sl],
                        ids,
                        p,
                        wavelength=self.cfg.wavelength,
                        polarization=self.cfg.polarization,
                        azimuth=0.0,
                        U=opt.U[sl],
                        V=opt.V[sl],
                        W=opt.W[sl],
                        X=opt.X[sl],
                        Y=opt.Y[sl],
                        Z=opt.Z[sl],
                        metric_det_root=det_root,
                    )
                    .float()
                    .contiguous()
                )
                chunks_out.append(self._render_chunk(refl, cnt, cap, prefix))

            phys = torch.cat(chunks_out, dim=0)
            q_bg = (opt.background_coeff @ self.basis).float()
            # Exact Gen3 GSAS-II background formula: additive 1.0 baseline + scaled background ratio.
            y = phys + q_bg * (1.0 + (opt.background_add_ratio.float() * phys.amax(dim=1))[:, None])
            if opt.poisson is not None:
                if self.is_cuda:
                    assert self.noise is not None
                    y = self.noise.transform(keys, y, opt.poisson, opt.gaussian)
                else:
                    y = _cpu_noise_transform(keys, y, opt.poisson, opt.gaussian)
            spectra.append(standardize_0_100(y))

        values = torch.stack(spectra, dim=0)
        spreads = values.amax(dim=-1) - values.amin(dim=-1)
        if not bool((torch.isfinite(values).all() & (spreads > 0.0).all()).item()):
            bad = torch.nonzero(~torch.isfinite(values).all(dim=-1) | (spreads <= 0.0)).cpu().tolist()
            raise FloatingPointError(f"nonfinite/empty Gen4 spectrum at {[(views[i], mids[j]) for i, j in bad]}")

        lp_targets = base_lp.unsqueeze(0).expand(len(views), n, 6).contiguous()
        return Gen4Batch(
            views=values,
            labels_cs=labels_cs,
            labels_sg=labels_sg,
            lattice_targets=lp_targets,
        )

    def train_batch(
        self,
        rows: Sequence[Gen4Row],
        epoch: int,
        step: int,
        *,
        seed: int = 20261209,
        cpu_pack=None,
        nominal: torch.Tensor | None = None,
    ) -> Gen4Batch:
        """Render exact Gen3 3-view Train batch: View 0 = nominal (cached or live), Views 1-2 = train."""
        if any(r.split != "train" for r in rows):
            raise ValueError("only Train parents permitted in Gen4 training panel")
        if nominal is not None:
            q0 = nominal.to(self.dev, non_blocking=self.is_cuda)
            if q0.shape != (len(rows), self.cfg.grid_bins):
                raise ValueError(f"nominal cache shape mismatch: got {tuple(q0.shape)}")
            later = self.render_views(rows, [(1, "train"), (2, "train")], epoch, step, seed=seed, cpu_pack=cpu_pack)
            views3 = torch.cat((q0.unsqueeze(0), later.views), dim=0)
            lp3 = later.lattice_targets[:1].expand(3, len(rows), 6).contiguous()
            return Gen4Batch(
                views=views3,
                labels_cs=later.labels_cs,
                labels_sg=later.labels_sg,
                lattice_targets=lp3,
            )
        return self.render_views(
            rows,
            [(0, "nominal"), (1, "train"), (2, "train")],
            epoch,
            step,
            seed=seed,
            cpu_pack=cpu_pack,
        )

    def validation_batch(self, rows: Sequence[Gen4Row], profile: str, *, seed: int = 20260721) -> Gen4Batch:
        if profile not in ALL_VAL_PROFILES or any(r.split != "validation" for r in rows):
            raise ValueError("only known Gen3 Validation profiles and Validation parents permitted")
        return self.render_views(rows, [(1, profile), (2, profile)], 0, 0, seed=seed)
