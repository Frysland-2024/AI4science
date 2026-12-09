"""Gen4 Cu K-alpha physical profile and real-domain perturbation laws (P0 + P2).

Addresses the two physical simulator gaps diagnosed against OpenAlphaDiffract on RRUFF-734
and extends real-domain robustness for CNRS-461 / opXRD-98:

P0 (Cu target physics & input resolution):
  1. Stochastic Cu K-alpha1 / K-alpha2 doublet rendering (1.540598 A + 1.544426 A,
     ratio ~0.42-0.55) mixed with monochromatic Cu K-alpha (1.54184 A) so high-angle
     doublet splitting is not confused with cubic->tetragonal symmetry lowering.
  2. Sharp-to-broad instrument + sample FWHM support extending down to ~0.02 deg Cu
     (covering sharp RRUFF minerals with median 0.066 deg / q25 0.043 deg as well as
     broad CNRS lab scans up to ~0.35 deg), paired with native 0.01 deg (7,000-bin)
     10.00-79.99 deg grid matching InformedXRD and RRUFF raw spacing.
  3. Non-static anchor view (view 0) with clean/low-noise mild physical jitter so the
     network cannot memorize fixed training bitmaps across epochs.

P2 (real-domain physical perturbations during training):
  - Native GSAS-II GPU-verified crystallographic March-Dollase preferred orientation
    (strictly more physical than Bin Cao's independent per-peak Gaussian jitter).
  - Native GSAS-II zero-shift (magnitude calibrated alongside Bin Cao's +-0.1-0.25 deg)
    and exact symmetry-preserving isotropic d-spacing scaling (+-1.5%, bridging MP PBE
    DFT ~1% lattice-constant bias and solid-solution shifts).
  - Degree-6 nonnegative Chebyshev polynomial background (matching Bin Cao's
    background_order=6 and background_ratio<=0.05) + dual-regime Poisson/Gaussian noise.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from xrd_robustness.gen3.batch_geometry import PXCViews
from xrd_robustness.gen3.cu_candidate_profiles import (
    ANCHOR_FWHM,
    BASE_AX,
    BASE_EQ,
    BASE_SIZE,
    POL,
    SHL,
    U as U0,
    V as V0,
    W as W0,
    X as X0,
    Y as Y0,
    Z as Z0,
)

# Canonical six OOD stress profiles (same names as V11/Gen3) plus sharp-doublet Val diagnostic.
PROFILES = (
    "ood_shift_negative",
    "ood_shift_positive",
    "ood_broadening",
    "ood_noise",
    "ood_background",
    "ood_texture",
)
DIAGNOSTIC_PROFILES = ("ood_sharp_doublet",)
ALL_VAL_PROFILES = PROFILES + DIAGNOSTIC_PROFILES

# Physical Cu wavelengths (Angstroms)
WAVE_CU_MEAN = 1.54184
WAVE_CU_KA1 = 1.540598
WAVE_CU_KA2 = 1.544426

# Native 0.01-degree Cu K-alpha grid matching InformedXRD RRUFF-473/325, opXRD-98 & RRUFF-734.
GRID_LO = 10.0
GRID_STEP = 0.01
GRID_BINS = 7000  # 10.00 .. 79.99 deg

# Degree-6 Chebyshev background (T_0 .. T_6 -> 7 basis functions), matching Bin Cao background_order=6.
BG_ORDER = 6
BG_COEFFS = BG_ORDER + 1
UNIFORM_CHANNELS = 32


@dataclass(frozen=True)
class Gen4PhysicsConfig:
    """Immutable hyperparameter specification for Gen4 P0 + P2 training physics."""

    grid_lo: float = GRID_LO
    grid_step: float = GRID_STEP
    grid_bins: int = GRID_BINS

    # P0: Cu Ka1/Ka2 doublet mixing
    train_doublet_prob: float = 0.65
    anchor_doublet_prob: float = 0.50
    ka2_ratio_min: float = 0.42
    ka2_ratio_max: float = 0.55

    # P0: Sharp-to-broad instrument & sample broadening
    train_hg_range: tuple[float, float] = (0.20, 1.55)
    train_hl_range: tuple[float, float] = (0.10, 1.55)
    train_size_range: tuple[float, float] = (0.10, 2.50)
    train_strain_range: tuple[float, float] = (150.0, 10000.0)

    anchor_hg_range: tuple[float, float] = (0.28, 0.95)
    anchor_hl_range: tuple[float, float] = (0.15, 0.95)
    anchor_size_range: tuple[float, float] = (0.40, 2.00)
    anchor_strain_range: tuple[float, float] = (200.0, 3000.0)

    # P2: Real-domain perturbations during training
    train_zero_shift_prob: float = 0.65
    train_zero_shift_max_deg: float = 0.25
    anchor_zero_shift_max_deg: float = 0.05

    train_d_scale_prob: float = 0.70
    train_d_scale_max_rel: float = 0.015  # +-1.5% isotropic lattice scaling
    anchor_d_scale_max_rel: float = 0.005  # +-0.5% mild jitter on anchor

    train_texture_prob: float = 0.55
    train_md_range: tuple[float, float] = (0.65, 1.35)  # platy (<1) and needle (>1) March-Dollase

    train_bg_prob: float = 0.55
    train_bg_ratio_range: tuple[float, float] = (0.005, 0.05)  # Bin Cao background_ratio <= 0.05
    train_bg_variation_range: tuple[float, float] = (0.15, 0.75)

    # Dual-regime Poisson + Gaussian noise (AlphaDiffract noisy regime + high-SNR lab regime)
    train_alpha_noise_prob: float = 0.50
    alpha_poisson_range: tuple[float, float] = (1.0, 100.0)
    alpha_gaussian_range: tuple[float, float] = (0.001, 0.08)
    lab_poisson_range: tuple[float, float] = (100.0, 40000.0)
    lab_gaussian_range: tuple[float, float] = (0.0, 0.015)

    anchor_poisson_range: tuple[float, float] = (1000.0, 40000.0)
    anchor_gaussian_range: tuple[float, float] = (0.0, 0.004)


DEFAULT_PHYSICS = Gen4PhysicsConfig()


@dataclass(frozen=True)
class Gen4Draw:
    """Resolved per-parent physical parameters for one rendered view."""

    sample: PXCViews
    U: torch.Tensor
    V: torch.Tensor
    W: torch.Tensor
    X: torch.Tensor
    Y: torch.Tensor
    Z: torch.Tensor
    d_scale: torch.Tensor
    use_doublet: torch.Tensor  # bool [B]
    ka2_weight: torch.Tensor  # float64 [B] (0 when monochromatic)
    poisson: torch.Tensor | None  # float32 [B] or None
    gaussian: torch.Tensor | None  # float32 [B] or None
    background_add_ratio: torch.Tensor  # float64 [B]
    background_coeff: torch.Tensor  # float64 [B, BG_COEFFS]


def make_two_theta_grid(
    *,
    grid_lo: float = GRID_LO,
    grid_step: float = GRID_STEP,
    grid_bins: int = GRID_BINS,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Return the exact uniform 2-theta axis [grid_lo + i * grid_step]."""
    return torch.arange(grid_bins, device=device, dtype=dtype) * float(grid_step) + float(grid_lo)


def chebyshev_basis(
    grid: torch.Tensor,
    *,
    order: int = BG_ORDER,
    anchor_lo: float = 0.02,
    anchor_hi: float = 130.0,
) -> torch.Tensor:
    """Compute Chebyshev polynomials T_0 .. T_order on grid anchored over [anchor_lo, anchor_hi]."""
    a = 2.0 * (grid - anchor_lo) / (anchor_hi - anchor_lo) - 1.0
    polys = [torch.ones_like(a)]
    if order >= 1:
        polys.append(a)
    for _ in range(2, order + 1):
        polys.append(2.0 * a * polys[-1] - polys[-2])
    return torch.stack(polys, dim=0)


def _log_uniform(u: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return torch.exp(math.log(lo) + u * math.log(hi / lo))


def _signed_bg_coeffs(
    raw_u: torch.Tensor,
    variation: torch.Tensor,
    const_one: torch.Tensor,
) -> torch.Tensor:
    """Map uniform draws [B, BG_ORDER] to strictly nonnegative Chebyshev coefficients [B, BG_COEFFS].

    Because |T_k(x)| <= 1 on [-1, 1], normalizing sum_{k>=1} |c_k| = variation <= 1 guarantees
    c_0 + sum_{k>=1} c_k T_k(x) >= 1 - variation >= 0 everywhere on the full guard interval.
    """
    signed = (raw_u - 0.5) * 2.0
    norm = signed.abs().sum(dim=1, keepdim=True).clamp_min(1e-15)
    higher = variation.unsqueeze(1) * signed / norm
    return torch.cat([const_one.unsqueeze(1), higher], dim=1)


def draw_gen4_views(
    uniform: torch.Tensor,
    texture_candidates: torch.Tensor,
    texture_counts: torch.Tensor,
    profile: str,
    cfg: Gen4PhysicsConfig = DEFAULT_PHYSICS,
) -> Gen4Draw:
    """Map deterministic [B, 32] Philox uniform draws to Gen4 physical view parameters.

    Channel layout (32 independent Philox streams per parent/view):
      0:  h_g (Gaussian instrument width scale)
      1:  h_l (Lorentzian instrument width scale)
      2:  crystallite size (um)
      3:  equatorial microstrain
      4:  doublet switch
      5:  ka2 intensity ratio
      6:  zero-shift switch
      7:  zero-shift magnitude / OOD shift draw
      8:  d_scale switch / OOD broadening draw
      9:  d_scale magnitude / OOD background ratio
      10: texture switch / OOD background variation
      11: texture axis index / OOD texture background switch
      12: texture MD r / OOD texture shift switch
      13: background switch
      14: background add ratio
      15: background variation
      16: noise regime switch
      17: Poisson lambda draw
      18: Gaussian sigma draw
      19..24: 6 Chebyshev background mode signs/weights (BG_ORDER=6)
      25..31: reserved
    """
    if (
        uniform.ndim != 2
        or uniform.shape[1] != UNIFORM_CHANNELS
        or texture_candidates.shape != (len(uniform), 16, 3)
        or texture_counts.shape != (len(uniform),)
    ):
        raise ValueError("invalid Gen4 keyed parameter field buffers")

    r = uniform.to(torch.float64).T
    zero = torch.zeros_like(r[0])
    one = zero + 1.0
    const = lambda val: zero + float(val)

    size, eqa, ax = const(BASE_SIZE), const(BASE_EQ), const(BASE_AX)
    u, v, w, x, y, z = const(U0), const(V0), const(W0), const(X0), const(Y0), const(Z0)
    zero_shift = zero
    md = one
    d_scale = one
    use_doublet = torch.zeros(len(uniform), dtype=torch.bool, device=uniform.device)
    ka2_weight = zero
    ratio = zero
    bg = torch.cat([one.unsqueeze(1), torch.zeros((len(uniform), BG_ORDER), dtype=torch.float64, device=uniform.device)], dim=1)
    axis = torch.stack([zero, zero, one], dim=1)
    lam: torch.Tensor | None = None
    sig: torch.Tensor | None = None

    if profile == "train":
        hg = _log_uniform(r[0], *cfg.train_hg_range)
        hl = _log_uniform(r[1], *cfg.train_hl_range)
        u, v, w = u * hg * hg, v * hg * hg, w * hg * hg
        x, y = x * hl, y * hl
        size = _log_uniform(r[2], *cfg.train_size_range)
        eqa = _log_uniform(r[3], *cfg.train_strain_range)

        use_doublet = r[4] < cfg.train_doublet_prob
        ka2_val = cfg.ka2_ratio_min + (cfg.ka2_ratio_max - cfg.ka2_ratio_min) * r[5]
        ka2_weight = torch.where(use_doublet, ka2_val, zero)

        zero_shift = torch.where(
            r[6] < cfg.train_zero_shift_prob,
            (2.0 * r[7] - 1.0) * cfg.train_zero_shift_max_deg,
            zero,
        )
        d_scale = torch.where(
            r[8] < cfg.train_d_scale_prob,
            1.0 + (2.0 * r[9] - 1.0) * cfg.train_d_scale_max_rel,
            one,
        )

        # Crystallographic March-Dollase texture on low-index visible plane
        tex_on = r[10] < cfg.train_texture_prob
        q = torch.minimum((r[11] * texture_counts.to(torch.float64)).long(), texture_counts - 1)
        ix = torch.arange(len(q), device=q.device)
        axis = torch.where(tex_on.unsqueeze(1), texture_candidates[ix, q].to(torch.float64), axis)
        md = torch.where(tex_on, _log_uniform(r[12], *cfg.train_md_range), one)

        # Degree-6 Chebyshev background (Bin Cao order=6, ratio<=0.05)
        bg_on = r[13] < cfg.train_bg_prob
        bg_lo, bg_hi = cfg.train_bg_ratio_range
        var_lo, var_hi = cfg.train_bg_variation_range
        ratio = torch.where(bg_on, bg_lo + (bg_hi - bg_lo) * r[14], zero)
        variation = torch.where(bg_on, var_lo + (var_hi - var_lo) * r[15], zero)
        bg = _signed_bg_coeffs(r[19 : 19 + BG_ORDER].T, variation, one)

        # Dual-regime Poisson + Gaussian noise
        alpha_reg = r[16] < cfg.train_alpha_noise_prob
        a_lam = cfg.alpha_poisson_range[0] + (cfg.alpha_poisson_range[1] - cfg.alpha_poisson_range[0]) * r[17]
        a_sig = cfg.alpha_gaussian_range[0] + (cfg.alpha_gaussian_range[1] - cfg.alpha_gaussian_range[0]) * r[18]
        l_lam = _log_uniform(r[17], *cfg.lab_poisson_range)
        l_sig = cfg.lab_gaussian_range[0] + (cfg.lab_gaussian_range[1] - cfg.lab_gaussian_range[0]) * r[18]
        lam = torch.where(alpha_reg, a_lam, l_lam)
        sig = torch.where(alpha_reg, a_sig, l_sig)

    elif profile == "anchor":
        # Non-static clean physical anchor: breaks fixed-bitmap memorization while remaining
        # cleaner (no background/texture, very low noise) than the two perturbed views.
        hg = _log_uniform(r[0], *cfg.anchor_hg_range)
        hl = _log_uniform(r[1], *cfg.anchor_hl_range)
        u, v, w = u * hg * hg, v * hg * hg, w * hg * hg
        x, y = x * hl, y * hl
        size = _log_uniform(r[2], *cfg.anchor_size_range)
        eqa = _log_uniform(r[3], *cfg.anchor_strain_range)

        use_doublet = r[4] < cfg.anchor_doublet_prob
        ka2_val = cfg.ka2_ratio_min + (cfg.ka2_ratio_max - cfg.ka2_ratio_min) * r[5]
        ka2_weight = torch.where(use_doublet, ka2_val, zero)

        zero_shift = (2.0 * r[7] - 1.0) * cfg.anchor_zero_shift_max_deg
        d_scale = 1.0 + (2.0 * r[9] - 1.0) * cfg.anchor_d_scale_max_rel

        lam = _log_uniform(r[17], *cfg.anchor_poisson_range)
        sig = cfg.anchor_gaussian_range[0] + (cfg.anchor_gaussian_range[1] - cfg.anchor_gaussian_range[0]) * r[18]

    elif profile == "nominal":
        pass

    elif profile == "ood_sharp_doublet":
        # Synthetic Validation diagnostic targeting sharp RRUFF-like Cu Ka1/Ka2 spectra
        # (FWHM ~0.040-0.068 deg at 40 deg, resolved doublet, mild shift/d-scale, clean SNR).
        hg = _log_uniform(r[0], 0.25, 0.45)
        hl = _log_uniform(r[1], 0.15, 0.35)
        u, v, w = u * hg * hg, v * hg * hg, w * hg * hg
        x, y = x * hl, y * hl
        size = _log_uniform(r[2], 0.80, 2.50)
        eqa = _log_uniform(r[3], 150.0, 1200.0)
        use_doublet = torch.ones(len(uniform), dtype=torch.bool, device=uniform.device)
        ka2_weight = const(0.50)
        zero_shift = (2.0 * r[7] - 1.0) * 0.10
        d_scale = 1.0 + (2.0 * r[9] - 1.0) * 0.01
        lam = _log_uniform(r[17], 2000.0, 40000.0)
        sig = const(0.002) * r[18]

    elif profile in PROFILES:
        # Preserve canonical six OOD stress definitions for comparable synthetic Validation
        if profile.startswith("ood_shift_"):
            zero_shift = (0.2 + 0.3 * r[7]) * (1.0 if profile.endswith("positive") else -1.0)
        if profile in ("ood_broadening", "ood_texture"):
            h = (0.20 + 0.15 * r[8] if profile == "ood_broadening" else 0.08 + 0.12 * r[8]) / ANCHOR_FWHM
            u, v, w = u * h * h, v * h * h, w * h * h
            x, y, z = x * h, y * h, z * h
            size, eqa, ax = size / h, eqa * h, ax * h
        if profile == "ood_noise":
            lam = torch.exp(math.log(100.0) + r[17] * math.log(25.0))
            sig = 5.0 * r[18] / lam
        elif profile == "ood_texture":
            lam = torch.exp(math.log(2500.0) + r[17] * math.log(16.0))
            sig = 2.0 * r[18] / lam
        else:
            lam = const(40000.0)
            sig = zero
        if profile in ("ood_background", "ood_texture"):
            if profile == "ood_background":
                ratio = 0.02 + 0.03 * r[9]
                variation = 0.35 + 0.55 * r[10]
            else:
                ratio = torch.where(r[11] <= 0.5, 0.02 * r[9], zero)
                variation = 0.15 + 0.30 * r[10]
                zero_shift = torch.where(r[12] <= 0.5, 0.4 * r[7] - 0.2, zero)
            bg = _signed_bg_coeffs(r[19 : 19 + BG_ORDER].T, variation, one)
        if profile == "ood_texture":
            md = 0.5 + 0.3 * r[12]
            q = torch.minimum((r[11] * texture_counts.to(torch.float64)).long(), texture_counts - 1)
            ix = torch.arange(len(q), device=q.device)
            axis = texture_candidates[ix, q].to(torch.float64)
    else:
        raise ValueError(f"unknown or held-out Gen4 profile: {profile!r}")

    return Gen4Draw(
        sample=PXCViews(size, eqa, ax, zero_shift, zero, zero, one, zero, md, axis),
        U=u,
        V=v,
        W=w,
        X=x,
        Y=y,
        Z=z,
        d_scale=d_scale,
        use_doublet=use_doublet,
        ka2_weight=ka2_weight,
        poisson=None if lam is None else lam.float(),
        gaussian=None if sig is None else sig.float(),
        background_add_ratio=ratio,
        background_coeff=bg,
    )
