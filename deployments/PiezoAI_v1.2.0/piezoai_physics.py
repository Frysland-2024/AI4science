"""Standalone pure-CPU deterministic physics tools for PiezoAI v2.0.0.

Includes:
1. Conditional Linear-Basis Pseudo-Voigt Profile Fit (LBPF) for simple perovskite
   tetragonal (P4mm) or cubic (Pm-3m) relative lattice geometry (a, c, c/a, z0, R_prof).
   - Method: Cu Ka1/Ka2 analytical pseudo-Voigt basis on active +-1.1 deg reflection
     windows with ridge-stabilized non-negative linear amplitudes, full-profile residual, bounded multi-start
     Nelder-Mead optimization anchored from Bragg {110}.
   - Strictly NOT iterative Le Bail extraction and NOT Rietveld refinement.
   - Uses blind physics-constrained multi-start (EXP-12 proved neural z_m initialization
     provides no accuracy or speed gain).
   - Conditional relative geometry reference only; no internal-standard absolute cell guarantee.
2. Observed reflection peak position & local FWHM extractor (pure SciPy/NumPy) for
   material-series comparison without inventing instrument resolution truth.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.ndimage import percentile_filter
from scipy.optimize import minimize
from scipy.signal import find_peaks, peak_widths

LAM_KA1 = 1.540598
LAM_KA2 = 1.544426

CUBIC_M2 = np.array([1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12], dtype=np.float64)
_TET_PAIRS_SET = set()
for _h in range(4):
    for _k in range(_h, 4):
        for _l in range(4):
            _m2 = _h * _h + _k * _k + _l * _l
            if 1 <= _m2 <= 12:
                _TET_PAIRS_SET.add((_h * _h + _k * _k, _l * _l))
TET_HK2_L2 = np.array(sorted(_TET_PAIRS_SET), dtype=np.float64)
TET_HK2 = TET_HK2_L2[:, 0]
TET_L2 = TET_HK2_L2[:, 1]

A_BOUNDS = (3.65, 4.45)
C_BOUNDS = (3.65, 4.75)
CA_BOUNDS = (1.0000, 1.2500)
Z0_BOUNDS = (-0.15, 0.15)
FWHM_BOUNDS = (0.06, 0.55)
ETA_BOUNDS = (0.05, 0.90)


def subtract_baseline(tt: np.ndarray, inten: np.ndarray) -> np.ndarray:
    """Robust rolling-quantile baseline removal + max normalization."""
    y = np.asarray(inten, dtype=np.float64)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    step = float(np.median(np.diff(tt))) if len(tt) > 2 else 0.02
    win = max(15, int(round(3.0 / max(step, 1e-4))))
    if win % 2 == 0:
        win += 1
    bg = percentile_filter(y, percentile=12, size=min(win, max(len(y) // 4, 15)))
    y_corr = np.maximum(y - bg, 0.0)
    mx = float(y_corr.max())
    return y_corr / mx if mx > 1e-12 else y_corr


def bragg_2theta_cubic(a: float, lam: float = LAM_KA1) -> np.ndarray:
    s = 0.5 * lam * np.sqrt(CUBIC_M2) / a
    ok = (s > 0.05) & (s < 0.995)
    out = np.full_like(s, np.nan)
    out[ok] = np.degrees(2.0 * np.arcsin(s[ok]))
    return out


def bragg_2theta_tet(a: float, c: float, lam: float = LAM_KA1) -> np.ndarray:
    inv_d = np.sqrt(TET_HK2 / (a * a) + TET_L2 / (c * c))
    s = 0.5 * lam * inv_d
    ok = (s > 0.05) & (s < 0.995)
    out = np.full_like(s, np.nan)
    out[ok] = np.degrees(2.0 * np.arcsin(s[ok]))
    return out


def estimate_a_pc_from_110(tt: np.ndarray, y_norm: np.ndarray, lam: float = LAM_KA1) -> tuple[float, float]:
    """Anchor pseudocubic cell scale a_pc from dominant perovskite {110} reflection (28..36.5 deg)."""
    m = (tt >= 28.0) & (tt <= 36.5)
    if not np.any(m):
        return 4.00, 31.6
    sub_tt = tt[m]
    sub_y = y_norm[m]
    step = float(np.median(np.diff(tt))) if len(tt) > 2 else 0.02
    pks, _ = find_peaks(sub_y, prominence=0.10, height=0.20, distance=max(2, int(0.15 / max(step, 1e-3))))
    if len(pks) > 0:
        best = pks[int(np.argmax(sub_y[pks]))]
        t110 = float(sub_tt[best])
    else:
        t110 = float(sub_tt[int(np.argmax(sub_y))])
    d110 = lam / (2.0 * math.sin(math.radians(t110 / 2.0)))
    a_pc = float(np.clip(d110 * math.sqrt(2.0), A_BOUNDS[0] + 0.02, A_BOUNDS[1] - 0.02))
    return a_pc, t110


def _pvoigt_basis(
    tt: np.ndarray,
    centers1: np.ndarray,
    centers2: np.ndarray,
    fwhm0: float,
    eta: float,
    ka2_ratio: float = 0.50,
) -> np.ndarray:
    th1 = np.radians(centers1 / 2.0)
    w = np.sqrt(fwhm0 * fwhm0 + (0.075 ** 2) * np.maximum(0.0, np.tan(th1) ** 2 - math.tan(math.radians(22.5)) ** 2))
    hg = w / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    hl = 0.5 * w
    d1 = tt[:, None] - centers1[None, :]
    b1 = (1.0 - eta) * np.exp(-0.5 * (d1 / hg[None, :]) ** 2) + eta / (1.0 + (d1 / hl[None, :]) ** 2)
    d2 = tt[:, None] - centers2[None, :]
    b2 = (1.0 - eta) * np.exp(-0.5 * (d2 / hg[None, :]) ** 2) + eta / (1.0 + (d2 / hl[None, :]) ** 2)
    return b1 + ka2_ratio * b2


def lbpf_evaluate(
    tt: np.ndarray,
    y_norm: np.ndarray,
    system: str,
    a: float,
    c: float,
    z0: float,
    fwhm0: float,
    eta: float,
    lam1: float = LAM_KA1,
    lam2: float = LAM_KA2,
    ka2_ratio: float = 0.50,
    return_details: bool = False,
) -> float | dict[str, Any]:
    tt_min, tt_max = float(tt[0]), float(tt[-1])
    if system == "cubic":
        t1 = bragg_2theta_cubic(a, lam1) + z0
        t2 = bragg_2theta_cubic(a, lam2) + z0
    else:
        t1 = bragg_2theta_tet(a, c, lam1) + z0
        t2 = bragg_2theta_tet(a, c, lam2) + z0

    ok = np.isfinite(t1) & np.isfinite(t2) & (t1 >= tt_min + 0.5) & (t1 <= tt_max - 0.5)
    t1, t2 = t1[ok], t2[ok]
    if len(t1) < 2:
        return 1e6 if not return_details else {"loss": 1e6, "r_prof": 1.0, "r_200": float("nan"), "n_pts": 0, "n_peaks": 0}

    dist = np.min(np.abs(tt[:, None] - t1[None, :]), axis=1)
    active = dist <= 1.1
    n_pts = int(np.sum(active))
    if n_pts < 20:
        return 1e6 if not return_details else {"loss": 1e6, "r_prof": 1.0, "r_200": float("nan"), "n_pts": n_pts, "n_peaks": int(len(t1))}

    tt_a = tt[active]
    y_a = y_norm[active]
    B = _pvoigt_basis(tt_a, t1, t2, fwhm0, eta, ka2_ratio=ka2_ratio)
    BtB = B.T @ B + 1e-4 * np.eye(B.shape[1])
    coef = np.maximum(np.linalg.solve(BtB, B.T @ y_a), 0.0)
    pos = coef > 1e-6
    if np.any(pos) and not np.all(pos):
        Bp = B[:, pos]
        cp = np.maximum(np.linalg.solve(Bp.T @ Bp + 1e-4 * np.eye(Bp.shape[1]), Bp.T @ y_a), 0.0)
        coef = np.zeros_like(coef)
        coef[pos] = cp

    y_hat = B @ coef
    res = y_a - y_hat
    # Treat unmodelled points as zero calculated intensity. Candidate-dependent
    # windows must not hide observed peaks or reward fits into empty regions.
    rss = float(np.dot(res, res) + np.dot(y_norm[~active], y_norm[~active]))
    total_energy = float(np.dot(y_norm, y_norm))
    r_prof = math.sqrt(rss / max(total_energy, 1e-9))
    loss = r_prof + 0.02 * (z0 ** 2)
    if not return_details:
        return loss

    a_pc_approx = (a * a * (a if system == "cubic" else c)) ** (1.0 / 3.0)
    s200 = lam1 / a_pc_approx
    r_200 = float("nan")
    if 0.05 < s200 < 0.99:
        t200 = math.degrees(2.0 * math.asin(s200)) + z0
        m200 = np.abs(tt_a - t200) <= 1.3
        if int(np.sum(m200)) >= 10:
            e200 = float(np.dot(y_a[m200], y_a[m200]))
            if e200 > 1e-8:
                r_200 = math.sqrt(float(np.dot(res[m200], res[m200])) / e200)

    return {
        "loss": float(loss),
        "r_prof": float(r_prof),
        "r_200": None if not math.isfinite(r_200) else round(float(r_200), 4),
        "n_pts": n_pts,
        "n_peaks": int(len(t1)),  # theoretical candidate reflections, not observed matches
        "active_energy_fraction": float(np.dot(y_a, y_a) / max(total_energy, 1e-9)),
    }


def _run_lbpf_local(
    tt: np.ndarray,
    y_norm: np.ndarray,
    system: str,
    a_init: float,
    c_init: float | None = None,
    z0_init: float = 0.0,
    fwhm_init: float = 0.16,
    eta_init: float = 0.35,
    lam1: float = LAM_KA1,
    lam2: float = LAM_KA2,
    maxiter: int = 400,
) -> dict[str, Any]:
    a0 = float(np.clip(a_init, A_BOUNDS[0] + 0.005, A_BOUNDS[1] - 0.005))
    z0 = float(np.clip(z0_init, Z0_BOUNDS[0] + 0.005, Z0_BOUNDS[1] - 0.005))
    w0 = float(np.clip(fwhm_init, FWHM_BOUNDS[0] + 0.01, FWHM_BOUNDS[1] - 0.01))
    e0 = float(np.clip(eta_init, ETA_BOUNDS[0] + 0.02, ETA_BOUNDS[1] - 0.02))

    if system == "cubic":
        def obj(p):
            a_v, z_v, w_v, e_v = p
            if not (A_BOUNDS[0] <= a_v <= A_BOUNDS[1] and Z0_BOUNDS[0] <= z_v <= Z0_BOUNDS[1]
                    and FWHM_BOUNDS[0] <= w_v <= FWHM_BOUNDS[1] and ETA_BOUNDS[0] <= e_v <= ETA_BOUNDS[1]):
                return 10.0
            return lbpf_evaluate(tt, y_norm, "cubic", a_v, a_v, z_v, w_v, e_v, lam1, lam2)

        x0 = np.array([a0, z0, w0, e0], dtype=np.float64)
        init_simplex = np.vstack([
            x0,
            x0 + [0.012, 0.0, 0.0, 0.0],
            x0 + [0.0, 0.025, 0.0, 0.0],
            x0 + [0.0, 0.0, 0.05, 0.0],
            x0 + [0.0, 0.0, 0.0, 0.15],
        ])
        res = minimize(obj, x0, method="Nelder-Mead",
                       options={"initial_simplex": init_simplex, "maxiter": maxiter, "xatol": 2e-4, "fatol": 2e-5})
        a_f, z_f, w_f, e_f = [float(v) for v in res.x]
        c_f = a_f
    else:
        c0 = float(np.clip(c_init if c_init is not None else a0 * 1.01, a0, C_BOUNDS[1] - 0.005))
        ca0 = float(np.clip(c0 / a0, CA_BOUNDS[0], CA_BOUNDS[1]))

        def obj(p):
            a_v, ca_v, z_v, w_v, e_v = p
            c_v = a_v * ca_v
            if not (A_BOUNDS[0] <= a_v <= A_BOUNDS[1] and CA_BOUNDS[0] <= ca_v <= CA_BOUNDS[1]
                    and C_BOUNDS[0] <= c_v <= C_BOUNDS[1] and Z0_BOUNDS[0] <= z_v <= Z0_BOUNDS[1]
                    and FWHM_BOUNDS[0] <= w_v <= FWHM_BOUNDS[1] and ETA_BOUNDS[0] <= e_v <= ETA_BOUNDS[1]):
                return 10.0
            return lbpf_evaluate(tt, y_norm, "tetragonal", a_v, c_v, z_v, w_v, e_v, lam1, lam2)

        x0 = np.array([a0, ca0, z0, w0, e0], dtype=np.float64)
        init_simplex = np.vstack([
            x0,
            x0 + [0.010, 0.0, 0.0, 0.0, 0.0],
            x0 + [0.0, 0.008, 0.0, 0.0, 0.0],
            x0 + [0.0, 0.0, 0.025, 0.0, 0.0],
            x0 + [0.0, 0.0, 0.0, 0.05, 0.0],
            x0 + [0.0, 0.0, 0.0, 0.0, 0.15],
        ])
        res = minimize(obj, x0, method="Nelder-Mead",
                       options={"initial_simplex": init_simplex, "maxiter": maxiter, "xatol": 2e-4, "fatol": 2e-5})
        a_f, ca_f, z_f, w_f, e_f = [float(v) for v in res.x]
        c_f = a_f * ca_f

    det = lbpf_evaluate(tt, y_norm, system, a_f, c_f, z_f, w_f, e_f, lam1, lam2, return_details=True)
    return {
        "a_angstrom": round(a_f, 4),
        "c_angstrom": round(c_f, 4),
        "c_over_a": round(c_f / a_f, 4),
        "z0_deg": round(z_f, 4),
        "fwhm0_deg": round(w_f, 4),
        "eta": round(e_f, 3),
        "optimizer_converged": bool(res.success),
        **det,
    }


def solve_conditional_lbpf(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    *,
    system: str = "tetragonal",
    lam1: float = LAM_KA1,
    lam2: float = LAM_KA2,
) -> dict[str, Any]:
    """Run blind physics-constrained multi-start LBPF for conditional tetragonal or cubic geometry."""
    sys_norm = system.strip().lower()
    if sys_norm not in ("tetragonal", "cubic"):
        raise ValueError(f"Conditional LBPF supports only 'tetragonal' or 'cubic', got {system!r}")

    t0 = time.perf_counter()
    tt = np.asarray(two_theta, dtype=np.float64)
    y = np.asarray(intensity, dtype=np.float64)
    if tt.ndim != 1 or y.ndim != 1 or tt.shape != y.shape or tt.size < 100:
        raise ValueError("Conditional fit requires at least 100 paired 2theta/count points.")
    if not np.all(np.isfinite(tt)) or not np.all(np.isfinite(y)) or not np.all(np.diff(tt) > 0):
        raise ValueError("Conditional fit requires finite, strictly increasing 2theta and intensity.")
    if tt[0] > 28.0 or tt[-1] < 46.5 or tt[-1] - tt[0] < 35.0:
        raise ValueError("Conditional fit requires a broad scan (>=35 degrees) covering the approximate Cu Ka {110} and {200} windows.")
    y_norm = subtract_baseline(tt, y)
    if float(y_norm.max()) <= 1e-12:
        raise ValueError("Conditional fit refused: no signal above baseline.")
    step = float(np.median(np.diff(tt)))
    peaks, _ = find_peaks(y_norm, prominence=0.10, height=0.10,
                          distance=max(2, int(round(0.20 / max(step, 1e-4)))))
    if len(peaks) < 4 or float(np.ptp(tt[peaks])) < 20.0:
        raise ValueError("Conditional fit refused: fewer than four distinct prominent peaks across 20 degrees.")
    anchor = peaks[(tt[peaks] >= 28.0) & (tt[peaks] <= 36.5) & (y_norm[peaks] >= 0.20)]
    if not len(anchor):
        raise ValueError("Conditional fit refused: no strong observed peak in approximate Cu Ka {110} window.")
    a_pc, t110 = estimate_a_pc_from_110(tt, y_norm, lam1)

    if sys_norm == "cubic":
        starts = [(a_pc - 0.015, a_pc - 0.015), (a_pc, a_pc), (a_pc + 0.015, a_pc + 0.015)]
        runs = [_run_lbpf_local(tt, y_norm, "cubic", a0, a0, 0.0, lam1=lam1, lam2=lam2) for a0, _ in starts]
    else:
        ca_grid = [1.000, 1.006, 1.018, 1.045, 1.110]
        runs = []
        for ca0 in ca_grid:
            a0 = a_pc * (ca0 ** (-1.0 / 3.0))
            c0 = a0 * ca0
            runs.append(_run_lbpf_local(tt, y_norm, "tetragonal", a0, c0, 0.0, lam1=lam1, lam2=lam2))

    # Withhold numerical geometry if no run converges and meets the
    # conservative engineering screen (not a calibrated goodness-of-fit test).
    runs_sorted = sorted(
        (r for r in runs if r["optimizer_converged"] and math.isfinite(r["r_prof"])
         and r["r_prof"] <= 0.65 and r.get("active_energy_fraction", 0.0) >= 0.70),
        key=lambda d: d["loss"]
    )
    if not runs_sorted:
        raise ValueError("Conditional fit refused: no converged solution with adequate full-profile residual and observed signal coverage.")
    best = dict(runs_sorted[0])
    near_best = [r for r in runs_sorted if r["loss"] <= best["loss"] * 1.15 + 0.005]
    best["system"] = sys_norm
    best["a_pc_110_angstrom"] = round(float(a_pc), 4)
    best["t110_deg"] = round(float(t110), 3)
    best["ms_a_spread"] = round(float(max(r["a_angstrom"] for r in near_best) - min(r["a_angstrom"] for r in near_best)), 4)
    best["ms_ca_spread"] = round(float(max(r["c_over_a"] for r in near_best) - min(r["c_over_a"] for r in near_best)), 4)
    best["time_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    best["method"] = "Cu Ka1/Ka2 Linear-Basis Pseudo-Voigt Profile Fit (LBPF, blind multi-start)"
    best["observed_prominent_peaks"] = int(len(peaks))
    best["scope_note"] = (
        "Assumes unstripped Cu Ka1/Ka2 (ratio 0.5), simple cubic or tetragonal "
        "perovskite with c/a >= 1. Conditional geometry only, not symmetry proof, "
        "Rietveld/Le Bail, or calibrated absolute lattice measurement. "
        "R_prof uses full baseline-subtracted profile; quality screen is heuristic, not calibrated. "
        "Multi-start spreads are not uncertainty intervals."
    )
    return best


def extract_observed_peaks_summary(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    *,
    max_peaks: int = 8,
    min_prominence: float = 0.05,
) -> list[dict[str, float]]:
    """Extract observed top peaks and baseline-corrected half-prominence widths (deg)."""
    tt = np.asarray(two_theta, dtype=np.float64)
    raw = np.asarray(intensity, dtype=np.float64)
    if tt.ndim != 1 or raw.ndim != 1 or tt.shape != raw.shape or len(tt) < 20:
        return []
    if not np.all(np.isfinite(tt)) or not np.all(np.isfinite(raw)) or not np.all(np.diff(tt) > 0):
        return []
    y = subtract_baseline(tt, raw)
    if float(y.max()) <= 0.0:
        return []
    step = float(np.median(np.diff(tt)))
    min_dist = max(2, int(round(0.12 / max(step, 1e-4))))
    pks, props = find_peaks(y, prominence=min_prominence, height=0.05, distance=min_dist)
    if len(pks) == 0:
        return []
    _, _, left_ips, right_ips = peak_widths(y, pks, rel_height=0.5)
    sample_index = np.arange(len(tt), dtype=float)
    widths_deg = np.interp(right_ips, sample_index, tt) - np.interp(left_ips, sample_index, tt)
    order = np.argsort(y[pks])[::-1][:max_peaks]
    out: list[dict[str, float]] = []
    for idx in order:
        p = int(pks[idx])
        t_deg = float(tt[p])
        d_ang = LAM_KA1 / (2.0 * math.sin(math.radians(t_deg / 2.0))) if 1.0 < t_deg < 175.0 else float("nan")
        out.append({
            "two_theta_deg": round(t_deg, 3),
            "rel_intensity": round(float(y[p]), 4),
            "apparent_fwhm_deg": round(float(widths_deg[idx]), 3),
            "d_spacing_ka1_angstrom": round(d_ang, 4) if math.isfinite(d_ang) else 0.0,
        })
    out.sort(key=lambda r: r["two_theta_deg"])
    return out
