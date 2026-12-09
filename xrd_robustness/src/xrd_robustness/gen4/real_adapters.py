"""Deterministic 0.01-degree (7,000-bin) real-domain input adapters for Gen4.

Preserves exact native 0.01 deg resolution for InformedXRD (RRUFF-473, RRUFF-325,
opXRD-98), raw RRUFF-734 XY profiles, and CNRS-461 raw spectra without extrapolation
or artificial peak insertion. Never opens held-out datasets automatically; only exposes
pure array-adaptation helpers for post-freeze scoring.
"""
from __future__ import annotations

import math
import numpy as np

from .physics import GRID_BINS, GRID_LO, GRID_STEP, WAVE_CU_MEAN


def gen4_target_grid(
    *,
    grid_lo: float = GRID_LO,
    grid_step: float = GRID_STEP,
    grid_bins: int = GRID_BINS,
) -> np.ndarray:
    """Return float64 target 2-theta axis [10.00, 10.01, ..., 79.99]."""
    return np.arange(grid_bins, dtype=np.float64) * float(grid_step) + float(grid_lo)


def adapt_spectrum_to_gen4_grid(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    *,
    source_wavelength: float = WAVE_CU_MEAN,
    target_wavelength: float = WAVE_CU_MEAN,
    grid_lo: float = GRID_LO,
    grid_step: float = GRID_STEP,
    grid_bins: int = GRID_BINS,
    floor_at_zero: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Bragg-convert and linearly interpolate one raw spectrum onto Gen4's 0.01 deg grid.

    Points outside the measured support [mapped_min, mapped_max] are explicitly marked
    False in the returned observation mask and filled with 0.0 (zero extrapolation).
    Observed points are min-max scaled to [0, 100].
    """
    x = np.asarray(two_theta, dtype=np.float64)
    y = np.asarray(intensity, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 2:
        raise ValueError("expected 1D matching two_theta and intensity arrays of length >= 2")
    if not (np.isfinite(x).all() and np.isfinite(y).all() and (np.diff(x) > 0).all()):
        raise ValueError("nonfinite or non-increasing two_theta/intensity input")

    if abs(float(source_wavelength) - float(target_wavelength)) > 1e-7:
        arg = np.sin(np.deg2rad(x / 2.0)) * float(target_wavelength) / float(source_wavelength)
        valid = (arg >= 0.0) & (arg <= 1.0)
        if valid.sum() < 2:
            raise ValueError("Bragg wavelength conversion produced fewer than 2 valid points")
        x = np.rad2deg(2.0 * np.arcsin(arg[valid]))
        y = y[valid]

    target = gen4_target_grid(grid_lo=grid_lo, grid_step=grid_step, grid_bins=grid_bins)
    obs = (target >= x[0] - 1e-9) & (target <= x[-1] + 1e-9)
    if not obs.any():
        raise ValueError("spectrum has zero overlap with Gen4 target window")

    interp = np.zeros(grid_bins, dtype=np.float64)
    interp[obs] = np.interp(target[obs], x, y)
    if floor_at_zero:
        interp[obs] = np.maximum(interp[obs], 0.0)

    lo = float(interp[obs].min())
    hi = float(interp[obs].max())
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError("degenerate or flat observed spectrum")

    out = np.zeros(grid_bins, dtype=np.float32)
    out[obs] = (100.0 * (interp[obs] - lo) / (hi - lo)).astype(np.float32)
    return out, obs
