"""Physical PXRD coordinate conversion and constant endpoint padding.
No label/model inputs. No invented peaks or Cu intensity correction.
"""
import numpy as np

CU = 1.541838
MO = 0.71073
GRID = np.round(10.0 + 0.02 * np.arange(3501, dtype=np.float64), 8)

def convert_angles(two_theta, source_wavelength, target_wavelength=CU):
    x = np.asarray(two_theta, dtype=np.float64)
    if not np.isfinite([source_wavelength, target_wavelength]).all() or min(source_wavelength, target_wavelength) <= 0:
        raise ValueError("Wavelengths must be positive and finite")
    if x.ndim != 1 or not np.isfinite(x).all() or np.any((x < 0) | (x > 180)):
        raise ValueError("Invalid 2theta values")
    if source_wavelength == target_wavelength:
        return x.copy(), np.ones(x.shape, dtype=bool)
    arg = (target_wavelength / source_wavelength) * np.sin(np.deg2rad(x/2))
    keep = arg <= 1.0
    return np.rad2deg(2*np.arcsin(np.clip(arg[keep], 0, 1))), keep

def adapt(x, y, source_wavelength, target_wavelength=CU, grid=GRID):
    x, y, grid = map(lambda a: np.asarray(a, dtype=np.float64), (x, y, grid))
    if x.ndim != 1 or x.shape != y.shape or len(x) < 1000 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("A dense finite measured profile is required")
    if np.any(np.diff(x) <= 0) or np.max(np.diff(x)) > .40 or np.median(np.diff(x)) >= .11:
        raise ValueError("Nonmonotone or sparse source profile")
    if grid.ndim != 1 or not np.isfinite(grid).all() or len(grid) < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("Invalid target grid")
    tx, keep = convert_angles(x, source_wavelength, target_wavelength)
    ty = y[keep]
    if len(tx) < 2 or np.any(np.diff(tx) <= 0):
        raise ValueError("Invalid transformed support")
    mask = (grid >= tx[0] - 1e-8) & (grid <= tx[-1] + 1e-8)
    if not mask.any():
        raise ValueError("No target-grid observations")
    # Exactly linear interpolation inside measured coverage; outside, the
    # edge intensity is held constant (XQueryer-style, no peak synthesis).
    raw = np.maximum(0, np.interp(grid, tx, ty, left=ty[0], right=ty[-1]))
    observed_max = float(raw[mask].max())
    if observed_max <= 0:
        raise ValueError("No positive observed signal")
    full_max = float(raw.max())
    result = (raw/full_max).astype(np.float32)
    old_observed = (raw[mask]/observed_max).astype(np.float32)
    return result, mask, {
        "transformed_min": float(tx[0]), "transformed_max": float(tx[-1]),
        "native_points": len(x), "physically_projectable_points": int(keep.sum()),
        "left_fill_bins": int((grid < tx[0]-1e-8).sum()), "right_fill_bins": int((grid > tx[-1]+1e-8).sum()),
        "left_fill_normalized": float(result[0]) if not mask[0] else None,
        "right_fill_normalized": float(result[-1]) if not mask[-1] else None,
        "observed_max": observed_max, "full_max": full_max,
        "normalization_changed_by_fill": full_max != observed_max,
        "old_observed": old_observed,
    }
