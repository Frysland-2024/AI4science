"""Source-bound CPU fallback using the immutable Train peak pack.

This path is used only when one view exceeds the bounded CUDA virtual-grid
capacity. It replays the exact packed perturbation draws and the original
V11 CPU TCH renderer; it does not require the private source NPZ files.
"""
import numpy as np

from xrd_robustness.gpu_renderer_v11 import finish_view_fast
from xrd_robustness.packed_peak_store import prepare_packed_view
from xrd_robustness.simulator import SimulationGrid
from xrd_robustness.simulator_v11 import render_tch_pseudo_voigt_peaks


def render_packed_cpu_batch(factory, store, rows, line_profile, *, epoch, step,
                            grid=SimulationGrid()):
    rows = tuple(rows)
    if not 1 <= len(rows) <= 16 or len({r.material_id for r in rows}) != len(rows):
        raise ValueError("fallback requires one to sixteen unique Train parents")
    if any(r.split != "train" for r in rows):
        raise ValueError("fallback is Train-only")

    views = [
        prepare_packed_view(factory, store[row.material_id], row.material_id,
                            epoch, step, view_id, line_profile)
        for view_id in (1, 2)
        for row in rows
    ]
    raw = [
        render_tch_pseudo_voigt_peaks(
            view.positions,
            view.intensities,
            grid.values,
            view.params.fwhm_deg,
            line_profile=line_profile,
            crystallite_size_nm=view.size_nm,
            microstrain=view.strain,
            normalize=False,
        )
        for view in views
    ]
    finished = np.stack([
        finish_view_fast(spectrum, view, grid=grid)
        for spectrum, view in zip(raw, views, strict=True)
    ])
    n = len(rows)
    labels = np.asarray([row.label for row in rows], dtype=np.int64)
    return finished[:n], finished[n:], labels
