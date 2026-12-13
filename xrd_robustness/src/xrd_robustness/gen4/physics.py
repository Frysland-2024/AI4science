"""Gen4 mature simulator contract: exact GSAS-II / AlphaDiffract-aligned Gen3 physics.

Reverts all speculative P0/P2 simulator changes back to the proven, GSAS-II-validated
Gen3 Cu K-alpha physical profile laws so Gen4 cleanly isolates multi-task supervision
(7-CS + 230-SG/GEMD + 6-Lattice), strong regularization, early-eligible checkpoint
selection (E10), and the strict 80/10/10 split without simulator confounders.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from xrd_robustness.gen3.cu_candidate_profiles import (
    ANCHOR_FWHM,
    BASE_AX,
    BASE_EQ,
    BASE_SIZE,
    Draw,
    POL,
    PROFILES,
    SHL,
    U,
    V,
    W,
    WAVE,
    X,
    Y,
    Z,
    draw,
    nominal_mid_width,
)

GRID_LO: float = 10.0
GRID_STEP: float = 0.02
GRID_BINS: int = 3500  # exact Gen3 10.00..79.98 deg grid
UNIFORM_CHANNELS: int = 16
BG_ORDER: int = 3  # exact Gen3 degree-3 Chebyshev over [0.02, 130.0] deg
ALL_VAL_PROFILES: tuple[str, ...] = ("nominal",) + PROFILES + ("ood_texture_lattice",)


@dataclass(frozen=True)
class Gen4PhysicsConfig:
    """Immutable Gen3-exact simulator geometry specification."""

    grid_lo: float = GRID_LO
    grid_step: float = GRID_STEP
    grid_bins: int = GRID_BINS
    wavelength: float = WAVE
    polarization: float = POL
    shl: float = SHL
    cheby_lo: float = 0.02
    cheby_hi: float = 130.0


DEFAULT_PHYSICS = Gen4PhysicsConfig()


def make_two_theta_grid(
    *,
    grid_lo: float = GRID_LO,
    grid_step: float = GRID_STEP,
    grid_bins: int = GRID_BINS,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Return the exact Gen3 2theta grid (10.00..79.98 deg, 3,500 bins at 0.02 deg)."""
    return torch.arange(grid_bins, device=device, dtype=dtype) * float(grid_step) + float(grid_lo)


def chebyshev_basis_gen3(
    grid: torch.Tensor,
    *,
    lo: float = 0.02,
    hi: float = 130.0,
) -> torch.Tensor:
    """Exact Gen3 degree-3 Chebyshev polynomial basis anchored over [0.02, 130.0] deg."""
    a = 2.0 * (grid - float(lo)) / (float(hi) - float(lo)) - 1.0
    return torch.stack((a * 0.0 + 1.0, a, 2.0 * a * a - 1.0, 4.0 * a * a * a - 3.0 * a), dim=0)


__all__ = [
    "ALL_VAL_PROFILES",
    "ANCHOR_FWHM",
    "BASE_AX",
    "BASE_EQ",
    "BASE_SIZE",
    "BG_ORDER",
    "DEFAULT_PHYSICS",
    "Draw",
    "GRID_BINS",
    "GRID_LO",
    "GRID_STEP",
    "Gen4PhysicsConfig",
    "POL",
    "PROFILES",
    "SHL",
    "U",
    "UNIFORM_CHANNELS",
    "V",
    "W",
    "WAVE",
    "X",
    "Y",
    "Z",
    "chebyshev_basis_gen3",
    "draw",
    "make_two_theta_grid",
    "nominal_mid_width",
]
