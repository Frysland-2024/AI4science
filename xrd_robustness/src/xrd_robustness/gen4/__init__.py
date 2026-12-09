"""Gen4 GPU-native Cu K-alpha doublet physics, multi-task model, and 80/10/10 split components.

This package isolates Gen4 development from all frozen V9/V11/Gen3 code and receipts.
It does not launch formal training or open held-out benchmarks on import.
"""

from .model import Gen4ModelConfig, Gen4MultiTaskModel, Gen4Output
from .objective import (
    EarlyStopGen4,
    Gen4LossConfig,
    Gen4WeightState,
    compute_gen4_objective,
    encode_lattice_targets,
    load_gemd_distance_matrix,
)
from .panel import Gen4Batch, Gen4Panel, Gen4Row
from .physics import (
    ALL_VAL_PROFILES,
    BG_ORDER,
    DIAGNOSTIC_PROFILES,
    GRID_BINS,
    GRID_LO,
    GRID_STEP,
    PROFILES,
    UNIFORM_CHANNELS,
    WAVE_CU_KA1,
    WAVE_CU_KA2,
    WAVE_CU_MEAN,
    Gen4Draw,
    Gen4PhysicsConfig,
    chebyshev_basis,
    draw_gen4_views,
    make_two_theta_grid,
)
from .real_adapters import adapt_spectrum_to_gen4_grid, gen4_target_grid
from .split_80_10_10 import Gen4CachedStore, ParentRecord, assign_stratified_parent_split
from .step import Gen4ParentOrder, Gen4Step, Gen4TrainConfig, lr_at, state_hash

__all__ = [
    "ALL_VAL_PROFILES",
    "BG_ORDER",
    "DIAGNOSTIC_PROFILES",
    "GRID_BINS",
    "GRID_LO",
    "GRID_STEP",
    "PROFILES",
    "UNIFORM_CHANNELS",
    "WAVE_CU_KA1",
    "WAVE_CU_KA2",
    "WAVE_CU_MEAN",
    "EarlyStopGen4",
    "Gen4Batch",
    "Gen4CachedStore",
    "Gen4Draw",
    "Gen4LossConfig",
    "Gen4ModelConfig",
    "Gen4MultiTaskModel",
    "Gen4Output",
    "Gen4Panel",
    "Gen4ParentOrder",
    "Gen4PhysicsConfig",
    "Gen4Row",
    "Gen4Step",
    "Gen4TrainConfig",
    "Gen4WeightState",
    "ParentRecord",
    "adapt_spectrum_to_gen4_grid",
    "assign_stratified_parent_split",
    "chebyshev_basis",
    "compute_gen4_objective",
    "draw_gen4_views",
    "encode_lattice_targets",
    "gen4_target_grid",
    "load_gemd_distance_matrix",
    "lr_at",
    "make_two_theta_grid",
    "state_hash",
]
