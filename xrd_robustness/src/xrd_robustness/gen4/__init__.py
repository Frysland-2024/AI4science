"""Gen4 multi-task crystal symmetry & lattice engine backed by the mature Gen3 simulator.

Combines:
  - Exact GSAS-II / AlphaDiffract-aligned Gen3 Cu K-alpha physics (3,500-bin 0.02 deg),
  - Zero-loss GPU engineering speedups (warp-ballot CUDA FCJ, workspace reuse,
    Train View-0 nominal cache, background CPU prefetch, fused CUDA AdamW),
  - Multi-task 1D ConvNeXt & regularized ResNet18 (7-CS + 230-SG/GEMD + 6-Lattice),
  - Strong regularization, 3-view Adaptive JS, E10 early-eligible EarlyStop,
  - Strict parent-grouped 80/10/10 split with spglib conventional cell extraction.

Isolated from all frozen V9/V11/Gen3 artifacts; never launches training on import.
"""

from .fast_cuda import (
    FastRaggedCudaFCJ,
    Gen4FixedValidationCache,
    Gen4NominalCache,
    Gen4TrajectoryPrefetch,
    build_gen4_fixed_validation_cache,
    build_gen4_nominal_cache,
    cpu_pack_rows,
    fast_batch_parameters,
    gen3_physics_binding,
)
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
    DEFAULT_PHYSICS,
    GRID_BINS,
    GRID_LO,
    GRID_STEP,
    POL,
    PROFILES,
    SHL,
    UNIFORM_CHANNELS,
    WAVE,
    Draw,
    Gen4PhysicsConfig,
    chebyshev_basis_gen3,
    draw,
    make_two_theta_grid,
)
from .real_adapters import adapt_spectrum_to_gen4_grid, gen4_target_grid
from .split_80_10_10 import Gen4CachedStore, ParentRecord, assign_stratified_parent_split
from .step import Gen4ParentOrder, Gen4Step, Gen4TrainConfig, lr_at, state_hash

__all__ = [
    "ALL_VAL_PROFILES",
    "BG_ORDER",
    "DEFAULT_PHYSICS",
    "GRID_BINS",
    "GRID_LO",
    "GRID_STEP",
    "POL",
    "PROFILES",
    "SHL",
    "UNIFORM_CHANNELS",
    "WAVE",
    "Draw",
    "EarlyStopGen4",
    "FastRaggedCudaFCJ",
    "Gen4Batch",
    "Gen4CachedStore",
    "Gen4FixedValidationCache",
    "Gen4LossConfig",
    "Gen4ModelConfig",
    "Gen4MultiTaskModel",
    "Gen4NominalCache",
    "Gen4Output",
    "Gen4Panel",
    "Gen4ParentOrder",
    "Gen4PhysicsConfig",
    "Gen4Row",
    "Gen4Step",
    "Gen4TrainConfig",
    "Gen4TrajectoryPrefetch",
    "Gen4WeightState",
    "ParentRecord",
    "adapt_spectrum_to_gen4_grid",
    "assign_stratified_parent_split",
    "build_gen4_fixed_validation_cache",
    "build_gen4_nominal_cache",
    "chebyshev_basis_gen3",
    "compute_gen4_objective",
    "cpu_pack_rows",
    "draw",
    "encode_lattice_targets",
    "fast_batch_parameters",
    "gen3_physics_binding",
    "gen4_target_grid",
    "load_gemd_distance_matrix",
    "lr_at",
    "make_two_theta_grid",
    "state_hash",
]
