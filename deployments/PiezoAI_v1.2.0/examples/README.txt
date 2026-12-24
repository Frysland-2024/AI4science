PiezoAI v1.2.0 Public Synthetic Demo Patterns
=============================================

All files in this directory are purely synthetic Cu K-alpha powder XRD patterns
generated from public open-access crystallographic structures (COD CC0).
No raw laboratory measurements are included.

- 01_single_phase_BaTiO3_T.xy:
  Synthetic single-phase tetragonal BaTiO3 (Cu K-alpha, 10-80 deg).
  Demonstrates frozen v1.1.0 classification (Tetragonal), {200}_pc splitting,
  and conditional LBPF relative lattice geometry (a, c, c/a).

- 02_knn_with_CuO_impurity.xy:
  Synthetic orthorhombic KNN with a CuO secondary phase (Cu K-alpha, 10-80 deg).
  Demonstrates Orthorhombic screening and automatic LBPF skip for non-T/C systems.

- 03_series_distortion/:
  5-scan synthetic continuous lattice distortion series (Cu K-alpha, 10-80 deg).
