# V11 Gen 2 research candidate (2026-12-05)

**Engineering and exploratory protocol evidence only.** Gen 1 remains pinned at 169e3f0; main remains local-first and DEFERRED. No formal execution lock changes, no held-out scoring, no paid compute. This branch is not a release.

## Results verified before the memory screen

A3 isolated mean timings (ms): preparation 3.98, render/D2H 9.86, CPU finish 7.73, model forward/backward 11.07, clip/check 0.78, AdamW 3.01. These serialized measurements are not the concurrent critical path. Graph clipping, fused AdamW, and capturable AdamW combinations slowed the pipeline. Larger effective batches 32/64/128 were screened at 4,096 Train exposures; all were slower than batch16 in the measured pipeline. They are distinct scientific configurations, not production optimizations.

Two render lanes, pinned producer outputs, and omission of the Gaussian contribution only in the rigorously negligible distant tail are the best verified combination so far. The four matched 8,192-exposure probes produced the following rates (parents/s), with model, optimizer and training history bitwise identical in every case:

| Architecture | Gen 1 | Gen 2 |
| --- | ---: | ---: |
| A0 | 521.48 | 566.33 |
| A1 | 469.61 | 508.37 |
| A2 | 538.43 | 597.95 |
| A3 | 582.72 | 654.87 |

A3 full-epoch comparison, 108,478 parents and 6,780 steps per arm: 571.45 vs 634.02 parents/s (+10.95%); all history/model/optimizer states bitwise equal; both arms had four bounded CPU fallback batches. One epoch is not a multi-hour thermal acceptance. Projected unchanged 900-epoch protocol: 42.65–51.94 Train hours + 1.59 hours A0-proxy Validation, approximately 44.25–53.53 hours before other costs, 57.52–69.59 with 30% planning reserve. Validation architecture-specific rates, long run and full formal runner remain open.

## Space–time experiments

Separate exact candidates: fixed 12M-bin FP64 workspaces (96 MB per lane), one device-side capacity guard and host completion, multiple bounded lanes, immutable full Train peak positions resident on GPU (260,559,880 bytes). An independent interpolated FP32 Gaussian/Lorentz lookup table is an approximate research variant, **not eligible for automatic adoption**. Retain dynamic seeded perturbations and NumPy Poisson/readout sequence. No cached perturbed training spectra. Compare raw and complete spectra, extreme structures and forced fallback, then matched full training. The source of the resident positions must remain the verified Train-only pack.

## Literature / implementation references

- BraggCalculator, https://github.com/FrederikLizakJohansen/BraggCalculator : README (blob 35e1610387ead377c51007465c71eb5287d6dd62), Apache-2.0 LICENSE (blob d645695673349e3947e8e5ae42332d0ac3164cd7). Ideal diffraction and optional effects, but replacing the frozen PeakTable generation would change evidence scope. No third-party code copied.
- van den Bekerom & Pannier, *A discrete integral transform for rapid spectral synthesis*, JQSRT, doi:10.1016/j.jqsrt.2020.107476, https://www.sciencedirect.com/science/article/abs/pii/S0022407320310049 . DIT uses width/position density interpolation and FFT. RADIS README (blob 6171d497da067371980721c6f55d515f367e2ab5, declares LGPL3). PXRD TCH is a pseudo-Voigt mixture, and this protocol has finite support, per-peak virtual-grid normalization and varying sub-grid centers. A dense FFT approach has not yet been benchmarked or validated; do not claim equivalence.
- ExoJAX MODIT / PreMODIT, https://secondearths.sakura.ne.jp/exojax/userguide/modit.html and https://secondearths.sakura.ne.jp/exojax/develop/userguide/premodit.html ; MIT LICENSE blob 0d13912da1a325266d026fdd329a9bb2b42d7e43. Motivates precomputation, but molecular line densities are not directly interchangeable with dynamic PXRD.
- NVIDIA CUB device-scope temporary storage and stream order: https://nvidia.github.io/cccl/unstable/cub/developer/device_scope.html ; https://developer.nvidia.com/blog/?p=111790 . Motivates reusable lane-owned workspaces, not incorporation of external CUB code.
- GAAS LICENSE lookup returned 404; do not import code without verified licensing. HOOMD-blue not yet reviewed in depth.

## Co-design pilot

`gen2_codesign.py` is an independent, bounded exploratory comparison, not formal HPO. It predeclares eight configurations, evaluates the complete hash-checked six-profile frozen Validation after each epoch, promotes the top two at epoch2 plus A3 anchor if absent to epoch4, saves immutable local checkpoints and records all attempts. Altered batch/LR/lambda configurations remain separately labeled. Pilot costs and all Validation queries must be included in any later search-budget review; short, single-seed results cannot justify automatic pruning or protocol replacement. Formal Test and RRUFF remain locked. Results and private data stay under _local, not Git.

## Reproduction

Use the CUDA-enabled project environment and the original read-only Train manifest / pack. The scripts accept explicit private output paths. See --help for benchmark_gen2.py, benchmark_gen2_batch.py, benchmark_gen2_memory_evidence.py and gen2_codesign.py. No script changes the formal runner entry point.
