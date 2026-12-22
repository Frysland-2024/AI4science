# Third-Party Notices

This repository contains or adapts components from third-party open-source projects.

## ML4pXRDs

The file `xrd_robustness/src/xrd_robustness/models/ml4pxrd_resnet1d.py` is a PyTorch port of the 1D ResNet family implemented in ML4pXRDs, including architecture logic described in the upstream `training/utils/resnet_keras_1D.py` and `training/models.py::build_model_resnet_i`.

- Upstream repository: https://github.com/aimat-lab/ML4pXRDs
- Upstream license: **MIT**

The upstream MIT permission and warranty disclaimer apply to the adapted portions. Third-party scientific datasets are **not** relicensed by this repository; their original terms continue to apply.

## GSAS-II profile and geometry reference

The forward-only FCJ/TCH and PXC components in `xrd_robustness/src/xrd_robustness/gen3/` adapt numerical conventions from the GSAS-II source pinned at `feb99aa4051756a1991c2cfe7bf3609e4f5fb8a7` (v5.5.2). Portions derived from GSAS-II remain governed by the original terms included in that directory as `LICENSE_GSASII.txt`. Changes are isolated GPU/CPU forward implementations for AI4science; no GSAS-II compiled binaries or datasets are included.

This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.

## OpenAlphaDiffract (GEMD space-group maximal-subgroup graph & multi-task design)

The file `xrd_robustness/src/xrd_robustness/gen4/maxsub_230.json` is vendored verbatim from OpenAlphaDiffract (`configs/resources/maxsub.json`, pinned commit `ec118b9d899f57e8971a7ad4d4aa23b3f38572e0`, SHA-256 `844ca1750b63394160867cf2f583994771f11ea57842016b263cd8bfe5be10ba`), and the multi-task ConvNeXt1D/GEMD objective in `xrd_robustness/src/xrd_robustness/gen4/` adapts ideas from OpenAlphaDiffract under the **BSD-3-Clause License**. The complete upstream license text is retained as `xrd_robustness/src/xrd_robustness/gen4/LICENSE_OPENALPHADIFFRACT.txt`.

- Upstream repository: https://github.com/AdvancedPhotonSource/OpenAlphaDiffract
