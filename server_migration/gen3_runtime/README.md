# Gen3 local execution source snapshot

These programs are the source-only Windows local lane for the user-approved Gen3 plan. No data, checkpoints, approval records, real-domain predictions, local validation results or third-party binaries are in this directory.

The exact running copies are staged in an isolated ignored run workspace, which must provide pinned GSAS-II and compatible binaries, the independent Cu reference, the already frozen Train/Validation structure archive, CUDA NVRTC/cuRAND, and verified source/checksum receipts. Do not run this tree directly inside the repository. The sibling Python package contains the portable, unit-tested loss, RNG, CUDA and A0 pieces.

1. Verify the pinned CPU oracle and the Train-only engineering checks. Build and audit all 108,478 Train and 23,245 Validation native reflection caches and lossless mmap pack. The exact canonical split and record digests come from the frozen source inventory.
2. Run only Stage 0: bounded CUDA throughput, same-step resume, complete six-profile simulated Validation, physical overlays and calibration, engineering cap and measured safety margin. A completed smoke test is not Stage 0 acceptance.
3. A separate single-run authorization binds the resulting full Stage 0 receipt, exact source hashes and two allowed Beijing dates. The Task Scheduler command refuses a partial gate, wrong dates, wrong files or an existing task. The default after failure or beyond the second window is no training.
4. Ordinary validation journals every complete block. Epoch 15 additionally binds the fixed Train-only native comparison to the exact model and guards the remaining budget and training health. It does not open Test or real data.
5. The night supervisor can prepare independent Synthetic Test and official frozen real cohorts only after a normal eligible final model has been frozen. Fit the temperature on full frozen simulated Validation first; use that same temperature without any re-fit. Never pass tests into model/hyperparameter selection. The existing real cohort rosters and labels stay fixed, observation masks are preserved, and only deterministic model-native input adaptation is permitted.

Ground-truth oracle: GSAS-II v5.5.2 with official compatible binary; original AlphaDiffract reference pinned at ec118b9. See the repository's existing third-party notices and the adjacent GSAS-II license for the CUDA FCJ forward port. No hosted compute or credentials are built into the code.

Engineering only until a full actual Stage 0 PASS exists: none of these source files or Git commits constitutes a Stage 0 or experimental result.
