# V11 validation record (2026-11-03)

Base: `origin/main` at `bc96731` (`docs(history): record ResNet hyperparameter retuning as intermediate phase before CNN11`).

## Automated tests

Command:

```powershell
& E:\AI4science\.venvs\xrd_test\Scripts\python.exe -m pytest xrd_robustness\tests\simulation xrd_robustness\tests\training\test_training_objectives.py xrd_robustness\tests\training\test_train_cli.py --no-header -q
```

Result: **50 passed in 6.48s**. Console output is preserved in `pytest_20261103.txt`.

## CIF-to-spectrum reproducibility method

Generate two simulated views from the same licensed CIF, verify the crystal-system label and array shape, and check exact replay at a fixed seed. Use an independently public CIF when reproducing the procedure. The original lab-associated example is retained only in the local archive.

## Seven-system physical acceptance and timing

`accept_simulator_v11.py` passed for seven CIF-round-tripped structures, preserving all seven crystal-system labels. Checks passed for fixed-seed pairs, V9 regression, angle/size/strain broadening trends, and discrete integrated peak area (`2.4999999984` for a requested area of `2.5`). Full results are in `acceptance_20261103.json`.

Mean cached two-view generation time over seven PeakTables: V9 `2.029 ms/pair`; V11 `5.147 ms/pair`; V11/V9 `2.537x`. This is a local timing observation, not a hardware-independent benchmark.

No model training was run.