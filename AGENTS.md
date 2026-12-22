# AGENTS.md — Repository Maintenance & Safety Rules

## 1. Project status & scope

- `main` is the sole maintenance branch. Research development concluded in December 2026; the repository is maintained in **frozen reference mode** ([docs/CURRENT_STATE.md](docs/CURRENT_STATE.md), [docs/state/gen4_domain_direction.json](docs/state/gen4_domain_direction.json)).
- **Retained software & evidence:**
  - `xrd_robustness/` — Cu Kα PXRD simulator, same-parent consistency training (`Dynamic JS` vs. `Dynamic ERM`), real-domain benchmark evaluation adapters (`InformedXRD`, `RRUFF`, `CNRS`), and frozen evaluation reports (`xrd_robustness/reports/`).
  - `deployments/PiezoAI_v1.1.0/` — Official standalone ABO₃ perovskite 5-crystal-system (`Monoclinic`, `Orthorhombic`, `Tetragonal`, `Trigonal`, `Cubic`) desktop GUI and CLI software (ONNX Runtime / PyTorch), with calibrated entropy review (`H > 0.850`).
  - `examples/` — Minimal synthetic-data public demonstration runnable without private model weights.
  - `docs/` & `archive/` — Authoritative project summary, data policy, chronological history, and archived historical design/protocol records.
- **Frozen boundaries:** Do not restart terminated training campaigns, alter frozen evaluation protocols or historical reports, or modify frozen model weights (`piezoai_abo3_ft5_encoder.pt`, `piezoai_five_class_head.npz`, `piezoai_backbone.onnx`) and SHA-256-locked audit scripts.

## 2. Data security & privacy rules

- **Zero leakage to Git / GitHub:** Never commit, stage, or expose raw XRD scans (`.raw`, `.ras`, `.rasx`, `.xy`, `.xye`, `.xrdml`, `.brml`, `.uxd`, `.mdi`, `.rd`, `.xry`), private phase files, unpublished laboratory measurements, spectrum-level outputs, internal sample IDs, formulations/process conditions, model weights, machine-specific absolute filesystem paths, `_local/` assets, or personal records.
- **Public scope:** Commits and public documentation may include only code, methods, non-sensitive configs/manifests, synthetic demonstration data, and explicitly authorized anonymous aggregate metrics.
- **Local-only test cohorts:** Never run or publish results from local-only experimental cohorts (`CNRS-461`, private `RRUFF-1036`, internal laboratory spectra) unless explicitly requested locally.

## 3. Repository engineering guidelines

- Keep changes minimal, clear, and regression-tested. Avoid adding new narrative status/summary Markdown files or speculative abstractions.
- Preserve backward compatibility for frozen checkpoint loading, `deployment.json` / `model_bundle.json` schemas, and the `piezoai` CLI/GUI entrypoints.
- Quote numerical metrics directly from machine-readable reports or [deployments/PiezoAI_v1.1.0/ACCEPTANCE.md](deployments/PiezoAI_v1.1.0/ACCEPTANCE.md); never fabricate evaluation results or conflate synthetic demo outputs with trained model inference.

## 4. Required verification commands before push

Run and pass all checks before pushing or opening a pull request (on Windows without system PyTorch, substitute `.venvs/xrd_test/Scripts/python.exe` for `python`):

```bash
python scripts/check_public_report_preflight.py --ref HEAD
python scripts/sync_docs.py --check
python scripts/check_docs_consistency.py --root .
python -m pytest -q tests/ xrd_robustness/tests/ -m "not data_bound"
python examples/public_piezoai_demo.py --no-plot
```
