"""Command-line batch inference entrypoint for PiezoAI v1.2.0-dev.

Built directly on frozen PiezoAI v1.1.0 weights and evaluation protocol, adding:
- {200}_pc physical profile metrics (FWHM, splitting, sub-grid asymmetry)
- Conditional pure-CPU LBPF relative lattice geometry (a, c, c/a, z0, R_prof)
- Explicit applicability guardrails (--unconfirmed-wavelength, --scope)
- Unified JSON evidence report export (--evidence-json)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from piezoai_predictor import PiezoAIPredictor, collect_input_files, save_predictions  # noqa: E402
from piezoai_utils import parse_spectrum_bytes  # noqa: E402
from piezoai_v12_modules import (  # noqa: E402
    PIEZOAI_V12_VERSION,
    SUPPORTED_SCOPES,
    build_v12_evidence_record,
    save_v12_evidence_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="piezoai",
        description=(
            f"PiezoAI v{PIEZOAI_V12_VERSION} standalone PXRD ABO3 5-crystal-system classifier "
            "(frozen v1.1.0 weights + physical {200}_pc & conditional LBPF descriptors + guardrails)."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Input XRD file(s) or folder(s) (.rasx, .raw, .ras, .csv, .txt, .xy, .xye, .dat).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for default piezoai_results.csv and piezoai_results.json outputs.",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Explicit output CSV path.")
    parser.add_argument("--json", type=Path, default=None, help="Explicit output JSON path.")
    parser.add_argument("--xlsx", type=Path, default=None, help="Optional output XLSX path.")
    parser.add_argument(
        "--evidence-json",
        type=Path,
        default=None,
        help="Optional unified v1.2.0 physical + guardrail evidence JSON path.",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively scan input directories for supported XRD files.",
    )
    parser.add_argument(
        "--mode",
        choices=("piezo", "general"),
        default="piezo",
        help="Analysis mode: 'piezo' (5-system ABO3 ferroelectric/piezo ceramics: M/O/T/R/C, default).",
    )
    parser.add_argument(
        "--scope",
        choices=SUPPORTED_SCOPES,
        default="abo3",
        help="Sample applicability scope ('abo3' default; 'non_perovskite' triggers honest domain guardrail).",
    )
    parser.add_argument(
        "--unconfirmed-wavelength",
        action="store_true",
        help="Mark radiation target as unconfirmed Cu K-alpha (triggers honest guardrail block).",
    )
    parser.add_argument(
        "--no-lbpf",
        action="store_true",
        help="Skip conditional pseudo-Voigt relative lattice geometry fit (LBPF).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "onnx", "pytorch"),
        default="auto",
        help="Inference backend (default: auto -> prefers onnxruntime).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to self-contained models directory (default: ./models next to this module).",
    )
    parser.add_argument(
        "--entropy-threshold",
        type=float,
        default=None,
        help="Shannon entropy review threshold H (default: 0.850 for 5-class piezo mode).",
    )
    parser.add_argument(
        "--sidehead-threshold",
        type=float,
        default=None,
        help="Optional auxiliary [20, 80]-deg sidehead threshold S (default: 0.431, legacy compatibility).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU intra-op thread count (default: 4).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify frozen v1.1.0 bundle SHA-256 checksums and backend initialization, then exit.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress per-sample console summary.",
    )
    return parser


def _resolve_output_paths(
    args: argparse.Namespace,
) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    csv_path = args.csv
    json_path = args.json
    xlsx_path = args.xlsx
    evidence_path = args.evidence_json
    if csv_path is None and json_path is None and xlsx_path is None and evidence_path is None:
        if args.output_dir is not None:
            out_dir = args.output_dir
        else:
            first = Path(args.inputs[0])
            out_dir = (first / "piezoai_output") if first.is_dir() else first.parent
        csv_path = out_dir / "piezoai_results.csv"
        json_path = out_dir / "piezoai_results.json"
        evidence_path = out_dir / "piezoai_v120_evidence.json"
    elif args.output_dir is not None:
        if csv_path is not None and not csv_path.is_absolute():
            csv_path = args.output_dir / csv_path
        if json_path is not None and not json_path.is_absolute():
            json_path = args.output_dir / json_path
        if xlsx_path is not None and not xlsx_path.is_absolute():
            xlsx_path = args.output_dir / xlsx_path
        if evidence_path is not None and not evidence_path.is_absolute():
            evidence_path = args.output_dir / evidence_path
    return csv_path, json_path, xlsx_path, evidence_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.verify_only and not args.inputs:
        parser.error("Provide at least one input file/folder, or pass --verify-only.")

    predictor = PiezoAIPredictor(
        model_dir=args.model_dir,
        backend=args.backend,
        mode=args.mode,
        entropy_threshold=args.entropy_threshold if args.mode == "piezo" else None,
        general_entropy_threshold=args.entropy_threshold if args.mode == "general" else None,
        sidehead_threshold=args.sidehead_threshold,
        num_threads=args.threads,
    )

    if args.verify_only:
        info = predictor.verify_integrity()
        info["software_version"] = PIEZOAI_V12_VERSION
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    files = collect_input_files(args.inputs, recursive=args.recursive)
    if not files:
        print("No supported XRD files found in the specified input path(s).", file=sys.stderr)
        return 2

    confirmed_cu_ka = not args.unconfirmed_wavelength
    results = predictor.predict_paths(files, recursive=False)
    evidence_records: list[dict] = []
    for path, pred in zip(files, results):
        x, y = None, None
        if pred.status == "OK":
            try:
                parsed = parse_spectrum_bytes(path.read_bytes(), filename=path.name)
                x, y = parsed.two_theta, parsed.intensity
            except Exception:
                x, y = None, None
        evidence_records.append(
            build_v12_evidence_record(
                pred,
                x,
                y,
                confirmed_cu_ka=confirmed_cu_ka,
                material_scope=args.scope,
                run_lbpf=not args.no_lbpf,
            )
        )

    csv_path, json_path, xlsx_path, evidence_path = _resolve_output_paths(args)
    written: dict[str, Path] = {}
    if csv_path is not None or json_path is not None or xlsx_path is not None:
        written.update(
            save_predictions(
                results,
                csv_path=csv_path,
                json_path=json_path,
                xlsx_path=xlsx_path,
                predictor=predictor,
            )
        )
    if evidence_path is not None:
        written["evidence_json"] = save_v12_evidence_json(evidence_records, evidence_path)

    if not args.quiet:
        ok_cnt = sum(1 for r in results if r.status == "OK")
        blk_cnt = sum(1 for ev in evidence_records if not ev["domain_guardrail"]["ai_inference_allowed"])
        print(
            f"[PiezoAI v{PIEZOAI_V12_VERSION}] backend={predictor.backend} | "
            f"frozen_head=v1.1.0 | total={len(results)} ok={ok_cnt} guardrail_blocked={blk_cnt}"
        )
        for ev in evidence_records:
            if ev["status"] != "OK":
                print(f"  - {ev['sample']}: ERROR ({ev.get('error')})")
                continue
            gr = ev["domain_guardrail"]
            pc = ev.get("pseudocubic_200_profile", {})
            pc_txt = (
                f"{{200}}pc FWHM={pc['envelope_fwhm_deg']:.3f}deg split={pc['splitting_deg']:.3f}deg"
                if pc.get("available")
                else "{200}pc=N/A"
            )
            if not gr["ai_inference_allowed"]:
                print(
                    f"  - {ev['sample']}: BLOCKED [{','.join(gr['blockers'])}] | {pc_txt}"
                )
            else:
                cls = ev["primary_classification"]
                lbpf = ev.get("conditional_physics_fit", {})
                lbpf_txt = (
                    f"LBPF c/a={lbpf['c_over_a']:.4f} (R_prof={lbpf['r_prof']:.3f})"
                    if lbpf.get("available")
                    else f"LBPF={lbpf.get('status', 'N/A')}"
                )
                h_txt = f"H={cls['entropy_H']:.3f}" if cls.get("entropy_H") is not None else "H=N/A"
                print(
                    f"  - {ev['sample']}: {cls['prediction']} ({cls['relative_score']:.1%}) | "
                    f"{h_txt} | {pc_txt} | {lbpf_txt}"
                )
        for kind, out_p in written.items():
            print(f"[Saved {kind.upper()}] {out_p}")

    return 0 if any(r.status == "OK" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
