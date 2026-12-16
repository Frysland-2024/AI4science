"""Command-line batch inference entrypoint for PiezoAI v1.0.0."""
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="piezoai",
        description="PiezoAI v1.0.0 standalone PXRD crystal-system classifier (piezo 4-system / general 7-system).",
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
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively scan input directories for supported XRD files.",
    )
    parser.add_argument(
        "--mode",
        choices=("piezo", "general"),
        default="piezo",
        help="Analysis mode: 'piezo' (4-system ferroelectric/piezo ceramics, default) or 'general' (7-system inorganic crystals).",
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
        help="Shannon entropy review threshold H (default: 1.068 for piezo, 1.150 for general).",
    )
    parser.add_argument(
        "--sidehead-threshold",
        type=float,
        default=None,
        help="Plan D [20, 80]-deg sidehead threshold S (default: 0.431).",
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
        help="Verify bundle SHA-256 checksums and backend initialization, then exit.",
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
) -> tuple[Path | None, Path | None, Path | None]:
    csv_path = args.csv
    json_path = args.json
    xlsx_path = args.xlsx
    if csv_path is None and json_path is None and xlsx_path is None:
        if args.output_dir is not None:
            out_dir = args.output_dir
        else:
            first = Path(args.inputs[0])
            out_dir = (first / "piezoai_output") if first.is_dir() else first.parent
        csv_path = out_dir / "piezoai_results.csv"
        json_path = out_dir / "piezoai_results.json"
    elif args.output_dir is not None:
        if csv_path is not None and not csv_path.is_absolute():
            csv_path = args.output_dir / csv_path
        if json_path is not None and not json_path.is_absolute():
            json_path = args.output_dir / json_path
        if xlsx_path is not None and not xlsx_path.is_absolute():
            xlsx_path = args.output_dir / xlsx_path
    return csv_path, json_path, xlsx_path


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
        print(json.dumps(predictor.verify_integrity(), indent=2, ensure_ascii=False))
        return 0

    files = collect_input_files(args.inputs, recursive=args.recursive)
    if not files:
        print("No supported XRD files found in the specified input path(s).", file=sys.stderr)
        return 2

    results = predictor.predict_paths(files, recursive=False)
    csv_path, json_path, xlsx_path = _resolve_output_paths(args)
    written = save_predictions(
        results,
        csv_path=csv_path,
        json_path=json_path,
        xlsx_path=xlsx_path,
        predictor=predictor,
    )

    if not args.quiet:
        if predictor.mode == "general":
            mode_desc = "General 7-crystal-system (GEN4 V3.1 native cs_head, alert_enabled=False)"
        elif predictor.sidehead_loaded:
            mode_desc = f"Piezo 4-system + Plan D dual-gate ({predictor.sidehead_version})"
        else:
            mode_desc = "Piezo 4-system + pure-entropy fallback (sidehead not loaded)"
        ok_cnt = sum(1 for r in results if r.status == "OK")
        rev_cnt = sum(1 for r in results if r.status == "OK" and r.review_flagged)
        err_cnt = len(results) - ok_cnt
        print(
            f"[PiezoAI] backend={predictor.backend} | mode={mode_desc} | "
            f"total={len(results)} ok={ok_cnt} review={rev_cnt} err={err_cnt}"
        )
        for r in results:
            if r.status == "OK":
                if r.mode == "general":
                    print(
                        f"  - {r.sample}: {r.prediction} ({r.relative_score:.1%}) | alert=N/A"
                    )
                else:
                    sh_txt = (
                        f"S={r.sidehead_score:+.3f}"
                        if r.sidehead_available and r.sidehead_score is not None
                        else "S=N/A"
                    )
                    print(
                        f"  - {r.sample}: {r.prediction} ({r.relative_score:.1%}) | "
                        f"H={r.entropy:.3f} | {sh_txt} | {r.reference_grade or r.review_badge} [{r.trigger_source}]"
                    )
            else:
                print(f"  - {r.sample}: ERROR ({r.error})")
        for kind, out_p in written.items():
            print(f"[Saved {kind.upper()}] {out_p}")

    return 0 if any(r.status == "OK" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
