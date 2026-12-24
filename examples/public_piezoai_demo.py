#!/usr/bin/env python3
"""Minimal runnable public example for the PiezoAI v1.1.0 preprocessing & review pipeline.

Runs completely offline in a public checkout WITHOUT private model weights or
laboratory XRD data. Synthetic Cu K-alpha ABO3 perovskite patterns are generated
on the fly to demonstrate:
  1. Parsing raw two-column (.xy) diffraction data via ``piezoai_utils``.
  2. Resampling and intensity-scaling onto the 3,500-bin [10 deg, 80 deg] model grid.
  3. Inspecting coverage and characteristic {111} / {200} pseudocubic peak regions.
  4. Evaluating the Shannon-entropy review rule (H > 0.850) using an explicitly
     labeled SYNTHETIC TEST DOUBLE (never fabricated trained-model outputs).

Usage:
  python examples/public_piezoai_demo.py
  python examples/public_piezoai_demo.py --no-plot
  python examples/public_piezoai_demo.py --plot-out demo_spectra.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PIEZOAI_DIR = REPO_ROOT / "deployments" / "PiezoAI_v1.2.0"
if str(PIEZOAI_DIR) not in sys.path:
    sys.path.insert(0, str(PIEZOAI_DIR))

from piezoai_utils import (  # noqa: E402
    CLASSES,
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_MIN_COVERAGE,
    MODEL_GRID,
    evaluate_review_hint,
    parse_spectrum_bytes,
    prepare_main_model_input,
    softmax_np,
)


def _pseudo_voigt(
    two_theta: np.ndarray,
    center: float,
    amplitude: float,
    fwhm: float = 0.22,
    eta: float = 0.45,
) -> np.ndarray:
    """Simple Cu K-alpha1/K-alpha2 doublet pseudo-Voigt peak for synthetic demos."""
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    gamma = fwhm / 2.0

    def _single(x: np.ndarray, x0: float) -> np.ndarray:
        g = np.exp(-0.5 * ((x - x0) / sigma) ** 2)
        l = 1.0 / (1.0 + ((x - x0) / gamma) ** 2)
        return (1.0 - eta) * g + eta * l

    rad = np.deg2rad(center / 2.0)
    sin_t2 = min(0.999, np.sin(rad) * (1.54439 / 1.54056))
    center_a2 = 2.0 * np.rad2deg(np.arcsin(sin_t2))
    return amplitude * (_single(two_theta, center) + 0.5 * _single(two_theta, center_a2))


def generate_synthetic_abo3_xy(kind: str, seed: int = 2026) -> bytes:
    """Generate a synthetic two-column Cu K-alpha ABO3 PXRD profile (.xy bytes).

    These are idealized illustrative profiles, NOT laboratory measurements.
    """
    rng = np.random.default_rng(seed)
    two_theta = np.arange(10.0, 80.001, 0.02, dtype=np.float64)
    intensity = np.full_like(two_theta, 120.0) + 25.0 * np.exp(-two_theta / 25.0)

    if kind == "tetragonal":
        peaks = [
            (22.15, 320.0),   # (001)/(100)
            (31.50, 2400.0),  # (101)/(110)
            (38.88, 620.0),   # (111) singlet
            (44.85, 480.0),   # (002)
            (45.38, 920.0),   # (200)
            (50.90, 260.0),   # (201)/(210)
            (56.12, 780.0),   # (211)
            (65.75, 420.0),   # (202)/(220)
            (74.85, 310.0),   # (301)/(310)
        ]
    elif kind == "cubic":
        peaks = [
            (22.78, 280.0),   # (100)
            (32.42, 2600.0),  # (110)
            (39.98, 680.0),   # (111)
            (46.48, 1250.0),  # (200)
            (52.35, 220.0),   # (210)
            (57.80, 860.0),   # (211)
            (67.82, 460.0),   # (220)
            (77.18, 340.0),   # (310)
        ]
    else:
        raise ValueError(f"Unsupported synthetic profile kind: {kind!r}")

    for pos, amp in peaks:
        intensity += _pseudo_voigt(two_theta, pos, amp)

    intensity += rng.normal(0.0, 14.0, size=two_theta.shape)
    intensity = np.clip(intensity, 1.0, None)
    lines = [
        f"# SYNTHETIC DEMO SPECTRUM ({kind}) - NOT A LABORATORY MEASUREMENT",
        "# two_theta_deg intensity_counts",
    ]
    lines.extend(f"{t:.3f} {y:.2f}" for t, y in zip(two_theta, intensity))
    return ("\n".join(lines) + "\n").encode("utf-8")


def synthetic_test_double_scores(x_aligned: np.ndarray, *, ambiguous: bool = False) -> np.ndarray:
    """Return explicitly synthetic relative scores for pipeline testing only.

    This is a deterministic test double with NO trained weights. It exists solely
    to exercise the entropy review rule without private model files.
    """
    if ambiguous:
        logits = np.array([0.2, 0.9, 0.85, 0.3, 0.1], dtype=np.float64)
    else:
        grid = MODEL_GRID[:-1]
        win = (grid >= 44.0) & (grid <= 47.0)
        sub = x_aligned[0, win]
        spread = float(np.std(grid[win][sub > 0.35 * float(sub.max())])) if sub.max() > 0 else 0.0
        if spread > 0.22:
            logits = np.array([-1.5, 3.6, -1.2, -1.4, -1.6], dtype=np.float64)
        else:
            logits = np.array([-1.6, -1.1, -1.4, 3.7, -1.8], dtype=np.float64)
    return softmax_np(logits)


def save_demo_plot(
    profiles: list[tuple[str, np.ndarray, np.ndarray]],
    output_path: Path,
) -> Path:
    """Save a diagnostic plot showing full scans and {111}/{200} zoom windows."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=150)
    colors = ["#1f5aa6", "#c95b2b"]

    for (label, t, y), color in zip(profiles, colors):
        y_norm = 100.0 * (y - y.min()) / max(float(y.max() - y.min()), 1e-6)
        axes[0].plot(t, y_norm, label=label, lw=1.2, color=color)
        m111 = (t >= 37.0) & (t <= 41.5)
        axes[1].plot(t[m111], y_norm[m111], label=label, lw=1.4, color=color)
        m200 = (t >= 43.5) & (t <= 47.5)
        axes[2].plot(t[m200], y_norm[m200], label=label, lw=1.4, color=color)

    axes[0].set_title("Full Cu Kα Scan (10°–80°)")
    axes[1].set_title("{111} Region (37°–41.5°)")
    axes[2].set_title("{200} Splitting Region (43.5°–47.5°)")
    for ax in axes:
        ax.set_xlabel("2θ (deg)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Scaled Intensity (0–100)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "PiezoAI Public Preprocessing Demo (Synthetic Profiles — Not Lab Measurements)",
        fontsize=10.5,
        y=0.99,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_demo(*, plot_out: Path | None = None) -> list[dict[str, object]]:
    """Run the end-to-end public demo and return structured summary records."""
    cases = [
        ("synthetic_tetragonal_batio3.xy", "tetragonal", False),
        ("synthetic_cubic_srtio3.xy", "cubic", False),
        ("synthetic_ambiguous_boundary.xy", "tetragonal", True),
    ]
    records: list[dict[str, object]] = []
    plot_profiles: list[tuple[str, np.ndarray, np.ndarray]] = []

    print("=== PiezoAI v1.1.0 Public Preprocessing & Review Demo ===")
    print("Note: Uses SYNTHETIC Cu K-alpha profiles + a SYNTHETIC TEST DOUBLE.")
    print("      Private model weights and laboratory spectra are NOT included.\n")

    for filename, kind, ambiguous in cases:
        raw_bytes = generate_synthetic_abo3_xy(kind)
        parsed = parse_spectrum_bytes(raw_bytes, filename)
        x_aligned, coverage = prepare_main_model_input(parsed.two_theta, parsed.intensity)
        scores = synthetic_test_double_scores(x_aligned, ambiguous=ambiguous)
        hint = evaluate_review_hint(
            scores=scores,
            classes=CLASSES,
            coverage=coverage,
            min_coverage=DEFAULT_MIN_COVERAGE,
            entropy_threshold=DEFAULT_ENTROPY_THRESHOLD,
            mode="piezo",
        )
        top_idx = int(np.argmax(scores))
        top_cls = CLASSES[top_idx]
        rec = {
            "sample": filename,
            "data_origin": "synthetic_demo",
            "inference_origin": "synthetic_test_double",
            "format": parsed.format_name,
            "points": int(parsed.two_theta.size),
            "grid_shape": list(x_aligned.shape),
            "coverage": round(coverage, 4),
            "top_class_test_double": top_cls,
            "entropy": round(float(hint["entropy"]), 4),
            "review_flagged": bool(hint["entropy_flagged"] or hint["sidehead_flagged"]),
            "review_badge": str(hint["badge"]),
        }
        records.append(rec)
        if not ambiguous:
            plot_profiles.append((f"Synthetic {kind}", parsed.two_theta, parsed.intensity))

        flag_str = "MANUAL REVIEW" if rec["review_flagged"] else "NORMAL"
        print(
            f"  - {filename}: parsed={rec['format']} ({rec['points']} pts -> grid {tuple(x_aligned.shape)}), "
            f"coverage={rec['coverage']:.1%}, H={rec['entropy']:.3f} -> {flag_str} "
            f"[test-double top={top_cls}]"
        )

    if plot_out is not None:
        saved = save_demo_plot(plot_profiles, plot_out)
        print(f"\n[Saved diagnostic plot] {saved}")

    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the offline PiezoAI public preprocessing & review demo (synthetic data only)."
    )
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=None,
        help="Optional PNG path to save a {111}/{200} diagnostic plot.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip plot generation (default unless --plot-out is passed).",
    )
    args = parser.parse_args(argv)
    plot_path = None if args.no_plot else args.plot_out
    run_demo(plot_out=plot_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
