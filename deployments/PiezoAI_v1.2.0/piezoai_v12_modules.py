"""PiezoAI v1.2.0 additive physics, domain-guardrail, and unified evidence module.

Strictly additive on top of frozen PiezoAI v1.1.0:
- NEVER modifies frozen v1.1.0 ONNX backbone, 5-class head weights, class scores,
  or calibrated Shannon entropy threshold (H > 0.850).
- Pure CPU NumPy + SciPy only (zero pymatgen, GSAS-II, torch, or external databases).
- Backports only the lightweight, auditable physical interpretability and
  applicability-guardrail components from v2.3.0_dev.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.signal import find_peaks

from piezoai_physics import extract_observed_peaks_summary, solve_conditional_lbpf
from piezoai_utils import DEFAULT_MIN_COVERAGE

PIEZOAI_V12_VERSION = "1.2.0"
EVIDENCE_SCHEMA_VERSION = "piezoai-evidence-v1.2.0"

SUPPORTED_SCOPES = ("abo3", "non_perovskite")

SCIENTIFIC_BOUNDARY_NOTE = (
    "PiezoAI v1.2.0 uses frozen v1.1.0 5-crystal-system weights scoped strictly to "
    "Cu K-alpha (10-80 deg) ABO3 perovskite ceramics. Output scores are relative class "
    "scores, not calibrated probabilities; low entropy does not rule out phase mixtures "
    "or impurities. {200}_pc FWHM/splitting and conditional LBPF (a, c, c/a) are "
    "deterministic physical reference descriptors, not Rietveld/Le Bail refinement or "
    "absolute calibrated lattice measurements."
)


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


def _validated_arrays(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 1 or ya.ndim != 1 or len(xa) != len(ya) or len(xa) <= 20:
        raise ValueError("Expected paired 1D spectrum arrays with >20 points.")
    if not (np.isfinite(xa).all() and np.isfinite(ya).all()) or not np.all(np.diff(xa) > 0) or np.ptp(ya) <= 0:
        raise ValueError("Spectrum must be finite, strictly increasing in 2theta, and non-flat.")
    return xa, ya


def analyze_pseudocubic_45_window(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Measure physical {200}_pc (44.0-46.8 deg) envelope FWHM, splitting, and sub-grid asymmetry."""
    x, y = _validated_arrays(x, y)
    m = (x >= 44.0) & (x <= 46.8)
    if int(m.sum()) < 10 or x[0] > 44.0 or x[-1] < 46.8:
        return {"available": False, "reason": "Scan does not cover 44.0-46.8 deg {200}_pc window."}
    xw, yw = x[m], y[m]
    yw = yw - np.percentile(yw, 10)
    ymax = float(np.max(yw))
    if ymax <= 0:
        return {"available": False, "reason": "No positive signal above baseline in {200}_pc window."}
    yn = yw / ymax
    above = xw[yn >= 0.5]
    fwhm_env = float(above[-1] - above[0]) if len(above) >= 2 else 0.0
    step = max(float(np.median(np.diff(xw))), 1e-4)
    pks, _ = find_peaks(yn, height=0.15, prominence=0.05, distance=max(2, int(0.08 / step)))
    pk_pos = [round(float(xw[i]), 3) for i in pks]
    imax = int(np.argmax(yn))
    x0 = float(xw[imax])
    center = x0
    if 0 < imax < len(xw) - 1:
        dl, dr = float(xw[imax - 1] - x0), float(xw[imax + 1] - x0)
        sl = float((yn[imax - 1] - yn[imax]) / dl)
        sr = float((yn[imax + 1] - yn[imax]) / dr)
        a = (sr - sl) / (dr - dl)
        b = sl - a * dl
        if a < 0:
            delta = -b / (2 * a)
            if dl <= delta <= dr:
                center += delta
    half = min(0.5, center - float(xw[0]), float(xw[-1]) - center)
    asym = None
    if half >= 0.5 - 1e-8:
        offsets = np.linspace(0.0, 0.5, 101)
        left = _trapezoid(np.interp(center - offsets, xw, yn), offsets)
        right = _trapezoid(np.interp(center + offsets, xw, yn), offsets)
        if right > 1e-6:
            asym = round(left / right, 3)
    return {
        "available": True,
        "window_deg": [44.0, 46.8],
        "peak_max_2theta": round(x0, 3),
        "asymmetry_center_2theta": round(center, 5),
        "envelope_fwhm_deg": round(fwhm_env, 3),
        "n_subpeaks": len(pk_pos),
        "subpeak_2theta": pk_pos,
        "splitting_deg": round(float(pk_pos[-1] - pk_pos[0]), 3) if len(pk_pos) >= 2 else 0.0,
        "left_right_area_ratio": asym,
    }


def evaluate_domain_guardrail(
    x: np.ndarray | None,
    y: np.ndarray | None,
    *,
    confirmed_cu_ka: bool = True,
    material_scope: str = "abo3",
    coverage: float | None = None,
) -> dict[str, Any]:
    """Explicit applicability guardrail before trusting ABO3 Cu K-alpha AI classification."""
    scope = (material_scope or "abo3").strip().lower()
    if scope not in SUPPORTED_SCOPES:
        raise ValueError(f"Unsupported material_scope {material_scope!r}; expected one of {SUPPORTED_SCOPES}")

    blockers: list[str] = []
    warnings: list[str] = []
    reasons_zh: list[str] = []

    if not confirmed_cu_ka:
        blockers.append("UNCONFIRMED_WAVELENGTH")
        reasons_zh.append("未确认 X 射线靶材为 Cu Kα（1.5406 Å）：系统拒绝猜测波长，暂不给出 AI 晶系结论。")

    if scope == "non_perovskite":
        blockers.append("OUT_OF_DOMAIN_NON_PEROVSKITE")
        reasons_zh.append("已标注为非 ABO₃ 钙钛矿体系：超出 PiezoAI 5 晶系模型适用域，已跳过 AI 分类断言。")

    if x is not None and len(x) > 1:
        x_min, x_max = float(x[0]), float(x[-1])
        if x_min > 25.0 or x_max < 55.0:
            warnings.append("NARROW_SCAN_RANGE")
            reasons_zh.append(f"扫描范围较窄（{x_min:.1f}°–{x_max:.1f}°），物理峰形与相对晶格拟合可能受限。")

    if coverage is not None and coverage < DEFAULT_MIN_COVERAGE:
        warnings.append("LOW_MODEL_WINDOW_COVERAGE")
        reasons_zh.append(
            f"10°–80° 模型窗口覆盖率偏低（{coverage * 100:.1f}% < {DEFAULT_MIN_COVERAGE * 100:.1f}%），需结合原始谱图人工复核。"
        )

    allowed = len(blockers) == 0
    if not allowed:
        status = "BLOCKED"
    elif warnings:
        status = "IN_DOMAIN_WITH_WARNING"
    else:
        status = "IN_DOMAIN"

    return {
        "status": status,
        "ai_inference_allowed": allowed,
        "confirmed_cu_ka": bool(confirmed_cu_ka),
        "material_scope": scope,
        "blockers": blockers,
        "warnings": warnings,
        "reasons_zh": reasons_zh,
    }


def run_v12_physics_supplement(
    x: np.ndarray,
    y: np.ndarray,
    prediction_en: str,
    *,
    confirmed_cu_ka: bool = True,
    material_scope: str = "abo3",
    run_lbpf: bool = True,
) -> dict[str, Any]:
    """Compute additive pure-CPU physical descriptors and conditional LBPF lattice geometry."""
    pc200 = analyze_pseudocubic_45_window(x, y)
    observed_peaks = extract_observed_peaks_summary(x, y, max_peaks=8)

    lbpf: dict[str, Any] = {"available": False, "status": "SKIPPED"}
    pred_lc = (prediction_en or "").strip().lower()
    if not run_lbpf:
        lbpf["reason"] = "Disabled by user (--no-lbpf)."
    elif not confirmed_cu_ka:
        lbpf["status"] = "BLOCKED_UNCONFIRMED_WAVELENGTH"
        lbpf["reason"] = "Skipped because Cu K-alpha wavelength is not confirmed."
    elif (material_scope or "abo3").strip().lower() != "abo3":
        lbpf["status"] = "BLOCKED_NON_PEROVSKITE"
        lbpf["reason"] = "Skipped because sample is outside ABO3 perovskite scope."
    elif pred_lc not in ("tetragonal", "cubic"):
        lbpf["status"] = "NOT_APPLICABLE_SYSTEM"
        lbpf["reason"] = (
            f"Conditional LBPF supports only simple perovskite Tetragonal/Cubic; predicted {prediction_en or 'N/A'}."
        )
    else:
        try:
            fit = solve_conditional_lbpf(x, y, system=pred_lc)
            lbpf = {"available": True, "status": "CONVERGED", **fit}
        except ValueError as exc:
            lbpf = {"available": False, "status": "REFUSED", "reason": str(exc)}

    return {
        "pseudocubic_200_profile": pc200,
        "observed_top_peaks": observed_peaks,
        "conditional_physics_fit": lbpf,
    }


def build_v12_evidence_record(
    pred: Any,
    x: np.ndarray | None,
    y: np.ndarray | None,
    *,
    confirmed_cu_ka: bool = True,
    material_scope: str = "abo3",
    run_lbpf: bool = True,
) -> dict[str, Any]:
    """Assemble a unified, auditable v1.2.0 evidence record without altering v1.1.0 predictions."""
    guardrail = evaluate_domain_guardrail(
        x,
        y,
        confirmed_cu_ka=confirmed_cu_ka,
        material_scope=material_scope,
        coverage=getattr(pred, "coverage", None),
    )

    if pred.status != "OK" or x is None or y is None:
        return {
            "schema_version": EVIDENCE_SCHEMA_VERSION,
            "software_version": PIEZOAI_V12_VERSION,
            "frozen_model_version": getattr(pred, "head_version", "PiezoAI-v1.1.0"),
            "sample": pred.sample,
            "filename": pred.filename,
            "status": "ERROR",
            "error": pred.error,
            "domain_guardrail": guardrail,
            "scientific_boundary_note": SCIENTIFIC_BOUNDARY_NOTE,
        }

    physics = run_v12_physics_supplement(
        x,
        y,
        pred.prediction if guardrail["ai_inference_allowed"] else "",
        confirmed_cu_ka=confirmed_cu_ka,
        material_scope=material_scope,
        run_lbpf=run_lbpf,
    )

    if guardrail["ai_inference_allowed"]:
        primary_classification: dict[str, Any] = {
            "status": "ACTIVE",
            "mode": pred.mode,
            "prediction": pred.prediction,
            "prediction_zh": pred.prediction_zh,
            "second_choice": pred.second_choice,
            "second_choice_zh": pred.second_choice_zh,
            "relative_score": pred.relative_score,
            "margin": pred.margin,
            "entropy_H": pred.entropy,
            "entropy_threshold": pred.entropy_threshold,
            "review_flagged": pred.review_flagged,
            "review_badge": pred.review_badge,
            "reference_grade": pred.reference_grade,
            "scores": pred.scores,
        }
    else:
        primary_classification = {
            "status": "BYPASSED_BY_GUARDRAIL",
            "blockers": guardrail["blockers"],
            "reasons_zh": guardrail["reasons_zh"],
            "note": "Frozen v1.1.0 AI classification withheld because applicability prerequisites were not met.",
        }

    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "software_version": PIEZOAI_V12_VERSION,
        "frozen_model_version": pred.head_version,
        "sample": pred.sample,
        "filename": pred.filename,
        "status": "OK",
        "format_name": pred.format_name,
        "scan_range_deg": list(pred.scan_range_deg) if pred.scan_range_deg else None,
        "points": pred.points,
        "coverage": pred.coverage,
        "domain_guardrail": guardrail,
        "primary_classification": primary_classification,
        "pseudocubic_200_profile": physics["pseudocubic_200_profile"],
        "conditional_physics_fit": physics["conditional_physics_fit"],
        "observed_top_peaks": physics["observed_top_peaks"],
        "scientific_boundary_note": SCIENTIFIC_BOUNDARY_NOTE,
    }


def save_v12_evidence_json(records: Sequence[dict[str, Any]], output_path: Path | str) -> Path:
    """Save unified v1.2.0 evidence records to a UTF-8 JSON file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "software_version": PIEZOAI_V12_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "count": len(records),
        "records": list(records),
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
