"""Standalone, web-free inference engine for PiezoAI v1.1.0.

Supports ONNX Runtime (default lightweight backend) and PyTorch (optional),
self-contained relative model-bundle loading with SHA-256 verification, and
ABO3 perovskite 5-crystal-system recognition (M/O/T/R/C) with calibrated
5-class Shannon entropy review guidance.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from piezoai_utils import (
    CLASSES,
    CLASSES_GENERAL,
    CLASS_LABELS_ZH,
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_GENERAL_ENTROPY_THRESHOLD,
    DEFAULT_MIN_COVERAGE,
    DEFAULT_SIDEHEAD_THRESHOLD,
    MIN_COVERAGE_BINS,
    MODEL_GRID,
    MODES,
    PiezoLinearHead,
    SIDEHEAD_MIN_BINS,
    SIDEHEAD_V4_FILENAME,
    SIDEHEAD_V4_SHA256,
    SIDEHEAD_WINDOW_DEG,
    SUPPORTED_EXTENSIONS,
    align_spectrum_to_model_grid,
    build_summary_csv_bytes,
    build_summary_xlsx_bytes,
    compute_energy_score,
    compute_shannon_entropy,
    evaluate_review_hint,
    parse_spectrum_bytes,
    prepare_main_model_input,
    prepare_sidehead_input,
    softmax_np,
    try_load_auxiliary_sidehead,
    verify_sha256,
)

PACKAGE_DIR = Path(__file__).resolve().parent
NAMES_EN = [c.title() for c in CLASSES]
NAMES_GENERAL_EN = [c.title() for c in CLASSES_GENERAL]
GENERAL7_HEAD_VERSION = "GEN4-V3.1-General7"

EXPORT_COLUMNS = [
    "样品名称",
    "状态",
    "分析模式",
    "预测晶系",
    "预测晶系(EN)",
    "次选晶系",
    "最高相对分(%)",
    "差值Margin(%)",
    "输出熵H",
    "杂相侧头分S",
    "触发来源",
    "复核提示",
    "窗口覆盖率(%)",
    "三斜(%)",
    "单斜(%)",
    "正交(%)",
    "四方(%)",
    "三方(%)",
    "六方(%)",
    "立方(%)",
    "扫描范围(2θ)",
    "解析格式",
    "提示说明",
]

# Fixed unified schema across both modes (alias retained for backwards compatibility).
EXPORT_COLUMNS_GENERAL = EXPORT_COLUMNS


def _validate_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {MODES}")
    return mode


@dataclass(frozen=True)
class PredictionResult:
    sample: str
    filename: str
    status: str
    error: str | None = None
    format_name: str = ""
    scan_range_deg: tuple[float, float] | None = None
    points: int = 0
    coverage: float | None = None
    prediction: str = ""
    prediction_zh: str = ""
    second_choice: str = ""
    second_choice_zh: str = ""
    relative_score: float | None = None
    margin: float | None = None
    entropy: float | None = None
    entropy_threshold: float | None = DEFAULT_ENTROPY_THRESHOLD
    entropy_flagged: bool = False
    sidehead_available: bool = False
    sidehead_score: float | None = None
    sidehead_threshold: float | None = DEFAULT_SIDEHEAD_THRESHOLD
    sidehead_flagged: bool = False
    trigger_source: str = ""
    review_mode: str = "entropy_only_fallback"
    review_level: str = "normal"
    review_badge: str = ""
    review_flagged: bool = False
    review_reasons: tuple[str, ...] = ()
    scores: dict[str, float] | None = None
    backend: str = "onnx"
    head_version: str = "PiezoAI-v1.1.0"
    mode: str = "piezo"
    alert_enabled: bool = True
    reference_grade: str = ""
    short_hint: str = ""
    review_guidance: tuple[str, ...] = ()

    def to_summary_row(self) -> dict[str, Any]:
        mode_zh = "通用无机(7晶系)" if self.mode == "general" else "压电陶瓷(5晶系)"
        if self.status != "OK" or self.scores is None:
            return {
                "样品名称": self.sample,
                "状态": "失败",
                "分析模式": mode_zh,
                "预测晶系": "",
                "预测晶系(EN)": "",
                "次选晶系": "",
                "最高相对分(%)": None,
                "差值Margin(%)": None,
                "输出熵H": "N/A" if self.mode == "general" else None,
                "杂相侧头分S": "N/A" if self.mode == "general" else None,
                "触发来源": "N/A" if self.mode == "general" else "读取/预处理失败",
                "复核提示": "N/A" if self.mode == "general" else "读取/预处理失败",
                "窗口覆盖率(%)": None,
                "三斜(%)": None,
                "单斜(%)": None,
                "正交(%)": None,
                "四方(%)": None,
                "三方(%)": None,
                "六方(%)": None,
                "立方(%)": None,
                "扫描范围(2θ)": "",
                "解析格式": "",
                "提示说明": self.error or "Unknown error",
            }
        sr = self.scan_range_deg

        def _pct(key: str) -> float | str:
            val = self.scores.get(key) if self.scores is not None else None
            return round(val * 100.0, 2) if val is not None else "N/A"

        if self.mode == "general" or not self.alert_enabled:
            ent_cell: Any = "N/A"
            sh_cell: Any = "N/A"
            trig_cell = "N/A"
            rev_cell = "N/A"
            reason_text = "通用模式未启用压电告警规则，仅作相对匹配分初筛"
        else:
            ent_cell = round(self.entropy or 0.0, 4)
            sh_cell = (
                round(self.sidehead_score, 4)
                if self.sidehead_available and self.sidehead_score is not None
                else None
            )
            trig_cell = self.trigger_source
            rev_cell = self.review_badge
            reason_text = "；".join(self.review_reasons) if self.review_reasons else "常规通过"

        return {
            "样品名称": self.sample,
            "状态": "成功",
            "分析模式": mode_zh,
            "预测晶系": self.prediction_zh,
            "预测晶系(EN)": self.prediction,
            "次选晶系": self.second_choice_zh,
            "最高相对分(%)": round((self.relative_score or 0.0) * 100.0, 2),
            "差值Margin(%)": round((self.margin or 0.0) * 100.0, 2),
            "输出熵H": ent_cell,
            "杂相侧头分S": sh_cell,
            "触发来源": trig_cell,
            "复核提示": rev_cell,
            "窗口覆盖率(%)": round((self.coverage or 0.0) * 100.0, 2),
            "三斜(%)": _pct("Triclinic"),
            "单斜(%)": _pct("Monoclinic"),
            "正交(%)": _pct("Orthorhombic"),
            "四方(%)": _pct("Tetragonal"),
            "三方(%)": _pct("Trigonal"),
            "六方(%)": _pct("Hexagonal"),
            "立方(%)": _pct("Cubic"),
            "扫描范围(2θ)": f"{sr[0]:.2f}-{sr[1]:.2f}" if sr else "",
            "解析格式": self.format_name,
            "提示说明": reason_text,
        }

    def to_dict(self) -> dict[str, Any]:
        if self.status != "OK" or self.scores is None:
            return {
                "sample": self.sample,
                "filename": self.filename,
                "mode": self.mode,
                "alert_enabled": self.alert_enabled,
                "status": "ERROR",
                "error": self.error or "Unknown error",
            }
        sr = self.scan_range_deg
        supported_en = NAMES_GENERAL_EN if self.mode == "general" else NAMES_EN
        return {
            "sample": self.sample,
            "filename": self.filename,
            "mode": self.mode,
            "alert_enabled": self.alert_enabled,
            "status": "OK",
            "format": self.format_name,
            "scan_range_deg": [round(sr[0], 4), round(sr[1], 4)] if sr else None,
            "points": self.points,
            "prediction": self.prediction,
            "prediction_zh": self.prediction_zh,
            "second_choice": self.second_choice,
            "second_choice_zh": self.second_choice_zh,
            "reference_grade": self.reference_grade,
            "short_hint": self.short_hint,
            "relative_class_score": self.relative_score,
            "score_margin": self.margin,
            "entropy": self.entropy if self.alert_enabled else None,
            "entropy_threshold": self.entropy_threshold if self.alert_enabled else None,
            "entropy_flagged": self.entropy_flagged if self.alert_enabled else False,
            "sidehead_available": self.sidehead_available if self.alert_enabled else False,
            "sidehead_score": self.sidehead_score if self.alert_enabled else None,
            "sidehead_threshold": self.sidehead_threshold if self.alert_enabled else None,
            "sidehead_flagged": self.sidehead_flagged if self.alert_enabled else False,
            "trigger_source": self.trigger_source if self.alert_enabled else "N/A",
            "review_mode": self.review_mode,
            "review_level": self.review_level if self.alert_enabled else "N/A",
            "review_badge": self.review_badge if self.alert_enabled else "N/A",
            "review_flagged": self.review_flagged if self.alert_enabled else False,
            "review_reasons": list(self.review_reasons) if self.alert_enabled else [],
            "review_guidance": list(self.review_guidance) if self.alert_enabled else [],
            "coverage": self.coverage,
            "confidence_calibrated": False,
            "supported_classes": supported_en,
            "head_version": self.head_version,
            "backend": self.backend,
            "scores": self.scores,
            "deployment_status": "deployed_official_release",
        }


def _resolve_model_dir(model_dir: Path | str | None) -> Path:
    if model_dir is not None:
        return Path(model_dir).resolve()
    candidate = PACKAGE_DIR / "models"
    if (candidate / "model_bundle.json").is_file():
        return candidate
    return PACKAGE_DIR


def _load_bundle_manifest(model_dir: Path) -> dict[str, Any]:
    bundle_path = model_dir / "model_bundle.json"
    if bundle_path.is_file():
        return json.loads(bundle_path.read_text(encoding="utf-8"))
    legacy_path = model_dir / "deployment.json"
    if legacy_path.is_file():
        cfg = json.loads(legacy_path.read_text(encoding="utf-8"))
        return {
            "schema_version": "legacy-deployment-v1",
            "version": cfg["version"],
            "status": cfg["status"],
            "supported_classes": cfg["classes"],
            "min_observed_training_coverage": cfg["min_observed_training_coverage"],
            "min_coverage_bins": MIN_COVERAGE_BINS,
            "default_entropy_threshold": DEFAULT_ENTROPY_THRESHOLD,
            "default_sidehead_threshold": DEFAULT_SIDEHEAD_THRESHOLD,
            "sidehead_window_deg": list(SIDEHEAD_WINDOW_DEG),
            "sidehead_min_bins": SIDEHEAD_MIN_BINS,
            "sidehead_version": "PiezoAI-Sidehead-v4-S12-5SeedEnsemble",
            "artifacts": {
                "head_npz": {
                    "filename": cfg["head_path"],
                    "sha256": cfg["head_sha256"],
                    "optional": False,
                },
                "encoder_pt": {
                    "filename": cfg["encoder_path"],
                    "sha256": cfg["encoder_sha256"],
                    "optional": True,
                },
                "sidehead_pt": {
                    "filename": SIDEHEAD_V4_FILENAME,
                    "sha256": SIDEHEAD_V4_SHA256,
                    "optional": True,
                },
            },
        }
    raise FileNotFoundError(
        f"Neither model_bundle.json nor deployment.json found in {model_dir}"
    )


def _find_artifact(model_dir: Path, filename: str) -> Path:
    p1 = model_dir / filename
    if p1.is_file():
        return p1
    p2 = model_dir.parent / filename
    if p2.is_file():
        return p2
    return p1


class PiezoAIPredictor:
    """Self-contained PXRD predictor (piezo 5-system M/O/T/R/C + optional general 7-system)."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        *,
        backend: str = "auto",
        mode: str = "piezo",
        entropy_threshold: float | None = None,
        general_entropy_threshold: float | None = None,
        sidehead_threshold: float | None = None,
        num_threads: int = 4,
    ) -> None:
        if backend not in ("auto", "onnx", "pytorch"):
            raise ValueError(f"Unsupported backend {backend!r}; expected auto, onnx, or pytorch")
        self.mode = _validate_mode(mode)
        self.model_dir = _resolve_model_dir(model_dir)
        self.bundle = _load_bundle_manifest(self.model_dir)
        self.artifacts: dict[str, Any] = self.bundle["artifacts"]
        self.head_version = str(self.bundle["version"])
        if tuple(self.bundle["supported_classes"]) != CLASSES:
            raise ValueError("Model bundle class order does not match the classifier")
        self.min_coverage = float(
            self.bundle.get("min_observed_training_coverage", DEFAULT_MIN_COVERAGE)
        )
        self.min_coverage_bins = int(self.bundle.get("min_coverage_bins", MIN_COVERAGE_BINS))
        self.entropy_threshold = float(
            self.bundle.get("default_entropy_threshold", DEFAULT_ENTROPY_THRESHOLD)
            if entropy_threshold is None
            else entropy_threshold
        )
        bundle_gen_eth = float(
            self.bundle.get("general_default_entropy_threshold", DEFAULT_GENERAL_ENTROPY_THRESHOLD)
        )
        self.general_entropy_threshold = float(
            bundle_gen_eth if general_entropy_threshold is None else general_entropy_threshold
        )
        self.sidehead_threshold = float(
            DEFAULT_SIDEHEAD_THRESHOLD
            if sidehead_threshold is None
            else sidehead_threshold
        )
        sh_win = self.bundle.get("sidehead_window_deg", list(SIDEHEAD_WINDOW_DEG))
        self.sidehead_window_deg = (float(sh_win[0]), float(sh_win[1]))
        self.sidehead_min_bins = int(self.bundle.get("sidehead_min_bins", SIDEHEAD_MIN_BINS))
        self.num_threads = max(1, int(num_threads))

        head_meta = self.artifacts["head_npz"]
        head_path = _find_artifact(self.model_dir, head_meta["filename"])
        if not head_path.is_file():
            raise FileNotFoundError(
                f"PiezoAI model weights not found at {head_path}. "
                "Private model weights are omitted from the public repository; "
                "see examples/public_piezoai_demo.py for a synthetic-data walkthrough."
            )
        self.head = PiezoLinearHead(head_path, head_meta["sha256"])

        self.backend = self._select_backend(backend)
        self._ort_backbone = None
        self._ort_general7 = None
        self._ort_sidehead = None
        self._pt_encoder = None
        self._pt_sidehead = None

        if self.backend == "onnx":
            self._init_onnx()
        else:
            self._init_pytorch()

        if self.mode == "general" and not self.general7_loaded:
            raise FileNotFoundError(
                f"General 7-crystal-system ONNX head not found in {self.model_dir}"
            )

    def _select_backend(self, requested: str) -> str:
        bb_meta = self.artifacts.get("backbone_onnx")
        has_onnx_file = bool(bb_meta and _find_artifact(self.model_dir, bb_meta["filename"]).is_file())
        if requested == "onnx":
            if not has_onnx_file:
                raise FileNotFoundError(f"ONNX backbone not found in {self.model_dir}")
            return "onnx"
        if requested == "pytorch":
            return "pytorch"
        # auto: prefer lightweight onnxruntime when available
        if has_onnx_file:
            try:
                import onnxruntime  # noqa: F401

                return "onnx"
            except ImportError:
                pass
        return "pytorch"

    def _init_onnx(self) -> None:
        import onnxruntime as ort

        bb_meta = self.artifacts["backbone_onnx"]
        bb_path = _find_artifact(self.model_dir, bb_meta["filename"])
        verify_sha256(bb_path, bb_meta["sha256"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        self._ort_backbone = ort.InferenceSession(
            str(bb_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        g7_meta = self.artifacts.get("general7_onnx")
        if g7_meta:
            g7_path = _find_artifact(self.model_dir, g7_meta["filename"])
            if g7_path.is_file():
                verify_sha256(g7_path, g7_meta["sha256"])
                self._ort_general7 = ort.InferenceSession(
                    str(g7_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )

        sh_meta = self.artifacts.get("sidehead_onnx")
        if sh_meta:
            sh_path = _find_artifact(self.model_dir, sh_meta["filename"])
            if sh_path.is_file():
                verify_sha256(sh_path, sh_meta["sha256"])
                self._ort_sidehead = ort.InferenceSession(
                    str(sh_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )

    def _init_pytorch(self) -> None:
        import torch

        src_dir = PACKAGE_DIR.parents[1] / "xrd_robustness" / "src"
        if src_dir.is_dir() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        from xrd_robustness.gen4.model import Gen4ModelConfig, Gen4MultiTaskModel

        enc_meta = self.artifacts["encoder_pt"]
        enc_path = _find_artifact(self.model_dir, enc_meta["filename"])
        verify_sha256(enc_path, enc_meta["sha256"])

        model = Gen4MultiTaskModel(Gen4ModelConfig(backbone="resnet18_mt"))
        model.load_state_dict(
            torch.load(enc_path, map_location="cpu", weights_only=False)["model"],
            strict=True,
        )
        model.eval()
        model.requires_grad_(False)
        torch.set_num_threads(self.num_threads)
        self._pt_encoder = model

        sh_meta = self.artifacts.get("sidehead_pt")
        if sh_meta:
            sh_filename = sh_meta["filename"]
            sh_sha = sh_meta["sha256"]
            sh_dir = self.model_dir if (self.model_dir / sh_filename).is_file() else self.model_dir.parent
            self._pt_sidehead = try_load_auxiliary_sidehead(
                sh_dir,
                expected_encoder_sha256=enc_meta["sha256"],
                expected_head_sha256=self.artifacts["head_npz"]["sha256"],
                filename=sh_filename,
                expected_sidehead_sha256=sh_sha,
            )

    @property
    def sidehead_loaded(self) -> bool:
        return (self._ort_sidehead is not None) or (self._pt_sidehead is not None)

    @property
    def general7_loaded(self) -> bool:
        if self._ort_general7 is not None:
            return True
        return bool(
            self._pt_encoder is not None
            and self.bundle.get("general7_enabled", False)
        )

    @property
    def sidehead_version(self) -> str | None:
        if not self.sidehead_loaded:
            return None
        if self._pt_sidehead is not None:
            return self._pt_sidehead.version
        return str(self.bundle.get("sidehead_version", "PiezoAI-Sidehead-v4-S12-5SeedEnsemble"))

    def review_mode_for(self, sidehead_available: bool) -> str:
        if sidehead_available:
            return "plan_d_dual_gate"
        if self.bundle.get("review_mode") == "entropy_only_calibrated":
            return "entropy_only_calibrated"
        return "entropy_only_fallback"

    def verify_integrity(self) -> dict[str, Any]:
        """Return active backend, mode, head availability, and verified manifest metadata."""
        return {
            "version": self.head_version,
            "mode": self.mode,
            "backend": self.backend,
            "model_dir": str(self.model_dir),
            "supported_classes": list(CLASSES_GENERAL if self.mode == "general" else CLASSES),
            "piezo_supported_classes": list(CLASSES),
            "general_supported_classes": list(CLASSES_GENERAL),
            "general7_loaded": self.general7_loaded,
            "sidehead_loaded": self.sidehead_loaded,
            "sidehead_version": self.sidehead_version,
            "entropy_threshold": self.entropy_threshold,
            "general_entropy_threshold": self.general_entropy_threshold,
            "sidehead_threshold": self.sidehead_threshold,
        }

    def _default_entropy_for_mode(self, mode: str) -> float:
        return self.general_entropy_threshold if mode == "general" else self.entropy_threshold

    def _head_version_for_mode(self, mode: str) -> str:
        return GENERAL7_HEAD_VERSION if mode == "general" else self.head_version

    def _run_batch(
        self,
        main_batch: list[np.ndarray],
        spectra_tv: list[tuple[np.ndarray, np.ndarray]],
        *,
        mode: str = "piezo",
    ) -> tuple[np.ndarray, list[float | None]]:
        active_mode = _validate_mode(mode)
        x_main = np.concatenate(main_batch, axis=0).astype(np.float32, copy=False)
        if active_mode == "general":
            if not self.general7_loaded:
                raise RuntimeError("General mode is unavailable for this model bundle")
            if self.backend == "onnx":
                if self._ort_general7 is None:
                    raise RuntimeError("通用无机 7 晶系模型头（gen4_general7_head.onnx）未加载")
                assert self._ort_backbone is not None
                feats = self._ort_backbone.run(None, {"spectrum": x_main})[0]
                logits_7 = self._ort_general7.run(
                    None, {"features": feats.astype(np.float32, copy=False)}
                )[0]
                return softmax_np(logits_7), [None] * len(spectra_tv)

            import torch

            assert self._pt_encoder is not None
            with torch.inference_mode():
                logits_7 = self._pt_encoder(torch.from_numpy(x_main))["cs_logits"].cpu().numpy()
            return softmax_np(logits_7), [None] * len(spectra_tv)

        if self.backend == "onnx":
            assert self._ort_backbone is not None
            feats = self._ort_backbone.run(None, {"spectrum": x_main})[0]
            all_scores = self.head.scores(feats)
            sidehead_scores: list[float | None] = [None] * len(spectra_tv)
            if self._ort_sidehead is not None:
                valid_pos: list[int] = []
                sh_inputs: list[np.ndarray] = []
                for idx, (t, v) in enumerate(spectra_tv):
                    z = prepare_sidehead_input(
                        t,
                        v,
                        grid=MODEL_GRID,
                        window_deg=self.sidehead_window_deg,
                        min_bins=self.sidehead_min_bins,
                    )
                    if z is not None:
                        valid_pos.append(idx)
                        sh_inputs.append(z)
                if sh_inputs:
                    x_sh = np.concatenate(sh_inputs, axis=0).astype(np.float32, copy=False)
                    sh_feats, s1, s2 = self._ort_backbone.run(None, {"spectrum": x_sh})
                    logits_4 = self.head.logits(sh_feats)
                    probs_4 = self.head.scores(sh_feats)
                    ent_vec = np.array(
                        [compute_shannon_entropy(r) for r in probs_4], dtype=np.float32
                    )[:, None]
                    eng_vec = compute_energy_score(logits_4).astype(np.float32)[:, None]
                    fx = np.concatenate([s1, s2, ent_vec, eng_vec], axis=1).astype(np.float32)
                    sh_preds = self._ort_sidehead.run(None, {"sidehead_features": fx})[0]
                    for pos, sc in zip(valid_pos, sh_preds):
                        sidehead_scores[pos] = float(sc)
            return all_scores, sidehead_scores

        import torch

        assert self._pt_encoder is not None
        with torch.inference_mode():
            feats = self._pt_encoder(torch.from_numpy(x_main))["features"].cpu().numpy()
            all_scores = self.head.scores(feats)
        if self._pt_sidehead is not None:
            sidehead_scores = self._pt_sidehead.score_spectra_20_80(
                self._pt_encoder,
                self.head,
                spectra_tv,
                MODEL_GRID,
                align_spectrum_to_model_grid,
            )
        else:
            sidehead_scores = [None] * len(spectra_tv)
        return all_scores, sidehead_scores

    def _build_ok_result(
        self,
        *,
        sample: str,
        filename: str,
        format_name: str,
        t: np.ndarray,
        coverage: float,
        scores_vec: np.ndarray,
        sidehead_score: float | None,
        entropy_threshold: float,
        sidehead_threshold: float,
        mode: str = "piezo",
    ) -> PredictionResult:
        active_mode = _validate_mode(mode)
        active_classes = CLASSES_GENERAL if active_mode == "general" else CLASSES
        active_names_en = NAMES_GENERAL_EN if active_mode == "general" else NAMES_EN
        review = evaluate_review_hint(
            scores_vec,
            active_classes,
            coverage=coverage,
            min_coverage=self.min_coverage,
            entropy_threshold=entropy_threshold,
            sidehead_score=None if active_mode == "general" else sidehead_score,
            sidehead_threshold=sidehead_threshold,
            mode=active_mode,
        )
        top1_cls = review["top1_class"]
        top2_cls = review["top2_class"]
        if active_mode == "general":
            return PredictionResult(
                sample=sample,
                filename=filename,
                status="OK",
                format_name=format_name,
                scan_range_deg=(float(t[0]), float(t[-1])),
                points=int(len(t)),
                coverage=float(coverage),
                prediction=top1_cls.title(),
                prediction_zh=CLASS_LABELS_ZH[top1_cls],
                second_choice=top2_cls.title(),
                second_choice_zh=CLASS_LABELS_ZH[top2_cls],
                relative_score=float(review["top1_score"]),
                margin=float(review["margin"]),
                entropy=None,
                entropy_threshold=None,
                entropy_flagged=False,
                sidehead_available=False,
                sidehead_score=None,
                sidehead_threshold=None,
                sidehead_flagged=False,
                trigger_source="N/A",
                review_mode="general_no_alert",
                review_level="N/A",
                review_badge="N/A",
                review_flagged=False,
                review_reasons=(),
                scores=dict(zip(active_names_en, map(float, scores_vec))),
                backend=self.backend,
                head_version=self._head_version_for_mode(active_mode),
                mode=active_mode,
                alert_enabled=False,
                reference_grade="N/A",
                short_hint="N/A",
                review_guidance=(),
            )

        review_mode = self.review_mode_for(review["sidehead_available"])
        return PredictionResult(
            sample=sample,
            filename=filename,
            status="OK",
            format_name=format_name,
            scan_range_deg=(float(t[0]), float(t[-1])),
            points=int(len(t)),
            coverage=float(coverage),
            prediction=top1_cls.title(),
            prediction_zh=CLASS_LABELS_ZH[top1_cls],
            second_choice=top2_cls.title(),
            second_choice_zh=CLASS_LABELS_ZH[top2_cls],
            relative_score=float(review["top1_score"]),
            margin=float(review["margin"]),
            entropy=float(review["entropy"]),
            entropy_threshold=float(review["entropy_threshold"]),
            entropy_flagged=bool(review["entropy_flagged"]),
            sidehead_available=bool(review["sidehead_available"]),
            sidehead_score=review["sidehead_score"],
            sidehead_threshold=float(review["sidehead_threshold"]),
            sidehead_flagged=bool(review["sidehead_flagged"]),
            trigger_source=str(review["trigger_source"]),
            review_mode=review_mode,
            review_level=str(review["level"]),
            review_badge=str(review["badge"]),
            review_flagged=bool(review["entropy_flagged"] or review["sidehead_flagged"]),
            review_reasons=tuple(review["reasons"]),
            scores=dict(zip(active_names_en, map(float, scores_vec))),
            backend=self.backend,
            head_version=self._head_version_for_mode(active_mode),
            mode=active_mode,
            alert_enabled=True,
            reference_grade=str(review["reference_grade"]),
            short_hint=str(review["short_hint"]),
            review_guidance=tuple(review["guidance"]),
        )

    def predict_spectrum(
        self,
        two_theta: np.ndarray,
        intensity: np.ndarray,
        *,
        sample_name: str = "spectrum",
        filename: str = "",
        format_name: str = "Array",
        mode: str | None = None,
        entropy_threshold: float | None = None,
        sidehead_threshold: float | None = None,
    ) -> PredictionResult:
        active_mode = _validate_mode(self.mode if mode is None else mode)
        eth = self._default_entropy_for_mode(active_mode) if entropy_threshold is None else float(entropy_threshold)
        sth = self.sidehead_threshold if sidehead_threshold is None else float(sidehead_threshold)
        try:
            t = np.asarray(two_theta, dtype=np.float64)
            v = np.asarray(intensity, dtype=np.float64)
            if t.ndim != 1 or v.ndim != 1 or len(t) != len(v) or len(t) <= 20:
                raise ValueError("有效衍射点数不足（需大于 20 个点）")
            if not (np.isfinite(t).all() and np.isfinite(v).all()):
                raise ValueError("谱图包含 NaN 或无穷大数值")
            if not np.all(np.diff(t) > 0):
                raise ValueError("2θ 角度必须严格递增")
            if float(np.ptp(v)) <= 0.0:
                raise ValueError("谱图强度为常数（平直谱）")
            x_aligned, coverage = prepare_main_model_input(
                t, v, grid=MODEL_GRID, min_bins=self.min_coverage_bins
            )
            scores_mat, sh_list = self._run_batch([x_aligned], [(t, v)], mode=active_mode)
            return self._build_ok_result(
                sample=sample_name,
                filename=filename or sample_name,
                format_name=format_name,
                t=t,
                coverage=coverage,
                scores_vec=scores_mat[0],
                sidehead_score=sh_list[0],
                entropy_threshold=eth,
                sidehead_threshold=sth,
                mode=active_mode,
            )
        except Exception as exc:
            return PredictionResult(
                sample=sample_name,
                filename=filename or sample_name,
                status="ERROR",
                error=str(exc),
                entropy_threshold=None if active_mode == "general" else eth,
                sidehead_threshold=None if active_mode == "general" else sth,
                backend=self.backend,
                head_version=self._head_version_for_mode(active_mode),
                mode=active_mode,
                alert_enabled=(active_mode != "general"),
                reference_grade="N/A" if active_mode == "general" else "读取失败",
                short_hint="N/A" if active_mode == "general" else "读取/预处理失败",
            )

    def predict_batch_bytes(
        self,
        items: Sequence[tuple[bytes, str, str | None]],
        *,
        mode: str | None = None,
        entropy_threshold: float | None = None,
        sidehead_threshold: float | None = None,
    ) -> list[PredictionResult]:
        active_mode = _validate_mode(self.mode if mode is None else mode)
        eth = self._default_entropy_for_mode(active_mode) if entropy_threshold is None else float(entropy_threshold)
        sth = self.sidehead_threshold if sidehead_threshold is None else float(sidehead_threshold)

        results: list[PredictionResult | None] = [None] * len(items)
        valid_indices: list[int] = []
        main_batch: list[np.ndarray] = []
        spectra_tv: list[tuple[np.ndarray, np.ndarray]] = []
        meta_list: list[tuple[str, str, str, float]] = []

        for idx, (raw, filename, custom_name) in enumerate(items):
            sample = custom_name.strip() if (custom_name and custom_name.strip()) else Path(filename).name
            try:
                spec = parse_spectrum_bytes(raw, filename)
                x_aligned, coverage = prepare_main_model_input(
                    spec.two_theta,
                    spec.intensity,
                    grid=MODEL_GRID,
                    min_bins=self.min_coverage_bins,
                )
                valid_indices.append(idx)
                main_batch.append(x_aligned)
                spectra_tv.append((spec.two_theta, spec.intensity))
                meta_list.append((sample, filename, spec.format_name, coverage))
            except Exception as exc:
                results[idx] = PredictionResult(
                    sample=sample,
                    filename=filename,
                    status="ERROR",
                    error=str(exc),
                    entropy_threshold=None if active_mode == "general" else eth,
                    sidehead_threshold=None if active_mode == "general" else sth,
                    backend=self.backend,
                    head_version=self._head_version_for_mode(active_mode),
                    mode=active_mode,
                    alert_enabled=(active_mode != "general"),
                    reference_grade="N/A" if active_mode == "general" else "读取失败",
                    short_hint="N/A" if active_mode == "general" else "读取/预处理失败",
                )

        if main_batch:
            scores_mat, sh_list = self._run_batch(main_batch, spectra_tv, mode=active_mode)
            for batch_pos, item_idx in enumerate(valid_indices):
                sample, filename, fmt_name, coverage = meta_list[batch_pos]
                t, _ = spectra_tv[batch_pos]
                results[item_idx] = self._build_ok_result(
                    sample=sample,
                    filename=filename,
                    format_name=fmt_name,
                    t=t,
                    coverage=coverage,
                    scores_vec=scores_mat[batch_pos],
                    sidehead_score=sh_list[batch_pos],
                    entropy_threshold=eth,
                    sidehead_threshold=sth,
                    mode=active_mode,
                )

        return [r for r in results if r is not None]

    def predict_bytes(
        self,
        raw: bytes,
        filename: str = "",
        *,
        sample_name: str | None = None,
        mode: str | None = None,
        entropy_threshold: float | None = None,
        sidehead_threshold: float | None = None,
    ) -> PredictionResult:
        return self.predict_batch_bytes(
            [(raw, filename, sample_name)],
            mode=mode,
            entropy_threshold=entropy_threshold,
            sidehead_threshold=sidehead_threshold,
        )[0]

    def predict_file(
        self,
        path: Path | str,
        *,
        sample_name: str | None = None,
        mode: str | None = None,
    ) -> PredictionResult:
        active_mode = _validate_mode(self.mode if mode is None else mode)
        p = Path(path)
        try:
            raw = p.read_bytes()
        except OSError as exc:
            return PredictionResult(
                sample=sample_name or p.name,
                filename=p.name,
                status="ERROR",
                error=str(exc),
                entropy_threshold=(
                    None if active_mode == "general" else self._default_entropy_for_mode(active_mode)
                ),
                sidehead_threshold=None if active_mode == "general" else self.sidehead_threshold,
                backend=self.backend,
                head_version=self._head_version_for_mode(active_mode),
                mode=active_mode,
                alert_enabled=(active_mode != "general"),
                reference_grade="N/A" if active_mode == "general" else "读取失败",
                short_hint="N/A" if active_mode == "general" else "读取/预处理失败",
            )
        return self.predict_bytes(raw, p.name, sample_name=sample_name or p.name, mode=active_mode)

    def predict_paths(
        self,
        paths: Sequence[Path | str],
        *,
        recursive: bool = False,
        mode: str | None = None,
    ) -> list[PredictionResult]:
        active_mode = _validate_mode(self.mode if mode is None else mode)
        files = collect_input_files(paths, recursive=recursive)
        items: list[tuple[bytes, str, str | None]] = []
        read_errors: dict[int, PredictionResult] = {}
        ok_positions: list[int] = []

        for idx, file_path in enumerate(files):
            try:
                items.append((file_path.read_bytes(), file_path.name, file_path.name))
                ok_positions.append(idx)
            except OSError as exc:
                read_errors[idx] = PredictionResult(
                    sample=file_path.name,
                    filename=file_path.name,
                    status="ERROR",
                    error=str(exc),
                    entropy_threshold=(
                        None if active_mode == "general" else self._default_entropy_for_mode(active_mode)
                    ),
                    sidehead_threshold=None if active_mode == "general" else self.sidehead_threshold,
                    backend=self.backend,
                    head_version=self._head_version_for_mode(active_mode),
                    mode=active_mode,
                    alert_enabled=(active_mode != "general"),
                    reference_grade="N/A" if active_mode == "general" else "读取失败",
                    short_hint="N/A" if active_mode == "general" else "读取/预处理失败",
                )

        batch_preds = self.predict_batch_bytes(items, mode=active_mode) if items else []
        out: list[PredictionResult | None] = [None] * len(files)
        for idx, err_res in read_errors.items():
            out[idx] = err_res
        for pos, pred in zip(ok_positions, batch_preds):
            out[pos] = pred
        return [r for r in out if r is not None]


def collect_input_files(
    paths: Sequence[Path | str],
    *,
    recursive: bool = False,
) -> list[Path]:
    """Expand files and directories into a sorted list of supported XRD spectrum files."""
    exts = {f".{ext.lower()}" for ext in SUPPORTED_EXTENSIONS}
    collected: list[Path] = []
    seen: set[Path] = set()

    for raw_p in paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                collected.append(p)
        elif p.is_dir():
            iterator = p.rglob("*") if recursive else p.iterdir()
            candidates = sorted(
                (c for c in iterator if c.is_file() and c.suffix.lower() in exts),
                key=lambda item: str(item).lower(),
            )
            for c in candidates:
                rc = c.resolve()
                if rc not in seen:
                    seen.add(rc)
                    collected.append(c)
    return collected


def save_predictions(
    results: Sequence[PredictionResult],
    *,
    csv_path: Path | str | None = None,
    json_path: Path | str | None = None,
    xlsx_path: Path | str | None = None,
    predictor: PiezoAIPredictor | None = None,
) -> dict[str, Path]:
    """Write prediction summary outputs to UTF-8 BOM CSV, JSON, and/or XLSX with unified fixed columns."""
    written: dict[str, Path] = {}
    summary_rows = [r.to_summary_row() for r in results]
    any_general = any(r.mode == "general" for r in results)
    active_mode = (
        "general"
        if (any_general or (not results and predictor is not None and predictor.mode == "general"))
        else "piezo"
    )
    export_cols = EXPORT_COLUMNS

    if csv_path is not None:
        p = Path(csv_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(build_summary_csv_bytes(summary_rows, export_cols))
        written["csv"] = p

    if xlsx_path is not None:
        p = Path(xlsx_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(build_summary_xlsx_bytes(summary_rows, export_cols))
        written["xlsx"] = p

    if json_path is not None:
        p = Path(json_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        ok_count = sum(1 for r in results if r.status == "OK")
        err_count = len(results) - ok_count
        alert_enabled = active_mode != "general"
        head_ver = (
            GENERAL7_HEAD_VERSION
            if active_mode == "general"
            else (predictor.head_version if predictor else (results[0].head_version if results else None))
        )
        payload: dict[str, Any] = {
            "mode": active_mode,
            "alert_enabled": alert_enabled,
            "head_version": head_ver,
            "backend": predictor.backend if predictor else (results[0].backend if results else "onnx"),
            "general7_loaded": predictor.general7_loaded if predictor else (active_mode == "general"),
            "entropy_threshold": (
                None
                if not alert_enabled
                else (
                    results[0].entropy_threshold
                    if results
                    else (predictor.entropy_threshold if predictor else DEFAULT_ENTROPY_THRESHOLD)
                )
            ),
            "sidehead_loaded": (
                False
                if not alert_enabled
                else (predictor.sidehead_loaded if predictor else any(r.sidehead_available for r in results))
            ),
            "sidehead_version": (
                None if not alert_enabled else (predictor.sidehead_version if predictor else None)
            ),
            "sidehead_threshold": (
                None
                if not alert_enabled
                else (
                    predictor.sidehead_threshold
                    if predictor
                    else (results[0].sidehead_threshold if results else DEFAULT_SIDEHEAD_THRESHOLD)
                )
            ),
            "total": len(results),
            "ok": ok_count,
            "errors": err_count,
            "results": [r.to_dict() for r in results],
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written["json"] = p

    return written
