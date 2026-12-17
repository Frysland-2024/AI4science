"""Export PiezoAI v1.1.0 ABO3 5-class fine-tuned backbone to self-contained ONNX."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

DEPLOY_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEPLOY_DIR.parents[1]
SRC_DIR = REPO_ROOT / "xrd_robustness" / "src"
for _p in (str(DEPLOY_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from piezoai_utils import (  # noqa: E402
    CLASSES,
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_MIN_COVERAGE,
    MIN_COVERAGE_BINS,
    MODEL_GRID,
    MODEL_GRID_POINTS,
    MODEL_GRID_START,
    MODEL_GRID_STEP,
    PiezoLinearHead4,
    compute_shannon_entropy,
    prepare_main_model_input,
    verify_sha256,
)
from xrd_robustness.gen4.model import Gen4ModelConfig, Gen4MultiTaskModel  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stage_stats_onnx(y: torch.Tensor) -> torch.Tensor:
    x = y.float()
    mean = x.mean(dim=-1)
    centered = x - mean.unsqueeze(-1)
    var_unbiased = (centered * centered).sum(dim=-1) / float(x.shape[-1] - 1)
    std = torch.sqrt(torch.clamp(var_unbiased, min=0.0))
    amax = x.amax(dim=-1)
    diff_abs_mean = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(dim=-1)
    st = torch.cat([mean, std, amax, diff_abs_mean], dim=1)
    return F.normalize(st, dim=1)


class _BackboneExportWrapper(nn.Module):
    """Pruned inference-only wrapper around Gen4MultiTaskModel backbone + stage stats."""

    def __init__(self, encoder: Gen4MultiTaskModel) -> None:
        super().__init__()
        self.stem = encoder.stem
        self.stages = encoder.stages
        self.head_proj = encoder.head_proj
        self.feat_norm = encoder.feat_norm

    def forward(self, spectrum: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = spectrum.unsqueeze(1)
        x = self.stem(x)
        s1: torch.Tensor | None = None
        s2: torch.Tensor | None = None
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            if idx == 1:
                s1 = _stage_stats_onnx(x)
            elif idx == 2:
                s2 = _stage_stats_onnx(x)
        if x.shape[-1] > 16:
            x = F.avg_pool1d(x, kernel_size=2, stride=2, ceil_mode=True)
        feat_map = self.head_proj(x)
        features = self.feat_norm(torch.flatten(feat_map, 1))
        assert s1 is not None and s2 is not None
        return features, s1, s2


def _load_pytorch_components() -> tuple[dict[str, Any], Gen4MultiTaskModel, PiezoLinearHead4]:
    cfg = json.loads((DEPLOY_DIR / "deployment.json").read_text(encoding="utf-8"))
    ck_path = DEPLOY_DIR / cfg["encoder_path"]
    verify_sha256(ck_path, cfg["encoder_sha256"])
    encoder = Gen4MultiTaskModel(Gen4ModelConfig(backbone="resnet18_mt"))
    encoder.load_state_dict(
        torch.load(ck_path, map_location="cpu", weights_only=False)["model"], strict=True
    )
    encoder.eval()
    encoder.requires_grad_(False)
    head = PiezoLinearHead4(DEPLOY_DIR / cfg["head_path"], cfg["head_sha256"])
    return cfg, encoder, head


def _synthetic_batch_spectra() -> list[tuple[np.ndarray, np.ndarray]]:
    t = MODEL_GRID.copy()
    specs = []
    peaks_list = (
        ((31.5, 1600.0), (45.2, 1200.0), (56.1, 700.0)),
        ((22.4, 900.0), (38.7, 1500.0), (44.8, 1100.0), (45.5, 1300.0)),
        ((28.2, 420.0), (31.8, 1800.0), (39.1, 950.0), (55.8, 640.0)),
        ((21.9, 1100.0), (31.4, 1900.0), (38.9, 800.0), (65.4, 550.0)),
        ((21.8, 1000.0), (31.2, 1750.0), (31.5, 1500.0), (44.9, 1150.0), (45.4, 950.0)),
    )
    for peaks in peaks_list:
        v = np.full_like(t, 80.0)
        for pos, amp in peaks:
            v = v + amp * np.exp(-0.5 * ((t - pos) / 0.14) ** 2)
        specs.append((t, v))
    return specs


def verify_onnx_parity(
    models_dir: Path | None = None,
    tol: float = 1e-5,
    composed_tol: float = 5e-5,
) -> dict[str, Any]:
    target_dir = Path(models_dir) if models_dir else (DEPLOY_DIR / "models")
    bundle_path = target_dir / "model_bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    artifacts = bundle["artifacts"]

    backbone_onnx = target_dir / artifacts["backbone_onnx"]["filename"]
    head_npz = target_dir / artifacts["head_npz"]["filename"]

    verify_sha256(backbone_onnx, artifacts["backbone_onnx"]["sha256"])
    verify_sha256(head_npz, artifacts["head_npz"]["sha256"])
    onnx.checker.check_model(str(backbone_onnx))

    _, encoder, head = _load_pytorch_components()
    head_bundle = PiezoLinearHead4(head_npz, artifacts["head_npz"]["sha256"])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess_bb = ort.InferenceSession(str(backbone_onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    spectra = _synthetic_batch_spectra()
    main_inputs = np.concatenate([prepare_main_model_input(t, v)[0] for t, v in spectra], axis=0)

    max_feat_err = 0.0
    mean_feat_err = 0.0
    max_logit_err = 0.0
    max_score_err = 0.0
    max_ent_err = 0.0

    for batch_slice in (slice(0, 1), slice(0, len(spectra))):
        xb = main_inputs[batch_slice]
        with torch.inference_mode():
            pt_feats = encoder(torch.from_numpy(xb))["features"].cpu().numpy()
        pt_logits = head.logits(pt_feats)
        pt_scores = head.scores(pt_feats)
        pt_ent = np.array([compute_shannon_entropy(r) for r in pt_scores], dtype=np.float64)

        ort_feats, _, _ = sess_bb.run(None, {"spectrum": xb})
        ort_logits = head_bundle.logits(ort_feats)
        ort_scores = head_bundle.scores(ort_feats)
        ort_ent = np.array([compute_shannon_entropy(r) for r in ort_scores], dtype=np.float64)

        max_feat_err = max(max_feat_err, float(np.max(np.abs(pt_feats - ort_feats))))
        mean_feat_err = max(mean_feat_err, float(np.mean(np.abs(pt_feats - ort_feats))))
        max_logit_err = max(max_logit_err, float(np.max(np.abs(pt_logits - ort_logits))))
        max_score_err = max(max_score_err, float(np.max(np.abs(pt_scores - ort_scores))))
        max_ent_err = max(max_ent_err, float(np.max(np.abs(pt_ent - ort_ent))))

    strict_pass = all(err < tol for err in (max_logit_err, max_score_err, max_ent_err))
    composed_pass = max_feat_err < composed_tol
    report = {
        "max_abs_error": {
            "logits_5": max_logit_err,
            "scores_5": max_score_err,
            "h5_entropy": max_ent_err,
            "features_3584_composed": max_feat_err,
            "features_3584_mean_abs": mean_feat_err,
        },
        "strict_tolerance": tol,
        "composed_tolerance": composed_tol,
        "parity_pass": bool(strict_pass and composed_pass),
        "sizes_bytes": {
            "backbone_onnx": backbone_onnx.stat().st_size,
            "head_npz": head_npz.stat().st_size,
        },
    }
    if not report["parity_pass"]:
        raise AssertionError(f"ONNX parity exceeded tolerances: {report['max_abs_error']}")
    return report


def export_bundle(models_dir: Path | None = None, opset: int = 17) -> dict[str, Any]:
    target_dir = Path(models_dir) if models_dir else (DEPLOY_DIR / "models")
    target_dir.mkdir(parents=True, exist_ok=True)

    cfg, encoder, _ = _load_pytorch_components()
    bb_wrapper = _BackboneExportWrapper(encoder).eval().requires_grad_(False)
    dummy_spec = torch.zeros((2, MODEL_GRID_POINTS - 1), dtype=torch.float32)

    bb_path = target_dir / "piezoai_backbone.onnx"
    head_dst = target_dir / cfg["head_path"]

    torch.onnx.export(
        bb_wrapper,
        (dummy_spec,),
        str(bb_path),
        input_names=["spectrum"],
        output_names=["features", "stage1_feat", "stage2_feat"],
        dynamic_axes={
            "spectrum": {0: "batch"},
            "features": {0: "batch"},
            "stage1_feat": {0: "batch"},
            "stage2_feat": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
        external_data=False,
        do_constant_folding=True,
    )

    shutil.copy2(DEPLOY_DIR / cfg["head_path"], head_dst)
    verify_sha256(head_dst, cfg["head_sha256"])

    bb_sha = _sha256_file(bb_path)
    bundle = {
        "schema_version": "piezoai-model-bundle-v1",
        "version": cfg["version"],
        "status": cfg["status"],
        "supported_classes": list(CLASSES),
        "general7_enabled": False,
        "grid": {
            "start_deg": MODEL_GRID_START,
            "step_deg": MODEL_GRID_STEP,
            "num_points": MODEL_GRID_POINTS,
            "input_bins": MODEL_GRID_POINTS - 1,
        },
        "min_observed_training_coverage": float(cfg.get("min_observed_training_coverage", DEFAULT_MIN_COVERAGE)),
        "min_coverage_bins": MIN_COVERAGE_BINS,
        "default_entropy_threshold": DEFAULT_ENTROPY_THRESHOLD,
        "review_mode": "entropy_only_calibrated",
        "artifacts": {
            "backbone_onnx": {
                "filename": bb_path.name,
                "sha256": bb_sha,
                "optional": False,
            },
            "head_npz": {
                "filename": head_dst.name,
                "sha256": cfg["head_sha256"],
                "optional": False,
            },
            "encoder_pt": {
                "filename": cfg["encoder_path"],
                "sha256": cfg["encoder_sha256"],
                "optional": True,
            },
        },
    }
    (target_dir / "model_bundle.json").write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    artifact_hashes = {
        cfg["encoder_path"]: cfg["encoder_sha256"],
        cfg["head_path"]: cfg["head_sha256"],
        f"models/{bb_path.name}": bb_sha,
    }
    (DEPLOY_DIR / "artifact_hashes.json").write_text(
        json.dumps(artifact_hashes, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return verify_onnx_parity(target_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify existing ONNX bundle parity without re-exporting")
    parser.add_argument("--models-dir", type=Path, default=None, help="Target models directory (default: ./models)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    args = parser.parse_args(argv)

    if args.verify_only:
        report = verify_onnx_parity(args.models_dir)
    else:
        report = export_bundle(args.models_dir, opset=args.opset)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
