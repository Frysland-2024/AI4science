"""Export PiezoAI v1.0.0 frozen backbone + Plan D sidehead to self-contained ONNX."""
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
    CLASSES_GENERAL,
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_GENERAL_ENTROPY_THRESHOLD,
    DEFAULT_MIN_COVERAGE,
    DEFAULT_SIDEHEAD_THRESHOLD,
    GENERAL7_ONNX_FILENAME,
    MIN_COVERAGE_BINS,
    MODEL_GRID,
    MODEL_GRID_POINTS,
    MODEL_GRID_START,
    MODEL_GRID_STEP,
    PiezoLinearHead4,
    PlanDSideheadEnsemble,
    SIDEHEAD_MIN_BINS,
    SIDEHEAD_V4_FILENAME,
    SIDEHEAD_V4_SHA256,
    SIDEHEAD_WINDOW_DEG,
    compute_energy_score,
    compute_shannon_entropy,
    prepare_main_model_input,
    prepare_sidehead_input,
    softmax_np,
    try_load_plan_d_sidehead,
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


class _General7HeadExportWrapper(nn.Module):
    """Inference-only wrapper around Gen4MultiTaskModel native 7-crystal-system cs_head."""

    def __init__(self, encoder: Gen4MultiTaskModel) -> None:
        super().__init__()
        self.cs_head = encoder.cs_head

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.cs_head(features)


class _SideheadExportWrapper(nn.Module):
    """5-seed Plan D [20, 80]-deg sidehead ensemble wrapper."""

    def __init__(self, ensemble: PlanDSideheadEnsemble) -> None:
        super().__init__()
        self.nets = nn.ModuleList([m[0] for m in ensemble.members])
        for idx, (_, mean, sd) in enumerate(ensemble.members):
            self.register_buffer(f"mean_{idx}", mean.unsqueeze(0))
            self.register_buffer(f"sd_{idx}", sd.unsqueeze(0))

    def forward(self, sidehead_features: torch.Tensor) -> torch.Tensor:
        acc: torch.Tensor | None = None
        for idx, net in enumerate(self.nets):
            mean = getattr(self, f"mean_{idx}")
            sd = getattr(self, f"sd_{idx}")
            xn = torch.clamp((sidehead_features - mean) / sd, -6.0, 6.0)
            lg = net(xn).squeeze(-1)
            acc = lg if acc is None else (acc + lg)
        assert acc is not None
        return acc / float(len(self.nets))


def _load_pytorch_components() -> tuple[dict[str, Any], Gen4MultiTaskModel, PiezoLinearHead4, PlanDSideheadEnsemble]:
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
    sidehead = try_load_plan_d_sidehead(
        DEPLOY_DIR,
        expected_encoder_sha256=cfg["encoder_sha256"],
        expected_head_sha256=cfg["head_sha256"],
        filename=SIDEHEAD_V4_FILENAME,
        expected_sidehead_sha256=SIDEHEAD_V4_SHA256,
    )
    if sidehead is None:
        raise FileNotFoundError(f"Missing required sidehead file for export: {DEPLOY_DIR / SIDEHEAD_V4_FILENAME}")
    return cfg, encoder, head, sidehead


def _synthetic_batch_spectra() -> list[tuple[np.ndarray, np.ndarray]]:
    t = MODEL_GRID.copy()
    specs = []
    peaks_list = (
        ((31.5, 1600.0), (45.2, 1200.0), (56.1, 700.0)),
        ((22.4, 900.0), (38.7, 1500.0), (44.8, 1100.0), (45.5, 1300.0)),
        ((28.2, 420.0), (31.8, 1800.0), (39.1, 950.0), (55.8, 640.0)),
        ((21.9, 1100.0), (31.4, 1900.0), (38.9, 800.0), (65.4, 550.0)),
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
    sidehead_onnx = target_dir / artifacts["sidehead_onnx"]["filename"]
    general7_onnx = target_dir / artifacts["general7_onnx"]["filename"]
    head_npz = target_dir / artifacts["head_npz"]["filename"]

    verify_sha256(backbone_onnx, artifacts["backbone_onnx"]["sha256"])
    verify_sha256(sidehead_onnx, artifacts["sidehead_onnx"]["sha256"])
    verify_sha256(general7_onnx, artifacts["general7_onnx"]["sha256"])
    verify_sha256(head_npz, artifacts["head_npz"]["sha256"])

    onnx.checker.check_model(str(backbone_onnx))
    onnx.checker.check_model(str(sidehead_onnx))
    onnx.checker.check_model(str(general7_onnx))

    _, encoder, head, sidehead = _load_pytorch_components()
    bb_wrapper = _BackboneExportWrapper(encoder).eval().requires_grad_(False)
    head_bundle = PiezoLinearHead4(head_npz, artifacts["head_npz"]["sha256"])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess_bb = ort.InferenceSession(str(backbone_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    sess_sh = ort.InferenceSession(str(sidehead_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    sess_g7 = ort.InferenceSession(str(general7_onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    spectra = _synthetic_batch_spectra()
    main_inputs = np.concatenate([prepare_main_model_input(t, v)[0] for t, v in spectra], axis=0)
    sh_inputs = np.concatenate(
        [x for t, v in spectra if (x := prepare_sidehead_input(t, v)) is not None],
        axis=0,
    )

    max_feat_err = 0.0
    mean_feat_err = 0.0
    max_s1_err = 0.0
    max_s2_err = 0.0
    max_logit_err = 0.0
    max_score_err = 0.0
    max_ent_err = 0.0
    max_g7_iso_err = 0.0
    max_g7_logit_err = 0.0
    max_g7_score_err = 0.0
    max_g7_ent_err = 0.0
    max_sh_iso_err = 0.0
    max_sh_err = 0.0

    # Test both B=1 and B=4 to verify dynamic batch axis
    for batch_slice in (slice(0, 1), slice(0, len(spectra))):
        xb = main_inputs[batch_slice]
        xsh = sh_inputs[batch_slice]

        with torch.inference_mode():
            pt_out = encoder(torch.from_numpy(xb))
            pt_feats = pt_out["features"].cpu().numpy()
            pt_cs7_logits = pt_out["cs_logits"].cpu().numpy()
            _, pt_s1_sh, pt_s2_sh = [t.cpu().numpy() for t in bb_wrapper(torch.from_numpy(xsh))]
        pt_logits = head.logits(pt_feats)
        pt_scores = head.scores(pt_feats)
        pt_ent = np.array([compute_shannon_entropy(r) for r in pt_scores], dtype=np.float64)
        pt_cs7_scores = softmax_np(pt_cs7_logits)
        pt_cs7_ent = np.array([compute_shannon_entropy(r) for r in pt_cs7_scores], dtype=np.float64)
        pt_sh = np.array(
            sidehead.score_spectra_20_80(
                encoder, head, spectra[batch_slice], MODEL_GRID,
                lambda arr, m: prepare_sidehead_align_passthrough(arr, m),
            ),
            dtype=np.float64,
        )

        ort_feats, _, _ = sess_bb.run(None, {"spectrum": xb})
        ort_logits = head_bundle.logits(ort_feats)
        ort_scores = head_bundle.scores(ort_feats)
        ort_ent = np.array([compute_shannon_entropy(r) for r in ort_scores], dtype=np.float64)

        ort_cs7_iso = sess_g7.run(None, {"features": pt_feats.astype(np.float32)})[0]
        ort_cs7_logits = sess_g7.run(None, {"features": ort_feats.astype(np.float32)})[0]
        ort_cs7_scores = softmax_np(ort_cs7_logits)
        ort_cs7_ent = np.array([compute_shannon_entropy(r) for r in ort_cs7_scores], dtype=np.float64)

        sh_feats, s1_sh, s2_sh = sess_bb.run(None, {"spectrum": xsh})
        l4_sh = head_bundle.logits(sh_feats)
        p4_sh = head_bundle.scores(sh_feats)
        ent_sh = np.array(
            [compute_shannon_entropy(r) for r in p4_sh], dtype=np.float32
        )[:, None]
        eng_sh = compute_energy_score(l4_sh).astype(np.float32)[:, None]
        fx_sh = np.concatenate([s1_sh, s2_sh, ent_sh, eng_sh], axis=1).astype(np.float32)
        ort_sh = sess_sh.run(None, {"sidehead_features": fx_sh})[0].astype(np.float64)
        pt_sh_same_fx = sidehead.score_feature_matrix(fx_sh)

        max_feat_err = max(max_feat_err, float(np.max(np.abs(pt_feats - ort_feats))))
        mean_feat_err = max(mean_feat_err, float(np.mean(np.abs(pt_feats - ort_feats))))
        max_s1_err = max(max_s1_err, float(np.max(np.abs(pt_s1_sh - s1_sh))))
        max_s2_err = max(max_s2_err, float(np.max(np.abs(pt_s2_sh - s2_sh))))
        max_logit_err = max(max_logit_err, float(np.max(np.abs(pt_logits - ort_logits))))
        max_score_err = max(max_score_err, float(np.max(np.abs(pt_scores - ort_scores))))
        max_ent_err = max(max_ent_err, float(np.max(np.abs(pt_ent - ort_ent))))
        max_g7_iso_err = max(max_g7_iso_err, float(np.max(np.abs(pt_cs7_logits - ort_cs7_iso))))
        max_g7_logit_err = max(max_g7_logit_err, float(np.max(np.abs(pt_cs7_logits - ort_cs7_logits))))
        max_g7_score_err = max(max_g7_score_err, float(np.max(np.abs(pt_cs7_scores - ort_cs7_scores))))
        max_g7_ent_err = max(max_g7_ent_err, float(np.max(np.abs(pt_cs7_ent - ort_cs7_ent))))
        max_sh_iso_err = max(max_sh_iso_err, float(np.max(np.abs(pt_sh_same_fx - ort_sh))))
        max_sh_err = max(max_sh_err, float(np.max(np.abs(pt_sh - ort_sh))))

    strict_pass = all(
        err < tol
        for err in (
            max_logit_err,
            max_score_err,
            max_ent_err,
            max_g7_iso_err,
            max_g7_logit_err,
            max_g7_score_err,
            max_g7_ent_err,
            max_s1_err,
            max_s2_err,
            max_sh_iso_err,
        )
    )
    composed_pass = all(err < composed_tol for err in (max_feat_err, max_sh_err))
    report = {
        "max_abs_error": {
            "logits_4": max_logit_err,
            "scores_4": max_score_err,
            "h4_entropy": max_ent_err,
            "cs_logits_7_isolated": max_g7_iso_err,
            "cs_logits_7_composed": max_g7_logit_err,
            "scores_7": max_g7_score_err,
            "h7_entropy": max_g7_ent_err,
            "stage1_feat": max_s1_err,
            "stage2_feat": max_s2_err,
            "sidehead_mlp_isolated": max_sh_iso_err,
            "features_3584_composed": max_feat_err,
            "features_3584_mean_abs": mean_feat_err,
            "sidehead_score_composed": max_sh_err,
        },
        "strict_tolerance": tol,
        "composed_tolerance": composed_tol,
        "parity_pass": bool(strict_pass and composed_pass),
        "sizes_bytes": {
            "backbone_onnx": backbone_onnx.stat().st_size,
            "general7_onnx": general7_onnx.stat().st_size,
            "sidehead_onnx": sidehead_onnx.stat().st_size,
            "head_npz": head_npz.stat().st_size,
        },
    }
    if not report["parity_pass"]:
        raise AssertionError(f"ONNX parity exceeded tolerances: {report['max_abs_error']}")
    return report


def prepare_sidehead_align_passthrough(x: np.ndarray, mask: np.ndarray):
    from piezoai_utils import align_spectrum_to_gen3_grid

    return align_spectrum_to_gen3_grid(x, mask)


def export_bundle(models_dir: Path | None = None, opset: int = 17) -> dict[str, Any]:
    target_dir = Path(models_dir) if models_dir else (DEPLOY_DIR / "models")
    target_dir.mkdir(parents=True, exist_ok=True)

    cfg, encoder, head, sidehead = _load_pytorch_components()

    bb_wrapper = _BackboneExportWrapper(encoder).eval().requires_grad_(False)
    g7_wrapper = _General7HeadExportWrapper(encoder).eval().requires_grad_(False)
    sh_wrapper = _SideheadExportWrapper(sidehead).eval().requires_grad_(False)

    dummy_spec = torch.zeros((2, MODEL_GRID_POINTS - 1), dtype=torch.float32)
    dummy_feats = torch.zeros((2, encoder.feat_dim), dtype=torch.float32)
    dummy_fx = torch.zeros((2, sidehead.in_dim), dtype=torch.float32)

    bb_path = target_dir / "piezoai_backbone.onnx"
    g7_path = target_dir / GENERAL7_ONNX_FILENAME
    sh_path = target_dir / "ood_sidehead_v4_s12.onnx"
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

    torch.onnx.export(
        g7_wrapper,
        (dummy_feats,),
        str(g7_path),
        input_names=["features"],
        output_names=["cs_logits_7"],
        dynamic_axes={
            "features": {0: "batch"},
            "cs_logits_7": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
        external_data=False,
        do_constant_folding=True,
    )

    torch.onnx.export(
        sh_wrapper,
        (dummy_fx,),
        str(sh_path),
        input_names=["sidehead_features"],
        output_names=["sidehead_score"],
        dynamic_axes={
            "sidehead_features": {0: "batch"},
            "sidehead_score": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
        external_data=False,
        do_constant_folding=True,
    )

    shutil.copy2(DEPLOY_DIR / cfg["head_path"], head_dst)
    verify_sha256(head_dst, cfg["head_sha256"])

    bundle = {
        "schema_version": "piezoai-model-bundle-v1",
        "version": cfg["version"],
        "status": cfg["status"],
        "supported_classes": list(CLASSES),
        "general_supported_classes": list(CLASSES_GENERAL),
        "grid": {
            "start_deg": MODEL_GRID_START,
            "step_deg": MODEL_GRID_STEP,
            "num_points": MODEL_GRID_POINTS,
            "input_bins": MODEL_GRID_POINTS - 1,
        },
        "min_observed_training_coverage": float(cfg.get("min_observed_training_coverage", DEFAULT_MIN_COVERAGE)),
        "min_coverage_bins": MIN_COVERAGE_BINS,
        "default_entropy_threshold": DEFAULT_ENTROPY_THRESHOLD,
        "general_default_entropy_threshold": DEFAULT_GENERAL_ENTROPY_THRESHOLD,
        "default_sidehead_threshold": DEFAULT_SIDEHEAD_THRESHOLD,
        "sidehead_window_deg": [float(SIDEHEAD_WINDOW_DEG[0]), float(SIDEHEAD_WINDOW_DEG[1])],
        "sidehead_min_bins": SIDEHEAD_MIN_BINS,
        "sidehead_version": sidehead.version,
        "artifacts": {
            "backbone_onnx": {
                "filename": bb_path.name,
                "sha256": _sha256_file(bb_path),
                "optional": False,
            },
            "general7_onnx": {
                "filename": g7_path.name,
                "sha256": _sha256_file(g7_path),
                "optional": True,
            },
            "sidehead_onnx": {
                "filename": sh_path.name,
                "sha256": _sha256_file(sh_path),
                "optional": True,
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
            "sidehead_pt": {
                "filename": SIDEHEAD_V4_FILENAME,
                "sha256": SIDEHEAD_V4_SHA256,
                "optional": True,
            },
        },
    }
    (target_dir / "model_bundle.json").write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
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
