"""Smoke test for frozen PiezoAI v1.0.0 deployment artifacts and syntax."""
from __future__ import annotations

import hashlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    deploy_dir = repo_root / "deployments" / "PiezoAI_v1.0.0"
    sys.path[:0] = [str(deploy_dir), str(repo_root / "xrd_robustness" / "src")]

    from export_onnx import verify_onnx_parity
    from piezoai_predictor import PiezoAIPredictor
    from piezoai_utils import (
        DEFAULT_ENTROPY_THRESHOLD,
        DEFAULT_SIDEHEAD_THRESHOLD,
        SIDEHEAD_V4_FILENAME,
        SIDEHEAD_V4_SHA256,
        evaluate_review_hint,
        try_load_plan_d_sidehead,
    )
    from xrd_robustness.gen4.model import Gen4ModelConfig, Gen4MultiTaskModel
    from xrd_robustness.gen4.piezo_four_class_head import CLASSES, PiezoLinearHead4
    from xrd_robustness.gen4.post_freeze_scoring import _to_gen3_aligned

    cfg = json.loads((deploy_dir / "deployment.json").read_text(encoding="utf-8"))
    hashes = json.loads((deploy_dir / "artifact_hashes.json").read_text(encoding="utf-8"))
    for key in ("encoder_path", "head_path"):
        artifact = deploy_dir / cfg[key]
        assert artifact.is_file(), f"Missing artifact: {artifact}"
        expected = cfg[key.replace("_path", "_sha256")]
        actual = hashlib.sha256(artifact.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {artifact.name}"
        assert hashes.get(cfg[key]) == expected, f"artifact_hashes.json mismatch for {cfg[key]}"

    receipt = json.loads(
        (repo_root / "docs" / "state" / "piezoai_current.json").read_text(encoding="utf-8")
    )
    cfg_lf_sha = hashlib.sha256(
        (deploy_dir / "deployment.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    assert cfg_lf_sha == receipt["deployment_config_sha256"]
    assert cfg["encoder_sha256"] == receipt["encoder_sha256"]
    assert cfg["head_sha256"] == receipt["head_sha256"]
    assert cfg.get("optional_sidehead_path") == SIDEHEAD_V4_FILENAME == receipt.get("optional_sidehead_path")
    assert cfg.get("optional_sidehead_sha256") == SIDEHEAD_V4_SHA256 == receipt.get("optional_sidehead_sha256")
    assert hashes.get(SIDEHEAD_V4_FILENAME) == SIDEHEAD_V4_SHA256
    assert abs(float(cfg["entropy_default_threshold"]) - DEFAULT_ENTROPY_THRESHOLD) < 1e-9
    assert abs(float(cfg["optional_sidehead_default_threshold"]) - DEFAULT_SIDEHEAD_THRESHOLD) < 1e-9
    assert tuple(cfg["classes"]) == CLASSES

    head = PiezoLinearHead4(deploy_dir / cfg["head_path"], cfg["head_sha256"])
    assert head.classes == CLASSES and len(CLASSES) == 4

    checkpoint = torch.load(
        deploy_dir / cfg["encoder_path"], map_location="cpu", weights_only=False
    )
    model = Gen4MultiTaskModel(Gen4ModelConfig(backbone="resnet18_mt"))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    model.requires_grad_(False)
    torch.set_num_threads(2)

    x = torch.zeros((2, 3500), dtype=torch.float32)
    x[:, 200:220] = torch.tensor(np.hanning(20), dtype=torch.float32)
    with torch.inference_mode():
        features = model(x)["features"].numpy()
        scores = head.scores(features)

    assert scores.shape == (2, 4)
    assert np.isfinite(scores).all() and np.all(scores >= 0)
    assert np.allclose(scores.sum(1), 1.0, atol=1e-6)

    # Plan D optional sidehead & fallback smoke verification
    assert (
        try_load_plan_d_sidehead(
            deploy_dir,
            expected_encoder_sha256=cfg["encoder_sha256"],
            expected_head_sha256=cfg["head_sha256"],
            filename="_missing_optional_sidehead.pt",
        )
        is None
    )
    fb_review = evaluate_review_hint(
        scores[0], CLASSES, coverage=1.0, min_coverage=cfg["min_observed_training_coverage"]
    )
    assert fb_review["sidehead_available"] is False and fb_review["sidehead_flagged"] is False

    grid = 10.0 + 0.02 * np.arange(3501)
    t_full = grid.copy()
    v_full = (
        100.0
        + 1500.0 * np.exp(-0.5 * ((t_full - 31.5) / 0.12) ** 2)
        + 1200.0 * np.exp(-0.5 * ((t_full - 45.2) / 0.12) ** 2)
    )
    t_short = t_full[t_full <= 21.0]
    v_short = v_full[: len(t_short)]

    sidehead_path = deploy_dir / SIDEHEAD_V4_FILENAME
    sidehead_loaded = False
    sidehead_scores = None
    if sidehead_path.is_file():
        actual_sh_sha = hashlib.sha256(sidehead_path.read_bytes()).hexdigest()
        assert actual_sh_sha == SIDEHEAD_V4_SHA256, "Sidehead SHA-256 mismatch"
        sidehead = try_load_plan_d_sidehead(
            deploy_dir,
            expected_encoder_sha256=cfg["encoder_sha256"],
            expected_head_sha256=cfg["head_sha256"],
            filename=SIDEHEAD_V4_FILENAME,
            expected_sidehead_sha256=SIDEHEAD_V4_SHA256,
        )
        assert sidehead is not None
        sidehead_loaded = True
        sidehead_scores = sidehead.score_spectra_20_80(
            model, head, [(t_full, v_full), (t_short, v_short)], grid, _to_gen3_aligned
        )
        assert sidehead_scores[0] is not None and np.isfinite(sidehead_scores[0])
        assert sidehead_scores[1] is None
        assert len(model.stages[1]._forward_hooks) == 0
        assert len(model.stages[2]._forward_hooks) == 0

        with torch.inference_mode():
            scores_after = head.scores(model(x)["features"].numpy())
        assert np.array_equal(scores, scores_after), "Sidehead mutated frozen main scores"

    # Legacy Streamlit web UI has been retired in favor of native PySide6 GUI
    for retired in ("app.py", "Launch_PiezoAI.bat", "requirements.txt"):
        assert not (deploy_dir / retired).exists(), f"Retired web UI file still present: {retired}"
    assert (deploy_dir / "icon.png").is_file(), "Missing icon.png asset in deployment directory"

    # Standalone PiezoAIPredictor + ONNX parity + missing-sidehead fallback check
    onnx_parity = verify_onnx_parity(deploy_dir / "models")
    p_onnx = PiezoAIPredictor(backend="onnx")
    res_onnx = p_onnx.predict_spectrum(t_full, v_full, sample_name="smoke_onnx")
    assert res_onnx.status == "OK" and res_onnx.alert_enabled is True and res_onnx.sidehead_available is True
    res_gen = p_onnx.predict_spectrum(t_full, v_full, sample_name="smoke_general", mode="general")
    assert (
        res_gen.status == "OK"
        and res_gen.alert_enabled is False
        and res_gen.sidehead_available is False
        and res_gen.review_badge == "N/A"
        and res_gen.trigger_source == "N/A"
        and len(res_gen.scores or {}) == 7
    )

    with tempfile.TemporaryDirectory() as td:
        fb_models = Path(td) / "models"
        fb_models.mkdir()
        for fname in ("model_bundle.json", "piezoai_backbone.onnx", "piezoai_four_class_head.npz"):
            shutil.copy2(deploy_dir / "models" / fname, fb_models / fname)
        p_fb = PiezoAIPredictor(fb_models, backend="onnx")
        assert p_fb.sidehead_loaded is False
        res_fb = p_fb.predict_spectrum(t_full, v_full, sample_name="smoke_fallback")
        assert res_fb.status == "OK" and res_fb.review_mode == "entropy_only_fallback"

    for py_name in (
        "piezoai_i18n.py",
        "piezoai_utils.py",
        "piezoai_predictor.py",
        "piezoai_cli.py",
        "piezoai_gui.py",
        "export_onnx.py",
        "build_portable.py",
    ):
        py_compile.compile(str(deploy_dir / py_name), doraise=True)

    gui_env = os.environ.copy()
    gui_env["QT_QPA_PLATFORM"] = "offscreen"
    gui_env["PYTHONUTF8"] = "1"
    gui_proc = subprocess.run(
        [sys.executable, str(deploy_dir / "piezoai_gui.py"), "--smoke-test"],
        env=gui_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    gui_smoke = json.loads(gui_proc.stdout)
    assert gui_smoke["gui_smoke"] == "PASS"
    assert gui_smoke["icon_loaded"] is True
    assert gui_smoke["bilingual_smoke"] == "PASS"

    print(
        json.dumps(
            {
                "encoder_loaded": True,
                "head_loaded": True,
                "sidehead_loaded": sidehead_loaded,
                "sidehead_scores_smoke": sidehead_scores,
                "onnx_parity": onnx_parity["max_abs_error"],
                "gui_smoke": gui_smoke,
                "feature_shape": list(features.shape),
                "scores_shape": list(scores.shape),
                "class_order": list(CLASSES),
                "scores_sum": scores.sum(1).tolist(),
                "fallback_smoke": "PASS",
                "syntax_check": "PASS",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
