"""Smoke test for frozen PiezoAI v1.0.0 deployment artifacts and syntax."""
from __future__ import annotations

import hashlib
import json
import py_compile
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    deploy_dir = repo_root / "deployments" / "PiezoAI_v1.0.0"
    sys.path[:0] = [str(deploy_dir), str(repo_root / "xrd_robustness" / "src")]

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

    # Streamlit AppTest regression check: active Plan D branch + missing-weight fallback branch
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class _DummyUpload:
        def __init__(self, name: str, raw: bytes) -> None:
            self.name = name
            self._raw = raw

        def getvalue(self) -> bytes:
            return self._raw

    def _xy_bytes(tt: np.ndarray, vv: np.ndarray) -> bytes:
        return "\n".join(f"{a:.4f} {b:.2f}" for a, b in zip(tt, vv)).encode("utf-8")

    up_full = _DummyUpload("full_sample.xy", _xy_bytes(t_full, v_full))
    up_short = _DummyUpload("short_range.xy", _xy_bytes(t_full[t_full <= 21.0], v_full[: len(t_short)]))
    up_bad = _DummyUpload("bad_empty.xy", b"")

    at_active = AppTest.from_file(str(deploy_dir / "app.py"), default_timeout=30)
    at_active.run()
    assert not at_active.exception, f"AppTest active idle failed: {at_active.exception}"
    slider_labels_active = [s.label for s in at_active.sidebar.slider]
    assert any("输出熵" in lbl for lbl in slider_labels_active)
    if sidehead_loaded:
        assert any("杂相侧头" in lbl for lbl in slider_labels_active)
        assert any(abs(s.value - DEFAULT_SIDEHEAD_THRESHOLD) < 1e-6 for s in at_active.sidebar.slider)
    assert any(abs(s.value - DEFAULT_ENTROPY_THRESHOLD) < 1e-6 for s in at_active.sidebar.slider)

    # Single-spectrum & batch upload end-to-end under active Plan D
    with patch("streamlit.file_uploader", return_value=[up_full]):
        at_single = AppTest.from_file(str(deploy_dir / "app.py"), default_timeout=30).run()
        assert not at_single.exception, f"AppTest single upload failed: {at_single.exception}"
        assert any(m.label == "20°–80° 侧头分 S" for m in at_single.metric)

    with patch("streamlit.file_uploader", return_value=[up_full, up_short, up_bad]):
        at_batch = AppTest.from_file(str(deploy_dir / "app.py"), default_timeout=30).run()
        assert not at_batch.exception, f"AppTest batch upload failed: {at_batch.exception}"
        assert any("方案 D 复核拆解" in c.value for c in at_batch.caption)

    # Clear cached load_model and simulate missing optional sidehead weight (idle + batch fallback)
    with patch("piezoai_utils.try_load_plan_d_sidehead", return_value=None):
        st.cache_resource.clear()
        at_fallback = AppTest.from_file(str(deploy_dir / "app.py"), default_timeout=30).run()
        assert not at_fallback.exception, f"AppTest fallback idle failed: {at_fallback.exception}"
        slider_labels_fb = [s.label for s in at_fallback.sidebar.slider]
        assert any("输出熵" in lbl for lbl in slider_labels_fb)
        assert not any("杂相侧头" in lbl for lbl in slider_labels_fb)
        assert any("纯输出熵" in info.value for info in at_fallback.sidebar.info)

        with patch("streamlit.file_uploader", return_value=[up_full]):
            at_fb_single = AppTest.from_file(str(deploy_dir / "app.py"), default_timeout=30).run()
            assert not at_fb_single.exception, f"AppTest fallback single failed: {at_fb_single.exception}"
            sh_metrics = [m for m in at_fb_single.metric if m.label == "20°–80° 侧头分 S"]
            assert sh_metrics and sh_metrics[0].value == "未启用"
        st.cache_resource.clear()

    py_compile.compile(str(deploy_dir / "app.py"), doraise=True)
    py_compile.compile(str(deploy_dir / "piezoai_utils.py"), doraise=True)
    print(
        json.dumps(
            {
                "encoder_loaded": True,
                "head_loaded": True,
                "sidehead_loaded": sidehead_loaded,
                "sidehead_scores_smoke": sidehead_scores,
                "feature_shape": list(features.shape),
                "scores_shape": list(scores.shape),
                "class_order": list(CLASSES),
                "scores_sum": scores.sum(1).tolist(),
                "apptest_active": "PASS",
                "apptest_fallback": "PASS",
                "app_syntax": "PASS",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
