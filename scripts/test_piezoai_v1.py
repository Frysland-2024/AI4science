"""Smoke test for frozen PiezoAI v1.0.0 deployment artifacts and syntax."""
from __future__ import annotations

import hashlib
import json
import py_compile
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    deploy_dir = repo_root / "deployments" / "PiezoAI_v1.0.0"
    sys.path.insert(0, str(repo_root / "xrd_robustness" / "src"))

    from xrd_robustness.gen4.model import Gen4ModelConfig, Gen4MultiTaskModel
    from xrd_robustness.gen4.piezo_four_class_head import CLASSES, PiezoLinearHead4

    cfg = json.loads((deploy_dir / "deployment.json").read_text(encoding="utf-8"))
    for key in ("encoder_path", "head_path"):
        artifact = deploy_dir / cfg[key]
        assert artifact.is_file(), f"Missing artifact: {artifact}"
        expected = cfg[key.replace("_path", "_sha256")]
        actual = hashlib.sha256(artifact.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {artifact.name}"

    receipt = json.loads(
        (repo_root / "docs" / "state" / "piezoai_current.json").read_text(encoding="utf-8")
    )
    cfg_lf_sha = hashlib.sha256(
        (deploy_dir / "deployment.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    assert cfg_lf_sha == receipt["deployment_config_sha256"]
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

    py_compile.compile(str(deploy_dir / "app.py"), doraise=True)
    py_compile.compile(str(deploy_dir / "piezoai_utils.py"), doraise=True)
    print(
        json.dumps(
            {
                "encoder_loaded": True,
                "head_loaded": True,
                "feature_shape": list(features.shape),
                "scores_shape": list(scores.shape),
                "class_order": list(CLASSES),
                "scores_sum": scores.sum(1).tolist(),
                "app_syntax": "PASS",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
