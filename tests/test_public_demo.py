"""Offline tests for the public synthetic-data PiezoAI demo and public-checkout behavior."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = REPO_ROOT / "examples" / "public_piezoai_demo.py"
PIEZOAI_DIR = REPO_ROOT / "deployments" / "PiezoAI_v1.1.0"
if str(PIEZOAI_DIR) not in sys.path:
    sys.path.insert(0, str(PIEZOAI_DIR))

from piezoai_predictor import PiezoAIPredictor  # noqa: E402


def _load_demo_module():
    spec = importlib.util.spec_from_file_location("public_piezoai_demo", DEMO_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_public_demo_runs_without_private_weights() -> None:
    demo = _load_demo_module()
    records = demo.run_demo(plot_out=None)
    assert len(records) == 3
    assert all(r["data_origin"] == "synthetic_demo" for r in records)
    assert all(r["inference_origin"] == "synthetic_test_double" for r in records)
    assert all(r["grid_shape"] == [1, 3500] for r in records)
    assert all(r["coverage"] >= 0.99 for r in records)
    assert records[0]["review_flagged"] is False
    assert records[1]["review_flagged"] is False
    assert records[2]["review_flagged"] is True


def test_missing_weights_message_guides_public_users(tmp_path: Path) -> None:
    src_manifest = PIEZOAI_DIR / "models" / "model_bundle.json"
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "model_bundle.json").write_text(
        src_manifest.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="examples/public_piezoai_demo.py"):
        PiezoAIPredictor(model_dir=models_dir, backend="auto")
