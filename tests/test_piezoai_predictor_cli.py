"""Unit & integration tests for standalone PiezoAIPredictor, CLI, ONNX parity, and relocation."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deployments" / "PiezoAI_v1.2.0"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from piezoai_cli import main as cli_main  # noqa: E402
from piezoai_predictor import (  # noqa: E402
    EXPORT_COLUMNS,
    EXPORT_COLUMNS_GENERAL,
    PiezoAIPredictor,
    save_predictions,
)
from piezoai_utils import (  # noqa: E402
    CLASSES,
    CLASSES_GENERAL,
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_GENERAL_ENTROPY_THRESHOLD,
    DEFAULT_SIDEHEAD_THRESHOLD,
    MODEL_GRID,
    PiezoLinearHead4,
    PlanDSideheadEnsemble,
    compute_energy_score,
    compute_shannon_entropy,
    prepare_main_model_input,
    prepare_sidehead_input,
    softmax_np,
)


class _TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=5, stride=5, padding=2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, stride=5, padding=2)
        self.proj = nn.Linear(64 * 140, 3584)

    def forward(self, spectrum: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = spectrum.unsqueeze(1)
        h1 = self.act(self.conv1(x))
        h2 = self.act(self.conv2(h1))
        s1 = self._stats(h1)
        s2 = self._stats(h2)
        feats = self.proj(torch.flatten(h2, 1))
        return feats, s1, s2

    @staticmethod
    def _stats(y: torch.Tensor) -> torch.Tensor:
        x = y.float()
        mean = x.mean(dim=-1)
        centered = x - mean.unsqueeze(-1)
        std = torch.sqrt(torch.clamp((centered * centered).sum(dim=-1) / float(x.shape[-1] - 1), min=0.0))
        amax = x.amax(dim=-1)
        diff_abs = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(dim=-1)
        st = torch.cat([mean, std, amax, diff_abs], dim=1)
        return nn.functional.normalize(st, dim=1)


class _TinySidehead(nn.Module):
    def __init__(self, in_dim: int = 386) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, sidehead_features: torch.Tensor) -> torch.Tensor:
        return self.net(sidehead_features).squeeze(-1)


class _TinyGeneral7Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3584, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 7),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def _synthetic_spectrum_xy(peak1: float = 31.5, peak2: float = 45.2, stop: float = 80.0) -> tuple[np.ndarray, np.ndarray]:
    t = MODEL_GRID[MODEL_GRID <= stop + 1e-9].copy()
    v = (
        100.0
        + 1500.0 * np.exp(-0.5 * ((t - peak1) / 0.14) ** 2)
        + 1100.0 * np.exp(-0.5 * ((t - peak2) / 0.14) ** 2)
    )
    return t, v


def _build_synthetic_onnx_bundle(bundle_dir: Path) -> tuple[Path, _TinyBackbone, _TinySidehead, _TinyGeneral7Head, str]:
    torch.manual_seed(42)
    models_dir = bundle_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    bb = _TinyBackbone().eval().requires_grad_(False)
    # _TinyBackbone outputs: s1=32*4=128, s2=64*4=256, + entropy + energy = 386
    sh = _TinySidehead(in_dim=386).eval().requires_grad_(False)
    g7 = _TinyGeneral7Head().eval().requires_grad_(False)

    bb_path = models_dir / "piezoai_backbone.onnx"
    sh_path = models_dir / "ood_sidehead_v4_s12.onnx"
    g7_path = models_dir / "gen4_general7_head.onnx"
    head_path = models_dir / "piezoai_four_class_head.npz"

    torch.onnx.export(
        bb,
        (torch.zeros((2, 3500), dtype=torch.float32),),
        str(bb_path),
        input_names=["spectrum"],
        output_names=["features", "stage1_feat", "stage2_feat"],
        dynamic_axes={"spectrum": {0: "batch"}, "features": {0: "batch"}, "stage1_feat": {0: "batch"}, "stage2_feat": {0: "batch"}},
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    torch.onnx.export(
        sh,
        (torch.zeros((2, 386), dtype=torch.float32),),
        str(sh_path),
        input_names=["sidehead_features"],
        output_names=["sidehead_score"],
        dynamic_axes={"sidehead_features": {0: "batch"}, "sidehead_score": {0: "batch"}},
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    torch.onnx.export(
        g7,
        (torch.zeros((2, 3584), dtype=torch.float32),),
        str(g7_path),
        input_names=["features"],
        output_names=["cs_logits_7"],
        dynamic_axes={"features": {0: "batch"}, "cs_logits_7": {0: "batch"}},
        opset_version=17,
        dynamo=False,
        external_data=False,
    )

    rng = np.random.default_rng(7)
    np.savez(
        head_path,
        weight=rng.normal(0.0, 0.2, size=(3584, len(CLASSES))).astype(np.float64),
        bias=np.array([0.1, 0.8, -0.2, -0.3, 0.05][: len(CLASSES)], dtype=np.float64),
        shift=np.zeros(3584, dtype=np.float64),
        div=np.ones(3584, dtype=np.float64),
        sample_l2=np.array(True),
        classes=np.array(CLASSES),
    )

    bb_sha = hashlib.sha256(bb_path.read_bytes()).hexdigest()
    sh_sha = hashlib.sha256(sh_path.read_bytes()).hexdigest()
    g7_sha = hashlib.sha256(g7_path.read_bytes()).hexdigest()
    head_sha = hashlib.sha256(head_path.read_bytes()).hexdigest()

    bundle = {
        "schema_version": "piezoai-model-bundle-v1",
        "version": "PiezoAI4-v1.0.0-synthetic",
        "status": "test",
        "supported_classes": list(CLASSES),
        "general_supported_classes": list(CLASSES_GENERAL),
        "min_observed_training_coverage": 0.8571428571428571,
        "min_coverage_bins": 150,
        "default_entropy_threshold": DEFAULT_ENTROPY_THRESHOLD,
        "general_default_entropy_threshold": DEFAULT_GENERAL_ENTROPY_THRESHOLD,
        "default_sidehead_threshold": DEFAULT_SIDEHEAD_THRESHOLD,
        "sidehead_window_deg": [20.0, 80.0],
        "sidehead_min_bins": 150,
        "sidehead_version": "Synthetic-Tiny-Sidehead",
        "artifacts": {
            "backbone_onnx": {"filename": bb_path.name, "sha256": bb_sha, "optional": False},
            "general7_onnx": {"filename": g7_path.name, "sha256": g7_sha, "optional": True},
            "sidehead_onnx": {"filename": sh_path.name, "sha256": sh_sha, "optional": True},
            "head_npz": {"filename": head_path.name, "sha256": head_sha, "optional": False},
        },
    }
    (models_dir / "model_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return models_dir, bb, sh, g7, head_sha


def test_onnx_vs_pytorch_parity_synthetic(tmp_path: Path):
    models_dir, bb, sh, g7, head_sha = _build_synthetic_onnx_bundle(tmp_path)
    predictor = PiezoAIPredictor(models_dir, backend="onnx")
    head = PiezoLinearHead4(models_dir / "piezoai_four_class_head.npz", head_sha)

    t1, v1 = _synthetic_spectrum_xy(31.5, 45.2, 80.0)
    t2, v2 = _synthetic_spectrum_xy(28.4, 38.9, 80.0)
    x_main = np.concatenate([prepare_main_model_input(t1, v1)[0], prepare_main_model_input(t2, v2)[0]], axis=0)
    x_sh = np.concatenate([prepare_sidehead_input(t1, v1), prepare_sidehead_input(t2, v2)], axis=0)

    with torch.inference_mode():
        pt_feats, _, _ = [arr.numpy() for arr in bb(torch.from_numpy(x_main))]
        pt_g7_scores = softmax_np(g7(torch.from_numpy(pt_feats)).numpy())
        sh_f, pt_s1, pt_s2 = [arr.numpy() for arr in bb(torch.from_numpy(x_sh))]
        pt_logits_sh = head.logits(sh_f)
        pt_probs_sh = head.scores(sh_f)
        ent = np.array([compute_shannon_entropy(r) for r in pt_probs_sh], dtype=np.float32)[:, None]
        eng = compute_energy_score(pt_logits_sh).astype(np.float32)[:, None]
        fx = np.concatenate([pt_s1, pt_s2, ent, eng], axis=1).astype(np.float32)
        pt_sh_scores = sh(torch.from_numpy(fx)).numpy()

    pt_scores = head.scores(pt_feats)
    r1 = predictor.predict_spectrum(t1, v1, sample_name="s1")
    r2 = predictor.predict_spectrum(t2, v2, sample_name="s2")
    assert r1.status == "OK" and r2.status == "OK"
    assert r1.scores is not None and r2.scores is not None
    ort_scores = np.array(
        [[r.scores[c.title()] for c in CLASSES] for r in (r1, r2)],
        dtype=np.float64,
    )
    assert np.max(np.abs(pt_scores - ort_scores)) < 1e-5
    assert np.max(np.abs(pt_sh_scores - np.array([r1.sidehead_score, r2.sidehead_score]))) < 1e-5

    # General 7-system mode parity & class order
    rg1 = predictor.predict_spectrum(t1, v1, sample_name="g1", mode="general")
    rg2 = predictor.predict_spectrum(t2, v2, sample_name="g2", mode="general")
    assert rg1.mode == "general" and rg1.sidehead_available is False
    assert tuple((rg1.scores or {}).keys()) == tuple(c.title() for c in CLASSES_GENERAL)
    ort_g7_scores = np.array(
        [[r.scores[c.title()] for c in CLASSES_GENERAL] for r in (rg1, rg2)],
        dtype=np.float64,
    )
    assert np.max(np.abs(pt_g7_scores - ort_g7_scores)) < 1e-5


def test_predictor_single_batch_and_exports(tmp_path: Path):
    models_dir, _, _, _, _ = _build_synthetic_onnx_bundle(tmp_path)
    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()

    t1, v1 = _synthetic_spectrum_xy(31.5, 45.2, 80.0)
    t_short, v_short = _synthetic_spectrum_xy(12.5, 18.2, 21.0)
    (scans_dir / "good_full.xy").write_text(
        "\n".join(f"{a:.4f} {b:.2f}" for a, b in zip(t1, v1)), encoding="utf-8"
    )
    (scans_dir / "narrow_scan.txt").write_text(
        "\n".join(f"{a:.4f}\t{b:.2f}" for a, b in zip(t_short, v_short)), encoding="utf-8"
    )
    (scans_dir / "broken.csv").write_text("bad,data\nfoo,bar\n", encoding="utf-8")

    predictor = PiezoAIPredictor(models_dir, backend="onnx")
    assert predictor.sidehead_loaded is True
    assert predictor.general7_loaded is True

    results = predictor.predict_paths([scans_dir])
    assert len(results) == 3
    by_name = {r.sample: r for r in results}
    assert by_name["good_full.xy"].status == "OK"
    assert by_name["good_full.xy"].sidehead_available is True
    assert by_name["narrow_scan.txt"].status == "OK"
    assert by_name["narrow_scan.txt"].sidehead_available is False
    assert by_name["narrow_scan.txt"].review_mode == "entropy_only_fallback"
    assert by_name["broken.csv"].status == "ERROR"

    out_dir = tmp_path / "out"
    written = save_predictions(
        results,
        csv_path=out_dir / "res.csv",
        json_path=out_dir / "res.json",
        xlsx_path=out_dir / "res.xlsx",
        predictor=predictor,
    )
    assert set(written.keys()) == {"csv", "json", "xlsx"}
    csv_lines = written["csv"].read_bytes().decode("utf-8-sig").splitlines()
    assert csv_lines[0].split(",") == EXPORT_COLUMNS
    report = json.loads(written["json"].read_text(encoding="utf-8"))
    assert report["total"] == 3 and report["ok"] == 2 and report["errors"] == 1
    assert report["backend"] == "onnx"
    assert report["mode"] == "piezo"
    assert report["alert_enabled"] is True
    ok_rows = [r for r in report["results"] if r["status"] == "OK"]
    assert len(ok_rows) == 2 and ok_rows[0]["confidence_calibrated"] is False
    assert ok_rows[0]["alert_enabled"] is True

    standalone = out_dir / "standalone.json"
    save_predictions(results, json_path=standalone)
    assert json.loads(standalone.read_text(encoding="utf-8"))["head_version"] == predictor.head_version

    # General 7-system CLI end-to-end uses the EXACT SAME fixed columns with N/A alerts
    gen_out = tmp_path / "out_general"
    rc = cli_main(
        [
            str(scans_dir),
            "-o",
            str(gen_out),
            "--model-dir",
            str(models_dir),
            "--backend",
            "onnx",
            "--mode",
            "general",
            "--xlsx",
            "gen.xlsx",
            "--csv",
            "gen.csv",
            "--json",
            "gen.json",
            "-q",
        ]
    )
    assert rc == 0
    gen_csv_lines = (gen_out / "gen.csv").read_bytes().decode("utf-8-sig").splitlines()
    assert gen_csv_lines[0].split(",") == EXPORT_COLUMNS
    import csv as _csv
    import io as _io
    gen_rows = list(_csv.DictReader(_io.StringIO("\n".join(gen_csv_lines))))
    good_row = next(row for row in gen_rows if row["样品名称"] == "good_full.xy")
    assert good_row["输出熵H"] == "N/A"
    assert good_row["杂相侧头分S"] == "N/A"
    assert good_row["触发来源"] == "N/A"
    assert good_row["复核提示"] == "N/A"

    gen_json = json.loads((gen_out / "gen.json").read_text(encoding="utf-8"))
    assert gen_json["mode"] == "general"
    assert gen_json["alert_enabled"] is False
    assert gen_json["sidehead_loaded"] is False
    gen_ok = [r for r in gen_json["results"] if r["status"] == "OK"]
    assert len(gen_ok) == 2 and len(gen_ok[0]["scores"]) == 7
    assert gen_ok[0]["alert_enabled"] is False
    assert gen_ok[0]["review_badge"] == "N/A"
    assert gen_ok[0]["trigger_source"] == "N/A"
    assert gen_ok[0]["supported_classes"] == [c.title() for c in CLASSES_GENERAL]


def test_predictor_missing_sidehead_fallback_and_tamper_rejection(tmp_path: Path):
    models_dir, _, _, _, _ = _build_synthetic_onnx_bundle(tmp_path)
    sh_path = models_dir / "ood_sidehead_v4_s12.onnx"

    # Tampered sidehead SHA must fail loudly
    orig_bytes = sh_path.read_bytes()
    sh_path.write_bytes(orig_bytes[:-4] + b"\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="SHA-256"):
        PiezoAIPredictor(models_dir, backend="onnx")

    # Missing optional sidehead seamlessly falls back to pure-entropy mode
    sh_path.unlink()
    predictor = PiezoAIPredictor(models_dir, backend="onnx")
    assert predictor.sidehead_loaded is False
    t1, v1 = _synthetic_spectrum_xy(31.5, 45.2, 80.0)
    res = predictor.predict_spectrum(t1, v1, sample_name="fallback_demo")
    assert res.status == "OK"
    assert res.sidehead_available is False
    assert res.sidehead_score is None
    assert res.sidehead_flagged is False
    assert res.review_mode == "entropy_only_fallback"


def test_relocated_chinese_path_cli_without_xrd_robustness(tmp_path: Path):
    models_dir, _, _, _, _ = _build_synthetic_onnx_bundle(tmp_path / "src_bundle")
    moved_dir = tmp_path / "移动目录_中文测试_PiezoAI"
    shutil.copytree(models_dir, moved_dir / "models")
    for fname in ("piezoai_utils.py", "piezoai_predictor.py", "piezoai_physics.py", "piezoai_v12_modules.py", "piezoai_cli.py"):
        shutil.copy2(DEPLOY_DIR / fname, moved_dir / fname)

    scans_dir = tmp_path / "实测谱图目录"
    scans_dir.mkdir()
    t1, v1 = _synthetic_spectrum_xy(31.5, 45.2, 80.0)
    (scans_dir / "样品A.xy").write_text(
        "\n".join(f"{a:.4f} {b:.2f}" for a, b in zip(t1, v1)), encoding="utf-8"
    )
    out_dir = tmp_path / "导出结果"

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(moved_dir / "piezoai_cli.py"),
            str(scans_dir),
            "-o",
            str(out_dir),
            "--backend",
            "onnx",
            "--mode",
            "general",
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}\n{proc.stdout}"
    assert (out_dir / "piezoai_results.csv").is_file()
    assert (out_dir / "piezoai_results.json").is_file()
    payload = json.loads((out_dir / "piezoai_results.json").read_text(encoding="utf-8"))
    assert payload["ok"] == 1
    assert payload["mode"] == "general"
    assert payload["backend"] == "onnx"
    assert payload["results"][0]["sample"] == "样品A.xy"
    assert len(payload["results"][0]["scores"]) == 7


def test_release_zip_root_and_no_bytecode(tmp_path: Path):
    import zipfile
    from build_portable import _write_archive

    root = tmp_path / "PiezoAI_v1.2.0_portable"
    (root / "__pycache__").mkdir(parents=True)
    (root / "__pycache__" / "test.pyc").touch()
    (root / "PiezoAI.bat").touch()
    archive = tmp_path / f"{root.name}.zip"
    _write_archive(root, archive)
    with zipfile.ZipFile(archive) as zf:
        assert zf.namelist() == [f"{root.name}/PiezoAI.bat"]


def test_real_bundle_onnx_vs_pytorch_parity_if_present():
    models_dir = DEPLOY_DIR / "models"
    manifest = json.loads((models_dir / "model_bundle.json").read_text(encoding="utf-8"))
    required = [manifest["artifacts"][key]["filename"] for key in ("backbone_onnx", "head_npz", "encoder_pt")]
    if not all(any((folder / name).is_file() for folder in (models_dir, DEPLOY_DIR)) for name in required):
        pytest.skip("Incomplete private model files for ONNX/PyTorch parity in this checkout")

    p_onnx = PiezoAIPredictor(models_dir, backend="onnx")
    p_pt = PiezoAIPredictor(models_dir, backend="pytorch")
    assert p_onnx.head_version == p_pt.head_version == "PiezoAI-v1.1.0"
    assert p_onnx.entropy_threshold == p_pt.entropy_threshold == 0.850
    assert not p_onnx.sidehead_loaded and not p_pt.sidehead_loaded
    t1, v1 = _synthetic_spectrum_xy(31.5, 45.2, 80.0)

    r_onnx = p_onnx.predict_spectrum(t1, v1, sample_name="parity")
    r_pt = p_pt.predict_spectrum(t1, v1, sample_name="parity")
    assert r_onnx.status == "OK" and r_pt.status == "OK"
    assert r_onnx.prediction == r_pt.prediction
    assert r_onnx.trigger_source == r_pt.trigger_source
    assert r_onnx.scores is not None and r_pt.scores is not None
    for cls_name in r_onnx.scores:
        assert abs(r_onnx.scores[cls_name] - r_pt.scores[cls_name]) < 1e-5
    assert abs((r_onnx.entropy or 0.0) - (r_pt.entropy or 0.0)) < 1e-5
    if r_onnx.sidehead_score is not None and r_pt.sidehead_score is not None:
        assert abs(r_onnx.sidehead_score - r_pt.sidehead_score) < 5e-5

    assert list(r_onnx.scores) == list(r_pt.scores) == [c.title() for c in CLASSES]
    assert r_onnx.review_mode == r_pt.review_mode == "entropy_only_calibrated"
    if not manifest.get("general7_enabled"):
        assert not p_onnx.general7_loaded and not p_pt.general7_loaded
        for predictor in (p_onnx, p_pt):
            disabled = predictor.predict_spectrum(t1, v1, sample_name="disabled", mode="general")
            assert disabled.status == "ERROR" and "unavailable" in disabled.error
        return

    # General 7-system real-weights ONNX vs PyTorch parity
    rg_onnx = p_onnx.predict_spectrum(t1, v1, sample_name="parity_g7", mode="general")
    rg_pt = p_pt.predict_spectrum(t1, v1, sample_name="parity_g7", mode="general")
    assert rg_onnx.status == "OK" and rg_pt.status == "OK"
    assert rg_onnx.prediction == rg_pt.prediction
    assert rg_onnx.scores is not None and rg_pt.scores is not None
    assert list(rg_onnx.scores.keys()) == [c.title() for c in CLASSES_GENERAL]
    for cls_name in rg_onnx.scores:
        assert abs(rg_onnx.scores[cls_name] - rg_pt.scores[cls_name]) < 1e-5
    assert abs((rg_onnx.entropy or 0.0) - (rg_pt.entropy or 0.0)) < 1e-5


def test_pyside6_gui_dark_mode_theme_and_dual_mode_switching(tmp_path: Path, monkeypatch):
    pytest.importorskip("PySide6.QtWidgets")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QMouseEvent, QPalette, QWheelEvent
    from PySide6.QtWidgets import QApplication, QComboBox, QScrollArea
    from piezoai_gui import APP_QSS, PiezoAIMainWindow, apply_light_theme

    app = QApplication.instance() or QApplication([])

    # Simulate hostile Windows Dark Mode palette before GUI initialization
    dark_pal = QPalette()
    for role in (
        QPalette.ColorRole.Window,
        QPalette.ColorRole.Base,
        QPalette.ColorRole.AlternateBase,
        QPalette.ColorRole.Button,
    ):
        dark_pal.setColor(role, QColor("#000000"))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
        QPalette.ColorRole.PlaceholderText,
    ):
        dark_pal.setColor(role, QColor("#FFFFFF"))
    app.setPalette(dark_pal)
    if hasattr(app.styleHints(), "setColorScheme") and hasattr(Qt, "ColorScheme"):
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)

    # 1. Active Plan D bundle + light theme override verification
    models_dir, _, _, _, _ = _build_synthetic_onnx_bundle(tmp_path / "active")
    win = PiezoAIMainWindow(model_dir=models_dir, backend="onnx", sync_init=True)
    win.resize(1380, 860)
    win.show()
    app.processEvents()
    assert app.style().objectName().lower() == "fusion"
    assert not win.windowIcon().isNull()
    assert win.brand_icon_label is not None and not win.brand_icon_label.pixmap().isNull()
    assert not hasattr(win, "mode_pill")
    assert not hasattr(win, "lbl_channels")
    assert win.subtitle_label.text() == "ABO₃ 钙钛矿五晶系 XRD 识别与谱形核查"
    assert win.ey1.text() == "主晶系判定"
    assert win.ey2.text() == "谱形复核"
    assert win.lbl_pred_disclaimer.text() == "未校准相对匹配分，非严格概率。"
    assert win.lbl_full_title.text() == "全谱衍射图"
    assert win.btn_advanced_toggle.text() == "▶ 高级参数与指标"

    pal = app.palette()
    for role in (
        QPalette.ColorRole.Window,
        QPalette.ColorRole.Base,
        QPalette.ColorRole.AlternateBase,
        QPalette.ColorRole.Button,
    ):
        assert pal.color(role).lightness() > 220, f"Role {role} remained dark"
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
        QPalette.ColorRole.PlaceholderText,
    ):
        assert pal.color(role).lightness() < 130, f"Text role {role} remained light"
    assert pal.color(QPalette.ColorRole.Highlight).lightness() < 150
    assert pal.color(QPalette.ColorRole.HighlightedText).lightness() > 230

    for selector in (
        "QScrollArea",
        "QWidget#ScrollContent",
        "QLabel",
        "QCheckBox",
        "QDoubleSpinBox",
        "QComboBox",
        "QTableWidget",
        "QTableWidget::item",
    ):
        assert selector in APP_QSS

    # Verify scroll viewport background is light, not black
    scroll = win.findChild(QScrollArea, "DetailScrollArea")
    assert scroll is not None
    scroll_img = scroll.viewport().grab().toImage()
    assert scroll_img.pixelColor(10, 10).lightness() > 220

    # Verify QComboBox under forced light theme renders light background
    probe_combo = QComboBox(win)
    probe_combo.addItem("测试项")
    probe_combo.resize(120, 30)
    combo_img = probe_combo.grab().toImage()
    assert combo_img.pixelColor(10, 15).lightness() > 200

    assert win.predictor is not None and win.predictor.sidehead_loaded is True
    assert win.predictor.general7_loaded is True
    assert win.advanced_body.isVisible() is False
    assert win.btn_advanced_toggle.isChecked() is False
    assert win.spin_sidehead.isEnabled() is True

    # Expand collapsible advanced parameters section
    win.btn_advanced_toggle.click()
    app.processEvents()
    assert win.advanced_body.isVisible() is True
    assert win.btn_advanced_toggle.text() == "▼ 高级参数与指标"

    t1, v1 = _synthetic_spectrum_xy(28.44, 47.30, 80.0)
    t_short, v_short = _synthetic_spectrum_xy(12.5, 18.2, 21.0)
    raw_full = "\n".join(f"{a:.4f} {b:.2f}" for a, b in zip(t1, v1)).encode("utf-8")
    raw_short = "\n".join(f"{a:.4f} {b:.2f}" for a, b in zip(t_short, v_short)).encode("utf-8")
    win.load_bytes_items(
        [
            (raw_full, "si_like.xy", "si_like.xy"),
            (raw_short, "short.xy", "short.xy"),
            (b"not numeric\n", "bad.xy", "bad.xy"),
        ]
    )
    assert win.table.rowCount() == 3
    assert "总数 3" in win.kpi_label.text()
    assert win.table.horizontalScrollBar().isVisible() is False
    assert win.table.columnWidth(0) >= 92
    assert win.table.columnWidth(1) >= 120

    # Live threshold re-evaluation without re-running ONNX
    win.spin_entropy.setValue(0.700)
    app.processEvents()
    ok_recs = [rec for rec in win._displayed_records if rec.result.status == "OK"]
    assert any(rec.result.entropy_flagged for rec in ok_recs)

    # Select si_like.xy in piezo mode and verify nice ticks + unzoomed zoom-window drag + full-plot drag
    for idx, rec in enumerate(win._displayed_records):
        if rec.sample == "si_like.xy":
            win.table.selectRow(idx)
            break
    app.processEvents()
    win.plot_full.repaint()
    win.plot_111.repaint()
    win.plot_200.repaint()
    assert win.plot_full.last_major_step in (5.0, 10.0)
    assert win.plot_111.last_major_step == 0.5
    assert win.plot_200.last_major_step == 0.5
    assert win.plot_111.last_y_ticks and all(y >= 0.0 for y in win.plot_111.last_y_ticks)
    assert len(win.plot_full.last_detected_peaks) >= 2

    def _simulate_drag(widget, dx_px: float):
        center = widget._plot_rect().center()
        p0 = QPointF(center.x(), center.y())
        p1 = QPointF(center.x() + dx_px, center.y())
        ev_press = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            p0,
            widget.mapToGlobal(p0.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ev_move = QMouseEvent(
            QMouseEvent.Type.MouseMove,
            p1,
            widget.mapToGlobal(p1.toPoint()),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ev_release = QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            p1,
            widget.mapToGlobal(p1.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        widget.mousePressEvent(ev_press)
        assert ev_press.isAccepted()
        assert widget.cursor().shape() == Qt.CursorShape.ClosedHandCursor
        widget.mouseMoveEvent(ev_move)
        assert ev_move.isAccepted()
        widget.mouseReleaseEvent(ev_release)
        assert ev_release.isAccepted()

    # Zoom windows must pan smoothly even WITHOUT prior wheel zoom, syncing SpinBoxes without rebound
    orig_111 = win.plot_111._x_range
    _simulate_drag(win.plot_111, -80.0)
    app.processEvents()
    assert win.plot_111._x_range[0] > orig_111[0] + 0.2
    assert win.spin_111_lo.value() == pytest.approx(win.plot_111._x_range[0], abs=0.02)

    orig_200 = win.plot_200._x_range
    _simulate_drag(win.plot_200, 80.0)
    app.processEvents()
    assert win.plot_200._x_range[0] < orig_200[0] - 0.2
    assert win.spin_200_lo.value() == pytest.approx(win.plot_200._x_range[0], abs=0.02)

    # Full plot after wheel zoom must also pan smoothly left & right
    c_full = win.plot_full._plot_rect().center()
    wheel_ev = QWheelEvent(
        c_full,
        win.plot_full.mapToGlobal(c_full.toPoint()),
        QPointF(0, 0).toPoint(),
        QPointF(0, 120).toPoint(),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    win.plot_full.wheelEvent(wheel_ev)
    assert win.plot_full._x_range[1] - win.plot_full._x_range[0] < 65.0
    full_before = win.plot_full._x_range
    _simulate_drag(win.plot_full, -90.0)
    assert win.plot_full._x_range[0] > full_before[0] + 0.5

    # Switch to General 7-system mode -> neutral UI, no alerts, immediate recompute, top-2 peak auto-zoom
    win.set_mode("general")
    app.processEvents()
    assert win.predictor.mode == "general"
    assert win.spin_sidehead.isEnabled() is False
    assert win.table.isColumnHidden(0) is True
    assert win.table.isColumnHidden(5) is True
    assert win.lbl_grade_pill.isHidden() is True
    assert win.lbl_badge.isHidden() is True
    assert "常规" not in win.kpi_label.text() and "复核" not in win.kpi_label.text()
    assert win.ey2.text() == "谱图概览"
    ok_gen = [rec for rec in win._displayed_records if rec.result.status == "OK"]
    assert all(
        rec.result.mode == "general"
        and rec.result.alert_enabled is False
        and rec.result.review_badge == "N/A"
        and len(rec.result.scores or {}) == 7
        for rec in ok_gen
    )

    for idx, rec in enumerate(win._displayed_records):
        if rec.sample == "si_like.xy":
            win.table.selectRow(idx)
            break
    app.processEvents()
    assert win.spin_111_lo.value() == pytest.approx(26.4, abs=0.2)
    assert win.spin_111_hi.value() == pytest.approx(30.4, abs=0.2)
    assert win.spin_200_lo.value() == pytest.approx(45.3, abs=0.2)
    assert win.spin_200_hi.value() == pytest.approx(49.3, abs=0.2)
    assert "主峰 1" in win.lbl_111_title.text()

    # Manual zoom edit persists for current sample, and auto-zoom button restores peak window
    win.spin_111_lo.setValue(25.0)
    app.processEvents()
    assert win.spin_111_lo.value() == pytest.approx(25.0, abs=0.05)
    win.btn_auto_zoom.click()
    app.processEvents()
    assert win.spin_111_lo.value() == pytest.approx(26.4, abs=0.2)

    # Switch back to Piezo mode -> restores full alerts, columns, and KPI counts
    win.set_mode("piezo")
    app.processEvents()
    assert win.table.isColumnHidden(0) is False
    assert win.table.isColumnHidden(5) is False
    assert win.lbl_grade_pill.isHidden() is False
    assert "建议复核" in win.kpi_label.text()

    # Live zh <-> en bilingual toggle across piezo and general modes without restart or re-inference
    import re as _re
    win.btn_lang.click()
    app.processEvents()
    assert win._lang == "en"
    assert win.btn_lang.text() == "中文"
    assert win.subtitle_label.text() == "ABO3 5-System XRD Screening & Profile Inspection"
    assert win.btn_mode_piezo.text() == "Piezoceramics (5-System)"
    assert win.btn_mode_general.text() == "General Inorganic (7-System)"
    assert win.ey1.text() == "Primary Symmetry"
    assert win.ey2.text() == "Profile Check"
    assert win.lbl_pred_disclaimer.text() == "Uncalibrated relative scores (not strict probabilities)."
    assert win.lbl_full_title.text() == "Full XRD Pattern"
    assert win.btn_reset_full.text() == "Reset View"
    assert "{111} Zoom" in win.lbl_111_title.text()
    assert "{200} Zoom" in win.lbl_200_title.text()
    assert win.btn_advanced_toggle.text() == "▶ Advanced Metrics"
    win.btn_advanced_toggle.click()
    app.processEvents()
    assert win.btn_advanced_toggle.text() == "▼ Advanced Metrics"
    assert win.lbl_grade_pill.text() in ("High", "Moderate", "Review")
    assert win.table.horizontalScrollBar().isVisible() is False
    assert win.table.columnWidth(1) >= 100
    # No untranslated Chinese left in core English UI widgets or score bars
    for text_val in (
        win.kpi_label.text(),
        win.lbl_pred_zh.text(),
        win.lbl_badge.text(),
        win.lbl_reasons.text(),
        win.lbl_adv_metrics.text(),
        win.lbl_111_cap.text(),
        win.lbl_200_cap.text(),
        *(lbl for lbl, _, _ in win.score_bars._items),
    ):
        assert not _re.search(r"[\u4e00-\u9fff]", text_val), f"Untranslated Chinese in EN UI: {text_val!r}"

    win.set_mode("general")
    app.processEvents()
    assert win.ey2.text() == "Pattern Overview"
    assert "Peak 1 Zoom" in win.lbl_111_title.text()
    assert "Peak 2 Zoom" in win.lbl_200_title.text()
    assert not _re.search(r"[\u4e00-\u9fff]", win.lbl_reasons.text())

    # Verify selecting error row in English mode renders cleanly without KeyError
    for idx, rec in enumerate(win._displayed_records):
        if rec.sample == "bad.xy":
            win.table.selectRow(idx)
            break
    app.processEvents()
    assert not _re.search(r"[\u4e00-\u9fff]", win.detail_meta.text())

    # Verify export CSV keeps fixed schema even while UI language is English
    en_out = tmp_path / "en_exports"
    en_written = save_predictions(
        [r.result for r in win._displayed_records],
        csv_path=en_out / "en_gui.csv",
        predictor=win.predictor,
    )
    assert en_written["csv"].read_bytes().decode("utf-8-sig").splitlines()[0].split(",") == EXPORT_COLUMNS

    # Toggle back to Chinese interactively
    win.btn_lang.click()
    app.processEvents()
    assert win._lang == "zh"
    assert win.btn_lang.text() == "EN"
    assert win.ey1.text() == "主晶系判定"
    assert win.ey2.text() == "谱图概览"
    win.set_mode("piezo")
    app.processEvents()
    assert win.ey2.text() == "谱形复核"

    win.resize(1240, 780)
    win.repaint()
    win.plot_full.reset_view()
    win.plot_full.repaint()
    win.plot_111.repaint()
    win.plot_200.repaint()
    win.score_bars.repaint()

    out_dir = tmp_path / "gui_exports"
    written = save_predictions(
        [r.result for r in win._displayed_records],
        csv_path=out_dir / "gui.csv",
        json_path=out_dir / "gui.json",
        xlsx_path=out_dir / "gui.xlsx",
        predictor=win.predictor,
    )
    assert all(p.is_file() for p in written.values())
    assert written["csv"].read_bytes().decode("utf-8-sig").splitlines()[0].split(",") == EXPORT_COLUMNS
    win.close()

    # 2. Missing sidehead fallback bundle
    fb_dir, _, _, _, _ = _build_synthetic_onnx_bundle(tmp_path / "fallback")
    (fb_dir / "ood_sidehead_v4_s12.onnx").unlink()
    win_fb = PiezoAIMainWindow(model_dir=fb_dir, backend="onnx", sync_init=True)
    assert win_fb.spin_sidehead.isEnabled() is False
    assert "兜底" in win_fb.spin_sidehead.toolTip()
    win_fb.load_bytes_items([(raw_full, "full_fb.xy", "full_fb.xy")])
    assert win_fb._displayed_records[0].result.review_mode == "entropy_only_fallback"
    win_fb.close()
    apply_light_theme(app)
