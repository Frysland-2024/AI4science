"""Synthetic unit tests for PiezoAI v1.1.0 multi-format parser, review hint,
zoom window slicing, and CSV/XLSX summary exports.
"""

from __future__ import annotations

import hashlib
import io
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deployments" / "PiezoAI_v1.1.0"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from piezoai_utils import (  # noqa: E402
    CLASSES_GENERAL,
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_GENERAL_ENTROPY_THRESHOLD,
    DEFAULT_SIDEHEAD_THRESHOLD,
    PlanDSideheadEnsemble,
    SIDEHEAD_V4_FILENAME,
    build_summary_csv_bytes,
    build_summary_xlsx_bytes,
    compute_energy_score,
    compute_nice_x_ticks,
    compute_shannon_entropy,
    detect_plot_peaks,
    evaluate_review_hint,
    find_top_diffraction_peaks,
    parse_spectrum_bytes,
    slice_zoom_window,
    try_load_plan_d_sidehead,
)

CLASSES = ("orthorhombic", "tetragonal", "trigonal", "cubic")
SRC_DIR = REPO_ROOT / "xrd_robustness" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _synthetic_pattern(start: float = 10.0, stop: float = 80.0, step: float = 0.02):
    n = int(round((stop - start) / step)) + 1
    t = start + step * np.arange(n, dtype=np.float64)
    v = (
        100.0
        + 1200.0 * np.exp(-0.5 * ((t - 38.5) / 0.12) ** 2)
        + 900.0 * np.exp(-0.5 * ((t - 44.8) / 0.12) ** 2)
        + 1500.0 * np.exp(-0.5 * ((t - 45.4) / 0.12) ** 2)
    )
    return t, v


def _make_rasx_bytes(t: np.ndarray, v: np.ndarray, member: str = "Data0/Profile0.txt") -> bytes:
    buf = io.BytesIO()
    lines = "\n".join(f"{x:.4f}\t{y:.2f}\t1.0" for x, y in zip(t, v))
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member, lines.encode("utf-8"))
    return buf.getvalue()


def _make_rigaku_fi_bytes(t: np.ndarray, v: np.ndarray) -> bytes:
    hdr = bytearray(3158)
    hdr[0:4] = b"FI\x00\x00"
    step = float(t[1] - t[0])
    struct.pack_into("<fff", hdr, 2962, float(t[0]), float(t[-1]), step)
    struct.pack_into("<I", hdr, 3154, len(t))
    return bytes(hdr) + np.asarray(v, dtype="<f4").tobytes()


def _make_bruker_raw101_bytes(
    t: np.ndarray, v: np.ndarray, supp_len: int = 0
) -> bytes:
    range_hdr_len = 304
    buf = bytearray(712 + range_hdr_len + supp_len)
    buf[0:8] = b"RAW1.01\x00"
    struct.pack_into("<I", buf, 12, 1)  # 1 scan range
    struct.pack_into("<II", buf, 712, range_hdr_len, len(t))
    struct.pack_into("<d", buf, 728, float(t[0]))
    struct.pack_into("<d", buf, 888, float(t[1] - t[0]))
    struct.pack_into("<I", buf, 712 + 256, supp_len)
    return bytes(buf) + np.asarray(v, dtype="<f4").tobytes()


def test_parse_rasx_standard_and_fallback_member():
    t, v = _synthetic_pattern(20.0, 60.0, 0.05)
    for member in ("Data0/Profile0.txt", "Data1/Profile2.txt"):
        spec = parse_spectrum_bytes(_make_rasx_bytes(t, v, member=member), "demo.rasx")
        assert spec.format_name == "Rigaku RASX"
        assert np.allclose(spec.two_theta, t, atol=1e-4)
        assert np.allclose(spec.intensity, v, atol=1e-2)


def test_parse_rigaku_fi_raw():
    t, v = _synthetic_pattern(20.0, 80.0, 0.02)
    spec = parse_spectrum_bytes(_make_rigaku_fi_bytes(t, v), "sample.RAW")
    assert spec.format_name == "Rigaku RAW (FI)"
    assert len(spec.two_theta) == len(t)
    assert np.allclose(spec.two_theta, t, atol=1e-3)
    assert np.allclose(spec.intensity, v, atol=1e-2)


@pytest.mark.parametrize("supp_len", [0, 40])
def test_parse_bruker_raw101_with_and_without_supp_header(supp_len: int):
    t, v = _synthetic_pattern(10.0, 70.0, 0.02)
    spec = parse_spectrum_bytes(
        _make_bruker_raw101_bytes(t, v, supp_len=supp_len), "scan.raw"
    )
    assert spec.format_name == "Bruker RAW1.01"
    assert np.allclose(spec.two_theta, t, atol=1e-6)
    assert np.allclose(spec.intensity, v, atol=1e-2)


def test_parse_ras_and_headered_text_formats():
    t, v = _synthetic_pattern(15.0, 55.0, 0.1)
    ras_text = (
        "*RAS_DATA_START\n*RAS_HEADER_START\n*DISP_NOTE \"Demo\"\n*RAS_INT_START\n"
        + "\n".join(f"{x:.4f} {y:.2f} 1.0000" for x, y in zip(t, v))
        + "\n*RAS_INT_END\n*RAS_DATA_END\n"
    )
    spec_ras = parse_spectrum_bytes(ras_text.encode("utf-8"), "demo.ras")
    assert spec_ras.format_name == "Rigaku RAS"
    assert np.allclose(spec_ras.two_theta, t, atol=1e-4)

    csv_text = "two_theta,intensity\n" + "\n".join(f"{x:.4f},{y:.2f}" for x, y in zip(t, v))
    spec_csv = parse_spectrum_bytes(csv_text.encode("utf-8-sig"), "demo.csv")
    assert spec_csv.format_name == "Text (CSV)"
    assert np.allclose(spec_csv.two_theta, t, atol=1e-4)

    # Header with Chinese metadata + stray numeric line before real scan + 3rd error column
    txt_text = (
        "# 仪器导出测试\n样品: Demo\n40 15\n2Theta;Intensity;Error\n"
        + "\n".join(f"{x:.4f};{y:.2f};1.5" for x, y in zip(t, v))
    )
    spec_txt = parse_spectrum_bytes(txt_text.encode("gb18030"), "demo.xye")
    assert spec_txt.format_name == "Text (XYE)"
    assert np.allclose(spec_txt.two_theta, t, atol=1e-4)


def test_parse_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        parse_spectrum_bytes(b"", "empty.txt")
    with pytest.raises(ValueError, match="RAW4"):
        parse_spectrum_bytes(b"RAW4.00\x00" + b"\x00" * 100, "v4.raw")
    flat = "\n".join(f"{10 + 0.1 * i:.2f} 100.0" for i in range(100)).encode("utf-8")
    with pytest.raises(ValueError, match="平直"):
        parse_spectrum_bytes(flat, "flat.xy")


def test_review_hint_entropy_and_pseudocubic_caution():
    # Confident tetragonal
    r_ok = evaluate_review_hint(
        [0.05, 0.85, 0.05, 0.05], CLASSES, coverage=0.95, min_coverage=0.857
    )
    assert r_ok["level"] == "normal"
    assert not r_ok["entropy_flagged"]
    assert r_ok["entropy"] < DEFAULT_ENTROPY_THRESHOLD

    # High-entropy competing phases
    r_rev = evaluate_review_hint(
        [0.36, 0.34, 0.18, 0.12], CLASSES, coverage=0.95, min_coverage=0.857
    )
    assert r_rev["level"] == "review"
    assert r_rev["entropy_flagged"]
    assert r_rev["entropy"] == pytest.approx(compute_shannon_entropy([0.36, 0.34, 0.18, 0.12]))

    # Pseudocubic T/C caution even below entropy threshold
    r_pc = evaluate_review_hint(
        [0.01, 0.28, 0.01, 0.69, 0.01], CLASSES, coverage=0.95, min_coverage=0.857
    )
    assert r_pc["pseudocubic_caution"]
    assert r_pc["level"] == "caution"

    # Low coverage caution
    r_cov = evaluate_review_hint(
        [0.05, 0.85, 0.05, 0.05], CLASSES, coverage=0.43, min_coverage=0.857
    )
    assert r_cov["low_coverage"]
    assert r_cov["level"] == "caution"


def test_slice_zoom_window():
    t, v = _synthetic_pattern(10.0, 80.0, 0.02)
    ts, vs, pk_x, pk_y = slice_zoom_window(t, v, 43.5, 46.5)
    assert len(ts) > 50
    assert pk_x == pytest.approx(45.4, abs=0.03)
    assert pk_y == float(np.max(vs))

    ts_empty, _, pk_none, _ = slice_zoom_window(t, v, 85.0, 90.0)
    assert len(ts_empty) == 0
    assert pk_none is None


def test_export_csv_and_xlsx():
    cols = ["样品名称", "预测晶系", "输出熵H", "复核提示"]
    rows = [
        {"样品名称": "demo_1.rasx", "预测晶系": "四方 (Tetragonal)", "输出熵H": 0.72, "复核提示": "常规通过"},
        {"样品名称": "demo_2.raw", "预测晶系": "立方 (Cubic)", "输出熵H": 1.12, "复核提示": "建议人工复核"},
    ]
    csv_bytes = build_summary_csv_bytes(rows, cols)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    text = csv_bytes.decode("utf-8-sig")
    assert "demo_1.rasx" in text and "建议人工复核" in text

    xlsx_bytes = build_summary_xlsx_bytes(rows, cols)
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {
            "[Content_Types].xml",
            "_rels/.rels",
            "xl/workbook.xml",
            "xl/_rels/workbook.xml.rels",
            "xl/worksheets/sheet1.xml",
        }.issubset(names)
        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        sheet_xml_str = ET.tostring(sheet_root, encoding="unicode")
        assert "demo_1.rasx" in sheet_xml_str
        assert "1.12" in sheet_xml_str


def _make_synthetic_sidehead_state(
    encoder_sha256: str = "a" * 64,
    head_sha256: str = "b" * 64,
    in_dim: int = 1538,
    hidden_dim: int = 64,
    bias_val: float = 0.0,
) -> dict:
    models = []
    for seed in range(5):
        net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(hidden_dim, 1),
        )
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net[4].bias.fill_(bias_val + 0.01 * seed)
        models.append(
            {
                "seed": 20261214 + seed,
                "mean": torch.zeros(in_dim, dtype=torch.float32),
                "sd": torch.ones(in_dim, dtype=torch.float32),
                "state_dict": net.state_dict(),
            }
        )
    return {
        "version": "Synthetic-Test-Sidehead",
        "encoder_sha256": encoder_sha256,
        "head_sha256": head_sha256,
        "window_deg": [20.0, 80.0],
        "in_dim": in_dim,
        "hidden_dim": hidden_dim,
        "default_threshold": DEFAULT_SIDEHEAD_THRESHOLD,
        "models": models,
    }


class _FakeStageEncoder(nn.Module):
    def __init__(self, fail_forward: bool = False) -> None:
        super().__init__()
        self.fail_forward = fail_forward
        self.stages = nn.ModuleList(
            [
                nn.Conv1d(1, 64, kernel_size=3, padding=1),
                nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            ]
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = self.stages[0](x)
        h = self.stages[1](h)
        h = self.stages[2](h)
        if self.fail_forward:
            raise RuntimeError("simulated forward error")
        b = h.shape[0]
        feats = torch.zeros((b, 3584), dtype=torch.float32, device=h.device)
        feats[:, :256] = h.mean(dim=-1)
        return {"features": feats}


class _FakeHead:
    def logits(self, feats: np.ndarray) -> np.ndarray:
        out = np.zeros((len(feats), 4), dtype=np.float64)
        out[:, 1] = 3.0
        return out

    def scores(self, feats: np.ndarray) -> np.ndarray:
        z = self.logits(feats)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


def _dummy_align(x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = x[:, :3500].astype(np.float64)
    m = mask[:, :3500].copy()
    lo = np.min(np.where(m, y, np.inf), axis=1, keepdims=True)
    hi = np.max(np.where(m, y, -np.inf), axis=1, keepdims=True)
    if not np.all(hi > lo):
        raise ValueError("flat observed signal")
    return np.where(m, 100.0 * (y - lo) / (hi - lo), 0.0).astype(np.float32), m


def test_compute_energy_score_1d_and_2d():
    z1 = np.array([1.0, 2.0, 0.5, -1.0], dtype=np.float64)
    z2 = np.array([[1.0, 2.0, 0.5, -1.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    e1 = compute_energy_score(z1)
    e2 = compute_energy_score(z2)
    assert np.isfinite(e1)
    assert e2.shape == (2,)
    assert float(e1) == pytest.approx(float(e2[0]))
    assert float(e2[1]) == pytest.approx(-np.log(4.0))


def test_review_hint_plan_d_dual_trigger_and_fallback():
    confident = [0.03, 0.90, 0.04, 0.03]
    competing = [0.36, 0.34, 0.18, 0.12]

    # 1. Sidehead present & below both thresholds -> normal
    r_norm = evaluate_review_hint(
        confident, CLASSES, coverage=0.95, min_coverage=0.857, sidehead_score=0.10
    )
    assert r_norm["level"] == "normal"
    assert r_norm["sidehead_available"] is True
    assert r_norm["sidehead_flagged"] is False
    assert r_norm["trigger_source"] == "未触发"

    # 2. Sidehead-only trigger (low entropy, high [20, 80] impurity logit)
    r_sh = evaluate_review_hint(
        confident, CLASSES, coverage=0.95, min_coverage=0.857, sidehead_score=0.65
    )
    assert r_sh["level"] == "review"
    assert r_sh["entropy_flagged"] is False
    assert r_sh["sidehead_flagged"] is True
    assert r_sh["trigger_source"] == "20°–80°侧头（局部弱杂峰）"
    assert any("局部杂相侧头触发" in msg for msg in r_sh["reasons"])

    # 3. Entropy-only trigger (high entropy, low sidehead logit)
    r_ent = evaluate_review_hint(
        competing, CLASSES, coverage=0.95, min_coverage=0.857, sidehead_score=0.10
    )
    assert r_ent["level"] == "review"
    assert r_ent["entropy_flagged"] is True
    assert r_ent["sidehead_flagged"] is False
    assert r_ent["trigger_source"] == "输出熵（相竞争/相界过渡）"
    assert any("相竞争信号触发" in msg for msg in r_ent["reasons"])

    # 4. Dual-channel simultaneous trigger
    r_dual = evaluate_review_hint(
        competing, CLASSES, coverage=0.95, min_coverage=0.857, sidehead_score=0.72
    )
    assert r_dual["level"] == "review"
    assert r_dual["entropy_flagged"] is True
    assert r_dual["sidehead_flagged"] is True
    assert r_dual["trigger_source"] == "双通道（相竞争+弱杂峰）"
    assert any("相竞争信号触发" in msg for msg in r_dual["reasons"])
    assert any("局部杂相侧头触发" in msg for msg in r_dual["reasons"])

    # 5. Missing / non-finite sidehead -> seamless pure-entropy fallback
    for bad_sh in (None, float("nan"), float("inf")):
        r_fb = evaluate_review_hint(
            competing, CLASSES, coverage=0.95, min_coverage=0.857, sidehead_score=bad_sh
        )
        assert r_fb["sidehead_available"] is False
        assert r_fb["sidehead_score"] is None
        assert r_fb["sidehead_flagged"] is False
        assert r_fb["entropy_flagged"] is True
        assert r_fb["trigger_source"] == "输出熵（相竞争/相界过渡）"


def test_try_load_plan_d_sidehead_fallback_and_validation(tmp_path: Path):
    # Missing optional file returns None for pure-entropy fallback
    assert (
        try_load_plan_d_sidehead(
            tmp_path,
            expected_encoder_sha256="a" * 64,
            expected_head_sha256="b" * 64,
            filename=SIDEHEAD_V4_FILENAME,
        )
        is None
    )

    state = _make_synthetic_sidehead_state(bias_val=0.50)
    pt_path = tmp_path / SIDEHEAD_V4_FILENAME
    torch.save(state, pt_path)
    actual_sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()

    ens = try_load_plan_d_sidehead(
        tmp_path,
        expected_encoder_sha256="A" * 64,
        expected_head_sha256="B" * 64,
        filename=SIDEHEAD_V4_FILENAME,
        expected_sidehead_sha256=actual_sha,
    )
    assert isinstance(ens, PlanDSideheadEnsemble)
    assert len(ens.members) == 5

    # Tampered sidehead SHA raises ValueError
    with pytest.raises(ValueError, match="SHA-256"):
        try_load_plan_d_sidehead(
            tmp_path,
            expected_encoder_sha256="a" * 64,
            expected_head_sha256="b" * 64,
            filename=SIDEHEAD_V4_FILENAME,
            expected_sidehead_sha256="0" * 64,
        )

    # Mismatched frozen main-model binding raises ValueError
    with pytest.raises(ValueError, match="哈希"):
        try_load_plan_d_sidehead(
            tmp_path,
            expected_encoder_sha256="c" * 64,
            expected_head_sha256="b" * 64,
            filename=SIDEHEAD_V4_FILENAME,
            expected_sidehead_sha256=actual_sha,
        )


def test_plan_d_sidehead_score_spectra_and_hook_cleanup():
    state = _make_synthetic_sidehead_state(bias_val=0.60)
    ens = PlanDSideheadEnsemble(state)
    grid = 10.0 + 0.02 * np.arange(3501)
    t_full, v_full = _synthetic_pattern(10.0, 80.0, 0.02)
    t_short, v_short = _synthetic_pattern(10.0, 21.5, 0.02)

    enc = _FakeStageEncoder().eval().requires_grad_(False)
    head = _FakeHead()
    scores = ens.score_spectra_20_80(
        enc, head, [(t_full, v_full), (t_short, v_short)], grid, _dummy_align
    )
    assert scores[0] == pytest.approx(0.62, abs=1e-5)
    assert scores[1] is None
    assert len(enc.stages[1]._forward_hooks) == 0
    assert len(enc.stages[2]._forward_hooks) == 0

    # Hooks are still cleaned up if forward fails mid-call
    failing_enc = _FakeStageEncoder(fail_forward=True).eval().requires_grad_(False)
    with pytest.raises(RuntimeError, match="simulated forward error"):
        ens.score_spectra_20_80(failing_enc, head, [(t_full, v_full)], grid, _dummy_align)
    assert len(failing_enc.stages[1]._forward_hooks) == 0
    assert len(failing_enc.stages[2]._forward_hooks) == 0

    # Refuses non-eval encoder
    train_enc = _FakeStageEncoder().train()
    with pytest.raises(ValueError, match="eval"):
        ens.score_spectra_20_80(train_enc, head, [(t_full, v_full)], grid, _dummy_align)


def test_export_piezoai_sidehead_roundtrip_and_verify(tmp_path: Path):
    import importlib.util

    script_path = REPO_ROOT / "scripts" / "export_piezoai_sidehead.py"
    spec = importlib.util.spec_from_file_location("export_piezoai_sidehead", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    syn_state = _make_synthetic_sidehead_state(bias_val=0.40)
    bundle = {
        mod.DEFAULT_PROTOCOL: (
            [
                {
                    "seed": m["seed"],
                    "mean": m["mean"],
                    "sd": m["sd"],
                    "net": m["state_dict"],
                }
                for m in syn_state["models"]
            ],
            [],
        )
    }
    packed = mod.build_sidehead_state(
        bundle=bundle,
        protocol=mod.DEFAULT_PROTOCOL,
        encoder_sha256="a" * 64,
        head_sha256="b" * 64,
        default_threshold=0.430579,
    )
    out_pt = tmp_path / SIDEHEAD_V4_FILENAME
    torch.save(packed, out_pt)
    loaded = torch.load(out_pt, map_location="cpu", weights_only=True)
    mod.verify_parity(packed, loaded)

    # Confirm PlanDSideheadEnsemble loads the packaged artifact cleanly
    ens = PlanDSideheadEnsemble(loaded)
    assert len(ens.members) == 5
    assert ens.default_threshold == pytest.approx(0.430579)


def test_general7_class_order_matches_health_reports():
    from xrd_robustness.gen3.health_reports import CLASSES as GEN3_CLASSES_7

    assert CLASSES_GENERAL == GEN3_CLASSES_7
    assert CLASSES_GENERAL == (
        "triclinic",
        "monoclinic",
        "orthorhombic",
        "tetragonal",
        "trigonal",
        "hexagonal",
        "cubic",
    )


def test_review_hint_general_mode_uncertainty_and_no_sidehead():
    confident_7 = [0.01, 0.01, 0.02, 0.02, 0.02, 0.02, 0.90]
    competing_7 = [0.15, 0.18, 0.16, 0.15, 0.12, 0.12, 0.12]
    pseudocubic_7 = [0.01, 0.01, 0.02, 0.35, 0.02, 0.02, 0.57]

    # General mode completely disables alerts, pseudocubic cautions, and 3-tier grading
    for vec, cov in ((confident_7, 0.98), (competing_7, 0.98), (pseudocubic_7, 0.40)):
        r_gen = evaluate_review_hint(
            vec,
            CLASSES_GENERAL,
            coverage=cov,
            min_coverage=0.857,
            sidehead_score=0.95,
            mode="general",
        )
        assert r_gen["mode"] == "general"
        assert r_gen["alert_enabled"] is False
        assert r_gen["entropy"] is None
        assert r_gen["entropy_flagged"] is False
        assert r_gen["sidehead_available"] is False
        assert r_gen["sidehead_flagged"] is False
        assert r_gen["sidehead_score"] is None
        assert r_gen["pseudocubic_caution"] is False
        assert r_gen["low_coverage"] is False
        assert r_gen["level"] == "N/A"
        assert r_gen["badge"] == "N/A"
        assert r_gen["reference_grade"] == "N/A"
        assert r_gen["short_hint"] == "N/A"
        assert r_gen["trigger_source"] == "N/A"
        assert r_gen["reasons"] == []
        assert r_gen["guidance"] == []


def test_compute_nice_x_ticks_125_and_zoom():
    # Full spectrum wide screen -> 5 deg major, 1 deg minor
    maj_s, min_s, maj_ticks, _ = compute_nice_x_ticks(10.0, 80.0, 720.0, is_zoom_window=False)
    assert maj_s == 5.0 and min_s == 1.0
    assert maj_ticks[0] == 10.0 and maj_ticks[-1] == 80.0

    # Full spectrum narrow screen -> 10 deg major, 2 deg minor
    maj_s_n, min_s_n, _, _ = compute_nice_x_ticks(10.0, 80.0, 360.0, is_zoom_window=False)
    assert maj_s_n == 10.0 and min_s_n == 2.0

    # Zoom window (~3 deg span) -> forced 0.5 deg major, 0.1 deg minor
    maj_z, min_z, z_ticks, _ = compute_nice_x_ticks(37.0, 40.0, 380.0, is_zoom_window=True)
    assert maj_z == 0.5 and min_z == 0.1
    assert z_ticks == [37.0, 37.5, 38.0, 38.5, 39.0, 39.5, 40.0]

    # Zoomed-in tight window -> 0.2 or 0.1 deg
    maj_tight, _, _, _ = compute_nice_x_ticks(44.8, 45.8, 380.0, is_zoom_window=True)
    assert maj_tight in (0.1, 0.2)


def test_detect_plot_peaks_multi_peak_and_noise_filter():
    t = 10.0 + 0.02 * np.arange(3501, dtype=np.float64)
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 6.0, size=len(t))
    v = (
        120.0
        + noise
        + 1200.0 * np.exp(-0.5 * ((t - 44.75) / 0.11) ** 2)
        + 1750.0 * np.exp(-0.5 * ((t - 45.35) / 0.11) ** 2)
        + 500.0 * np.exp(-0.5 * ((t - 46.10) / 0.12) ** 2)
    )
    zoom_peaks = detect_plot_peaks(t, v, 43.5, 46.5, max_peaks=3, min_sep_deg=0.25, min_prominence_frac=0.06)
    xs = sorted(px for px, _ in zoom_peaks)
    assert len(xs) == 3
    assert xs[0] == pytest.approx(44.75, abs=0.05)
    assert xs[1] == pytest.approx(45.35, abs=0.05)
    assert xs[2] == pytest.approx(46.10, abs=0.05)


def test_find_top_diffraction_peaks_for_non_perovskite():
    t = 10.0 + 0.02 * np.arange(3501, dtype=np.float64)
    # Simulate Si-like strongest reflections around 28.44° and 47.30° + weak peak at 56.12° + sloped bg
    v = (
        180.0 - 1.2 * (t - 10.0)
        + 2400.0 * np.exp(-0.5 * ((t - 28.44) / 0.12) ** 2)
        + 1450.0 * np.exp(-0.5 * ((t - 47.30) / 0.12) ** 2)
        + 600.0 * np.exp(-0.5 * ((t - 56.12) / 0.12) ** 2)
    )
    peaks = find_top_diffraction_peaks(t, v, n_peaks=2, min_separation_deg=2.5, half_width_deg=2.0)
    assert len(peaks) == 2
    assert peaks[0][0] == pytest.approx(28.44, abs=0.05)
    assert peaks[0][2] == pytest.approx((26.4, 30.4), abs=0.1)
    assert peaks[1][0] == pytest.approx(47.30, abs=0.05)
    assert peaks[1][2] == pytest.approx((45.3, 49.3), abs=0.1)
