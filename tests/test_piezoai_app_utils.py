"""Synthetic unit tests for PiezoAI v1.0.0 multi-format parser, review hint,
zoom window slicing, and CSV/XLSX summary exports.
"""

from __future__ import annotations

import io
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deployments" / "PiezoAI_v1.0.0"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from piezoai_utils import (  # noqa: E402
    DEFAULT_ENTROPY_THRESHOLD,
    build_summary_csv_bytes,
    build_summary_xlsx_bytes,
    compute_shannon_entropy,
    evaluate_review_hint,
    parse_spectrum_bytes,
    slice_zoom_window,
)

CLASSES = ("orthorhombic", "tetragonal", "trigonal", "cubic")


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
        [0.05, 0.30, 0.04, 0.61], CLASSES, coverage=0.95, min_coverage=0.857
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
