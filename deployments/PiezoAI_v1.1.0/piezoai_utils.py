"""Utilities for PiezoAI v1.1.0 local lab app: multi-format XRD parsing,
batch summary export (UTF-8 BOM CSV & pure-Python XLSX), 5-crystal-system
Shannon entropy review hints (calibrated on 19-group OOF LOGO), and perovskite
{111}/{200} local zoom slicing.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from xml.sax.saxutils import escape as xml_escape

import numpy as np

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 30 * 1024 * 1024

CLASSES: tuple[str, ...] = ("orthorhombic", "tetragonal", "trigonal", "cubic", "monoclinic")
CLASSES_GENERAL: tuple[str, ...] = (
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
)
MODES: tuple[str, ...] = ("piezo", "general")
MODEL_GRID_START = 10.0
MODEL_GRID_STEP = 0.02
MODEL_GRID_POINTS = 3501
MODEL_GRID = MODEL_GRID_START + MODEL_GRID_STEP * np.arange(MODEL_GRID_POINTS, dtype=np.float64)
MIN_COVERAGE_BINS = 150
DEFAULT_MIN_COVERAGE = 0.8571428571428571

DEFAULT_ENTROPY_THRESHOLD = 0.850
DEFAULT_GENERAL_ENTROPY_THRESHOLD = 1.150
DEFAULT_SIDEHEAD_THRESHOLD = 0.431
SIDEHEAD_WINDOW_DEG = (20.0, 80.0)
SIDEHEAD_MIN_BINS = 150
SIDEHEAD_V4_FILENAME = "ood_sidehead_v4_s12.pt"
SIDEHEAD_V4_SHA256 = "9b39073dc844412ec7ecd06ca1a2482edaae5823761f1d65e49b9a67be0b8079"
GENERAL7_ONNX_FILENAME = "gen4_general7_head.onnx"

DEFAULT_WINDOW_111 = (37.0, 40.0)
DEFAULT_WINDOW_200 = (43.5, 46.5)

SUPPORTED_EXTENSIONS = (
    "rasx",
    "raw",
    "ras",
    "csv",
    "txt",
    "xy",
    "xye",
    "dat",
)

CLASS_LABELS_ZH = {
    "triclinic": "三斜 (Triclinic)",
    "monoclinic": "单斜 (Monoclinic)",
    "orthorhombic": "正交 (Orthorhombic)",
    "tetragonal": "四方 (Tetragonal)",
    "trigonal": "三方 (Trigonal)",
    "hexagonal": "六方 (Hexagonal)",
    "cubic": "立方 (Cubic)",
}

CLASS_SHORT_ZH = {
    "triclinic": "三斜",
    "monoclinic": "单斜",
    "orthorhombic": "正交",
    "tetragonal": "四方",
    "trigonal": "三方",
    "hexagonal": "六方",
    "cubic": "立方",
}

_FLOAT_TOKEN_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_SPLIT_RE = re.compile(r"[\s,;]+")


@dataclass(frozen=True)
class ParsedSpectrum:
    two_theta: np.ndarray
    intensity: np.ndarray
    format_name: str


def _decode_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _extract_numeric_pairs_from_lines(lines: Sequence[str]) -> np.ndarray:
    """Extract the longest contiguous strictly-increasing 2theta run from text lines.

    Handles header lines, metadata lines, comments (#, *, ;, //, !), CSV/TSV/space
    delimiters, and 3-column files (.xye / .ras) by reading the first two numeric columns.
    """
    runs: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []

    def _flush() -> None:
        nonlocal current
        if current:
            runs.append(current)
            current = []

    for line in lines:
        s = line.strip()
        if not s or s.startswith(("#", "*", ";", "//", "!")):
            _flush()
            continue
        parts = _SPLIT_RE.split(s)
        if len(parts) < 2 or not (_FLOAT_TOKEN_RE.match(parts[0]) and _FLOAT_TOKEN_RE.match(parts[1])):
            _flush()
            continue
        x = float(parts[0])
        y = float(parts[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            _flush()
            continue
        if current and x <= current[-1][0]:
            _flush()
        current.append((x, y))
    _flush()

    if not runs:
        raise ValueError("未在文本中识别到有效的两列数值衍射数据（2θ, 强度）")
    best = max(runs, key=len)
    return np.asarray(best, dtype=np.float64)


def _parse_rasx(raw: bytes) -> ParsedSpectrum:
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise ValueError("无效的 .rasx 文件（无法作为 ZIP 压缩包打开）") from exc

    with zf:
        names = zf.namelist()
        target = None
        if "Data0/Profile0.txt" in names:
            target = "Data0/Profile0.txt"
        else:
            candidates = sorted(
                n for n in names if re.match(r"^Data\d+/Profile\d+\.txt$", n, re.IGNORECASE)
            )
            if not candidates:
                candidates = sorted(n for n in names if n.lower().endswith(".txt"))
            if candidates:
                target = candidates[0]
        if target is None:
            raise ValueError(".rasx 压缩包内未找到 Profile 文本数据（如 Data0/Profile0.txt）")
        info = zf.getinfo(target)
        if info.file_size > MAX_UNCOMPRESSED_BYTES:
            raise ValueError(".rasx 解压后的谱图文本超过安全大小上限")
        text = _decode_text(zf.read(target))
    arr = _extract_numeric_pairs_from_lines(text.splitlines())
    return ParsedSpectrum(arr[:, 0], arr[:, 1], "Rigaku RASX")


def _parse_rigaku_fi_raw(raw: bytes) -> ParsedSpectrum:
    if len(raw) < 3162:
        raise ValueError("Rigaku FI .raw 文件长度不足（小于 3162 字节）")
    start, stop, step = struct.unpack_from("<fff", raw, 2962)
    n_points = struct.unpack_from("<I", raw, 3154)[0]
    if n_points <= 20:
        raise ValueError(f"Rigaku FI .raw 点数异常：{n_points}")
    expected_len = 3158 + 4 * n_points
    if expected_len != len(raw):
        raise ValueError(
            f"Rigaku FI .raw 文件字节数不匹配（预期 {expected_len}，实际 {len(raw)}）"
        )
    if not (math.isfinite(start) and math.isfinite(stop) and math.isfinite(step) and step > 0):
        raise ValueError("Rigaku FI .raw 角度步长头信息异常")
    end_est = start + step * (n_points - 1)
    if abs(end_est - stop) > max(0.15, 2.0 * step):
        raise ValueError(
            f"Rigaku FI .raw 起止角校验失败（推算终止角 {end_est:.3f}°，头记录 {stop:.3f}°）"
        )
    t = start + step * np.arange(n_points, dtype=np.float64)
    v = np.frombuffer(raw, dtype="<f4", count=n_points, offset=3158).astype(np.float64)
    return ParsedSpectrum(t, v, "Rigaku RAW (FI)")


def _parse_bruker_raw101(raw: bytes) -> ParsedSpectrum:
    if len(raw) < 1016:
        raise ValueError("Bruker RAW1.01 文件长度不足")
    n_ranges = struct.unpack_from("<I", raw, 12)[0]
    if n_ranges < 1:
        raise ValueError(f"Bruker RAW1.01 扫描段数异常：{n_ranges}")
    range_hdr_len, n_points = struct.unpack_from("<II", raw, 712)
    if n_points <= 20 or range_hdr_len < 184:
        raise ValueError(f"Bruker RAW1.01 段头或点数异常（header={range_hdr_len}, n={n_points}）")
    start = struct.unpack_from("<d", raw, 728)[0]
    step = struct.unpack_from("<d", raw, 888)[0]
    if not (math.isfinite(start) and math.isfinite(step) and step > 0):
        raise ValueError("Bruker RAW1.01 角度参数异常")

    supp_len = struct.unpack_from("<I", raw, 712 + 256)[0] if range_hdr_len >= 260 else 0
    off_with_supp = 712 + range_hdr_len + supp_len
    off_plain = 712 + range_hdr_len

    if supp_len > 0 and off_with_supp + 4 * n_points <= len(raw):
        data_offset = off_with_supp
    elif off_plain + 4 * n_points <= len(raw):
        data_offset = off_plain
    else:
        raise ValueError(
            f"Bruker RAW1.01 强度区越界（offset={off_with_supp}, n={n_points}, len={len(raw)}）"
        )
    t = start + step * np.arange(n_points, dtype=np.float64)
    v = np.frombuffer(raw, dtype="<f4", count=n_points, offset=data_offset).astype(np.float64)
    return ParsedSpectrum(t, v, "Bruker RAW1.01")


def _parse_ras_ascii(text: str) -> ParsedSpectrum:
    lines = text.splitlines()
    in_block = False
    block: list[str] = []
    for line in lines:
        s = line.strip()
        if s == "*RAS_INT_START":
            in_block = True
            block = []
            continue
        if s == "*RAS_INT_END" and in_block:
            break
        if in_block:
            block.append(s)
    if not block:
        arr = _extract_numeric_pairs_from_lines(lines)
    else:
        arr = _extract_numeric_pairs_from_lines(block)
    return ParsedSpectrum(arr[:, 0], arr[:, 1], "Rigaku RAS")


def _validate_spectrum(spec: ParsedSpectrum) -> ParsedSpectrum:
    t, v = spec.two_theta, spec.intensity
    if t.ndim != 1 or v.ndim != 1 or len(t) != len(v) or len(t) <= 20:
        raise ValueError("有效衍射点数不足（需大于 20 个点）")
    if not (np.isfinite(t).all() and np.isfinite(v).all()):
        raise ValueError("谱图包含 NaN 或无穷大数值")
    if not np.all(np.diff(t) > 0):
        raise ValueError("2θ 角度必须严格递增")
    if float(np.ptp(v)) <= 0.0:
        raise ValueError("谱图强度为常数（平直谱）")
    return spec


def parse_spectrum_bytes(raw: bytes, filename: str = "") -> ParsedSpectrum:
    """Parse instrument-native (.rasx/.raw/.ras) or tabular text XRD spectra."""
    if not raw:
        raise ValueError("上传文件为空")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"文件过大（上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB）")

    ext = Path(filename).suffix.lower()

    # 1. Binary magic detection takes precedence over extension casing
    if raw.startswith(b"PK\x03\x04") or ext == ".rasx":
        return _validate_spectrum(_parse_rasx(raw))
    if raw.startswith(b"FI\x00\x00"):
        return _validate_spectrum(_parse_rigaku_fi_raw(raw))
    if raw.startswith(b"RAW1.01\x00"):
        return _validate_spectrum(_parse_bruker_raw101(raw))
    if ext == ".raw":
        if raw.startswith(b"RAW4."):
            raise ValueError("暂不支持 Bruker RAW4 二进制格式，请在仪器软件中另存为 .xy / .txt / .rasx")
        try:
            text = _decode_text(raw)
            arr = _extract_numeric_pairs_from_lines(text.splitlines())
            return _validate_spectrum(ParsedSpectrum(arr[:, 0], arr[:, 1], "ASCII RAW"))
        except Exception as exc:
            raise ValueError(
                "未识别的 .raw 二进制头（已支持 Rigaku FI 与 Bruker RAW1.01）"
            ) from exc

    # 2. Text formats (.ras, .csv, .txt, .xy, .xye, .dat)
    text = _decode_text(raw)
    if ext == ".ras" or "*RAS_INT_START" in text:
        return _validate_spectrum(_parse_ras_ascii(text))

    arr = _extract_numeric_pairs_from_lines(text.splitlines())
    fmt_label = f"Text ({ext.lstrip('.').upper()})" if ext else "Text"
    return _validate_spectrum(ParsedSpectrum(arr[:, 0], arr[:, 1], fmt_label))


def compute_shannon_entropy(scores: Sequence[float] | np.ndarray) -> float:
    arr = np.asarray(scores, dtype=np.float64)
    clipped = np.clip(arr, 1e-12, 1.0)
    return float(-np.sum(arr * np.log(clipped)))


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    shifted = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_energy_score(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    m = np.max(z, axis=-1, keepdims=True)
    return -(np.squeeze(m, axis=-1) + np.log(np.sum(np.exp(z - m), axis=-1)))


def verify_sha256(path: Path | str, expected_sha256: str) -> str:
    """Verify file SHA-256 matches the expected lowercase hex digest."""
    target = Path(path)
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual != expected_sha256.lower():
        raise ValueError(f"Artifact SHA-256 mismatch: {target.name}")
    return actual


def align_spectrum_to_model_grid(
    x: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Align [B, 3501] 10-80 deg grids to [B, 3500] float32 with [0, 100] observed scaling."""
    arr = np.asarray(x)
    msk = np.asarray(mask)
    if (
        arr.ndim != 2
        or arr.shape[1] != MODEL_GRID_POINTS
        or msk.shape != arr.shape
        or msk.dtype != np.bool_
        or not np.isfinite(arr).all()
    ):
        raise ValueError("Invalid 3501-point spectrum or observation mask")
    y = arr[:, : MODEL_GRID_POINTS - 1].astype(np.float64)
    m = msk[:, : MODEL_GRID_POINTS - 1].copy()
    if not m.any(axis=1).all():
        raise ValueError("No usable observations on an entire case")
    lo = np.min(np.where(m, y, np.inf), axis=1, keepdims=True)
    hi = np.max(np.where(m, y, -np.inf), axis=1, keepdims=True)
    if not np.all(hi > lo):
        raise ValueError("Flat observed signal")
    result = np.where(m, 100.0 * (y - lo) / (hi - lo), 0.0).astype(np.float32)
    return result, m


# Backward-compatible alias for earlier callers/tests.
align_spectrum_to_gen3_grid = align_spectrum_to_model_grid


def prepare_main_model_input(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    grid: np.ndarray = MODEL_GRID,
    min_bins: int = MIN_COVERAGE_BINS,
) -> tuple[np.ndarray, float]:
    """Interpolate and scale a validated spectrum onto the 10-80 deg model grid."""
    mask = (grid >= float(two_theta[0]) - 0.005) & (grid <= float(two_theta[-1]) + 0.005)
    n_cov = int(mask[:-1].sum())
    coverage = float(mask[:-1].mean())
    if n_cov < min_bins:
        raise ValueError(
            f"10°–80° 有效覆盖点数不足（仅 {n_cov}/{MODEL_GRID_POINTS - 1} 点，"
            f"范围 {two_theta[0]:.2f}°–{two_theta[-1]:.2f}°）"
        )
    x_aligned, _ = align_spectrum_to_model_grid(
        np.interp(grid, two_theta, intensity)[None, :],
        mask[None, :],
    )
    if not np.isfinite(x_aligned).all():
        raise ValueError("预处理后的谱图包含非有限值")
    return x_aligned, coverage


def prepare_sidehead_input(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    grid: np.ndarray = MODEL_GRID,
    window_deg: tuple[float, float] = SIDEHEAD_WINDOW_DEG,
    min_bins: int = SIDEHEAD_MIN_BINS,
) -> np.ndarray | None:
    """Prepare [1, 3500] [20, 80]-deg input for optional auxiliary sidehead, or None if coverage is insufficient."""
    lo, hi = float(window_deg[0]), float(window_deg[1])
    keep = (two_theta >= lo) & (two_theta <= hi)
    if int(keep.sum()) < 20:
        return None
    tc, vc = two_theta[keep], intensity[keep]
    if float(np.ptp(vc)) <= 0.0:
        return None
    mask = (grid >= max(lo, float(tc[0])) - 0.005) & (grid <= min(hi, float(tc[-1])) + 0.005)
    if int(mask[:-1].sum()) < min_bins:
        return None
    try:
        z, _ = align_spectrum_to_model_grid(
            np.interp(grid, tc, vc)[None, :],
            mask[None, :],
        )
    except ValueError:
        return None
    if not np.isfinite(z).all():
        return None
    return z


class PiezoLinearHead:
    """Self-contained pure-NumPy loader for the PiezoAI crystal-system linear head (5-class in v1.1.0)."""

    def __init__(self, path: Path | str, sha256: str) -> None:
        verify_sha256(path, sha256)
        with np.load(path, allow_pickle=False) as a:
            self.weight = a["weight"].astype(np.float64)
            self.bias = a["bias"].astype(np.float64)
            self.shift = a["shift"].astype(np.float64)
            self.div = a["div"].astype(np.float64)
            self.sample_l2 = bool(a["sample_l2"])
            self.classes = tuple(a["classes"].tolist())
        n_cls = len(CLASSES)
        if (
            self.classes != CLASSES
            or self.weight.shape != (3584, n_cls)
            or self.bias.shape != (n_cls,)
            or self.shift.shape != (3584,)
            or self.div.shape != (3584,)
        ):
            raise ValueError(f"Unexpected {n_cls}-class head schema")
        if (
            not all(np.isfinite(v).all() for v in (self.weight, self.bias, self.shift, self.div))
            or np.any(self.div <= 0)
        ):
            raise ValueError("Invalid head parameters")

    def logits(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 3584 or not np.isfinite(x).all():
            raise ValueError("Expected finite N x 3584 frozen features")
        if self.sample_l2:
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return ((x - self.shift) / self.div) @ self.weight + self.bias

    def scores(self, features: np.ndarray) -> np.ndarray:
        z = self.logits(features)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


# Backward-compatible alias for earlier 4-class callers/tests.
PiezoLinearHead4 = PiezoLinearHead


class AuxiliarySideheadEnsemble:
    """Read-only [20, 80]-deg Stage 1+2 synthetic 5-seed sidehead ensemble.

    Never mutates the frozen encoder or 4-class linear head; forward hooks are
    registered and guaranteed to be removed inside a ``try ... finally`` block.
    """

    def __init__(self, state: dict[str, Any]) -> None:
        import torch
        from torch import nn

        self.version = str(state["version"])
        self.in_dim = int(state["in_dim"])
        self.hidden_dim = int(state["hidden_dim"])
        self.window_deg = (float(state["window_deg"][0]), float(state["window_deg"][1]))
        self.default_threshold = float(state.get("default_threshold", DEFAULT_SIDEHEAD_THRESHOLD))
        self.members: list[tuple[Any, Any, Any]] = []

        for entry in state["models"]:
            mean = entry["mean"].detach().cpu().float()
            sd = entry["sd"].detach().cpu().float().clamp_min(1e-5)
            if mean.numel() != self.in_dim or sd.numel() != self.in_dim:
                raise ValueError("Sidehead normalization shape mismatch")
            net = nn.Sequential(
                nn.Linear(self.in_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU(),
                nn.Dropout(0.30),
                nn.Linear(self.hidden_dim, 1),
            )
            net.load_state_dict(entry["state_dict"], strict=True)
            net.eval()
            net.requires_grad_(False)
            self.members.append((net, mean, sd))

        if not self.members:
            raise ValueError("Empty sidehead ensemble")

    def score_feature_matrix(self, feat_matrix: Any) -> np.ndarray:
        import torch

        x = torch.as_tensor(feat_matrix, dtype=torch.float32)
        if x.ndim != 2 or x.shape[1] != self.in_dim:
            raise ValueError(f"Expected [B, {self.in_dim}] sidehead features, got {tuple(x.shape)}")
        logits_acc = np.zeros(x.shape[0], dtype=np.float64)
        with torch.inference_mode():
            for net, mean, sd in self.members:
                xn = ((x - mean) / sd).clamp(-6.0, 6.0)
                lg = net(xn).flatten().cpu().numpy().astype(np.float64)
                if not np.isfinite(lg).all():
                    raise ValueError("Non-finite sidehead score")
                logits_acc += lg
        return logits_acc / len(self.members)

    def score_spectra_20_80(
        self,
        encoder: Any,
        head: Any,
        spectra_tv: Sequence[tuple[np.ndarray, np.ndarray]],
        grid: np.ndarray,
        align_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, Any]],
    ) -> list[float | None]:
        """Compute [20, 80]-deg sidehead ensemble logits without altering encoder state."""
        import torch
        from torch import nn

        if getattr(encoder, "training", False):
            raise ValueError("Frozen encoder must remain in eval mode")

        lo, hi = self.window_deg
        valid_pos: list[int] = []
        batch_aligned: list[np.ndarray] = []

        for idx, (t, v) in enumerate(spectra_tv):
            keep = (t >= lo) & (t <= hi)
            if int(keep.sum()) < 20:
                continue
            tc, vc = t[keep], v[keep]
            if float(np.ptp(vc)) <= 0.0:
                continue
            mask = (grid >= max(lo, float(tc[0])) - 0.005) & (
                grid <= min(hi, float(tc[-1])) + 0.005
            )
            if int(mask[:-1].sum()) < SIDEHEAD_MIN_BINS:
                continue
            try:
                z, _ = align_fn(np.interp(grid, tc, vc)[None, :], mask[None, :])
            except ValueError:
                continue
            if np.isfinite(z).all():
                valid_pos.append(idx)
                batch_aligned.append(z)

        results: list[float | None] = [None] * len(spectra_tv)
        if not batch_aligned:
            return results

        stage_buf: dict[int, Any] = {}
        handles = []
        try:
            for si in (1, 2):
                def _make_hook(stage_idx: int):
                    def _capture(layer: Any, _inputs: Any, y: Any) -> None:
                        x = y.detach().float()
                        st = torch.cat(
                            [
                                x.mean(-1),
                                x.std(-1),
                                x.amax(-1),
                                x.diff(dim=-1).abs().mean(-1),
                            ],
                            dim=1,
                        )
                        stage_buf[stage_idx] = nn.functional.normalize(st, dim=1).cpu()

                    return _capture

                handles.append(encoder.stages[si].register_forward_hook(_make_hook(si)))

            param_device = next((p.device for p in encoder.parameters()), torch.device("cpu"))
            x_tensor = torch.from_numpy(np.concatenate(batch_aligned, axis=0)).to(param_device)
            with torch.inference_mode():
                feats = encoder(x_tensor)["features"].cpu().numpy()
            logits_4 = head.logits(feats)
            probs_4 = head.scores(feats)
            ent_vec = -np.sum(probs_4 * np.log(np.clip(probs_4, 1e-12, 1.0)), axis=1, keepdims=True)
            eng_vec = compute_energy_score(logits_4)[:, None]

            fx = torch.cat(
                [
                    stage_buf[1],
                    stage_buf[2],
                    torch.from_numpy(ent_vec.astype(np.float32)),
                    torch.from_numpy(eng_vec.astype(np.float32)),
                ],
                dim=1,
            )
            scores = self.score_feature_matrix(fx)
        finally:
            for h in handles:
                h.remove()

        for pos, sc in zip(valid_pos, scores):
            results[pos] = float(sc)
        return results


# Backward-compatible alias for earlier sidehead callers/tests.
PlanDSideheadEnsemble = AuxiliarySideheadEnsemble


def try_load_auxiliary_sidehead(
    deploy_dir: Path,
    expected_encoder_sha256: str,
    expected_head_sha256: str,
    filename: str = SIDEHEAD_V4_FILENAME,
    expected_sidehead_sha256: str | None = SIDEHEAD_V4_SHA256,
) -> AuxiliarySideheadEnsemble | None:
    """Load optional local auxiliary sidehead if present; return None for pure-entropy fallback."""
    import torch

    path = Path(deploy_dir) / filename
    if not path.is_file():
        return None
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sidehead_sha256 is not None and actual_sha != expected_sidehead_sha256.lower():
        raise ValueError(f"侧头权重 SHA-256 校验不匹配：{path.name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"侧头权重格式异常：{path.name}")
    if (
        str(state.get("encoder_sha256", "")).lower() != expected_encoder_sha256.lower()
        or str(state.get("head_sha256", "")).lower() != expected_head_sha256.lower()
    ):
        raise ValueError("侧头权重绑定的冻结主模型哈希与当前部署不一致")
    return AuxiliarySideheadEnsemble(state)


try_load_plan_d_sidehead = try_load_auxiliary_sidehead


def evaluate_review_hint(
    scores: Sequence[float] | np.ndarray,
    classes: Sequence[str],
    coverage: float,
    min_coverage: float,
    entropy_threshold: float | None = None,
    sidehead_score: float | None = None,
    sidehead_threshold: float = DEFAULT_SIDEHEAD_THRESHOLD,
    mode: str = "piezo",
) -> dict[str, Any]:
    """Build review guidance for piezo (entropy/optional sidehead) or general (7-system uncertainty)."""
    if mode not in MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {MODES}")

    q = np.asarray(scores, dtype=np.float64)
    order = np.argsort(q)[::-1]
    top1_idx, top2_idx = int(order[0]), int(order[1])
    top1_cls, top2_cls = classes[top1_idx], classes[top2_idx]
    top1_score, top2_score = float(q[top1_idx]), float(q[top2_idx])
    margin = top1_score - top2_score
    entropy = compute_shannon_entropy(q)

    default_eth = DEFAULT_GENERAL_ENTROPY_THRESHOLD if mode == "general" else DEFAULT_ENTROPY_THRESHOLD
    eth = float(default_eth if entropy_threshold is None else entropy_threshold)
    entropy_flagged = entropy > eth

    low_coverage = coverage < float(min_coverage)
    pseudocubic_pair = {top1_cls, top2_cls} == {"tetragonal", "cubic"} and (
        entropy_flagged or margin < 0.45
    )

    if mode == "general":
        return {
            "mode": mode,
            "alert_enabled": False,
            "top1_class": top1_cls,
            "top2_class": top2_cls,
            "top1_score": top1_score,
            "top2_score": top2_score,
            "margin": margin,
            "entropy": None,
            "entropy_threshold": None,
            "entropy_flagged": False,
            "sidehead_available": False,
            "sidehead_score": None,
            "sidehead_threshold": None,
            "sidehead_flagged": False,
            "trigger_source": "N/A",
            "low_coverage": False,
            "pseudocubic_caution": False,
            "level": "N/A",
            "badge": "N/A",
            "reference_grade": "N/A",
            "short_hint": "N/A",
            "reasons": [],
            "guidance": [],
        }

    # Piezo 5-crystal-system mode (entropy review with optional sidehead)
    sidehead_available = sidehead_score is not None and math.isfinite(float(sidehead_score))
    sidehead_val = float(sidehead_score) if sidehead_available else None
    sidehead_flagged = bool(
        sidehead_available and sidehead_val > float(sidehead_threshold)  # type: ignore[operator]
    )

    reasons = []
    guidance = []
    if entropy_flagged:
        reasons.append(
            f"相竞争信号触发（输出熵 H={entropy:.3f} > {eth:.3f}）：可能存在两相共存/相界过渡（MPB/PPT 相界竞争）或五晶系外结构，请重点复核 {{111}}/{{200}} 峰形"
        )
        guidance.append(
            "谱形存在多晶系竞争，疑似两相共存/相界过渡（组分驱动 MPB 或温度驱动 PPT）或超出当前支持晶系（M/O/T/R/C），请核查 {111} 与 {200} 主峰劈裂。"
        )
    if sidehead_flagged and sidehead_val is not None:
        reasons.append(
            f"局部杂相侧头触发（20°–80° 杂相分 S={sidehead_val:+.3f} > {sidehead_threshold:+.3f}）：主峰之外检出疑似非宿主附加弱峰（如残余氧化物/烧绿石等），请核查全谱弱峰区"
        )
        guidance.append(
            "主峰之外检测到疑似附加弱杂峰（如残余氧化物/烧绿石等第二相），请检查全谱低强度区与背底附近的微弱衍射峰。"
        )
    if pseudocubic_pair:
        reasons.append(
            "准立方四方与立方较易混淆，建议重点查看 {200}（43.5°–46.5°）局部放大窗核对峰劈裂"
        )
        guidance.append(
            "四方与立方接近（准立方特征），请重点查看 {200}（43.5°–46.5°）峰形是否劈裂或存在肩峰。"
        )
    if low_coverage:
        reasons.append(
            f"10°–80° 窗口覆盖率偏低（{coverage:.1%} < {min_coverage:.1%}），结果仅作初筛参考"
        )
        guidance.append(
            f"扫描范围偏窄（10°–80° 覆盖率 {coverage:.1%}），仅作初筛参考。"
        )

    if entropy_flagged and sidehead_flagged:
        trigger_source = "双通道（相竞争+弱杂峰）"
        short_hint = "相竞争 + 疑似附加弱杂峰"
    elif entropy_flagged:
        trigger_source = "输出熵（相竞争/相界过渡）"
        short_hint = "疑似两相共存 / 相界过渡竞争"
    elif sidehead_flagged:
        trigger_source = "20°–80°侧头（局部弱杂峰）"
        short_hint = "检出疑似附加弱杂峰"
    elif pseudocubic_pair or low_coverage:
        trigger_source = "准立方/覆盖率提示"
        short_hint = "准立方特征，请核对 {200}" if pseudocubic_pair else "扫描范围偏窄，仅作初筛"
    else:
        trigger_source = "未触发"
        short_hint = "未见明显异常"

    if entropy_flagged or sidehead_flagged:
        level = "review"
        badge = "建议人工复核"
        reference_grade = "需人工复核"
    elif pseudocubic_pair or low_coverage:
        level = "caution"
        badge = "建议核对峰形/范围"
        reference_grade = "中等一致"
    else:
        level = "normal"
        badge = "常规通过"
        if top1_score < 0.75 or margin < 0.35:
            reference_grade = "中等一致"
            top2_zh = CLASS_LABELS_ZH.get(top2_cls, top2_cls.title())
            short_hint = f"与次选（{CLASS_SHORT_ZH.get(top2_cls, top2_cls)}）有一定接近"
            guidance.append(
                f"主晶系领先幅度中等，次选晶系（{top2_zh}）仍有一定匹配度，建议结合 {{111}}/{{200}} 峰形复核。"
            )
        else:
            reference_grade = "高一致"

    return {
        "mode": mode,
        "alert_enabled": True,
        "top1_class": top1_cls,
        "top2_class": top2_cls,
        "top1_score": top1_score,
        "top2_score": top2_score,
        "margin": margin,
        "entropy": entropy,
        "entropy_threshold": eth,
        "entropy_flagged": bool(entropy_flagged),
        "sidehead_available": bool(sidehead_available),
        "sidehead_score": sidehead_val,
        "sidehead_threshold": float(sidehead_threshold),
        "sidehead_flagged": bool(sidehead_flagged),
        "trigger_source": trigger_source,
        "low_coverage": bool(low_coverage),
        "pseudocubic_caution": bool(pseudocubic_pair),
        "level": level,
        "badge": badge,
        "reference_grade": reference_grade,
        "short_hint": short_hint,
        "reasons": reasons,
        "guidance": guidance,
    }


def find_top_diffraction_peaks(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    *,
    n_peaks: int = 2,
    min_separation_deg: float = 2.5,
    half_width_deg: float = 2.0,
) -> list[tuple[float, float, tuple[float, float]]]:
    """Locate up to n_peaks strongest distinct diffraction peaks and ±half_width_deg zoom windows.

    Returns a list of ``(peak_2theta, peak_intensity, (win_lo, win_hi))`` ordered by
    net peak height descending so non-perovskite patterns (e.g., Ni, Si, minerals)
    automatically zoom onto real reflections instead of empty background.
    """
    t = np.asarray(two_theta, dtype=np.float64)
    v = np.asarray(intensity, dtype=np.float64)
    if len(t) < 3 or n_peaks <= 0:
        return []

    t_min, t_max = float(t[0]), float(t[-1])
    span = max(t_max - t_min, 1e-6)

    # Smooth coarse baseline via 10th percentile in ~4-deg blocks to suppress sloped backgrounds
    n_blocks = max(2, min(40, int(round(span / 4.0))))
    edges = np.linspace(0, len(t), n_blocks + 1, dtype=int)
    bx: list[float] = []
    by: list[float] = []
    for i0, i1 in zip(edges[:-1], edges[1:]):
        if i1 <= i0:
            continue
        bx.append(float(0.5 * (t[i0] + t[i1 - 1])))
        by.append(float(np.percentile(v[i0:i1], 10)))
    baseline = np.interp(t, bx, by) if len(bx) >= 2 else np.full_like(v, float(np.min(v)))
    net = v - baseline

    # Mild 3-point smoothing for stable local-maxima detection
    smooth = net.copy()
    if len(net) >= 3:
        smooth[1:-1] = 0.25 * net[:-2] + 0.5 * net[1:-1] + 0.25 * net[2:]

    is_max = np.zeros(len(t), dtype=bool)
    is_max[1:-1] = (smooth[1:-1] >= smooth[:-2]) & (smooth[1:-1] >= smooth[2:]) & (smooth[1:-1] > 0.0)
    cand_indices = np.flatnonzero(is_max)
    if len(cand_indices) == 0:
        cand_indices = np.array([int(np.argmax(net))], dtype=int)

    order = cand_indices[np.argsort(net[cand_indices])[::-1]]

    chosen_idx: list[int] = []
    chosen_pos: list[float] = []
    for raw_idx in order:
        # Refine peak to the exact highest raw point within ±0.15 deg
        center_t = float(t[raw_idx])
        local_mask = (t >= center_t - 0.15) & (t <= center_t + 0.15)
        local_ids = np.flatnonzero(local_mask)
        refined_idx = int(local_ids[int(np.argmax(v[local_ids]))]) if len(local_ids) else int(raw_idx)
        pk_t = float(t[refined_idx])
        if all(abs(pk_t - prev_t) >= min_separation_deg for prev_t in chosen_pos):
            chosen_idx.append(refined_idx)
            chosen_pos.append(pk_t)
            if len(chosen_idx) >= n_peaks:
                break

    # Fallback if fewer than n_peaks separated local maxima were found
    if len(chosen_idx) < n_peaks:
        for fallback_idx in np.argsort(net)[::-1]:
            pk_t = float(t[int(fallback_idx)])
            if all(abs(pk_t - prev_t) >= min_separation_deg for prev_t in chosen_pos):
                chosen_idx.append(int(fallback_idx))
                chosen_pos.append(pk_t)
                if len(chosen_idx) >= n_peaks:
                    break

    results: list[tuple[float, float, tuple[float, float]]] = []
    for idx in chosen_idx:
        pk_t = float(t[idx])
        pk_v = float(v[idx])
        lo = round(max(t_min, pk_t - half_width_deg), 1)
        hi = round(min(t_max, pk_t + half_width_deg), 1)
        if hi - lo < 0.5:
            lo = round(max(t_min, hi - 2.0 * half_width_deg), 1)
            hi = round(min(t_max, lo + 2.0 * half_width_deg), 1)
        results.append((pk_t, pk_v, (lo, hi)))
    return results


def compute_nice_x_ticks(
    x_lo: float,
    x_hi: float,
    plot_width_px: float,
    *,
    is_zoom_window: bool = False,
) -> tuple[float, float, list[float], list[float]]:
    """Compute human-friendly 1-2-5 major/minor 2theta ticks for full or zoom plots."""
    lo = float(x_lo)
    hi = float(x_hi)
    span = max(hi - lo, 1e-6)
    width = max(120.0, float(plot_width_px))

    if not is_zoom_window and span >= 35.0:
        if width >= 460.0 and span / 5.0 <= 18.0:
            major_step, minor_step = 5.0, 1.0
        else:
            major_step, minor_step = 10.0, 2.0
    elif is_zoom_window and 1.8 <= span <= 5.5:
        major_step, minor_step = 0.5, 0.1
    else:
        candidates = (
            (0.02, 0.005),
            (0.05, 0.01),
            (0.1, 0.02),
            (0.2, 0.05),
            (0.5, 0.1),
            (1.0, 0.2),
            (2.0, 0.5),
            (5.0, 1.0),
            (10.0, 2.0),
            (20.0, 5.0),
        )
        max_ticks = max(4, min(13, int(width // 52.0)))
        major_step, minor_step = candidates[-1]
        for maj, minr in candidates:
            if span / maj <= max_ticks:
                major_step, minor_step = maj, minr
                break

    eps = 1e-9
    k0 = math.ceil((lo - eps) / major_step)
    k1 = math.floor((hi + eps) / major_step)
    major_ticks = [round(k * major_step, 6) for k in range(k0, k1 + 1)]
    major_ticks = [v for v in major_ticks if lo - 1e-7 <= v <= hi + 1e-7]

    m0 = math.ceil((lo - eps) / minor_step)
    m1 = math.floor((hi + eps) / minor_step)
    major_set = {round(v / minor_step) for v in major_ticks}
    minor_ticks = [
        round(k * minor_step, 6)
        for k in range(m0, m1 + 1)
        if k not in major_set and (lo - 1e-7 <= k * minor_step <= hi + 1e-7)
    ]
    return major_step, minor_step, major_ticks, minor_ticks


def detect_plot_peaks(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    x_lo: float,
    x_hi: float,
    *,
    max_peaks: int = 3,
    min_sep_deg: float = 0.25,
    min_prominence_frac: float = 0.06,
) -> list[tuple[float, float]]:
    """Detect significant local diffraction peaks inside [x_lo, x_hi] sorted by net height."""
    t_all = np.asarray(two_theta, dtype=np.float64)
    v_all = np.asarray(intensity, dtype=np.float64)
    mask = (t_all >= float(x_lo)) & (t_all <= float(x_hi))
    if int(mask.sum()) < 3 or max_peaks <= 0:
        return []

    t = t_all[mask]
    v = v_all[mask]
    span = max(float(t[-1] - t[0]), 1e-6)

    if span <= 12.0:
        edge_n = max(2, len(t) // 8)
        b_lo = float(np.percentile(v[:edge_n], 20))
        b_hi = float(np.percentile(v[-edge_n:], 20))
        baseline = np.linspace(b_lo, b_hi, len(t))
        baseline = np.minimum(baseline, np.percentile(v, 30))
    else:
        n_blocks = max(2, min(40, int(round(span / 4.0))))
        edges = np.linspace(0, len(t), n_blocks + 1, dtype=int)
        bx: list[float] = []
        by: list[float] = []
        for i0, i1 in zip(edges[:-1], edges[1:]):
            if i1 <= i0:
                continue
            bx.append(float(0.5 * (t[i0] + t[i1 - 1])))
            by.append(float(np.percentile(v[i0:i1], 10)))
        baseline = np.interp(t, bx, by) if len(bx) >= 2 else np.full_like(v, float(np.min(v)))

    net = np.maximum(v - baseline, 0.0)
    net_max = float(np.max(net))
    if net_max <= 0.0:
        return []

    smooth = net.copy()
    if len(net) >= 3:
        smooth[1:-1] = 0.25 * net[:-2] + 0.5 * net[1:-1] + 0.25 * net[2:]

    is_max = np.zeros(len(t), dtype=bool)
    is_max[1:-1] = (
        (smooth[1:-1] >= smooth[:-2])
        & (smooth[1:-1] >= smooth[2:])
        & (smooth[1:-1] > 0.0)
    )
    cand_indices = np.flatnonzero(is_max)
    if len(cand_indices) == 0:
        idx_max = int(np.argmax(net))
        return [(float(t[idx_max]), float(v[idx_max]))]

    refine_r = min(0.15, max(0.05, 0.03 * span))
    prom_r = min(3.0, max(0.8, 0.45 * span))
    refined: list[int] = []
    seen: set[int] = set()
    for raw_idx in cand_indices:
        ct = float(t[raw_idx])
        loc = np.flatnonzero((t >= ct - refine_r) & (t <= ct + refine_r))
        r_idx = int(loc[int(np.argmax(v[loc]))]) if len(loc) else int(raw_idx)
        if r_idx not in seen:
            seen.add(r_idx)
            refined.append(r_idx)

    scored: list[tuple[float, int]] = []
    for idx in refined:
        if net[idx] < 0.08 * net_max:
            continue
        pt = float(t[idx])
        l_mask = (t >= pt - prom_r) & (t < pt)
        r_mask = (t > pt) & (t <= pt + prom_r)
        l_min = float(np.min(net[l_mask])) if l_mask.any() else float(net[idx])
        r_min = float(np.min(net[r_mask])) if r_mask.any() else float(net[idx])
        near_edge = (pt - float(t[0]) < 0.25) or (float(t[-1]) - pt < 0.25)
        ref_valley = min(l_min, r_min) if near_edge else max(l_min, r_min)
        prom = float(net[idx] - ref_valley)
        if prom >= min_prominence_frac * net_max:
            scored.append((float(net[idx]), idx))

    if not scored:
        idx_max = int(np.argmax(net))
        return [(float(t[idx_max]), float(v[idx_max]))]

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[float, float]] = []
    for _, idx in scored:
        pk_t = float(t[idx])
        pk_v = float(v[idx])
        if all(abs(pk_t - prev_t) >= min_sep_deg for prev_t, _ in chosen):
            chosen.append((pk_t, pk_v))
            if len(chosen) >= max_peaks:
                break
    return chosen


def slice_zoom_window(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    low: float,
    high: float,
) -> tuple[np.ndarray, np.ndarray, float | None, float | None]:
    """Slice a 2theta zoom window and return (t_sub, v_sub, peak_2theta, peak_intensity)."""
    mask = (two_theta >= low) & (two_theta <= high)
    if int(mask.sum()) < 2:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), None, None
    t_sub = two_theta[mask]
    v_sub = intensity[mask]
    idx = int(np.argmax(v_sub))
    return t_sub, v_sub, float(t_sub[idx]), float(v_sub[idx])


def build_summary_csv_bytes(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> bytes:
    """Export UTF-8 with BOM CSV so Chinese Excel opens it without mojibake."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: "" if row.get(k) is None else row.get(k) for k in columns})
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def _col_letter(idx_1based: int) -> str:
    letters = []
    n = idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(ord("A") + rem))
    return "".join(reversed(letters))


def build_summary_xlsx_bytes(
    rows: Sequence[dict[str, Any]],
    columns: Sequence[str],
    sheet_name: str = "PiezoAI_Summary",
) -> bytes:
    """Dependency-free minimal OOXML .xlsx generator (compatible with Microsoft Excel/WPS)."""
    safe_sheet = re.sub(r"[\[\]:*?/\\]", "_", sheet_name)[:31] or "Summary"

    sheet_rows_xml: list[str] = []
    header_cells = []
    for c_idx, col in enumerate(columns, start=1):
        ref = f"{_col_letter(c_idx)}1"
        header_cells.append(
            f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(str(col))}</t></is></c>'
        )
    sheet_rows_xml.append(f'<row r="1">{"".join(header_cells)}</row>')

    for r_idx, row in enumerate(rows, start=2):
        cells = []
        for c_idx, col in enumerate(columns, start=1):
            val = row.get(col)
            if val is None or val == "":
                continue
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if isinstance(val, bool):
                cells.append(f'<c r="{ref}" t="b"><v>{1 if val else 0}</v></c>')
            elif isinstance(val, (int, float)) and math.isfinite(float(val)):
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                cells.append(
                    f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(str(val))}</t></is></c>'
                )
        sheet_rows_xml.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows_xml)}</sheetData>'
        "</worksheet>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{xml_escape(safe_sheet)}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return out.getvalue()
