"""Utilities for PiezoAI v1.0.0 local lab web app: multi-format XRD parsing,
batch summary export (UTF-8 BOM CSV & pure-Python XLSX), Plan D dual-engine
review hints (four-class Shannon entropy + [20, 80]-deg Stage 1/2 synthetic
5-seed ensemble sidehead with pure-entropy fallback), and perovskite {111}/{200}
local zoom slicing.

Frozen model weights, deployment.json, and 4-class scoring logic are untouched.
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

DEFAULT_ENTROPY_THRESHOLD = 1.068
DEFAULT_SIDEHEAD_THRESHOLD = 0.431
SIDEHEAD_WINDOW_DEG = (20.0, 80.0)
SIDEHEAD_MIN_BINS = 150
SIDEHEAD_V4_FILENAME = "ood_sidehead_v4_s12.pt"
SIDEHEAD_V4_SHA256 = "9b39073dc844412ec7ecd06ca1a2482edaae5823761f1d65e49b9a67be0b8079"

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
    "orthorhombic": "正交 (Orthorhombic)",
    "tetragonal": "四方 (Tetragonal)",
    "trigonal": "三方 (Trigonal)",
    "cubic": "立方 (Cubic)",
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


def compute_energy_score(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    m = np.max(z, axis=-1, keepdims=True)
    return -(np.squeeze(m, axis=-1) + np.log(np.sum(np.exp(z - m), axis=-1)))


class PlanDSideheadEnsemble:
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


def try_load_plan_d_sidehead(
    deploy_dir: Path,
    expected_encoder_sha256: str,
    expected_head_sha256: str,
    filename: str = SIDEHEAD_V4_FILENAME,
    expected_sidehead_sha256: str | None = SIDEHEAD_V4_SHA256,
) -> PlanDSideheadEnsemble | None:
    """Load optional local Plan D sidehead if present; return None for pure-entropy fallback."""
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
    return PlanDSideheadEnsemble(state)


def evaluate_review_hint(
    scores: Sequence[float] | np.ndarray,
    classes: Sequence[str],
    coverage: float,
    min_coverage: float,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    sidehead_score: float | None = None,
    sidehead_threshold: float = DEFAULT_SIDEHEAD_THRESHOLD,
) -> dict[str, Any]:
    """Build Plan D complementary dual-trigger review guidance (with pure-entropy fallback)."""
    q = np.asarray(scores, dtype=np.float64)
    order = np.argsort(q)[::-1]
    top1_idx, top2_idx = int(order[0]), int(order[1])
    top1_cls, top2_cls = classes[top1_idx], classes[top2_idx]
    top1_score, top2_score = float(q[top1_idx]), float(q[top2_idx])
    margin = top1_score - top2_score
    entropy = compute_shannon_entropy(q)

    entropy_flagged = entropy > float(entropy_threshold)
    sidehead_available = sidehead_score is not None and math.isfinite(float(sidehead_score))
    sidehead_val = float(sidehead_score) if sidehead_available else None
    sidehead_flagged = bool(
        sidehead_available and sidehead_val > float(sidehead_threshold)  # type: ignore[operator]
    )

    low_coverage = coverage < float(min_coverage)
    pseudocubic_pair = {top1_cls, top2_cls} == {"tetragonal", "cubic"} and (
        entropy_flagged or margin < 0.45
    )

    reasons: list[str] = []
    if entropy_flagged:
        reasons.append(
            f"相竞争信号触发（输出熵 H={entropy:.3f} > {entropy_threshold:.3f}）：可能存在共存相（MPB）、相变边界竞争或四晶系外结构，请重点复核 {{111}}/{{200}} 峰形"
        )
    if sidehead_flagged and sidehead_val is not None:
        reasons.append(
            f"局部杂相侧头触发（20°–80° 杂相分 S={sidehead_val:+.3f} > {sidehead_threshold:+.3f}）：主峰之外检出疑似非宿主附加弱峰（如残余氧化物/烧绿石等），请核查全谱弱峰区"
        )
    if pseudocubic_pair:
        reasons.append(
            "准立方四方与立方较易混淆，建议重点查看 {200}（43.5°–46.5°）局部放大窗核对峰劈裂"
        )
    if low_coverage:
        reasons.append(
            f"10°–80° 窗口覆盖率偏低（{coverage:.1%} < {min_coverage:.1%}），结果仅作初筛参考"
        )

    if entropy_flagged and sidehead_flagged:
        trigger_source = "双通道（相竞争+弱杂峰）"
    elif entropy_flagged:
        trigger_source = "输出熵（相竞争/MPB）"
    elif sidehead_flagged:
        trigger_source = "20°–80°侧头（局部弱杂峰）"
    elif pseudocubic_pair or low_coverage:
        trigger_source = "准立方/覆盖率提示"
    else:
        trigger_source = "未触发"

    if entropy_flagged or sidehead_flagged:
        level = "review"
        badge = "建议人工复核"
    elif pseudocubic_pair or low_coverage:
        level = "caution"
        badge = "建议核对峰形/范围"
    else:
        level = "normal"
        badge = "常规通过"

    return {
        "top1_class": top1_cls,
        "top2_class": top2_cls,
        "top1_score": top1_score,
        "top2_score": top2_score,
        "margin": margin,
        "entropy": entropy,
        "entropy_threshold": float(entropy_threshold),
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
        "reasons": reasons,
    }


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
