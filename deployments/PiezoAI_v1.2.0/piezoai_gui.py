"""Native PySide6 desktop GUI for PiezoAI v1.1.0 (zero browser / web dependencies)."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QFontMetricsF,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from piezoai_i18n import (  # noqa: E402
    build_profile_reasons,
    class_label,
    format_kpi_summary,
    grade_label,
    normalize_lang,
    short_hint_label,
    tr,
    trigger_label,
)
from piezoai_predictor import (  # noqa: E402
    EXPORT_COLUMNS,
    PiezoAIPredictor,
    PredictionResult,
    collect_input_files,
    save_predictions,
)
from piezoai_utils import (  # noqa: E402
    CLASSES,
    CLASSES_GENERAL,
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_GENERAL_ENTROPY_THRESHOLD,
    DEFAULT_MIN_COVERAGE,
    DEFAULT_SIDEHEAD_THRESHOLD,
    DEFAULT_WINDOW_111,
    DEFAULT_WINDOW_200,
    MODEL_GRID,
    MODES,
    SUPPORTED_EXTENSIONS,
    compute_nice_x_ticks,
    detect_plot_peaks,
    evaluate_review_hint,
    find_top_diffraction_peaks,
    parse_spectrum_bytes,
)
from piezoai_v12_modules import (  # noqa: E402
    PIEZOAI_V12_VERSION,
    SCIENTIFIC_BOUNDARY_NOTE,
    build_v12_evidence_record,
    save_v12_evidence_json,
)

CU_KA1_ANGSTROM = 1.5406

APP_QSS = """
QMainWindow, QWidget#RootCanvas, QDialog, QMessageBox {
    background: #F4F7FA;
    color: #172B40;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QScrollArea, QScrollArea#DetailScrollArea, QWidget#ScrollViewport, QWidget#ScrollContent {
    border: none;
    background: #F4F7FA;
    color: #172B40;
}
QScrollArea > QWidget > QWidget {
    background: #F4F7FA;
    color: #172B40;
}
QScrollBar:vertical {
    background: #EEF2F6;
    width: 10px;
    margin: 0;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #B9C8D8;
    min-height: 28px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover {
    background: #92A8BF;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background: #EEF2F6;
    height: 10px;
    margin: 0;
    border-radius: 5px;
}
QScrollBar::handle:horizontal {
    background: #B9C8D8;
    min-width: 28px;
    border-radius: 5px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}
QFrame#Card {
    background: #FFFFFF;
    color: #172B40;
    border: 1px solid #DCE4ED;
    border-radius: 12px;
}
QFrame#ModeSwitchBar {
    background: #E8EFF6;
    border: 1px solid #C8D7E6;
    border-radius: 10px;
}
QFrame#DropZone {
    background: #F9FBFD;
    color: #172B40;
    border: 2px dashed #A8BED4;
    border-radius: 10px;
}
QFrame#DropZone:hover {
    border-color: #2464A2;
    background: #F2F7FC;
}
QLabel {
    color: #172B40;
    background: transparent;
}
QLabel#Brand {
    font-size: 24px;
    font-weight: 800;
    color: #172B40;
}
QLabel#Eyebrow {
    font-size: 11px;
    font-weight: 700;
    color: #64778B;
    letter-spacing: 0.8px;
}
QLabel#ResultClass {
    font-size: 22px;
    font-weight: 700;
    color: #172B40;
}
QLabel#MetricValue {
    font-size: 18px;
    font-weight: 700;
    color: #172B40;
}
QLabel#Muted {
    color: #5C6F84;
    font-size: 12px;
}
QLabel#GradeOk, QLabel#BadgeOk {
    background: #E9F5EF;
    color: #1D5E3A;
    border: 1px solid #BFE3CD;
    border-radius: 8px;
    padding: 5px 10px;
    font-weight: 700;
}
QLabel#GradeCaution, QLabel#BadgeCaution {
    background: #FFF8E6;
    color: #7A5306;
    border: 1px solid #F0D799;
    border-radius: 8px;
    padding: 5px 10px;
    font-weight: 700;
}
QLabel#GradeAlert, QLabel#BadgeAlert {
    background: #FFF0E8;
    color: #9B3216;
    border: 1px solid #F2BFB0;
    border-radius: 8px;
    padding: 5px 10px;
    font-weight: 700;
}
QLabel#ModePill {
    background: #EAF2FA;
    color: #1D4E80;
    border: 1px solid #C5DAF0;
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
}
QLabel#ModePillFallback {
    background: #FFF8E6;
    color: #7A5306;
    border: 1px solid #F0D799;
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
}
QCheckBox {
    color: #172B40;
    background: transparent;
    spacing: 6px;
}
QCheckBox:disabled {
    color: #8A9BAC;
}
QPushButton {
    background: #FFFFFF;
    color: #172B40;
    border: 1px solid #C8D4E1;
    border-radius: 8px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background: #F0F5FA;
    border-color: #90ABC7;
}
QPushButton:disabled {
    color: #9AA9B8;
    background: #F5F7FA;
}
QPushButton#PrimaryBtn {
    background: #2464A2;
    color: #FFFFFF;
    border: 1px solid #1E5488;
}
QPushButton#PrimaryBtn:hover {
    background: #1D548A;
}
QPushButton#ModeBtn {
    background: transparent;
    color: #36506B;
    border: none;
    border-radius: 8px;
    padding: 5px 12px;
    font-weight: 700;
}
QPushButton#ModeBtn:hover {
    background: #DCE7F3;
    color: #172B40;
}
QPushButton#ModeBtn:checked {
    background: #2464A2;
    color: #FFFFFF;
}
QPushButton#LangBtn {
    background: #EAF2FA;
    color: #1D4E80;
    border: 1px solid #C5DAF0;
    border-radius: 8px;
    padding: 5px 10px;
    font-weight: 700;
    min-width: 44px;
}
QPushButton#LangBtn:hover {
    background: #DCE9F7;
    border-color: #90ABC7;
}
QToolButton#SectionToggle {
    background: #F7FAFC;
    color: #334A62;
    border: 1px solid #DCE4ED;
    border-radius: 8px;
    padding: 6px 10px;
    font-weight: 700;
    text-align: left;
}
QToolButton#SectionToggle:hover {
    background: #EEF4FA;
    color: #172B40;
}
QTableWidget {
    background: #FFFFFF;
    alternate-background-color: #F8FAFC;
    color: #172B40;
    border: 1px solid #DCE4ED;
    border-radius: 8px;
    gridline-color: #EEF2F6;
    selection-background-color: #E7F0FA;
    selection-color: #172B40;
}
QTableWidget::item {
    color: #172B40;
    background: #FFFFFF;
    padding: 4px 6px;
}
QTableWidget::item:selected {
    background: #E7F0FA;
    color: #172B40;
}
QHeaderView::section {
    background: #F7FAFC;
    color: #42566B;
    border: none;
    border-bottom: 1px solid #DCE4ED;
    padding: 6px 5px;
    font-weight: 700;
    font-size: 12px;
}
QDoubleSpinBox {
    background: #FFFFFF;
    color: #172B40;
    border: 1px solid #CBD6E2;
    border-radius: 6px;
    padding: 3px 6px;
    selection-background-color: #2464A2;
    selection-color: #FFFFFF;
}
QDoubleSpinBox:disabled {
    background: #F1F5F9;
    color: #8A9BAC;
    border-color: #DCE4ED;
}
QComboBox {
    background: #FFFFFF;
    color: #172B40;
    border: 1px solid #CBD6E2;
    border-radius: 6px;
    padding: 4px 10px;
}
QComboBox:disabled {
    background: #F1F5F9;
    color: #8A9BAC;
}
QComboBox QAbstractItemView {
    background: #FFFFFF;
    color: #172B40;
    border: 1px solid #CBD6E2;
    selection-background-color: #E7F0FA;
    selection-color: #172B40;
}
QStatusBar {
    background: #F4F7FA;
    color: #42566B;
    border-top: 1px solid #DCE4ED;
}
"""


def build_light_palette() -> QPalette:
    """Construct an explicit light QPalette immune to Windows Dark Mode inheritance."""
    palette = QPalette()
    window = QColor("#F4F7FA")
    base = QColor("#FFFFFF")
    alt_base = QColor("#F8FAFC")
    text = QColor("#172B40")
    muted = QColor("#64778B")
    disabled_text = QColor("#8A9BAC")
    highlight = QColor("#2464A2")
    highlighted_text = QColor("#FFFFFF")

    roles = {
        QPalette.ColorRole.Window: window,
        QPalette.ColorRole.WindowText: text,
        QPalette.ColorRole.Base: base,
        QPalette.ColorRole.AlternateBase: alt_base,
        QPalette.ColorRole.ToolTipBase: base,
        QPalette.ColorRole.ToolTipText: text,
        QPalette.ColorRole.Text: text,
        QPalette.ColorRole.Button: base,
        QPalette.ColorRole.ButtonText: text,
        QPalette.ColorRole.BrightText: text,
        QPalette.ColorRole.Highlight: highlight,
        QPalette.ColorRole.HighlightedText: highlighted_text,
        QPalette.ColorRole.PlaceholderText: muted,
        QPalette.ColorRole.Link: highlight,
        QPalette.ColorRole.Light: base,
        QPalette.ColorRole.Midlight: QColor("#EEF2F6"),
        QPalette.ColorRole.Mid: QColor("#CBD6E2"),
        QPalette.ColorRole.Dark: QColor("#94A6B8"),
        QPalette.ColorRole.Shadow: muted,
    }
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        for role, color in roles.items():
            palette.setColor(group, role, color)

    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Window, window)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, disabled_text)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, QColor("#F5F7FA"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.AlternateBase, QColor("#F5F7FA"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, disabled_text)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Button, QColor("#F5F7FA"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, disabled_text)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.PlaceholderText, disabled_text)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor("#DCE4ED"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, disabled_text)
    return palette


def apply_light_theme(app: QApplication) -> None:
    """Force Qt6 Fusion style, Light color scheme, and full light QPalette."""
    app.setStyle("Fusion")
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme") and hasattr(Qt, "ColorScheme"):
        hints.setColorScheme(Qt.ColorScheme.Light)
    app.setPalette(build_light_palette())


def _set_windows_app_user_model_id() -> None:
    """Bind a dedicated Windows AppUserModelID so the taskbar uses PiezoAI's own icon."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AI4Science.PiezoAI.v1.1.0")
    except Exception:
        pass


def _load_icon_pixmap(icon_path: Path | None = None) -> QPixmap | None:
    """Load the local app icon PNG if present and readable."""
    target = icon_path if icon_path is not None else (_PKG_DIR / "icon.png")
    if not target.is_file():
        return None
    pm = QPixmap(str(target))
    return None if pm.isNull() else pm


def build_app_icon(icon_pixmap: QPixmap | None = None, *, icon_path: Path | None = None) -> QIcon:
    """Construct a multi-resolution QIcon for window titlebars and the Windows taskbar."""
    pm = icon_pixmap if icon_pixmap is not None else _load_icon_pixmap(icon_path)
    icon = QIcon()
    if pm is None or pm.isNull():
        return icon
    for size in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(
            pm.scaled(
                size,
                size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
    return icon


def _build_header_logo_pixmap(
    icon_pixmap: QPixmap | None,
    logical_size: int = 50,
    dpr: float = 2.0,
) -> QPixmap | None:
    """Scale the source icon cleanly for the HiDPI header brand badge."""
    if icon_pixmap is None or icon_pixmap.isNull():
        return None
    target_px = max(16, int(round(logical_size * max(1.0, dpr))))
    scaled = icon_pixmap.scaled(
        target_px,
        target_px,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    scaled.setDevicePixelRatio(max(1.0, dpr))
    return scaled


@dataclass
class _ItemRecord:
    raw_bytes: bytes
    filename: str
    sample: str
    two_theta: np.ndarray | None
    intensity: np.ndarray | None
    scores_vec: np.ndarray | None
    sidehead_score: float | None
    coverage: float | None
    result: PredictionResult


def _d_spacing_cu_ka1(two_theta_deg: float) -> float | None:
    if not (0.0 < two_theta_deg < 180.0):
        return None
    s = math.sin(math.radians(two_theta_deg * 0.5))
    if s <= 1e-6:
        return None
    return CU_KA1_ANGSTROM / (2.0 * s)


def _extract_scores_vec(res: PredictionResult) -> np.ndarray | None:
    if res.status != "OK" or res.scores is None:
        return None
    active_classes = CLASSES_GENERAL if res.mode == "general" else CLASSES
    return np.array([res.scores[c.title()] for c in active_classes], dtype=np.float64)


def _downsample_xy(
    x: np.ndarray,
    y: np.ndarray,
    x_min: float,
    x_max: float,
    max_points: int = 1800,
) -> tuple[np.ndarray, np.ndarray]:
    mask = (x >= x_min) & (x <= x_max)
    if int(mask.sum()) < 2:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    xs = x[mask]
    ys = y[mask]
    n = len(xs)
    if n <= max_points:
        return xs, ys
    buckets = max(100, max_points // 2)
    step = n / buckets
    out_x: list[float] = []
    out_y: list[float] = []
    for b in range(buckets):
        i0 = int(b * step)
        i1 = min(n, int((b + 1) * step))
        if i1 <= i0:
            continue
        seg_x = xs[i0:i1]
        seg_y = ys[i0:i1]
        imin = int(np.argmin(seg_y))
        imax = int(np.argmax(seg_y))
        if imin <= imax:
            out_x.extend((float(seg_x[imin]), float(seg_x[imax])))
            out_y.extend((float(seg_y[imin]), float(seg_y[imax])))
        else:
            out_x.extend((float(seg_x[imax]), float(seg_x[imin])))
            out_y.extend((float(seg_y[imax]), float(seg_y[imin])))
    return np.asarray(out_x, dtype=np.float64), np.asarray(out_y, dtype=np.float64)


def _format_tick_label(val: float, major_step: float) -> str:
    if major_step >= 1.0 and abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}"
    if major_step >= 0.1 - 1e-9:
        return f"{val:.1f}"
    return f"{val:.2f}"


class XRDPlotWidget(QWidget):
    """Anti-aliased interactive 1D diffraction pattern canvas with smooth panning, nice ticks & multi-peak labels."""

    xRangeChanged = Signal(float, float)

    def __init__(
        self,
        *,
        line_color: str = "#2464A2",
        min_height: int = 235,
        is_zoom_window: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumHeight(min_height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._line_color = QColor(line_color)
        self._is_zoom_window = is_zoom_window
        self._lang = "zh"
        self._t = np.empty(0, dtype=np.float64)
        self._v = np.empty(0, dtype=np.float64)
        self._pan_bounds: tuple[float, float] = (10.0, 80.0)
        self._initial_x_range: tuple[float, float] = (10.0, 80.0)
        self._x_range: tuple[float, float] = (10.0, 80.0)
        self._bands: list[tuple[float, float, str, QColor]] = []
        self._empty_text = tr("zh", "plot_empty_full")
        self._drag_start_px: float | None = None
        self._drag_start_range: tuple[float, float] | None = None
        self._hover_pos: tuple[float, float] | None = None
        self.last_major_step: float = 5.0 if not is_zoom_window else 0.5
        self.last_major_ticks: list[float] = []
        self.last_y_ticks: list[float] = []
        self.last_detected_peaks: list[tuple[float, float]] = []
        self.setToolTip(tr("zh", "plot_tooltip"))

    def set_language(self, lang: str) -> None:
        self._lang = normalize_lang(lang)
        self.setToolTip(tr(self._lang, "plot_tooltip"))
        self.update()

    def set_empty_message(self, msg: str) -> None:
        self._t = np.empty(0, dtype=np.float64)
        self._v = np.empty(0, dtype=np.float64)
        self._drag_start_px = None
        self._drag_start_range = None
        self._hover_pos = None
        self.last_detected_peaks = []
        self.unsetCursor()
        self._empty_text = msg
        self.update()

    def set_spectrum(
        self,
        two_theta: np.ndarray,
        intensity: np.ndarray,
        *,
        x_range: tuple[float, float] | None = None,
        pan_bounds: tuple[float, float] | None = None,
        bands: Sequence[tuple[float, float, str, str]] = (),
    ) -> None:
        self._t = np.asarray(two_theta, dtype=np.float64)
        self._v = np.asarray(intensity, dtype=np.float64)
        if len(self._t) < 2:
            self.set_empty_message(tr(self._lang, "plot_empty_invalid"))
            return

        b_lo = float(self._t[0]) if pan_bounds is None else float(pan_bounds[0])
        b_hi = float(self._t[-1]) if pan_bounds is None else float(pan_bounds[1])
        if b_hi <= b_lo:
            b_hi = b_lo + 1.0
        self._pan_bounds = (b_lo, b_hi)

        init_lo = b_lo if x_range is None else max(b_lo, float(x_range[0]))
        init_hi = b_hi if x_range is None else min(b_hi, float(x_range[1]))
        if init_hi <= init_lo:
            init_lo, init_hi = b_lo, b_hi
        self._initial_x_range = (init_lo, init_hi)
        self._x_range = (init_lo, init_hi)
        self._bands = [(float(lo), float(hi), lbl, QColor(col)) for lo, hi, lbl, col in bands]
        self._drag_start_px = None
        self._drag_start_range = None
        self._hover_pos = None
        self.update()

    def set_bands(self, bands: Sequence[tuple[float, float, str, str]]) -> None:
        self._bands = [(float(lo), float(hi), lbl, QColor(col)) for lo, hi, lbl, col in bands]
        self.update()

    def set_x_range(self, lo: float, hi: float) -> None:
        if len(self._t) < 2:
            return
        b_lo, b_hi = self._pan_bounds
        c_lo = max(b_lo, float(lo))
        c_hi = min(b_hi, float(hi))
        if c_hi <= c_lo + 0.05:
            return
        self._x_range = (c_lo, c_hi)
        self.update()

    def reset_view(self) -> None:
        if len(self._t) < 2:
            return
        self._x_range = self._initial_x_range
        self.update()
        if self._is_zoom_window:
            self.xRangeChanged.emit(self._x_range[0], self._x_range[1])

    def _plot_rect(self) -> QRectF:
        return QRectF(
            64.0,
            20.0,
            max(60.0, float(self.width()) - 82.0),
            max(60.0, float(self.height()) - 64.0),
        )

    def _hit_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(2.0, 2.0, -2.0, -2.0)

    def _sample_hover_at(self, px: float, rect: QRectF) -> tuple[float, float] | None:
        if len(self._t) < 2 or rect.width() <= 1.0:
            return None
        lo, hi = self._x_range
        rel = min(1.0, max(0.0, (px - rect.left()) / rect.width()))
        x_val = lo + rel * (hi - lo)
        idx = int(np.searchsorted(self._t, x_val))
        if idx <= 0:
            best = 0
        elif idx >= len(self._t):
            best = len(self._t) - 1
        else:
            best = idx if abs(self._t[idx] - x_val) < abs(x_val - self._t[idx - 1]) else idx - 1
        return float(self._t[best]), float(self._v[best])

    def _update_hover_and_cursor(self, pos: QPointF, rect: QRectF) -> None:
        if len(self._t) < 2 or not self._hit_rect().contains(pos):
            self._hover_pos = None
            self.unsetCursor()
            self.update()
            return
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        if rect.contains(pos):
            self._hover_pos = self._sample_hover_at(float(pos.x()), rect)
        else:
            self._hover_pos = None
        self.update()

    def wheelEvent(self, event) -> None:
        if len(self._t) < 2:
            super().wheelEvent(event)
            return
        rect = self._plot_rect()
        pos = event.position()
        if not self._hit_rect().contains(pos):
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        if delta == 0:
            event.accept()
            return
        factor = 0.8 if delta > 0 else 1.25
        lo, hi = self._x_range
        span = hi - lo
        bound_lo, bound_hi = self._pan_bounds
        bound_span = max(1e-3, bound_hi - bound_lo)
        rel = min(1.0, max(0.0, (float(pos.x()) - rect.left()) / max(1.0, rect.width())))
        anchor = lo + rel * span
        new_span = min(bound_span, max(0.25, span * factor))
        new_lo = max(bound_lo, anchor - rel * new_span)
        new_hi = min(bound_hi, new_lo + new_span)
        if new_hi - new_lo < new_span:
            new_lo = max(bound_lo, new_hi - new_span)
        self._x_range = (new_lo, new_hi)
        self.update()
        self.xRangeChanged.emit(new_lo, new_hi)
        event.accept()

    def mousePressEvent(self, event) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and len(self._t) >= 2
            and self._hit_rect().contains(event.position())
        ):
            self._drag_start_px = float(event.position().x())
            self._drag_start_range = self._x_range
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if len(self._t) < 2:
            self._drag_start_px = None
            self._drag_start_range = None
            self.unsetCursor()
            super().mouseMoveEvent(event)
            return

        rect = self._plot_rect()
        px = float(event.position().x())
        if self._drag_start_px is not None and self._drag_start_range is not None:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._drag_start_px = None
                self._drag_start_range = None
                self._update_hover_and_cursor(event.position(), rect)
                event.accept()
                return

            prev_lo, prev_hi = self._x_range
            dx = px - self._drag_start_px
            lo0, hi0 = self._drag_start_range
            span = hi0 - lo0
            bound_lo, bound_hi = self._pan_bounds
            shift = -dx / max(1.0, rect.width()) * span
            new_lo = lo0 + shift
            new_hi = hi0 + shift
            if new_lo < bound_lo:
                new_lo = bound_lo
                new_hi = min(bound_hi, bound_lo + span)
                self._drag_start_range = (new_lo, new_hi)
                self._drag_start_px = px
            elif new_hi > bound_hi:
                new_hi = bound_hi
                new_lo = max(bound_lo, bound_hi - span)
                self._drag_start_range = (new_lo, new_hi)
                self._drag_start_px = px
            self._x_range = (new_lo, new_hi)
            if rect.contains(event.position()):
                self._hover_pos = self._sample_hover_at(px, rect)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()
            if abs(new_lo - prev_lo) > 1e-6 or abs(new_hi - prev_hi) > 1e-6:
                self.xRangeChanged.emit(new_lo, new_hi)
            event.accept()
            return

        self._update_hover_and_cursor(event.position(), rect)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            was_dragging = self._drag_start_px is not None
            self._drag_start_px = None
            self._drag_start_range = None
            self._update_hover_and_cursor(event.position(), self._plot_rect())
            if was_dragging:
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if len(self._t) >= 2 and self._hit_rect().contains(event.position()):
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_pos = None
        if self._drag_start_px is None:
            self.unsetCursor()
        self.update()
        super().leaveEvent(event)

    def focusOutEvent(self, event) -> None:
        self._drag_start_px = None
        self._drag_start_range = None
        self._hover_pos = None
        self.unsetCursor()
        self.update()
        super().focusOutEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self._plot_rect()

        painter.fillRect(self.rect(), QColor("#FFFFFF"))

        if len(self._t) < 2:
            painter.setPen(QColor("#788B9E"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._empty_text)
            return

        x_lo, x_hi = self._x_range
        xs, ys = _downsample_xy(self._t, self._v, x_lo, x_hi)
        if len(xs) < 2:
            painter.setPen(QColor("#788B9E"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, tr(self._lang, "plot_empty_nodata"))
            return

        y_min = float(np.min(ys))
        y_max = float(np.max(ys))
        y_span = max(y_max - y_min, 1e-6)
        top_pad = (0.24 * y_span) if self._is_zoom_window else (0.18 * y_span)
        y_hi = y_max + top_pad

        if y_min >= 0.0:
            y_lo = y_min - 0.03 * y_span
            y_tick_lo = max(0.0, y_min - 0.01 * y_span)
            if y_min <= 0.05 * y_span:
                y_tick_lo = 0.0
        else:
            y_lo = y_min - 0.04 * y_span
            y_tick_lo = y_min
        y_tick_hi = y_max + 0.10 * y_span

        def to_px(x_val: float, y_val: float) -> QPointF:
            px = rect.left() + (x_val - x_lo) / max(1e-9, x_hi - x_lo) * rect.width()
            py = rect.bottom() - (y_val - y_lo) / max(1e-9, y_hi - y_lo) * rect.height()
            return QPointF(px, py)

        occupied_rects: list[QRectF] = []

        # Shaded diagnostic windows (full spectrum view)
        small_font = QFont(self.font())
        small_font.setPointSize(8)
        painter.setFont(small_font)
        fm = QFontMetricsF(small_font)

        painter.save()
        painter.setClipRect(rect)
        for blo, bhi, lbl, col in self._bands:
            if bhi < x_lo or blo > x_hi:
                continue
            p0 = to_px(max(x_lo, blo), y_hi).x()
            p1 = to_px(min(x_hi, bhi), y_hi).x()
            fill_col = QColor(col)
            fill_col.setAlpha(28)
            painter.fillRect(QRectF(p0, rect.top(), max(1.0, p1 - p0), rect.height()), fill_col)
            painter.setPen(col)
            tag_rect = QRectF(p0 + 3.0, rect.top() + 3.0, max(36.0, fm.horizontalAdvance(lbl) + 6.0), 15.0)
            painter.drawText(tag_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, lbl)
            occupied_rects.append(tag_rect.adjusted(-2.0, -2.0, 2.0, 2.0))
        painter.restore()

        # Y-axis horizontal gridlines and non-negative clamped labels
        h_grid_pen = QPen(QColor("#ECF1F6"), 1.0)
        v_grid_pen = QPen(QColor("#E3E9F0"), 1.0, Qt.PenStyle.DashLine)
        tick_pen = QPen(QColor("#A3B4C6"), 1.0)
        text_pen = QColor("#53677B")

        self.last_y_ticks = []
        for k in range(5):
            frac = k / 4.0
            y_val = y_tick_lo + frac * (y_tick_hi - y_tick_lo)
            if y_min >= 0.0 and y_val < 0.0:
                y_val = 0.0
            py = to_px(x_lo, y_val).y()
            if py < rect.top() - 1.0 or py > rect.bottom() + 1.0:
                continue
            self.last_y_ticks.append(float(y_val))
            painter.setPen(h_grid_pen)
            painter.drawLine(QPointF(rect.left(), py), QPointF(rect.right(), py))
            painter.setPen(text_pen)
            lbl_str = "0" if (y_min >= 0.0 and abs(y_val) < 1e-6) else (
                f"{y_val:.0f}" if abs(y_tick_hi - y_tick_lo) >= 20.0 else f"{y_val:.2g}"
            )
            painter.drawText(
                QRectF(4.0, py - 9.0, rect.left() - 10.0, 18.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                lbl_str,
            )

        # Nice 1-2-5 X-axis major/minor ticks and light grey dashed vertical grid
        major_step, _, major_ticks, minor_ticks = compute_nice_x_ticks(
            x_lo, x_hi, rect.width(), is_zoom_window=self._is_zoom_window
        )
        self.last_major_step = major_step
        self.last_major_ticks = list(major_ticks)

        for x_val in minor_ticks:
            px = to_px(x_val, y_lo).x()
            if rect.left() - 0.5 <= px <= rect.right() + 0.5:
                painter.setPen(tick_pen)
                painter.drawLine(QPointF(px, rect.bottom()), QPointF(px, rect.bottom() + 3.0))

        for x_val in major_ticks:
            px = to_px(x_val, y_lo).x()
            if rect.left() - 0.5 <= px <= rect.right() + 0.5:
                if px > rect.left() + 1.0 and px < rect.right() - 1.0:
                    painter.setPen(v_grid_pen)
                    painter.drawLine(QPointF(px, rect.top()), QPointF(px, rect.bottom()))
                painter.setPen(tick_pen)
                painter.drawLine(QPointF(px, rect.bottom()), QPointF(px, rect.bottom() + 5.0))
                painter.setPen(text_pen)
                lbl = _format_tick_label(x_val, major_step)
                lbl_x = min(max(px - 24.0, rect.left() - 18.0), rect.right() - 30.0)
                painter.drawText(
                    QRectF(lbl_x, rect.bottom() + 6.0, 48.0, 16.0),
                    Qt.AlignmentFlag.AlignCenter,
                    lbl,
                )

        # Axes border & bottom axis title
        painter.setPen(QPen(QColor("#C8D4E1"), 1.0))
        painter.drawRect(rect)
        painter.setPen(text_pen)
        painter.drawText(
            QRectF(rect.left(), rect.bottom() + 23.0, rect.width(), 17.0),
            Qt.AlignmentFlag.AlignCenter,
            "2θ (°)",
        )

        # Reserve hover pill area if active so peak labels don't overlap it
        hover_box_rect: QRectF | None = None
        hover_txt = ""
        if self._hover_pos is not None:
            hx, hy = self._hover_pos
            hover_txt = f"2θ = {hx:.2f}°  {tr(self._lang, 'hover_int_label')} = {hy:.4g}"
            hw = fm.horizontalAdvance(hover_txt) + 14.0
            hover_box_rect = QRectF(rect.right() - hw - 6.0, rect.top() + 4.0, hw, 18.0)
            occupied_rects.append(hover_box_rect.adjusted(-2.0, -2.0, 2.0, 2.0))

        # Spectrum curve & multi-peak annotations
        path = QPainterPath()
        first = to_px(float(xs[0]), float(ys[0]))
        path.moveTo(first)
        for xv, yv in zip(xs[1:], ys[1:]):
            path.lineTo(to_px(float(xv), float(yv)))

        span_x = max(1e-6, x_hi - x_lo)
        if self._is_zoom_window:
            peaks = detect_plot_peaks(
                self._t,
                self._v,
                x_lo,
                x_hi,
                max_peaks=3,
                min_sep_deg=max(0.16, 0.06 * span_x),
                min_prominence_frac=0.06,
            )
        else:
            peaks = detect_plot_peaks(
                self._t,
                self._v,
                x_lo,
                x_hi,
                max_peaks=6,
                min_sep_deg=max(1.2, 0.035 * span_x),
                min_prominence_frac=0.08,
            )
        self.last_detected_peaks = list(peaks)

        painter.save()
        painter.setClipRect(rect)
        painter.setPen(QPen(self._line_color, 1.7))
        painter.drawPath(path)

        for pk_x, pk_y in peaks:
            pt = to_px(pk_x, pk_y)
            tri_tip_y = max(rect.top() + 10.0, pt.y() - 3.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#C44536"))
            tri = QPainterPath()
            tri.moveTo(pt.x(), tri_tip_y)
            tri.lineTo(pt.x() - 4.0, tri_tip_y - 6.5)
            tri.lineTo(pt.x() + 4.0, tri_tip_y - 6.5)
            tri.closeSubpath()
            painter.drawPath(tri)

            lbl = f"{pk_x:.2f}°"
            lw = fm.horizontalAdvance(lbl) + 6.0
            lh = 14.0
            base_y = max(rect.top() + 3.0, tri_tip_y - 8.5 - lh)
            candidates = (
                (0.0, 0.0),
                (0.0, -13.0),
                (-16.0, -4.0),
                (16.0, -4.0),
            )
            chosen_rect: QRectF | None = None
            for dx_off, dy_off in candidates:
                cx = min(max(rect.left() + 3.0, pt.x() - lw * 0.5 + dx_off), rect.right() - lw - 3.0)
                cy = max(rect.top() + 2.0, base_y + dy_off)
                cand = QRectF(cx, cy, lw, lh)
                if not any(cand.intersects(occ) for occ in occupied_rects):
                    chosen_rect = cand
                    break
            if chosen_rect is not None:
                occupied_rects.append(chosen_rect.adjusted(-2.0, -1.0, 2.0, 1.0))
                painter.setPen(QColor("#9E2A2B"))
                painter.drawText(chosen_rect, Qt.AlignmentFlag.AlignCenter, lbl)

        # Hover vertical dashed crosshair & top-right readout
        if self._hover_pos is not None:
            hx, hy = self._hover_pos
            if x_lo <= hx <= x_hi:
                h_pt = to_px(hx, hy)
                painter.setPen(QPen(QColor("#2464A2"), 1.0, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(h_pt.x(), rect.top()), QPointF(h_pt.x(), rect.bottom()))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#2464A2"))
                painter.drawEllipse(h_pt, 3.2, 3.2)
            if hover_box_rect is not None:
                painter.setPen(QPen(QColor("#C5DAF0"), 1.0))
                painter.setBrush(QColor(255, 255, 255, 232))
                painter.drawRoundedRect(hover_box_rect, 4.0, 4.0)
                painter.setPen(QColor("#1D4E80"))
                painter.drawText(hover_box_rect, Qt.AlignmentFlag.AlignCenter, hover_txt)
        painter.restore()


class ScoreBarsWidget(QWidget):
    """Horizontal crystal-system relative match-score bar chart (adapts 4 or 7 systems)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(112)
        self._items: list[tuple[str, float, bool]] = []
        self._lang = "zh"
        self._last_scores: dict[str, float] | None = None
        self._last_top_en = ""
        self._last_mode = "piezo"

    def set_language(self, lang: str) -> None:
        self._lang = normalize_lang(lang)
        self.set_scores(self._last_scores, self._last_top_en, mode=self._last_mode, lang=self._lang)

    def set_scores(
        self,
        scores: dict[str, float] | None,
        top_en: str = "",
        *,
        mode: str = "piezo",
        lang: str | None = None,
    ) -> None:
        if lang is not None:
            self._lang = normalize_lang(lang)
        self._last_scores = scores
        self._last_top_en = top_en
        self._last_mode = mode
        if not scores:
            self._items = []
            self.setMinimumHeight(112)
        else:
            active_classes = (
                CLASSES_GENERAL if (mode == "general" or len(scores) > 4) else CLASSES
            )
            pairs = [
                (class_label(self._lang, c), float(scores.get(c.title(), 0.0)), c.title() == top_en)
                for c in active_classes
            ]
            pairs.sort(key=lambda item: item[1], reverse=True)
            self._items = pairs
            self.setMinimumHeight(186 if len(pairs) > 4 else 112)
        self.updateGeometry()
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#FFFFFF"))
        if not self._items:
            return

        row_h = max(23.0, self.height() / max(1, len(self._items)))
        label_w = 148.0 if self._lang == "zh" else 112.0
        pct_w = 54.0
        bar_max_w = max(40.0, self.width() - label_w - pct_w - 16.0)

        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)

        for idx, (label, val, is_top) in enumerate(self._items):
            y0 = idx * row_h + (row_h - 14.0) * 0.5
            painter.setPen(QColor("#172B40") if is_top else QColor("#53677B"))
            painter.drawText(
                QRectF(2.0, idx * row_h, label_w - 6.0, row_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                label,
            )
            bg_rect = QRectF(label_w, y0, bar_max_w, 14.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#EDF2F7"))
            painter.drawRoundedRect(bg_rect, 4.0, 4.0)

            fill_w = max(2.0, bar_max_w * min(1.0, max(0.0, val)))
            painter.setBrush(QColor("#2464A2") if is_top else QColor("#B9C9DA"))
            painter.drawRoundedRect(QRectF(label_w, y0, fill_w, 14.0), 4.0, 4.0)

            painter.setPen(QColor("#172B40") if is_top else QColor("#53677B"))
            painter.drawText(
                QRectF(label_w + bar_max_w + 6.0, idx * row_h, pct_w, row_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"{val:.1%}",
            )


class _ModelLoaderThread(QThread):
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, model_dir: Path | None, backend: str, mode: str) -> None:
        super().__init__()
        self.model_dir = model_dir
        self.backend = backend
        self.mode = mode

    def run(self) -> None:
        try:
            pred = PiezoAIPredictor(model_dir=self.model_dir, backend=self.backend, mode=self.mode)
            self.loaded.emit(pred)
        except Exception as exc:
            self.failed.emit(str(exc))


class _PredictWorkerThread(QThread):
    finished_items = Signal(list)
    failed = Signal(str)

    def __init__(
        self,
        predictor: PiezoAIPredictor,
        file_paths: list[Path],
        mode: str,
        entropy_threshold: float,
        sidehead_threshold: float,
    ) -> None:
        super().__init__()
        self.predictor = predictor
        self.file_paths = file_paths
        self.mode = mode
        self.entropy_threshold = entropy_threshold
        self.sidehead_threshold = sidehead_threshold

    def run(self) -> None:
        try:
            records = _run_batch_files(
                self.predictor,
                self.file_paths,
                mode=self.mode,
                entropy_threshold=self.entropy_threshold,
                sidehead_threshold=self.sidehead_threshold,
            )
            self.finished_items.emit(records)
        except Exception as exc:
            self.failed.emit(str(exc))


def _run_batch_files(
    predictor: PiezoAIPredictor,
    file_paths: Sequence[Path],
    *,
    mode: str,
    entropy_threshold: float,
    sidehead_threshold: float,
) -> list[_ItemRecord]:
    raw_items: list[tuple[bytes, str, str | None]] = []
    read_errors: dict[int, _ItemRecord] = {}
    ok_positions: list[int] = []

    for idx, fp in enumerate(file_paths):
        try:
            raw = fp.read_bytes()
            raw_items.append((raw, fp.name, fp.name))
            ok_positions.append(idx)
        except OSError as exc:
            err_res = PredictionResult(
                sample=fp.name,
                filename=fp.name,
                status="ERROR",
                error=str(exc),
                entropy_threshold=None if mode == "general" else entropy_threshold,
                sidehead_threshold=None if mode == "general" else sidehead_threshold,
                backend=predictor.backend,
                head_version=predictor._head_version_for_mode(mode),
                mode=mode,
                alert_enabled=(mode != "general"),
                reference_grade="N/A" if mode == "general" else "读取失败",
                short_hint="N/A" if mode == "general" else "读取/预处理失败",
            )
            read_errors[idx] = _ItemRecord(
                raw_bytes=b"",
                filename=fp.name,
                sample=fp.name,
                two_theta=None,
                intensity=None,
                scores_vec=None,
                sidehead_score=None,
                coverage=None,
                result=err_res,
            )

    preds = (
        predictor.predict_batch_bytes(
            raw_items,
            mode=mode,
            entropy_threshold=entropy_threshold,
            sidehead_threshold=sidehead_threshold,
        )
        if raw_items
        else []
    )
    out: list[_ItemRecord | None] = [None] * len(file_paths)
    for idx, rec in read_errors.items():
        out[idx] = rec
    for pos, (raw_bytes, fname, _), res in zip(ok_positions, raw_items, preds):
        t_arr: np.ndarray | None = None
        v_arr: np.ndarray | None = None
        if res.status == "OK" and res.scores is not None:
            spec = parse_spectrum_bytes(raw_bytes, fname)
            t_arr, v_arr = spec.two_theta, spec.intensity
        q_vec = _extract_scores_vec(res)
        out[pos] = _ItemRecord(
            raw_bytes=raw_bytes,
            filename=fname,
            sample=res.sample,
            two_theta=t_arr,
            intensity=v_arr,
            scores_vec=q_vec,
            sidehead_score=res.sidehead_score,
            coverage=res.coverage,
            result=res,
        )
    return [r for r in out if r is not None]


class PiezoAIMainWindow(QMainWindow):
    """Main desktop window for PiezoAI v1.1.0."""

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        backend: str = "auto",
        mode: str = "piezo",
        lang: str = "zh",
        initial_inputs: Sequence[Path | str] = (),
        sync_init: bool = False,
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {MODES}")

        self._lang = normalize_lang(lang)

        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_light_theme(app)

        self._source_icon_pixmap = _load_icon_pixmap()
        self._app_icon = build_app_icon(self._source_icon_pixmap)
        if not self._app_icon.isNull():
            self.setWindowIcon(self._app_icon)
            if isinstance(app, QApplication) and app.windowIcon().isNull():
                app.setWindowIcon(self._app_icon)

        self.setWindowTitle(tr(self._lang, "window_title"))
        self.resize(1420, 900)
        self.setMinimumSize(1120, 720)
        self.setAcceptDrops(True)

        self._model_dir = model_dir
        self._backend_arg = backend
        self._active_mode = mode
        self._initial_inputs = [Path(p) for p in initial_inputs]
        self._sync_mode = sync_init

        self._piezo_entropy_th = DEFAULT_ENTROPY_THRESHOLD
        self._general_entropy_th = DEFAULT_GENERAL_ENTROPY_THRESHOLD
        self._piezo_sidehead_th = DEFAULT_SIDEHEAD_THRESHOLD
        self._custom_zoom_sample: str | None = None
        self._last_general_sample: str | None = None

        self.predictor: PiezoAIPredictor | None = None
        self._records: list[_ItemRecord] = []
        self._displayed_records: list[_ItemRecord] = []
        self._v12_evidence_cache: dict[tuple[str, bool, str], dict[str, Any]] = {}
        self._loader_thread: _ModelLoaderThread | None = None
        self._worker_thread: _PredictWorkerThread | None = None

        self._build_ui()
        self.setStyleSheet(APP_QSS)
        self._apply_language_to_static_widgets()
        self._sync_mode_widgets_visuals()
        self._clear_detail_panel()

        if sync_init:
            self._on_model_loaded(PiezoAIPredictor(model_dir=model_dir, backend=backend, mode=mode))
        else:
            self._start_model_loader()

    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setObjectName("RootCanvas")
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(16, 14, 16, 10)
        main_layout.setSpacing(12)

        # Header bar
        header = QHBoxLayout()
        header.setSpacing(10)
        self.brand_icon_label: QLabel | None = None
        dpr = self.devicePixelRatioF() if hasattr(self, "devicePixelRatioF") else 2.0
        header_logo = _build_header_logo_pixmap(self._source_icon_pixmap, logical_size=44, dpr=max(2.0, dpr))
        if header_logo is not None:
            self.brand_icon_label = QLabel()
            self.brand_icon_label.setObjectName("BrandIcon")
            self.brand_icon_label.setFixedSize(44, 44)
            self.brand_icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.brand_icon_label.setPixmap(header_logo)
            header.addWidget(self.brand_icon_label)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        brand = QLabel("Piezo<span style='color:#2464A2'>AI</span>")
        brand.setObjectName("Brand")
        brand.setTextFormat(Qt.TextFormat.RichText)
        self.subtitle_label = QLabel(tr(self._lang, "subtitle"))
        self.subtitle_label.setObjectName("Muted")
        title_col.addWidget(brand)
        title_col.addWidget(self.subtitle_label)
        header.addLayout(title_col)

        header.addStretch(1)

        # Prominent dual-mode segmented switcher
        mode_bar = QFrame()
        mode_bar.setObjectName("ModeSwitchBar")
        mode_bar_lay = QHBoxLayout(mode_bar)
        mode_bar_lay.setContentsMargins(4, 4, 4, 4)
        mode_bar_lay.setSpacing(4)

        self.btn_mode_piezo = QPushButton(tr(self._lang, "mode_piezo"))
        self.btn_mode_piezo.setObjectName("ModeBtn")
        self.btn_mode_piezo.setCheckable(True)

        self.btn_mode_general = QPushButton(tr(self._lang, "mode_general"))
        self.btn_mode_general.setObjectName("ModeBtn")
        self.btn_mode_general.setCheckable(True)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.btn_mode_piezo)
        self.mode_group.addButton(self.btn_mode_general)
        if self._active_mode == "general":
            self.btn_mode_general.setChecked(True)
        else:
            self.btn_mode_piezo.setChecked(True)

        self.btn_mode_piezo.clicked.connect(lambda: self._on_mode_requested("piezo"))
        self.btn_mode_general.clicked.connect(lambda: self._on_mode_requested("general"))

        mode_bar_lay.addWidget(self.btn_mode_piezo)
        mode_bar_lay.addWidget(self.btn_mode_general)
        header.addWidget(mode_bar)

        self.recursive_cb = QCheckBox(tr(self._lang, "recursive"))
        header.addWidget(self.recursive_cb)

        self.cb_confirm_cuka = QCheckBox("已确认 Cu Kα")
        self.cb_confirm_cuka.setChecked(True)
        self.cb_confirm_cuka.setToolTip("确认输入谱图为 Cu Kα 靶材（1.5406 Å）；取消勾选将触发适用域护栏拦截 AI 断言。")
        self.cb_confirm_cuka.toggled.connect(self._refresh_current_detail)
        header.addWidget(self.cb_confirm_cuka)

        self.btn_add_files = QPushButton(tr(self._lang, "add_files"))
        self.btn_add_files.setObjectName("PrimaryBtn")
        self.btn_add_files.clicked.connect(self._choose_files)
        header.addWidget(self.btn_add_files)

        self.btn_add_dir = QPushButton(tr(self._lang, "add_dir"))
        self.btn_add_dir.clicked.connect(self._choose_folder)
        header.addWidget(self.btn_add_dir)

        self.btn_clear = QPushButton(tr(self._lang, "clear"))
        self.btn_clear.clicked.connect(self.clear_records)
        header.addWidget(self.btn_clear)

        self.btn_export_xlsx = QPushButton(tr(self._lang, "export_xlsx"))
        self.btn_export_xlsx.clicked.connect(lambda: self._export_dialog("xlsx"))
        header.addWidget(self.btn_export_xlsx)

        self.btn_export_csv = QPushButton(tr(self._lang, "export_csv"))
        self.btn_export_csv.clicked.connect(lambda: self._export_dialog("csv"))
        header.addWidget(self.btn_export_csv)

        self.btn_export_json = QPushButton(tr(self._lang, "export_json"))
        self.btn_export_json.clicked.connect(lambda: self._export_dialog("json"))
        header.addWidget(self.btn_export_json)

        self.btn_export_evidence = QPushButton("证据 JSON")
        self.btn_export_evidence.setToolTip("导出含 {200}_pc 物理峰形、条件 LBPF 与适用域护栏的 v1.2.0 统一证据 JSON")
        self.btn_export_evidence.clicked.connect(self._export_v12_evidence_dialog)
        header.addWidget(self.btn_export_evidence)

        self.btn_about_bounds = QPushButton("能力边界")
        self.btn_about_bounds.clicked.connect(self._show_v12_boundaries_dialog)
        header.addWidget(self.btn_about_bounds)

        self.btn_lang = QPushButton(tr(self._lang, "lang_btn"))
        self.btn_lang.setObjectName("LangBtn")
        self.btn_lang.clicked.connect(self._toggle_language)
        header.addWidget(self.btn_lang)

        main_layout.addLayout(header)

        # Body splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)
        main_layout.addWidget(splitter, 1)

        # Left pane
        left_pane = QWidget()
        left_pane.setMinimumWidth(520)
        left_layout = QVBoxLayout(left_pane)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(10)

        drop_card = QFrame()
        drop_card.setObjectName("DropZone")
        drop_lay = QVBoxLayout(drop_card)
        drop_lay.setContentsMargins(12, 10, 12, 10)
        self.drop_title = QLabel(tr(self._lang, "drop_title"))
        self.drop_title.setStyleSheet("font-weight: 700; color: #2464A2;")
        self.drop_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_sub = QLabel(tr(self._lang, "drop_sub"))
        self.drop_sub.setObjectName("Muted")
        self.drop_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_sub.setWordWrap(True)
        drop_lay.addWidget(self.drop_title)
        drop_lay.addWidget(self.drop_sub)
        left_layout.addWidget(drop_card)

        self.kpi_label = QLabel("")
        self.kpi_label.setObjectName("Muted")
        left_layout.addWidget(self.kpi_label)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            [
                tr(self._lang, "col_grade"),
                tr(self._lang, "col_sample"),
                tr(self._lang, "col_sym"),
                tr(self._lang, "col_score"),
                tr(self._lang, "col_margin"),
                tr(self._lang, "col_hint"),
            ]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(32)
        hdr = self.table.horizontalHeader()
        hdr.setMinimumSectionSize(56)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(
            2,
            QHeaderView.ResizeMode.ResizeToContents if self._lang == "zh" else QHeaderView.ResizeMode.Interactive,
        )
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(0, 94 if self._lang == "zh" else 88)
        if self._lang == "en":
            self.table.setColumnWidth(2, 108)
        self.table.setColumnWidth(3, 62)
        self.table.setColumnWidth(4, 66)
        self.table.setColumnWidth(5, 88)
        self.table.itemSelectionChanged.connect(self._on_table_selection_changed)
        left_layout.addWidget(self.table, 1)

        # Collapsible Advanced Parameters & Metrics section (piezo mode only)
        self.btn_advanced_toggle = QToolButton()
        self.btn_advanced_toggle.setObjectName("SectionToggle")
        self.btn_advanced_toggle.setCheckable(True)
        self.btn_advanced_toggle.setChecked(False)
        self.btn_advanced_toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_advanced_toggle.setText(tr(self._lang, "adv_collapsed"))
        self.btn_advanced_toggle.toggled.connect(self._on_advanced_toggled)
        left_layout.addWidget(self.btn_advanced_toggle)

        self.advanced_body = QFrame()
        self.advanced_body.setObjectName("Card")
        self.advanced_body.setVisible(False)
        adv_lay = QVBoxLayout(self.advanced_body)
        adv_lay.setContentsMargins(12, 10, 12, 10)
        adv_lay.setSpacing(8)

        self.lbl_adv_metrics = QLabel(tr(self._lang, "adv_metrics_empty"))
        self.lbl_adv_metrics.setObjectName("Muted")
        self.lbl_adv_metrics.setWordWrap(True)
        adv_lay.addWidget(self.lbl_adv_metrics)

        adv_grid = QGridLayout()
        adv_grid.setSpacing(8)

        self.lbl_entropy_th_name = QLabel(tr(self._lang, "entropy_th"))
        adv_grid.addWidget(self.lbl_entropy_th_name, 0, 0)
        self.spin_entropy = QDoubleSpinBox()
        self.spin_entropy.setRange(0.500, 1.900)
        self.spin_entropy.setSingleStep(0.005)
        self.spin_entropy.setDecimals(3)
        self.spin_entropy.setValue(DEFAULT_ENTROPY_THRESHOLD)
        self.spin_entropy.valueChanged.connect(self._on_thresholds_changed)
        adv_grid.addWidget(self.spin_entropy, 0, 1)

        self.lbl_sidehead_th_name = QLabel(tr(self._lang, "sidehead_th"))
        adv_grid.addWidget(self.lbl_sidehead_th_name, 0, 2)
        self.spin_sidehead = QDoubleSpinBox()
        self.spin_sidehead.setRange(-0.500, 1.500)
        self.spin_sidehead.setSingleStep(0.005)
        self.spin_sidehead.setDecimals(3)
        self.spin_sidehead.setValue(DEFAULT_SIDEHEAD_THRESHOLD)
        self.spin_sidehead.valueChanged.connect(self._on_thresholds_changed)
        adv_grid.addWidget(self.spin_sidehead, 0, 3)

        self.btn_reset_thresholds = QPushButton(tr(self._lang, "reset_thresholds"))
        self.btn_reset_thresholds.clicked.connect(self._reset_thresholds)
        adv_grid.addWidget(self.btn_reset_thresholds, 0, 4)

        adv_lay.addLayout(adv_grid)
        left_layout.addWidget(self.advanced_body)

        splitter.addWidget(left_pane)

        # Right pane (scrollable cards with explicit light background)
        scroll = QScrollArea()
        scroll.setObjectName("DetailScrollArea")
        scroll.setWidgetResizable(True)
        scroll.viewport().setObjectName("ScrollViewport")
        scroll.viewport().setAutoFillBackground(True)

        right_container = QWidget()
        right_container.setObjectName("ScrollContent")
        right_container.setAutoFillBackground(True)
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(6, 2, 6, 8)
        right_layout.setSpacing(10)
        scroll.setWidget(right_container)

        self.detail_title = QLabel(tr(self._lang, "waiting_title"))
        self.detail_title.setStyleSheet("font-size: 17px; font-weight: 700; color: #172B40;")
        self.detail_meta = QLabel(tr(self._lang, "waiting_meta"))
        self.detail_meta.setObjectName("Muted")
        right_layout.addWidget(self.detail_title)
        right_layout.addWidget(self.detail_meta)

        self.error_banner = QLabel("")
        self.error_banner.setObjectName("BadgeAlert")
        self.error_banner.setWordWrap(True)
        self.error_banner.setVisible(False)
        right_layout.addWidget(self.error_banner)

        # Top summary cards
        top_cards = QHBoxLayout()
        top_cards.setSpacing(10)

        # Card 1: Primary Symmetry & Match Scores
        card_pred = QFrame()
        card_pred.setObjectName("Card")
        cp_lay = QVBoxLayout(card_pred)
        cp_lay.setContentsMargins(14, 12, 14, 12)
        cp_lay.setSpacing(6)
        self.ey1 = QLabel(tr(self._lang, "card_primary"))
        self.ey1.setObjectName("Eyebrow")
        cp_lay.addWidget(self.ey1)

        pred_top_row = QHBoxLayout()
        self.lbl_pred_zh = QLabel("—")
        self.lbl_pred_zh.setObjectName("ResultClass")
        self.lbl_grade_pill = QLabel(tr(self._lang, "pending_grade"))
        self.lbl_grade_pill.setObjectName("GradeOk")
        self.lbl_grade_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        pred_top_row.addWidget(self.lbl_pred_zh, 1)
        pred_top_row.addWidget(self.lbl_grade_pill)
        cp_lay.addLayout(pred_top_row)

        m_row1 = QHBoxLayout()
        self.lbl_top1_score = QLabel(f"{tr(self._lang, 'score_prefix')}—")
        self.lbl_margin = QLabel(f"{tr(self._lang, 'margin_prefix')}—")
        self.lbl_second = QLabel(f"{tr(self._lang, 'second_prefix')}—")
        self.lbl_top1_score.setWordWrap(True)
        self.lbl_margin.setWordWrap(True)
        self.lbl_second.setWordWrap(True)
        m_row1.addWidget(self.lbl_top1_score)
        m_row1.addWidget(self.lbl_margin)
        cp_lay.addLayout(m_row1)
        cp_lay.addWidget(self.lbl_second)

        self.score_bars = ScoreBarsWidget()
        cp_lay.addWidget(self.score_bars)

        self.lbl_pred_disclaimer = QLabel(tr(self._lang, "disclaimer"))
        self.lbl_pred_disclaimer.setObjectName("Muted")
        self.lbl_pred_disclaimer.setWordWrap(True)
        cp_lay.addWidget(self.lbl_pred_disclaimer)
        top_cards.addWidget(card_pred, 3)

        # Card 2: Profile Check (piezo) / Pattern Overview (general)
        card_rev = QFrame()
        card_rev.setObjectName("Card")
        cr_lay = QVBoxLayout(card_rev)
        cr_lay.setContentsMargins(14, 12, 14, 12)
        cr_lay.setSpacing(6)
        self.ey2 = QLabel(tr(self._lang, "card_profile_piezo"))
        self.ey2.setObjectName("Eyebrow")
        self.lbl_badge = QLabel(tr(self._lang, "pending_badge"))
        self.lbl_badge.setObjectName("BadgeOk")
        self.lbl_badge.setWordWrap(True)
        cr_lay.addWidget(self.ey2)
        cr_lay.addWidget(self.lbl_badge)

        m_row2 = QHBoxLayout()
        self.lbl_coverage = QLabel(f"{tr(self._lang, 'coverage_prefix')}—")
        self.lbl_distinction = QLabel(f"{tr(self._lang, 'distinction_prefix')}—")
        self.lbl_coverage.setWordWrap(True)
        self.lbl_distinction.setWordWrap(True)
        m_row2.addWidget(self.lbl_coverage)
        m_row2.addWidget(self.lbl_distinction)
        cr_lay.addLayout(m_row2)

        self.lbl_reasons = QLabel("")
        self.lbl_reasons.setWordWrap(True)
        self.lbl_reasons.setObjectName("Muted")
        cr_lay.addWidget(self.lbl_reasons)
        cr_lay.addStretch(1)
        top_cards.addWidget(card_rev, 2)

        right_layout.addLayout(top_cards)

        # Full spectrum card
        full_card = QFrame()
        full_card.setObjectName("Card")
        fc_lay = QVBoxLayout(full_card)
        fc_lay.setContentsMargins(12, 10, 12, 10)
        fc_hdr = QHBoxLayout()
        self.lbl_full_title = QLabel(tr(self._lang, "full_plot_title"))
        self.lbl_full_title.setStyleSheet("font-weight: 700; color: #172B40;")
        self.btn_reset_full = QPushButton(tr(self._lang, "reset_view"))
        self.btn_reset_full.clicked.connect(lambda: self.plot_full.reset_view())
        fc_hdr.addWidget(self.lbl_full_title)
        fc_hdr.addStretch(1)
        fc_hdr.addWidget(self.btn_reset_full)
        fc_lay.addLayout(fc_hdr)
        self.plot_full = XRDPlotWidget(line_color="#2464A2", min_height=265, is_zoom_window=False)
        fc_lay.addWidget(self.plot_full)
        right_layout.addWidget(full_card)

        # Adaptive zoom window toolbar
        zoom_ctrl_card = QFrame()
        zoom_ctrl_card.setObjectName("Card")
        zc_lay = QHBoxLayout(zoom_ctrl_card)
        zc_lay.setContentsMargins(12, 8, 12, 8)
        zc_lay.setSpacing(8)

        self.lbl_zoom1_ctrl = QLabel(tr(self._lang, "zoom_111_ctrl"))
        self.spin_111_lo = QDoubleSpinBox()
        self.spin_111_lo.setRange(5.0, 110.0)
        self.spin_111_lo.setSingleStep(0.1)
        self.spin_111_lo.setDecimals(2)
        self.spin_111_lo.setValue(DEFAULT_WINDOW_111[0])
        self.spin_111_hi = QDoubleSpinBox()
        self.spin_111_hi.setRange(5.5, 115.0)
        self.spin_111_hi.setSingleStep(0.1)
        self.spin_111_hi.setDecimals(2)
        self.spin_111_hi.setValue(DEFAULT_WINDOW_111[1])
        self.spin_111_lo.valueChanged.connect(self._on_zoom_spin_changed)
        self.spin_111_hi.valueChanged.connect(self._on_zoom_spin_changed)

        self.lbl_zoom2_ctrl = QLabel(tr(self._lang, "zoom_200_ctrl"))
        self.spin_200_lo = QDoubleSpinBox()
        self.spin_200_lo.setRange(5.0, 110.0)
        self.spin_200_lo.setSingleStep(0.1)
        self.spin_200_lo.setDecimals(2)
        self.spin_200_lo.setValue(DEFAULT_WINDOW_200[0])
        self.spin_200_hi = QDoubleSpinBox()
        self.spin_200_hi.setRange(5.5, 115.0)
        self.spin_200_hi.setSingleStep(0.1)
        self.spin_200_hi.setDecimals(2)
        self.spin_200_hi.setValue(DEFAULT_WINDOW_200[1])
        self.spin_200_lo.valueChanged.connect(self._on_zoom_spin_changed)
        self.spin_200_hi.valueChanged.connect(self._on_zoom_spin_changed)

        self.btn_auto_zoom = QPushButton(tr(self._lang, "btn_reset_piezo_zoom"))
        self.btn_auto_zoom.clicked.connect(self._reset_zoom_windows_for_mode)

        zc_lay.addWidget(self.lbl_zoom1_ctrl)
        zc_lay.addWidget(self.spin_111_lo)
        zc_lay.addWidget(QLabel("–"))
        zc_lay.addWidget(self.spin_111_hi)
        zc_lay.addSpacing(10)
        zc_lay.addWidget(self.lbl_zoom2_ctrl)
        zc_lay.addWidget(self.spin_200_lo)
        zc_lay.addWidget(QLabel("–"))
        zc_lay.addWidget(self.spin_200_hi)
        zc_lay.addStretch(1)
        zc_lay.addWidget(self.btn_auto_zoom)
        right_layout.addWidget(zoom_ctrl_card)

        # Zoom windows row
        zoom_row = QHBoxLayout()
        zoom_row.setSpacing(10)

        c111 = QFrame()
        c111.setObjectName("Card")
        l111 = QVBoxLayout(c111)
        l111.setContentsMargins(12, 10, 12, 10)
        self.lbl_111_title = QLabel("")
        self.lbl_111_title.setStyleSheet("font-weight: 700; color: #172B40;")
        self.plot_111 = XRDPlotWidget(line_color="#1F7A70", min_height=235, is_zoom_window=True)
        self.plot_111.xRangeChanged.connect(lambda lo, hi: self._on_zoom_plot_panned(1, lo, hi))
        self.lbl_111_cap = QLabel(tr(self._lang, "zoom_cap_111_ref"))
        self.lbl_111_cap.setObjectName("Muted")
        self.lbl_111_cap.setWordWrap(True)
        l111.addWidget(self.lbl_111_title)
        l111.addWidget(self.plot_111)
        l111.addWidget(self.lbl_111_cap)
        zoom_row.addWidget(c111, 1)

        c200 = QFrame()
        c200.setObjectName("Card")
        l200 = QVBoxLayout(c200)
        l200.setContentsMargins(12, 10, 12, 10)
        self.lbl_200_title = QLabel("")
        self.lbl_200_title.setStyleSheet("font-weight: 700; color: #172B40;")
        self.plot_200 = XRDPlotWidget(line_color="#C45D3B", min_height=235, is_zoom_window=True)
        self.plot_200.xRangeChanged.connect(lambda lo, hi: self._on_zoom_plot_panned(2, lo, hi))
        self.lbl_200_cap = QLabel(tr(self._lang, "zoom_cap_200_ref"))
        self.lbl_200_cap.setObjectName("Muted")
        self.lbl_200_cap.setWordWrap(True)
        l200.addWidget(self.lbl_200_title)
        l200.addWidget(self.plot_200)
        l200.addWidget(self.lbl_200_cap)
        zoom_row.addWidget(c200, 1)

        right_layout.addLayout(zoom_row)

        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 8)
        splitter.setStretchFactor(1, 13)
        splitter.setSizes([560, 860])

        self._set_controls_enabled(False)
        self.statusBar().showMessage(tr(self._lang, "status_init"))

    def set_language(self, lang: str) -> None:
        """Switch UI language ('zh' or 'en') live without restart or re-inference."""
        new_lang = normalize_lang(lang)
        if new_lang == self._lang:
            return
        self._lang = new_lang
        selected_name = None
        cur_row = self.table.currentRow()
        if 0 <= cur_row < len(self._displayed_records):
            selected_name = self._displayed_records[cur_row].sample

        self._apply_language_to_static_widgets()
        self._sync_mode_widgets_visuals()
        if self._records:
            self._rebuild_table(select_sample=selected_name)
        else:
            self._clear_detail_panel()
        self.statusBar().showMessage(tr(self._lang, "status_lang_switched"))

    def _toggle_language(self) -> None:
        self.set_language("en" if self._lang == "zh" else "zh")

    def _apply_language_to_static_widgets(self) -> None:
        lang = self._lang
        self.setWindowTitle(tr(lang, "window_title"))
        self.subtitle_label.setText(tr(lang, "subtitle"))
        self.btn_mode_piezo.setText(tr(lang, "mode_piezo"))
        self.btn_mode_piezo.setToolTip(tr(lang, "mode_piezo_tip"))
        self.btn_mode_general.setText(tr(lang, "mode_general"))
        if self.predictor is not None and not self.predictor.general7_loaded:
            self.btn_mode_general.setToolTip(tr(lang, "mode_general_missing_tip"))
        else:
            self.btn_mode_general.setToolTip(tr(lang, "mode_general_tip"))

        self.recursive_cb.setText(tr(lang, "recursive"))
        self.btn_add_files.setText(tr(lang, "add_files"))
        self.btn_add_dir.setText(tr(lang, "add_dir"))
        self.btn_clear.setText(tr(lang, "clear"))
        self.btn_export_xlsx.setText(tr(lang, "export_xlsx"))
        self.btn_export_xlsx.setToolTip(tr(lang, "export_xlsx_tip"))
        self.btn_export_csv.setText(tr(lang, "export_csv"))
        self.btn_export_csv.setToolTip(tr(lang, "export_csv_tip"))
        self.btn_export_json.setText(tr(lang, "export_json"))
        self.btn_export_json.setToolTip(tr(lang, "export_json_tip"))
        self.btn_lang.setText(tr(lang, "lang_btn"))
        self.btn_lang.setToolTip(tr(lang, "lang_btn_tip"))

        self.drop_title.setText(tr(lang, "drop_title"))
        self.drop_sub.setText(tr(lang, "drop_sub"))
        self.table.setHorizontalHeaderLabels(
            [
                tr(lang, "col_grade"),
                tr(lang, "col_sample"),
                tr(lang, "col_sym"),
                tr(lang, "col_score"),
                tr(lang, "col_margin"),
                tr(lang, "col_hint"),
            ]
        )
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(
            2,
            QHeaderView.ResizeMode.ResizeToContents if lang == "zh" else QHeaderView.ResizeMode.Interactive,
        )
        self.table.setColumnWidth(0, 94 if lang == "zh" else 88)
        if lang == "en":
            self.table.setColumnWidth(2, 108)

        self.btn_advanced_toggle.setText(
            tr(lang, "adv_expanded" if self.btn_advanced_toggle.isChecked() else "adv_collapsed")
        )
        self.lbl_entropy_th_name.setText(tr(lang, "entropy_th"))
        self.lbl_sidehead_th_name.setText(tr(lang, "sidehead_th"))
        self.btn_reset_thresholds.setText(tr(lang, "reset_thresholds"))

        self.ey1.setText(tr(lang, "card_primary"))
        self.lbl_pred_disclaimer.setText(tr(lang, "disclaimer"))
        self.lbl_full_title.setText(tr(lang, "full_plot_title"))
        self.btn_reset_full.setText(tr(lang, "reset_view"))

        self.plot_full.set_language(lang)
        self.plot_111.set_language(lang)
        self.plot_200.set_language(lang)
        self.score_bars.set_language(lang)

    def _on_advanced_toggled(self, expanded: bool) -> None:
        self.advanced_body.setVisible(expanded)
        self.btn_advanced_toggle.setText(
            tr(self._lang, "adv_expanded" if expanded else "adv_collapsed")
        )

    def _set_controls_enabled(self, enabled: bool) -> None:
        for btn in (
            self.btn_add_files,
            self.btn_add_dir,
            self.btn_clear,
            self.btn_export_xlsx,
            self.btn_export_csv,
            self.btn_export_json,
            self.btn_mode_piezo,
            self.btn_mode_general,
            self.btn_lang,
        ):
            btn.setEnabled(enabled)

    def _start_model_loader(self) -> None:
        self._loader_thread = _ModelLoaderThread(self._model_dir, self._backend_arg, self._active_mode)
        self._loader_thread.loaded.connect(self._on_model_loaded)
        self._loader_thread.failed.connect(self._on_model_failed)
        self._loader_thread.start()

    def _sync_mode_widgets_visuals(self) -> None:
        is_general = self._active_mode == "general"
        lang = self._lang
        self.btn_mode_piezo.blockSignals(True)
        self.btn_mode_general.blockSignals(True)
        self.btn_mode_general.setChecked(is_general)
        self.btn_mode_piezo.setChecked(not is_general)
        self.btn_mode_piezo.blockSignals(False)
        self.btn_mode_general.blockSignals(False)

        self.subtitle_label.setText(tr(lang, "subtitle"))

        # Hide alert columns & alert widgets completely in general mode; restore in piezo mode
        self.table.setColumnHidden(0, is_general)
        self.table.setColumnHidden(5, is_general)
        self.lbl_grade_pill.setVisible(not is_general)
        self.lbl_badge.setVisible(not is_general)
        self.btn_advanced_toggle.setVisible(not is_general)
        self.lbl_pred_disclaimer.setText(tr(lang, "disclaimer"))
        if is_general:
            self.btn_advanced_toggle.setChecked(False)
            self.advanced_body.setVisible(False)
            self.lbl_zoom1_ctrl.setText(tr(lang, "zoom_p1_ctrl"))
            self.lbl_zoom2_ctrl.setText(tr(lang, "zoom_p2_ctrl"))
            self.btn_auto_zoom.setText(tr(lang, "btn_auto_general_zoom"))
            self.ey2.setText(tr(lang, "card_profile_general"))
        else:
            self.lbl_zoom1_ctrl.setText(tr(lang, "zoom_111_ctrl"))
            self.lbl_zoom2_ctrl.setText(tr(lang, "zoom_200_ctrl"))
            self.btn_auto_zoom.setText(tr(lang, "btn_reset_piezo_zoom"))
            self.ey2.setText(tr(lang, "card_profile_piezo"))

        self.spin_entropy.blockSignals(True)
        self.spin_sidehead.blockSignals(True)
        self.spin_entropy.setValue(
            self._general_entropy_th if is_general else self._piezo_entropy_th
        )
        self.spin_sidehead.setValue(self._piezo_sidehead_th)
        self.spin_entropy.blockSignals(False)
        self.spin_sidehead.blockSignals(False)

        if self.predictor is not None:
            if is_general:
                self.spin_entropy.setEnabled(False)
                self.spin_sidehead.setEnabled(False)
                self.spin_sidehead.setToolTip(tr(lang, "sidehead_disabled_general_tip"))
            elif self.predictor.sidehead_loaded:
                self.spin_entropy.setEnabled(True)
                self.spin_sidehead.setEnabled(True)
                self.spin_sidehead.setToolTip(tr(lang, "sidehead_active_tip"))
            else:
                self.spin_entropy.setEnabled(True)
                self.spin_sidehead.setEnabled(False)
                calibrated = self.predictor.review_mode_for(False) == "entropy_only_calibrated"
                self.spin_sidehead.setToolTip(tr(lang, "sidehead_entropy_tip" if calibrated else "sidehead_fallback_tip"))

        self._update_kpis()

    def _on_model_loaded(self, predictor: PiezoAIPredictor) -> None:
        self.predictor = predictor
        self._piezo_entropy_th = predictor.entropy_threshold
        self._general_entropy_th = predictor.general_entropy_threshold
        self._piezo_sidehead_th = predictor.sidehead_threshold
        self._active_mode = predictor.mode
        self.btn_mode_general.setVisible(predictor.general7_loaded)

        self.btn_mode_general.setEnabled(predictor.general7_loaded)
        self.btn_mode_general.setToolTip(
            tr(self._lang, "mode_general_tip" if predictor.general7_loaded else "mode_general_missing_tip")
        )

        self._sync_mode_widgets_visuals()
        self._set_controls_enabled(True)
        self.btn_mode_general.setEnabled(predictor.general7_loaded)
        status_key = (
            "status_ready"
            if (self._active_mode == "general" or predictor.sidehead_loaded)
            else "status_ready_fallback"
        )
        self.statusBar().showMessage(tr(self._lang, status_key))
        if self._initial_inputs:
            self.load_paths(self._initial_inputs)

    def _on_model_failed(self, msg: str) -> None:
        self.statusBar().showMessage(tr(self._lang, "status_model_fail", msg=msg))
        QMessageBox.critical(self, tr(self._lang, "dlg_model_fail_title"), msg)

    def set_mode(self, mode: str) -> None:
        """Programmatically or interactively switch between 'piezo' and 'general' modes."""
        self._on_mode_requested(mode)

    def _on_mode_requested(self, new_mode: str) -> None:
        if new_mode not in MODES:
            return
        if new_mode == self._active_mode:
            self._sync_mode_widgets_visuals()
            return
        if self.predictor is not None and new_mode == "general" and not self.predictor.general7_loaded:
            QMessageBox.warning(
                self,
                tr(self._lang, "dlg_missing_g7_title"),
                tr(self._lang, "dlg_missing_g7_body"),
            )
            self._sync_mode_widgets_visuals()
            return

        self._active_mode = new_mode
        if self.predictor is not None:
            self.predictor.mode = new_mode
        self._custom_zoom_sample = None
        self._last_general_sample = None
        self._sync_mode_widgets_visuals()

        if new_mode == "piezo":
            self._set_zoom_spin_values(DEFAULT_WINDOW_111, DEFAULT_WINDOW_200)

        if self._records and self.predictor is not None:
            self._recompute_loaded_records()
        else:
            self._clear_detail_panel()

    def _recompute_loaded_records(self) -> None:
        if self.predictor is None or not self._records:
            return
        selected_name = None
        cur_row = self.table.currentRow()
        if 0 <= cur_row < len(self._displayed_records):
            selected_name = self._displayed_records[cur_row].sample

        mode = self._active_mode
        eth = self.spin_entropy.value()
        sth = self.spin_sidehead.value()

        raw_positions: list[int] = []
        raw_items: list[tuple[bytes, str, str | None]] = []
        for idx, rec in enumerate(self._records):
            if rec.raw_bytes:
                raw_positions.append(idx)
                raw_items.append((rec.raw_bytes, rec.filename, rec.sample))
            else:
                rec.result = PredictionResult(
                    sample=rec.sample,
                    filename=rec.filename,
                    status="ERROR",
                    error=rec.result.error,
                    entropy_threshold=None if mode == "general" else eth,
                    sidehead_threshold=None if mode == "general" else sth,
                    backend=self.predictor.backend,
                    head_version=self.predictor._head_version_for_mode(mode),
                    mode=mode,
                    alert_enabled=(mode != "general"),
                    reference_grade="N/A" if mode == "general" else "读取失败",
                    short_hint="N/A" if mode == "general" else "读取/预处理失败",
                )

        if raw_items:
            preds = self.predictor.predict_batch_bytes(
                raw_items,
                mode=mode,
                entropy_threshold=eth,
                sidehead_threshold=sth,
            )
            for pos, res in zip(raw_positions, preds):
                rec = self._records[pos]
                rec.result = res
                rec.scores_vec = _extract_scores_vec(res)
                rec.sidehead_score = res.sidehead_score
                rec.coverage = res.coverage

        self._rebuild_table(select_sample=selected_name)
        mode_label = tr(self._lang, "mode_general" if mode == "general" else "mode_piezo")
        self.statusBar().showMessage(
            tr(self._lang, "status_mode_switched", mode_label=mode_label, n=len(self._records))
        )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.load_paths(paths)

    def _choose_files(self) -> None:
        exts = " ".join(f"*.{e}" for e in SUPPORTED_EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(
            self,
            tr(self._lang, "dlg_choose_files"),
            "",
            f"XRD Spectra ({exts});;All Files (*.*)",
        )
        if files:
            self.load_paths([Path(f) for f in files])

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr(self._lang, "dlg_choose_folder"))
        if folder:
            self.load_paths([Path(folder)])

    def load_paths(self, paths: Sequence[Path | str]) -> None:
        if self.predictor is None:
            return
        try:
            files = collect_input_files(paths, recursive=self.recursive_cb.isChecked())
        except Exception as exc:
            QMessageBox.warning(self, tr(self._lang, "dlg_path_err_title"), str(exc))
            return
        if not files:
            QMessageBox.information(
                self,
                tr(self._lang, "dlg_no_files_title"),
                tr(self._lang, "dlg_no_files_body"),
            )
            return

        if self._sync_mode:
            records = _run_batch_files(
                self.predictor,
                files,
                mode=self._active_mode,
                entropy_threshold=self.spin_entropy.value(),
                sidehead_threshold=self.spin_sidehead.value(),
            )
            self._append_records(records)
            return

        self._set_controls_enabled(False)
        self.statusBar().showMessage(tr(self._lang, "status_inferring", n=len(files)))
        self._worker_thread = _PredictWorkerThread(
            self.predictor,
            files,
            self._active_mode,
            self.spin_entropy.value(),
            self.spin_sidehead.value(),
        )
        self._worker_thread.finished_items.connect(self._on_predict_finished)
        self._worker_thread.failed.connect(self._on_predict_failed)
        self._worker_thread.start()

    def load_bytes_items(self, items: Sequence[tuple[bytes, str, str | None]]) -> None:
        """Direct helper for programmatic/unit-test ingestion of in-memory spectra."""
        if self.predictor is None:
            raise RuntimeError("Predictor not initialized")
        eth = self.spin_entropy.value()
        sth = self.spin_sidehead.value()
        preds = self.predictor.predict_batch_bytes(
            items,
            mode=self._active_mode,
            entropy_threshold=eth,
            sidehead_threshold=sth,
        )
        records: list[_ItemRecord] = []
        for (raw, fname, _), res in zip(items, preds):
            t_arr = v_arr = None
            if res.status == "OK" and res.scores is not None:
                spec = parse_spectrum_bytes(raw, fname)
                t_arr, v_arr = spec.two_theta, spec.intensity
            records.append(
                _ItemRecord(
                    raw_bytes=raw,
                    filename=fname,
                    sample=res.sample,
                    two_theta=t_arr,
                    intensity=v_arr,
                    scores_vec=_extract_scores_vec(res),
                    sidehead_score=res.sidehead_score,
                    coverage=res.coverage,
                    result=res,
                )
            )
        self._append_records(records)

    def _on_predict_finished(self, records: list[_ItemRecord]) -> None:
        self._set_controls_enabled(True)
        self.btn_mode_general.setEnabled(bool(self.predictor and self.predictor.general7_loaded))
        self._append_records(records)
        self.statusBar().showMessage(tr(self._lang, "status_batch_done", n=len(records)))

    def _on_predict_failed(self, msg: str) -> None:
        self._set_controls_enabled(True)
        self.btn_mode_general.setEnabled(bool(self.predictor and self.predictor.general7_loaded))
        self.statusBar().showMessage(tr(self._lang, "status_batch_fail", msg=msg))
        QMessageBox.critical(self, tr(self._lang, "dlg_infer_fail_title"), msg)

    def _append_records(self, records: list[_ItemRecord]) -> None:
        self._records.extend(records)
        self._custom_zoom_sample = None
        self._last_general_sample = None
        self._rebuild_table(select_row=0)

    def clear_records(self) -> None:
        self._records.clear()
        self._displayed_records.clear()
        self._custom_zoom_sample = None
        self._last_general_sample = None
        self.table.setRowCount(0)
        self._update_kpis()
        self._clear_detail_panel()
        self.statusBar().showMessage(tr(self._lang, "status_cleared"))

    def _reset_thresholds(self) -> None:
        if self._active_mode == "general":
            return
        self._piezo_entropy_th = (
            self.predictor.entropy_threshold if self.predictor else DEFAULT_ENTROPY_THRESHOLD
        )
        self._piezo_sidehead_th = (
            self.predictor.sidehead_threshold if self.predictor else DEFAULT_SIDEHEAD_THRESHOLD
        )
        self.spin_entropy.blockSignals(True)
        self.spin_sidehead.blockSignals(True)
        self.spin_entropy.setValue(self._piezo_entropy_th)
        self.spin_sidehead.setValue(self._piezo_sidehead_th)
        self.spin_entropy.blockSignals(False)
        self.spin_sidehead.blockSignals(False)
        self._on_thresholds_changed()

    def _on_thresholds_changed(self) -> None:
        if self._active_mode == "general":
            return
        eth = self.spin_entropy.value()
        sth = self.spin_sidehead.value()
        self._piezo_entropy_th = eth
        self._piezo_sidehead_th = sth

        if self.predictor is None or not self._records:
            return

        selected_name = None
        cur_row = self.table.currentRow()
        if 0 <= cur_row < len(self._displayed_records):
            selected_name = self._displayed_records[cur_row].sample

        for rec in self._records:
            r = rec.result
            if r.status != "OK" or rec.scores_vec is None or rec.coverage is None or r.mode != "piezo":
                continue
            rev = evaluate_review_hint(
                rec.scores_vec,
                CLASSES,
                coverage=rec.coverage,
                min_coverage=self.predictor.min_coverage,
                entropy_threshold=eth,
                sidehead_score=rec.sidehead_score,
                sidehead_threshold=sth,
                mode="piezo",
            )
            review_mode = self.predictor.review_mode_for(rev["sidehead_available"])
            rec.result = PredictionResult(
                sample=r.sample,
                filename=r.filename,
                status="OK",
                format_name=r.format_name,
                scan_range_deg=r.scan_range_deg,
                points=r.points,
                coverage=r.coverage,
                prediction=r.prediction,
                prediction_zh=r.prediction_zh,
                second_choice=r.second_choice,
                second_choice_zh=r.second_choice_zh,
                relative_score=r.relative_score,
                margin=r.margin,
                entropy=rev["entropy"],
                entropy_threshold=float(rev["entropy_threshold"]),
                entropy_flagged=bool(rev["entropy_flagged"]),
                sidehead_available=bool(rev["sidehead_available"]),
                sidehead_score=rev["sidehead_score"],
                sidehead_threshold=float(rev["sidehead_threshold"]),
                sidehead_flagged=bool(rev["sidehead_flagged"]),
                trigger_source=str(rev["trigger_source"]),
                review_mode=review_mode,
                review_level=str(rev["level"]),
                review_badge=str(rev["badge"]),
                review_flagged=bool(rev["entropy_flagged"] or rev["sidehead_flagged"]),
                review_reasons=tuple(rev["reasons"]),
                scores=r.scores,
                backend=r.backend,
                head_version=r.head_version,
                mode="piezo",
                alert_enabled=True,
                reference_grade=str(rev["reference_grade"]),
                short_hint=str(rev["short_hint"]),
                review_guidance=tuple(rev["guidance"]),
            )

        self._rebuild_table(select_sample=selected_name)

    def _on_table_selection_changed(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._displayed_records):
            sample = self._displayed_records[row].sample
            if sample != self._last_general_sample:
                self._custom_zoom_sample = None
        self._refresh_current_detail()

    def _current_zoom_labels_and_ranges(self) -> tuple[str, str, tuple[float, float], tuple[float, float]]:
        w1 = (
            min(self.spin_111_lo.value(), self.spin_111_hi.value()),
            max(self.spin_111_lo.value(), self.spin_111_hi.value()),
        )
        w2 = (
            min(self.spin_200_lo.value(), self.spin_200_hi.value()),
            max(self.spin_200_lo.value(), self.spin_200_hi.value()),
        )
        is_gen = self._active_mode == "general"
        k1 = "zoom_band_p1" if is_gen else "zoom_band_111"
        k2 = "zoom_band_p2" if is_gen else "zoom_band_200"
        return tr(self._lang, k1), tr(self._lang, k2), w1, w2

    def _refresh_zoom_captions(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._displayed_records):
            return
        rec = self._displayed_records[row]
        r = rec.result
        if r.status != "OK" or rec.two_theta is None or rec.intensity is None:
            return
        t, v = rec.two_theta, rec.intensity
        lang = self._lang
        b1_lbl, b2_lbl, w1, w2 = self._current_zoom_labels_and_ranges()

        self.lbl_111_title.setText(tr(lang, "zoom_title_fmt", label=b1_lbl, lo=w1[0], hi=w1[1]))
        pks1 = detect_plot_peaks(t, v, w1[0], w1[1], max_peaks=3, min_sep_deg=0.18, min_prominence_frac=0.06)
        if not pks1:
            self.lbl_111_cap.setText(tr(lang, "zoom_cap_empty"))
        elif r.mode == "general":
            pk_txt = " / ".join(f"{px:.2f}°" for px, _ in pks1)
            d1 = _d_spacing_cu_ka1(pks1[0][0])
            d1_txt = tr(lang, "zoom_cap_general_d", d=d1) if d1 is not None else ""
            self.lbl_111_cap.setText(tr(lang, "zoom_cap_general_peaks", peaks=pk_txt, d_txt=d1_txt))
        else:
            pk_txt = " / ".join(f"{px:.2f}°" for px, _ in pks1)
            self.lbl_111_cap.setText(tr(lang, "zoom_cap_piezo_peaks", peaks=pk_txt, ref=tr(lang, "zoom_cap_111_ref")))

        self.lbl_200_title.setText(tr(lang, "zoom_title_fmt", label=b2_lbl, lo=w2[0], hi=w2[1]))
        pks2 = detect_plot_peaks(t, v, w2[0], w2[1], max_peaks=3, min_sep_deg=0.18, min_prominence_frac=0.06)
        if not pks2:
            self.lbl_200_cap.setText(tr(lang, "zoom_cap_empty"))
        elif r.mode == "general":
            pk_txt = " / ".join(f"{px:.2f}°" for px, _ in pks2)
            d2 = _d_spacing_cu_ka1(pks2[0][0])
            d2_txt = tr(lang, "zoom_cap_general_d", d=d2) if d2 is not None else ""
            self.lbl_200_cap.setText(tr(lang, "zoom_cap_general_peaks", peaks=pk_txt, d_txt=d2_txt))
        else:
            pk_txt = " / ".join(f"{px:.2f}°" for px, _ in pks2)
            self.lbl_200_cap.setText(tr(lang, "zoom_cap_piezo_peaks", peaks=pk_txt, ref=tr(lang, "zoom_cap_200_ref")))

    def _on_zoom_plot_panned(self, which: int, lo: float, hi: float) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._displayed_records):
            self._custom_zoom_sample = self._displayed_records[row].sample
        spins = (self.spin_111_lo, self.spin_111_hi) if which == 1 else (self.spin_200_lo, self.spin_200_hi)
        spins[0].blockSignals(True)
        spins[1].blockSignals(True)
        spins[0].setValue(round(float(lo), 2))
        spins[1].setValue(round(float(hi), 2))
        spins[0].blockSignals(False)
        spins[1].blockSignals(False)

        b1_lbl, b2_lbl, w1, w2 = self._current_zoom_labels_and_ranges()
        self.plot_full.set_bands(
            [
                (w1[0], w1[1], b1_lbl, "#2A9D8F"),
                (w2[0], w2[1], b2_lbl, "#E76F51"),
            ]
        )
        self._refresh_zoom_captions()

    def _on_zoom_spin_changed(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._displayed_records):
            self._custom_zoom_sample = self._displayed_records[row].sample
        b1_lbl, b2_lbl, w1, w2 = self._current_zoom_labels_and_ranges()
        self.plot_111.set_x_range(w1[0], w1[1])
        self.plot_200.set_x_range(w2[0], w2[1])
        self.plot_full.set_bands(
            [
                (w1[0], w1[1], b1_lbl, "#2A9D8F"),
                (w2[0], w2[1], b2_lbl, "#E76F51"),
            ]
        )
        self._refresh_zoom_captions()

    def _reset_zoom_windows_for_mode(self) -> None:
        self._custom_zoom_sample = None
        if self._active_mode == "piezo":
            self._set_zoom_spin_values(DEFAULT_WINDOW_111, DEFAULT_WINDOW_200)
        self._last_general_sample = None
        self._refresh_current_detail()

    def _set_zoom_spin_values(
        self,
        win1: tuple[float, float],
        win2: tuple[float, float],
    ) -> None:
        for spin, val in (
            (self.spin_111_lo, win1[0]),
            (self.spin_111_hi, win1[1]),
            (self.spin_200_lo, win2[0]),
            (self.spin_200_hi, win2[1]),
        ):
            spin.blockSignals(True)
            spin.setValue(float(val))
            spin.blockSignals(False)

    def _rebuild_table(self, *, select_row: int | None = None, select_sample: str | None = None) -> None:
        is_general = self._active_mode == "general"
        lang = self._lang
        prio = {"review": 0, "caution": 1, "normal": 2, "N/A": 3}
        if is_general:
            ordered = list(self._records)
        else:
            ordered = sorted(
                self._records,
                key=lambda rec: (
                    0 if rec.result.status == "OK" else 1,
                    prio.get(rec.result.review_level, 3),
                    -(int(rec.result.entropy_flagged) + int(rec.result.sidehead_flagged)),
                    -(rec.result.entropy or 0.0),
                ),
            )
        self._displayed_records = ordered

        self.table.blockSignals(True)
        self.table.setRowCount(len(ordered))
        target_row = 0
        for row_idx, rec in enumerate(ordered):
            r = rec.result
            if select_sample is not None and r.sample == select_sample:
                target_row = row_idx

            self.table.removeCellWidget(row_idx, 0)
            sym_tip = ""
            if r.status != "OK":
                grade_txt = "N/A" if is_general else tr(lang, "grade_fail_short")
                hint_txt = "N/A" if is_general else tr(lang, "grade_fail")
                vals = [
                    grade_txt,
                    r.sample,
                    tr(lang, "grade_fail") if is_general else "—",
                    "—",
                    "—",
                    hint_txt,
                ]
                fg, bg, bdr = "#9B3216", "#FFF0E8", "#F2BFB0"
            elif is_general or not r.alert_enabled:
                grade_txt = "N/A"
                hint_txt = "N/A"
                sym_tip = class_label(lang, r.prediction, short=False)
                vals = [
                    grade_txt,
                    r.sample,
                    class_label(lang, r.prediction, short=True),
                    f"{(r.relative_score or 0.0):.1%}",
                    f"{(r.margin or 0.0):.1%}",
                    hint_txt,
                ]
                fg = bg = bdr = ""
            else:
                grade_txt = grade_label(lang, r)
                hint_txt = short_hint_label(lang, r)
                sym_tip = class_label(lang, r.prediction, short=False)
                vals = [
                    grade_txt,
                    r.sample,
                    class_label(lang, r.prediction, short=True),
                    f"{(r.relative_score or 0.0):.1%}",
                    f"{(r.margin or 0.0):.1%}",
                    hint_txt,
                ]
                if r.review_level == "review":
                    fg, bg, bdr = "#9B3216", "#FFF0E8", "#F2BFB0"
                elif r.review_level == "caution" or r.reference_grade == "中等一致":
                    fg, bg, bdr = "#7A5306", "#FFF8E6", "#F0D799"
                else:
                    fg, bg, bdr = "#1D5E3A", "#E9F5EF", "#BFE3CD"

            for col_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if col_idx == 1:
                    item.setToolTip(txt)
                elif col_idx == 2 and sym_tip:
                    item.setToolTip(sym_tip)
                elif col_idx == 5:
                    item.setToolTip(txt)
                self.table.setItem(row_idx, col_idx, item)

            if not is_general and fg:
                badge_lbl = QLabel(grade_txt)
                badge_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                badge_lbl.setMinimumWidth(78 if lang == "zh" else 74)
                badge_lbl.setStyleSheet(
                    f"background: {bg}; color: {fg}; border: 1px solid {bdr}; "
                    "border-radius: 5px; margin: 2px 3px; padding: 1px 4px; font-weight: 700; font-size: 12px;"
                )
                self.table.setCellWidget(row_idx, 0, badge_lbl)
        self.table.blockSignals(False)

        self._update_kpis()
        if ordered:
            row_to_pick = select_row if select_row is not None and select_sample is None else target_row
            self.table.selectRow(min(row_to_pick, len(ordered) - 1))
            self._refresh_current_detail()
        else:
            self._clear_detail_panel()

    def _update_kpis(self) -> None:
        results = [r.result for r in self._records]
        self.kpi_label.setText(format_kpi_summary(self._lang, results, mode=self._active_mode))

    def _set_grade_label_style(self, lbl: QLabel, obj_name: str) -> None:
        lbl.setObjectName(obj_name)
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)

    def _clear_detail_panel(self) -> None:
        is_general = self._active_mode == "general"
        lang = self._lang
        self.detail_title.setText(tr(lang, "waiting_title"))
        self.detail_meta.setText(tr(lang, "waiting_meta"))
        self.error_banner.setVisible(False)
        self.lbl_pred_zh.setText("—")
        self.lbl_grade_pill.setVisible(not is_general)
        self.lbl_grade_pill.setText(tr(lang, "pending_grade"))
        self._set_grade_label_style(self.lbl_grade_pill, "GradeOk")
        self.lbl_top1_score.setText(f"{tr(lang, 'score_prefix')}—")
        self.lbl_margin.setText(f"{tr(lang, 'margin_prefix')}—")
        self.lbl_second.setText(f"{tr(lang, 'second_prefix')}—")
        self.score_bars.set_scores(None, mode=self._active_mode, lang=lang)
        self.lbl_badge.setVisible(not is_general)
        self._set_grade_label_style(self.lbl_badge, "BadgeOk")
        self.lbl_badge.setText(tr(lang, "pending_badge"))
        self.lbl_coverage.setText(f"{tr(lang, 'coverage_prefix')}—")
        self.lbl_distinction.setText(
            f"{tr(lang, 'range_prefix')}—" if is_general else f"{tr(lang, 'distinction_prefix')}—"
        )
        self.lbl_reasons.setText(tr(lang, "general_note") if is_general else "")
        self.lbl_adv_metrics.setText(tr(lang, "adv_metrics_empty"))
        self.plot_full.set_empty_message(tr(lang, "plot_empty_full"))
        self.plot_111.set_empty_message(tr(lang, "plot_empty_zoom"))
        self.plot_200.set_empty_message(tr(lang, "plot_empty_zoom"))
        if is_general:
            self.lbl_111_title.setText(tr(lang, "zoom_idle_p1_title"))
            self.lbl_200_title.setText(tr(lang, "zoom_idle_p2_title"))
            self.lbl_111_cap.setText(tr(lang, "zoom_cap_general_p1_idle"))
            self.lbl_200_cap.setText(tr(lang, "zoom_cap_general_p2_idle"))
        else:
            w111 = (self.spin_111_lo.value(), self.spin_111_hi.value())
            w200 = (self.spin_200_lo.value(), self.spin_200_hi.value())
            self.lbl_111_title.setText(
                tr(lang, "zoom_title_fmt", label=tr(lang, "zoom_band_111"), lo=w111[0], hi=w111[1])
            )
            self.lbl_200_title.setText(
                tr(lang, "zoom_title_fmt", label=tr(lang, "zoom_band_200"), lo=w200[0], hi=w200[1])
            )
            self.lbl_111_cap.setText(tr(lang, "zoom_cap_111_ref"))
            self.lbl_200_cap.setText(tr(lang, "zoom_cap_200_ref"))

    def _refresh_current_detail(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._displayed_records):
            return
        rec = self._displayed_records[row]
        r = rec.result
        lang = self._lang
        self.detail_title.setText(r.sample)

        if r.status != "OK" or rec.two_theta is None or rec.intensity is None:
            self.detail_meta.setText(tr(lang, "detail_meta_err", filename=r.filename))
            self.error_banner.setText(tr(lang, "error_banner_fmt", error=r.error))
            self.error_banner.setVisible(True)
            self.lbl_pred_zh.setText("—")
            self.lbl_top1_score.setText(f"{tr(lang, 'score_prefix')}—")
            self.lbl_margin.setText(f"{tr(lang, 'margin_prefix')}—")
            self.lbl_second.setText(f"{tr(lang, 'second_prefix')}—")
            self.lbl_grade_pill.setVisible(r.mode != "general")
            self.lbl_grade_pill.setText(tr(lang, "grade_fail"))
            self._set_grade_label_style(self.lbl_grade_pill, "GradeAlert")
            self.lbl_badge.setVisible(r.mode != "general")
            self._set_grade_label_style(self.lbl_badge, "BadgeAlert")
            self.lbl_badge.setText(tr(lang, "grade_fail"))
            self.lbl_coverage.setText(f"{tr(lang, 'coverage_prefix')}—")
            self.lbl_distinction.setText(
                f"{tr(lang, 'range_prefix')}—" if r.mode == "general" else f"{tr(lang, 'distinction_prefix')}—"
            )
            self.lbl_reasons.setText("")
            self.score_bars.set_scores(None, mode=self._active_mode, lang=lang)
            self.lbl_adv_metrics.setText(tr(lang, "adv_metrics_err"))
            self.plot_full.set_empty_message(tr(lang, "plot_empty_error"))
            self.plot_111.set_empty_message(tr(lang, "plot_empty_unavail"))
            self.plot_200.set_empty_message(tr(lang, "plot_empty_unavail"))
            return

        self.error_banner.setVisible(False)
        t = rec.two_theta
        v = rec.intensity
        cov = float(r.coverage or 0.0)
        mode_tag = tr(lang, "mode_tag_general" if r.mode == "general" else "mode_tag_piezo")
        self.detail_meta.setText(
            tr(
                lang,
                "detail_meta_ok",
                mode_tag=mode_tag,
                fmt=r.format_name,
                lo=float(t[0]),
                hi=float(t[-1]),
                pts=len(t),
                cov=cov,
            )
        )

        # Card 1: Primary Symmetry & Match Scores
        self.lbl_pred_zh.setText(class_label(lang, r.prediction, short=False))
        self.lbl_top1_score.setText(f"{tr(lang, 'score_prefix')}{(r.relative_score or 0.0):.1%}")
        self.lbl_margin.setText(f"{tr(lang, 'margin_prefix')}{(r.margin or 0.0):+.1%}")
        sec_name = class_label(lang, r.second_choice, short=False)
        sec_pct = (r.scores or {}).get(r.second_choice, 0.0)
        self.lbl_second.setText(f"{tr(lang, 'second_prefix')}{sec_name} ({sec_pct:.1%})")
        self.score_bars.set_scores(r.scores, top_en=r.prediction, mode=r.mode, lang=lang)

        if r.mode == "general" or not r.alert_enabled:
            self.lbl_grade_pill.setVisible(False)
            self.lbl_badge.setVisible(False)
            self.lbl_coverage.setText(f"{tr(lang, 'coverage_prefix')}{cov:.1%}")
            self.lbl_distinction.setText(
                f"{tr(lang, 'range_prefix')}{t[0]:.2f}°–{t[-1]:.2f}° ({len(t)} {tr(lang, 'points_unit')})"
            )
            self.lbl_reasons.setText(tr(lang, "general_note"))
        else:
            grade_txt = grade_label(lang, r)
            self.lbl_grade_pill.setVisible(True)
            self.lbl_grade_pill.setText(grade_txt)
            if r.review_level == "review":
                self._set_grade_label_style(self.lbl_grade_pill, "GradeAlert")
            elif r.review_level == "caution" or r.reference_grade == "中等一致":
                self._set_grade_label_style(self.lbl_grade_pill, "GradeCaution")
            else:
                self._set_grade_label_style(self.lbl_grade_pill, "GradeOk")

            badge_obj = (
                "BadgeAlert"
                if r.review_level == "review"
                else ("BadgeCaution" if (r.review_level == "caution" or r.reference_grade == "中等一致") else "BadgeOk")
            )
            self.lbl_badge.setVisible(True)
            self._set_grade_label_style(self.lbl_badge, badge_obj)
            short_txt = short_hint_label(lang, r)
            summary_line = f"{grade_txt} · {short_txt}" if short_txt else grade_txt
            self.lbl_badge.setText(summary_line)

            self.lbl_coverage.setText(f"{tr(lang, 'coverage_prefix')}{cov:.1%}")
            margin_val = float(r.margin or 0.0)
            dist_key = "dist_clear" if margin_val >= 0.45 else ("dist_mod" if margin_val >= 0.20 else "dist_close")
            self.lbl_distinction.setText(f"{tr(lang, 'distinction_prefix')}{tr(lang, dist_key)}")

            min_cov = self.predictor.min_coverage if self.predictor is not None else DEFAULT_MIN_COVERAGE
            reason_lines = build_profile_reasons(lang, r, min_coverage=min_cov)
            confirmed_cuka = self.cb_confirm_cuka.isChecked()
            cache_key = (r.sample, confirmed_cuka, r.mode)
            ev = self._v12_evidence_cache.get(cache_key)
            if ev is None:
                ev = build_v12_evidence_record(
                    r, t, v, confirmed_cu_ka=confirmed_cuka, material_scope="abo3", run_lbpf=True
                )
                self._v12_evidence_cache[cache_key] = ev
            gr = ev["domain_guardrail"]
            if not gr["ai_inference_allowed"]:
                if lang == "en":
                    self.error_banner.setText("Applicability guardrail blocked: " + ", ".join(gr["blockers"]))
                    self.lbl_pred_zh.setText("Blocked (Cu K-alpha unconfirmed)")
                else:
                    self.error_banner.setText("适用域护栏已拦截：" + " ".join(gr["reasons_zh"]))
                    self.lbl_pred_zh.setText("已拦截（未确认 Cu Kα）")
                self.error_banner.setVisible(True)
            pc = ev.get("pseudocubic_200_profile", {})
            if pc.get("available"):
                if lang == "en":
                    asym_s = f" | L/R area={pc['left_right_area_ratio']}" if pc.get("left_right_area_ratio") is not None else ""
                    reason_lines.append(
                        f"{{200}}_pc profile: FWHM={pc['envelope_fwhm_deg']:.3f} deg, subpeaks={pc['n_subpeaks']}, split={pc['splitting_deg']:.3f} deg{asym_s}"
                    )
                else:
                    asym_s = f" | 左右面积比 {pc['left_right_area_ratio']}" if pc.get("left_right_area_ratio") is not None else ""
                    reason_lines.append(
                        f"{{200}}_pc 物理峰形：FWHM={pc['envelope_fwhm_deg']:.3f}°，子峰数={pc['n_subpeaks']}，劈裂={pc['splitting_deg']:.3f}°{asym_s}"
                    )
            lbpf = ev.get("conditional_physics_fit", {})
            if lbpf.get("available"):
                if lang == "en":
                    reason_lines.append(
                        f"Conditional LBPF (non-Rietveld): a={lbpf['a_angstrom']:.4f} A, c={lbpf['c_angstrom']:.4f} A, c/a={lbpf['c_over_a']:.4f}, R_prof={lbpf['r_prof']:.3f}"
                    )
                else:
                    reason_lines.append(
                        f"条件相对晶格 LBPF（非 Rietveld）：a={lbpf['a_angstrom']:.4f} Å，c={lbpf['c_angstrom']:.4f} Å，c/a={lbpf['c_over_a']:.4f}，R_prof={lbpf['r_prof']:.3f}"
                    )
            if reason_lines:
                self.lbl_reasons.setText("• " + "\n• ".join(reason_lines))
            else:
                self.lbl_reasons.setText(tr(lang, "piezo_normal_note"))

            sh_adv = (
                tr(lang, "adv_sh_fmt", s=r.sidehead_score, sth=r.sidehead_threshold)
                if r.sidehead_available and r.sidehead_score is not None
                else tr(lang, "adv_sh_unavail")
            )
            self.lbl_adv_metrics.setText(
                tr(
                    lang,
                    "adv_metrics_ok",
                    h=(r.entropy or 0.0),
                    eth=r.entropy_threshold,
                    sh=sh_adv,
                    trig=trigger_label(lang, r.trigger_source),
                )
            )

        # Adaptive zoom windows (general mode snaps to top-2 peaks; both modes pan across full t range)
        if r.mode == "general":
            if self._custom_zoom_sample != r.sample and self._last_general_sample != r.sample:
                peaks = find_top_diffraction_peaks(
                    t, v, n_peaks=2, min_separation_deg=2.5, half_width_deg=2.0
                )
                if len(peaks) >= 2:
                    w1, w2 = peaks[0][2], peaks[1][2]
                elif len(peaks) == 1:
                    w1 = peaks[0][2]
                    t_mid = 0.5 * (float(t[0]) + float(t[-1]))
                    w2 = (round(max(float(t[0]), t_mid - 2.0), 1), round(min(float(t[-1]), t_mid + 2.0), 1))
                else:
                    w1, w2 = DEFAULT_WINDOW_111, DEFAULT_WINDOW_200
                self._set_zoom_spin_values(w1, w2)
                self._last_general_sample = r.sample

        b1_lbl, b2_lbl, w1, w2 = self._current_zoom_labels_and_ranges()
        pan_bounds = (float(t[0]), float(t[-1]))

        self.plot_full.set_spectrum(
            t,
            v,
            pan_bounds=pan_bounds,
            bands=[
                (w1[0], w1[1], b1_lbl, "#2A9D8F"),
                (w2[0], w2[1], b2_lbl, "#E76F51"),
            ],
        )
        self.plot_111.set_spectrum(t, v, x_range=w1, pan_bounds=pan_bounds)
        self.plot_200.set_spectrum(t, v, x_range=w2, pan_bounds=pan_bounds)
        self._refresh_zoom_captions()

    def _export_dialog(self, fmt: str) -> None:
        if not self._displayed_records:
            QMessageBox.information(
                self,
                tr(self._lang, "dlg_no_export_title"),
                tr(self._lang, "dlg_no_export_body"),
            )
            return
        ext_map = {
            "xlsx": (tr(self._lang, "export_xlsx_title"), "piezoai_summary.xlsx", "Excel (*.xlsx)"),
            "csv": (tr(self._lang, "export_csv_title"), "piezoai_summary.csv", "CSV (*.csv)"),
            "json": (tr(self._lang, "export_json_title"), "piezoai_report.json", "JSON (*.json)"),
        }
        title, default_name, filt = ext_map[fmt]
        out_path, _ = QFileDialog.getSaveFileName(self, title, default_name, filt)
        if not out_path:
            return
        results = [rec.result for rec in self._displayed_records]
        kwargs = {f"{fmt}_path": Path(out_path), "predictor": self.predictor}
        save_predictions(results, **kwargs)
        self.statusBar().showMessage(tr(self._lang, "status_exported", path=out_path))

    def _export_v12_evidence_dialog(self) -> None:
        if not self._displayed_records:
            QMessageBox.information(
                self,
                tr(self._lang, "dlg_no_export_title"),
                tr(self._lang, "dlg_no_export_body"),
            )
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self, "导出 PiezoAI v1.2.0 统一证据 JSON", "piezoai_v120_evidence.json", "JSON (*.json)"
        )
        if not out_path:
            return
        confirmed_cuka = self.cb_confirm_cuka.isChecked()
        ev_records = [
            build_v12_evidence_record(
                rec.result,
                rec.two_theta,
                rec.intensity,
                confirmed_cu_ka=confirmed_cuka,
                material_scope=("abo3" if rec.result.mode == "piezo" else "non_perovskite"),
                run_lbpf=(rec.result.mode == "piezo"),
            )
            for rec in self._displayed_records
        ]
        save_v12_evidence_json(ev_records, Path(out_path))
        self.statusBar().showMessage(tr(self._lang, "status_exported", path=out_path))

    def _show_v12_boundaries_dialog(self) -> None:
        msg = (
            f"PiezoAI v{PIEZOAI_V12_VERSION}（基于冻结 v1.1.0 权重与评估协议）\n\n"
            "1. 适用范围：仅限 Cu Kα（1.5406 Å，10°–80°）ABO₃ 钙钛矿陶瓷 5 晶系初筛。\n"
            "2. 概率与杂相边界：输出为相对类别分而非校准概率；低熵不排除两相共存或杂相；单斜实测正样本尚未验证。\n"
            "3. 物理附加项边界：{200}_pc FWHM/劈裂与条件 LBPF（a, c, c/a）为纯 CPU 确定性相对几何参考，不构成 Rietveld/Le Bail 精修或绝对晶格标定。\n\n"
            f"{SCIENTIFIC_BOUNDARY_NOTE}"
        )
        QMessageBox.information(self, "PiezoAI v1.2.0 能力边界与科学声明", msg)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PiezoAI v1.1.0 native Qt6 desktop client.")
    parser.add_argument("inputs", nargs="*", help="Optional files or folders to load on startup.")
    parser.add_argument("--model-dir", type=Path, default=None, help="Optional models directory.")
    parser.add_argument("--backend", choices=("auto", "onnx", "pytorch"), default="auto")
    parser.add_argument("--mode", choices=("piezo", "general"), default="piezo")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    parser.add_argument("--smoke-test", action="store_true", help="Run headless UI smoke verification and exit.")
    args = parser.parse_args(argv)

    _set_windows_app_user_model_id()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    if isinstance(app, QApplication):
        apply_light_theme(app)
        app_icon = build_app_icon()
        if not app_icon.isNull():
            app.setWindowIcon(app_icon)

    if args.smoke_test:
        win = PiezoAIMainWindow(
            model_dir=args.model_dir,
            backend=args.backend,
            mode=args.mode,
            lang=args.lang,
            sync_init=True,
        )
        t = MODEL_GRID.copy()
        v = (
            100.0
            + 1500.0 * np.exp(-0.5 * ((t - 31.5) / 0.14) ** 2)
            + 1200.0 * np.exp(-0.5 * ((t - 45.2) / 0.14) ** 2)
        )
        raw = "\n".join(f"{a:.4f} {b:.2f}" for a, b in zip(t, v)).encode("utf-8")
        win.load_bytes_items([(raw, "smoke.xy", "smoke.xy")])
        win.spin_entropy.setValue(0.950)
        win.resize(1240, 780)
        win.show()
        app.processEvents()
        win.repaint()
        assert len(win._displayed_records) == 1
        assert win._displayed_records[0].result.status == "OK"
        piezo_pred = win._displayed_records[0].result.prediction

        win.set_language("en")
        app.processEvents()
        assert win.ey1.text() == "Primary Symmetry"
        assert win.ey2.text() == "Profile Check"
        win.set_language("zh")
        app.processEvents()
        assert win.ey1.text() == "主晶系判定"

        general_pred = None
        if win.predictor and win.predictor.general7_loaded:
            win.set_mode("general")
            app.processEvents()
            win.repaint()
            assert win._displayed_records[0].result.mode == "general"
            assert win._displayed_records[0].result.alert_enabled is False
            assert len(win._displayed_records[0].result.scores or {}) == 7
            general_pred = win._displayed_records[0].result.prediction

        print(
            json.dumps(
                {
                    "gui_smoke": "PASS",
                    "icon_loaded": not win.windowIcon().isNull(),
                    "bilingual_smoke": "PASS",
                    "backend": win.predictor.backend if win.predictor else None,
                    "sidehead_loaded": win.predictor.sidehead_loaded if win.predictor else False,
                    "general7_loaded": win.predictor.general7_loaded if win.predictor else False,
                    "piezo_prediction": piezo_pred,
                    "general_prediction": general_pred,
                    "export_columns": len(EXPORT_COLUMNS),
                },
                indent=2,
            )
        )
        QTimer.singleShot(0, win.close)
        app.processEvents()
        win.close()
        return 0

    win = PiezoAIMainWindow(
        model_dir=args.model_dir,
        backend=args.backend,
        mode=args.mode,
        lang=args.lang,
        initial_inputs=args.inputs,
        sync_init=False,
    )
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
