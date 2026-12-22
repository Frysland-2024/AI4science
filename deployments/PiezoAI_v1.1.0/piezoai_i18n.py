"""Lightweight zh/en UI localization dictionary and formatters for PiezoAI v1.1.0.

Pure Python dictionaries with zero Qt .ts/.qm compilation dependencies.
Export schemas (CSV/XLSX/JSON) and inference/alert logic are never altered here.
"""
from __future__ import annotations

from typing import Any

SUPPORTED_LANGUAGES: tuple[str, ...] = ("zh", "en")

CLASS_NAMES: dict[str, dict[str, str]] = {
    "zh": {
        "triclinic": "三斜 (Triclinic)",
        "monoclinic": "单斜 (Monoclinic)",
        "orthorhombic": "正交 (Orthorhombic)",
        "tetragonal": "四方 (Tetragonal)",
        "trigonal": "三方 (Trigonal)",
        "hexagonal": "六方 (Hexagonal)",
        "cubic": "立方 (Cubic)",
    },
    "en": {
        "triclinic": "Triclinic",
        "monoclinic": "Monoclinic",
        "orthorhombic": "Orthorhombic",
        "tetragonal": "Tetragonal",
        "trigonal": "Trigonal",
        "hexagonal": "Hexagonal",
        "cubic": "Cubic",
    },
}

CLASS_NAMES_SHORT: dict[str, dict[str, str]] = {
    "zh": {
        "triclinic": "三斜",
        "monoclinic": "单斜",
        "orthorhombic": "正交",
        "tetragonal": "四方",
        "trigonal": "三方",
        "hexagonal": "六方",
        "cubic": "立方",
    },
    "en": {
        "triclinic": "Triclinic",
        "monoclinic": "Monoclinic",
        "orthorhombic": "Orthorhombic",
        "tetragonal": "Tetragonal",
        "trigonal": "Trigonal",
        "hexagonal": "Hexagonal",
        "cubic": "Cubic",
    },
}

TEXTS: dict[str, dict[str, str]] = {
    "zh": {
        "window_title": "PiezoAI v1.1.0 | ABO₃ 钙钛矿五晶系 XRD 识别与谱形核查",
        "subtitle": "ABO₃ 钙钛矿五晶系 XRD 识别与谱形核查",
        "mode_piezo": "压电陶瓷 (5 晶系)",
        "mode_piezo_tip": "ABO₃ 钙钛矿专精：单斜/正交/四方/三方/立方五晶系识别与熵复核",
        "mode_general": "通用无机晶体 (7 晶系)",
        "mode_general_tip": "通用无机 7 晶系相对匹配分初筛（不启用压电告警规则）",
        "mode_general_missing_tip": "当前 v1.1.0 专精版聚焦 ABO₃ 五晶系识别（未随附通用 7 晶系头）",
        "lang_btn": "EN",
        "lang_btn_tip": "Switch UI language to English",
        "recursive": "递归子目录",
        "add_files": "添加文件",
        "add_dir": "导入文件夹",
        "clear": "清空",
        "export_xlsx": "导出 Excel",
        "export_xlsx_tip": "导出汇总表为 Excel (.xlsx)",
        "export_csv": "导出 CSV",
        "export_csv_tip": "导出汇总表为 CSV (.csv)",
        "export_json": "导出 JSON",
        "export_json_tip": "导出完整识别报告为 JSON (.json)",
        "drop_title": "拖入 XRD 文件或文件夹到窗口任意位置",
        "drop_sub": "支持 .rasx / .raw (Rigaku FI & Bruker RAW1.01) / .ras / .csv / .txt / .xy / .xye / .dat",
        "col_grade": "参考等级",
        "col_sample": "样品名称",
        "col_sym": "主晶系",
        "col_score": "匹配度",
        "col_margin": "差值",
        "col_hint": "物相提示",
        "adv_collapsed": "▶ 高级参数与指标",
        "adv_expanded": "▼ 高级参数与指标",
        "adv_metrics_empty": "输出熵 H：— ｜ 杂相侧头分 S：— ｜ 触发通道：—",
        "entropy_th": "输出熵阈值 H",
        "sidehead_th": "杂相侧头阈值 S",
        "sidehead_disabled_general_tip": "通用 7 晶系模式不启用压电告警规则",
        "sidehead_active_tip": "调整 20°–80° 局部附加弱杂峰检测阈值",
        "sidehead_entropy_tip": "当前模型使用输出熵进行复核提示",
        "sidehead_fallback_tip": "未加载压电侧头权重，已回退纯输出熵兜底",
        "reset_thresholds": "恢复默认",
        "waiting_title": "等待加载衍射谱图",
        "waiting_meta": "点击上方“添加文件 / 导入文件夹”，或直接将 XRD 文件拖入窗口。",
        "card_primary": "主晶系判定",
        "card_profile_piezo": "谱形复核",
        "card_profile_general": "谱图概览",
        "pending_grade": "待分析",
        "pending_badge": "等待加载谱图",
        "score_prefix": "相对匹配分：",
        "margin_prefix": "领先次选：",
        "second_prefix": "次选晶系：",
        "disclaimer": "未校准相对匹配分，非严格概率。",
        "coverage_prefix": "扫描覆盖率：",
        "distinction_prefix": "主次晶系区分度：",
        "range_prefix": "2θ 范围：",
        "general_note": "通用模式仅作相对匹配分初筛，不启用压电告警规则。",
        "piezo_normal_note": "未见明显相竞争或杂峰，建议结合 PDF 卡片确认。",
        "full_plot_title": "全谱衍射图",
        "plot_tooltip": "滚轮缩放 · 左键拖拽平移 · 双击重置视图",
        "reset_view": "重置视图",
        "zoom_111_ctrl": "{111} 窗 (°)",
        "zoom_200_ctrl": "{200} 窗 (°)",
        "zoom_p1_ctrl": "主峰 1 窗 (°)",
        "zoom_p2_ctrl": "主峰 2 窗 (°)",
        "btn_reset_piezo_zoom": "恢复 {111}/{200}",
        "btn_auto_general_zoom": "自动定位最强双峰",
        "zoom_band_111": "{111}",
        "zoom_band_200": "{200}",
        "zoom_band_p1": "主峰 1",
        "zoom_band_p2": "主峰 2",
        "zoom_title_fmt": "{label} 局部放大窗（{lo:.2f}°–{hi:.2f}°）",
        "zoom_idle_p1_title": "主峰 1 局部放大窗",
        "zoom_idle_p2_title": "主峰 2 局部放大窗",
        "zoom_cap_111_ref": "参考：三方/菱方相常在 {111} 出现劈裂，四方相多呈单峰。",
        "zoom_cap_200_ref": "参考：四方相常现 (002)/(200) 劈裂，立方/准立方接近单峰或弱肩峰。",
        "zoom_cap_general_p1_idle": "加载谱图后将自动定位最强第一主峰（±2.0°），支持直接拖拽平移。",
        "zoom_cap_general_p2_idle": "加载谱图后将自动定位最强第二主峰（±2.0°），支持直接拖拽平移。",
        "zoom_cap_empty": "当前区间无显著衍射峰，可拖拽画布或调整上方区间。",
        "zoom_cap_general_peaks": "检出峰位：{peaks}{d_txt}",
        "zoom_cap_general_d": "（主峰 d ≈ {d:.3f} Å，Cu Kα₁）",
        "zoom_cap_piezo_peaks": "检出峰位：{peaks}｜{ref}",
        "detail_meta_ok": "模式：{mode_tag} · 格式：{fmt} · 扫描范围：{lo:.2f}°–{hi:.2f}°（{pts} 点）· 10–80° 覆盖率：{cov:.1%}",
        "detail_meta_err": "文件：{filename} · 状态：读取/预处理失败",
        "error_banner_fmt": "处理失败：{error}",
        "adv_metrics_ok": "输出熵 H = {h:.3f}（阈值 {eth:.3f}）｜ 杂相侧头分 S = {sh} ｜ 触发：{trig}",
        "adv_metrics_err": "输出熵 H：— ｜ 杂相侧头分 S：— ｜ 触发：读取失败",
        "adv_sh_fmt": "{s:+.3f}（阈值 {sth:+.3f}）",
        "plot_empty_full": "拖入 XRD 谱图后显示全谱",
        "plot_empty_zoom": "等待谱图",
        "plot_empty_invalid": "当前区间无有效数据点",
        "plot_empty_nodata": "当前视图范围无数据",
        "plot_empty_error": "无法绘制（读取或覆盖范围校验失败）",
        "plot_empty_unavail": "不可用",
        "hover_int_label": "强度",
        "grade_high": "高一致",
        "grade_mod": "中等一致",
        "grade_rev": "需人工复核",
        "grade_fail": "读取失败",
        "grade_fail_short": "失败",
        "status_init": "正在加载并校验本地 ONNX 模型包…",
        "status_ready": "模型校验通过，就绪（支持直接拖入文件或文件夹，顶部可切换压电/通用模式）。",
        "status_ready_fallback": "模型校验通过，使用输出熵进行复核提示。",
        "status_cleared": "已清空列表。",
        "status_model_fail": "模型加载失败：{msg}",
        "dlg_model_fail_title": "PiezoAI 模型校验失败",
        "dlg_missing_g7_title": "缺少通用 7 晶系模型",
        "dlg_missing_g7_body": "当前模型包未包含 gen4_general7_head.onnx，请先运行 export_onnx.py 导出后再切换通用模式。",
        "dlg_choose_files": "选择 XRD 衍射文件",
        "dlg_choose_folder": "选择包含 XRD 文件的文件夹",
        "dlg_path_err_title": "路径读取失败",
        "dlg_no_files_title": "未发现支持文件",
        "dlg_no_files_body": "所选路径下未找到支持的 XRD 文件格式。",
        "dlg_no_export_title": "暂无结果",
        "dlg_no_export_body": "请先导入并识别至少一条谱图。",
        "export_xlsx_title": "导出 Excel 汇总",
        "export_csv_title": "导出 CSV 汇总",
        "export_json_title": "导出 JSON 报告",
        "status_inferring": "正在推理 {n} 个文件…",
        "status_batch_done": "完成本批 {n} 条谱图识别。",
        "status_batch_fail": "批量推理失败：{msg}",
        "dlg_infer_fail_title": "推理失败",
        "status_exported": "已导出：{path}",
        "status_mode_switched": "已切换至「{mode_label}」并重新计算 {n} 条谱图。",
        "status_lang_switched": "界面已切换为中文。",
        "dist_clear": "清晰",
        "dist_mod": "中等",
        "dist_close": "接近",
        "mode_tag_piezo": "压电陶瓷 5 晶系",
        "mode_tag_general": "通用无机 7 晶系",
        "points_unit": "点",
        "adv_sh_unavail": "未启用/覆盖不足",
    },
    "en": {
        "window_title": "PiezoAI v1.1.0 | ABO3 5-System XRD Screening & Profile Inspection",
        "subtitle": "ABO3 5-System XRD Screening & Profile Inspection",
        "mode_piezo": "Piezoceramics (5-System)",
        "mode_piezo_tip": "ABO3 perovskite 5-system screening (M/O/T/R/C) with calibrated entropy review",
        "mode_general": "General Inorganic (7-System)",
        "mode_general_tip": "General 7-crystal-system relative score screening (piezo alert rules disabled)",
        "mode_general_missing_tip": "v1.1.0 specializes in ABO3 5-system recognition (General 7-system head not bundled)",
        "lang_btn": "中文",
        "lang_btn_tip": "切换为中文界面",
        "recursive": "Recursive",
        "add_files": "Add Files",
        "add_dir": "Add Folder",
        "clear": "Clear",
        "export_xlsx": "Excel",
        "export_xlsx_tip": "Export summary table as Excel (.xlsx)",
        "export_csv": "CSV",
        "export_csv_tip": "Export summary table as CSV (.csv)",
        "export_json": "JSON",
        "export_json_tip": "Export full report as JSON (.json)",
        "drop_title": "Drop XRD files or folders anywhere",
        "drop_sub": "Supports .rasx / .raw (Rigaku FI & Bruker RAW1.01) / .ras / .csv / .txt / .xy / .xye / .dat",
        "col_grade": "Grade",
        "col_sample": "Sample",
        "col_sym": "Symmetry",
        "col_score": "Score",
        "col_margin": "Margin",
        "col_hint": "Note",
        "adv_collapsed": "▶ Advanced Metrics",
        "adv_expanded": "▼ Advanced Metrics",
        "adv_metrics_empty": "Entropy H: — | Sidehead S: — | Trigger: —",
        "entropy_th": "Entropy Thresh. H",
        "sidehead_th": "Sidehead Thresh. S",
        "sidehead_disabled_general_tip": "Piezo review rules are disabled in General 7-system mode",
        "sidehead_active_tip": "Threshold for weak extra peaks in 20°–80°",
        "sidehead_entropy_tip": "This model uses entropy for review alerts",
        "sidehead_fallback_tip": "Sidehead weights not loaded. Entropy-only fallback active.",
        "reset_thresholds": "Defaults",
        "waiting_title": "Waiting for XRD Pattern",
        "waiting_meta": "Click Add Files / Add Folder above, or drag XRD files into the window.",
        "card_primary": "Primary Symmetry",
        "card_profile_piezo": "Profile Check",
        "card_profile_general": "Pattern Overview",
        "pending_grade": "Pending",
        "pending_badge": "Waiting for pattern",
        "score_prefix": "Match Score: ",
        "margin_prefix": "Margin: ",
        "second_prefix": "Runner-up: ",
        "disclaimer": "Uncalibrated relative scores (not strict probabilities).",
        "coverage_prefix": "Coverage: ",
        "distinction_prefix": "Separation: ",
        "range_prefix": "2θ Range: ",
        "general_note": "General 7-system screening only; piezo review rules disabled.",
        "piezo_normal_note": "No notable phase competition or extra peaks; confirm against standard PDF cards.",
        "full_plot_title": "Full XRD Pattern",
        "plot_tooltip": "Scroll to zoom · Drag to pan · Double-click to reset",
        "reset_view": "Reset View",
        "zoom_111_ctrl": "{111} (°)",
        "zoom_200_ctrl": "{200} (°)",
        "zoom_p1_ctrl": "Peak 1 (°)",
        "zoom_p2_ctrl": "Peak 2 (°)",
        "btn_reset_piezo_zoom": "Reset {111}/{200}",
        "btn_auto_general_zoom": "Auto Top-2 Peaks",
        "zoom_band_111": "{111}",
        "zoom_band_200": "{200}",
        "zoom_band_p1": "Peak 1",
        "zoom_band_p2": "Peak 2",
        "zoom_title_fmt": "{label} Zoom ({lo:.2f}°–{hi:.2f}°)",
        "zoom_idle_p1_title": "Peak 1 Zoom",
        "zoom_idle_p2_title": "Peak 2 Zoom",
        "zoom_cap_111_ref": "Ref: Rhombohedral/trigonal phases often split at {111}; tetragonal typically stays single.",
        "zoom_cap_200_ref": "Ref: Tetragonal shows (002)/(200) splitting; cubic/pseudocubic stays near-single.",
        "zoom_cap_general_p1_idle": "Auto-centers on the strongest peak (±2.0°) once loaded; drag to pan.",
        "zoom_cap_general_p2_idle": "Auto-centers on the second strongest peak (±2.0°) once loaded; drag to pan.",
        "zoom_cap_empty": "No major peaks in this range; pan the plot or adjust bounds.",
        "zoom_cap_general_peaks": "Peaks: {peaks}{d_txt}",
        "zoom_cap_general_d": " (d ≈ {d:.3f} Å, Cu Kα₁)",
        "zoom_cap_piezo_peaks": "Peaks: {peaks} | {ref}",
        "detail_meta_ok": "Mode: {mode_tag} · Format: {fmt} · Range: {lo:.2f}°–{hi:.2f}° ({pts} pts) · 10–80° Coverage: {cov:.1%}",
        "detail_meta_err": "File: {filename} · Status: Read/Parse Error",
        "error_banner_fmt": "Processing failed: {error}",
        "adv_metrics_ok": "Entropy H = {h:.3f} (thresh {eth:.3f}) | Sidehead S = {sh} | Trigger: {trig}",
        "adv_metrics_err": "Entropy H: — | Sidehead S: — | Trigger: Read Error",
        "adv_sh_fmt": "{s:+.3f} (thresh {sth:+.3f})",
        "plot_empty_full": "Drop an XRD pattern to inspect",
        "plot_empty_zoom": "No pattern",
        "plot_empty_invalid": "Insufficient points in range",
        "plot_empty_nodata": "No data in view range",
        "plot_empty_error": "Plot unavailable (parse or range error)",
        "plot_empty_unavail": "Unavailable",
        "hover_int_label": "Int.",
        "grade_high": "High",
        "grade_mod": "Moderate",
        "grade_rev": "Review",
        "grade_fail": "Read Error",
        "grade_fail_short": "Error",
        "status_init": "Loading and verifying local ONNX bundle…",
        "status_ready": "Models verified and ready (drop files/folders or switch mode at the top).",
        "status_ready_fallback": "Models verified. Entropy-based review is active.",
        "status_cleared": "List cleared.",
        "status_model_fail": "Model load failed: {msg}",
        "dlg_model_fail_title": "PiezoAI Model Verification Failed",
        "dlg_missing_g7_title": "Missing General 7-System Model",
        "dlg_missing_g7_body": "gen4_general7_head.onnx was not found in the model bundle; run export_onnx.py first.",
        "dlg_choose_files": "Select XRD Files",
        "dlg_choose_folder": "Select Folder Containing XRD Files",
        "dlg_path_err_title": "Path Error",
        "dlg_no_files_title": "No Supported Files",
        "dlg_no_files_body": "No supported XRD files found under the selected path.",
        "dlg_no_export_title": "No Results",
        "dlg_no_export_body": "Load and classify at least one pattern before exporting.",
        "export_xlsx_title": "Export Excel Summary",
        "export_csv_title": "Export CSV Summary",
        "export_json_title": "Export JSON Report",
        "status_inferring": "Running inference on {n} file(s)…",
        "status_batch_done": "Classified {n} pattern(s).",
        "status_batch_fail": "Batch inference failed: {msg}",
        "dlg_infer_fail_title": "Inference Failed",
        "status_exported": "Exported: {path}",
        "status_mode_switched": "Switched to {mode_label}; recomputed {n} pattern(s).",
        "status_lang_switched": "UI language switched to English.",
        "dist_clear": "Clear",
        "dist_mod": "Moderate",
        "dist_close": "Close",
        "mode_tag_piezo": "Piezoceramics (5-System)",
        "mode_tag_general": "General Inorganic (7-System)",
        "points_unit": "pts",
        "adv_sh_unavail": "Unavailable / low coverage",
    },
}

_TRIGGER_EN: dict[str, str] = {
    "双通道（相竞争+弱杂峰）": "Dual-channel (Entropy + Sidehead)",
    "输出熵（相竞争/相界过渡）": "Entropy (Phase competition)",
    "20°–80°侧头（局部弱杂峰）": "20°–80° Sidehead (Extra peaks)",
    "准立方/覆盖率提示": "Pseudocubic / Coverage",
    "未触发": "None",
    "读取/预处理失败": "Read/Parse Error",
    "N/A": "N/A",
}

_SHORT_HINT_EN: dict[str, str] = {
    "相竞争 + 疑似附加弱杂峰": "Phase competition + extra peaks",
    "疑似两相共存 / 相界过渡竞争": "Possible phase coexistence (MPB/PPT)",
    "检出疑似附加弱杂峰": "Possible weak impurity peaks",
    "准立方特征，请核对 {200}": "Pseudocubic T/C; inspect {200}",
    "扫描范围偏窄，仅作初筛": "Narrow scan range",
    "未见明显异常": "No anomalies detected",
    "读取/预处理失败": "Read/parse error",
    "N/A": "N/A",
}


def normalize_lang(lang: str) -> str:
    """Validate and normalize UI language code ('zh' or 'en')."""
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language {lang!r}; expected one of {SUPPORTED_LANGUAGES}")
    return lang


def tr(lang: str, key: str, **kwargs: Any) -> str:
    """Lookup localized UI string and optionally format placeholders."""
    loc = TEXTS[normalize_lang(lang)]
    tmpl = loc[key]
    return tmpl.format(**kwargs) if kwargs else tmpl


def class_label(lang: str, cls_name: str, *, short: bool = False) -> str:
    """Return crystal-system display name for the active language."""
    norm_lang = normalize_lang(lang)
    key = cls_name.strip().lower()
    mapping = CLASS_NAMES_SHORT[norm_lang] if short else CLASS_NAMES[norm_lang]
    return mapping.get(key, cls_name)


def grade_label(lang: str, result: Any) -> str:
    """Return localized status badge ('High' / 'Moderate' / 'Review' or Chinese equivalents)."""
    norm_lang = normalize_lang(lang)
    if result.status != "OK":
        return tr(norm_lang, "grade_fail")
    if result.mode == "general" or not result.alert_enabled:
        return "N/A"
    if result.review_level == "review":
        return tr(norm_lang, "grade_rev")
    if result.review_level == "caution" or result.reference_grade == "中等一致":
        return tr(norm_lang, "grade_mod")
    return tr(norm_lang, "grade_high")


def trigger_label(lang: str, trigger_source: str) -> str:
    """Localize trigger source text without altering stored PredictionResult fields."""
    if normalize_lang(lang) == "zh":
        return trigger_source
    return _TRIGGER_EN.get(trigger_source, trigger_source)


def short_hint_label(lang: str, result: Any) -> str:
    """Localize short table/badge hint without altering PredictionResult."""
    norm_lang = normalize_lang(lang)
    if result.status != "OK":
        return "N/A" if result.mode == "general" else tr(norm_lang, "grade_fail")
    if result.mode == "general" or not result.alert_enabled:
        return "N/A"
    raw = result.short_hint or result.review_badge
    if norm_lang == "zh":
        return raw
    if raw in _SHORT_HINT_EN:
        return _SHORT_HINT_EN[raw]
    if raw.startswith("与次选"):
        sec = class_label("en", result.second_choice, short=True)
        return f"Close to {sec}"
    return raw


def build_profile_reasons(lang: str, result: Any, *, min_coverage: float) -> list[str]:
    """Build concise, non-boilerplate profile check bullets from frozen PredictionResult fields."""
    norm_lang = normalize_lang(lang)
    lines: list[str] = []
    if result.entropy_flagged and result.entropy is not None and result.entropy_threshold is not None:
        if norm_lang == "zh":
            lines.append(
                f"输出熵偏高（H={result.entropy:.3f} > {result.entropy_threshold:.3f}），疑似相界共存（MPB/PPT）或五晶系外结构。"
            )
        else:
            lines.append(
                f"High entropy (H={result.entropy:.3f} > {result.entropy_threshold:.3f}); possible phase coexistence (MPB/PPT) or out-of-scope symmetry."
            )
    if (
        result.sidehead_flagged
        and result.sidehead_score is not None
        and result.sidehead_threshold is not None
    ):
        if norm_lang == "zh":
            lines.append(
                f"杂相侧头触发（S={result.sidehead_score:+.3f} > {result.sidehead_threshold:+.3f}），主峰外存在疑似弱杂峰。"
            )
        else:
            lines.append(
                f"Sidehead triggered (S={result.sidehead_score:+.3f} > {result.sidehead_threshold:+.3f}); possible weak impurity peaks."
            )
    pair = {result.prediction.lower(), result.second_choice.lower()}
    if pair == {"tetragonal", "cubic"} and (result.entropy_flagged or (result.margin or 0.0) < 0.45):
        if norm_lang == "zh":
            lines.append("四方/立方接近（准立方特征），请重点核对 {200} 峰是否劈裂。")
        else:
            lines.append("Pseudocubic T/C proximity; inspect {200} reflection for peak splitting.")
    cov = float(result.coverage or 0.0)
    if cov < float(min_coverage):
        if norm_lang == "zh":
            lines.append(f"10°–80° 覆盖率偏低（{cov:.1%}），结果仅作初筛参考。")
        else:
            lines.append(f"Low 10°–80° coverage ({cov:.1%}); screening reference only.")
    if (
        not lines
        and not result.entropy_flagged
        and not result.sidehead_flagged
        and ((result.relative_score or 0.0) < 0.75 or (result.margin or 0.0) < 0.35)
    ):
        sec_zh = class_label("zh", result.second_choice, short=True)
        if norm_lang == "zh":
            lines.append(f"与次选（{sec_zh}）接近，建议核对 {{111}}/{{200}} 峰形。")
        else:
            lines.append(f"Moderate lead over {result.second_choice}; inspect {{111}}/{{200}} profiles.")
    return lines


def format_kpi_summary(lang: str, results: list[Any], *, mode: str) -> str:
    """Format left-pane summary statistics line."""
    norm_lang = normalize_lang(lang)
    total = len(results)
    ok_list = [r for r in results if r.status == "OK"]
    err_cnt = total - len(ok_list)
    if mode == "general":
        if norm_lang == "zh":
            return f"总数 {total} · 成功 {len(ok_list)} · 失败 {err_cnt}"
        return f"Total {total} · OK {len(ok_list)} · Failed {err_cnt}"
    n_norm = sum(1 for r in ok_list if r.review_level == "normal")
    n_rev = sum(1 for r in ok_list if r.review_level in ("review", "caution"))
    if norm_lang == "zh":
        return f"总数 {total} · 成功 {len(ok_list)} · 高/中一致 {n_norm} · 建议复核 {n_rev} · 失败 {err_cnt}"
    return f"Total {total} · OK {len(ok_list)} · Pass {n_norm} · Review {n_rev} · Failed {err_cnt}"
