import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
for _p in (str(D), str(ROOT / "xrd_robustness" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from piezoai_utils import (
    CLASS_LABELS_ZH,
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_SIDEHEAD_THRESHOLD,
    DEFAULT_WINDOW_111,
    DEFAULT_WINDOW_200,
    SIDEHEAD_V4_FILENAME,
    SIDEHEAD_V4_SHA256,
    SIDEHEAD_WINDOW_DEG,
    SUPPORTED_EXTENSIONS,
    build_summary_csv_bytes,
    build_summary_xlsx_bytes,
    evaluate_review_hint,
    parse_spectrum_bytes,
    slice_zoom_window,
    try_load_plan_d_sidehead,
)
from xrd_robustness.gen4.model import Gen4ModelConfig, Gen4MultiTaskModel
from xrd_robustness.gen4.piezo_four_class_head import (
    CLASSES,
    PiezoLinearHead4 as PiezoLinearHead,
    verify_sha256,
)
from xrd_robustness.gen4.post_freeze_scoring import _to_gen3_aligned

GRID = 10.0 + 0.02 * np.arange(3501)
NAMES_EN = [c.title() for c in CLASSES]
NAMES_ZH = [CLASS_LABELS_ZH[c] for c in CLASSES]
CFG = json.loads((D / "deployment.json").read_text(encoding="utf-8"))
ENTROPY_DEFAULT = float(CFG.get("entropy_default_threshold", DEFAULT_ENTROPY_THRESHOLD))
SIDEHEAD_FILENAME = str(CFG.get("optional_sidehead_path", SIDEHEAD_V4_FILENAME))
SIDEHEAD_SHA256 = str(CFG.get("optional_sidehead_sha256", SIDEHEAD_V4_SHA256))
SIDEHEAD_DEFAULT = float(
    CFG.get("optional_sidehead_default_threshold", DEFAULT_SIDEHEAD_THRESHOLD)
)

EXPORT_COLUMNS = [
    "样品名称",
    "状态",
    "预测晶系",
    "预测晶系(EN)",
    "次选晶系",
    "最高相对分(%)",
    "差值Margin(%)",
    "输出熵H",
    "杂相侧头分S",
    "触发来源",
    "复核提示",
    "窗口覆盖率(%)",
    "正交(%)",
    "四方(%)",
    "三方(%)",
    "立方(%)",
    "扫描范围(2θ)",
    "解析格式",
    "提示说明",
]

st.set_page_config(page_title="PiezoAI | 实验室 XRD 晶系识别", layout="wide")


@st.cache_resource
def load_model():
    ck = D / CFG["encoder_path"]
    verify_sha256(ck, CFG["encoder_sha256"])
    model = Gen4MultiTaskModel(Gen4ModelConfig(backbone="resnet18_mt"))
    # Only the operator-pinned, local checkpoint is accepted.
    model.load_state_dict(
        torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=True
    )
    model.eval()
    model.requires_grad_(False)
    torch.set_num_threads(4)
    head = PiezoLinearHead(D / CFG["head_path"], CFG["head_sha256"])
    sidehead = try_load_plan_d_sidehead(
        D,
        expected_encoder_sha256=CFG["encoder_sha256"],
        expected_head_sha256=CFG["head_sha256"],
        filename=SIDEHEAD_FILENAME,
        expected_sidehead_sha256=SIDEHEAD_SHA256,
    )
    return model, head, sidehead


def _build_zoom_figure(
    t: np.ndarray,
    v: np.ndarray,
    low: float,
    high: float,
    accent_color: str,
) -> tuple[go.Figure | None, float | None]:
    t_sub, v_sub, pk_x, pk_y = slice_zoom_window(t, v, low, high)
    if len(t_sub) < 2:
        return None, None
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_sub,
            y=v_sub,
            mode="lines",
            line=dict(color=accent_color, width=1.8),
            hovertemplate="2θ %{x:.3f}°<br>强度 %{y:.4g}<extra></extra>",
            name="衍射谱",
        )
    )
    if pk_x is not None and pk_y is not None:
        fig.add_trace(
            go.Scatter(
                x=[pk_x],
                y=[pk_y],
                mode="markers+text",
                marker=dict(color="#c44536", size=7, symbol="triangle-down"),
                text=[f"{pk_x:.2f}°"],
                textposition="top center",
                textfont=dict(size=11, color="#9e2a2b"),
                hovertemplate="局部最高峰 %{x:.3f}°<br>强度 %{y:.4g}<extra></extra>",
                showlegend=False,
            )
        )
    y_min = float(np.min(v_sub))
    y_max = float(np.max(v_sub))
    y_pad = max((y_max - y_min) * 0.14, 1e-6)
    fig.update_layout(
        template="plotly_white",
        height=270,
        margin=dict(l=48, r=14, t=14, b=40),
        xaxis_title="2θ (°)",
        yaxis_title="强度 (a.u.)",
        xaxis=dict(range=[low, high], showgrid=True, gridcolor="#eef2f6"),
        yaxis=dict(
            range=[y_min - y_pad * 0.25, y_max + y_pad],
            showgrid=True,
            gridcolor="#eef2f6",
        ),
        font=dict(color="#42566b"),
        showlegend=False,
        dragmode="zoom",
    )
    return fig, pk_x


def _render_single_detail(
    item: dict,
    win_111: tuple[float, float],
    win_200: tuple[float, float],
    show_single_export: bool,
) -> None:
    label = item["sample"]
    t = item["two_theta"]
    v = item["intensity"]
    q = item["scores"]
    review = item["review"]
    coverage = item["coverage"]
    best = int(np.argmax(q))

    st.subheader(label)
    st.caption(
        f"格式：{item['format_name']} · 扫描范围：{t[0]:.2f}°–{t[-1]:.2f}°（{len(t)} 点）· "
        f"10–80° 模型窗口覆盖率：{coverage:.1%}"
    )

    left, right = st.columns([2.15, 1.0], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**全谱衍射图（Diffraction Pattern）**")
            fig = go.Figure(
                go.Scatter(
                    x=t,
                    y=v,
                    mode="lines",
                    line=dict(color="#2464a2", width=1.5),
                    hovertemplate="2θ %{x:.3f}°<br>强度 %{y:.4g}<extra></extra>",
                )
            )
            fig.add_vrect(
                x0=win_111[0],
                x1=win_111[1],
                fillcolor="rgba(42, 157, 143, 0.11)",
                line_width=0,
                annotation_text="{111}",
                annotation_position="top left",
                annotation_font_size=11,
                annotation_font_color="#1f7a70",
            )
            fig.add_vrect(
                x0=win_200[0],
                x1=win_200[1],
                fillcolor="rgba(231, 111, 81, 0.11)",
                line_width=0,
                annotation_text="{200}",
                annotation_position="top left",
                annotation_font_size=11,
                annotation_font_color="#b84a32",
            )
            fig.update_layout(
                template="plotly_white",
                height=380,
                margin=dict(l=55, r=15, t=14, b=42),
                xaxis_title="2θ (°)",
                yaxis_title="强度 (a.u.)",
                dragmode="zoom",
                font=dict(color="#42566b"),
                xaxis=dict(showgrid=False),
                yaxis=dict(gridcolor="#e8edf3"),
            )
            st.plotly_chart(
                fig,
                width="stretch",
                config={"displaylogo": False, "scrollZoom": True},
            )

        z1, z2 = st.columns(2, gap="medium")
        with z1:
            with st.container(border=True):
                st.markdown(f"**{{111}} 局部放大窗（{win_111[0]:.1f}°–{win_111[1]:.1f}°）**")
                fig_111, pk_111 = _build_zoom_figure(
                    t, v, win_111[0], win_111[1], "#1f7a70"
                )
                if fig_111 is None:
                    st.info(f"当前谱图未覆盖 {win_111[0]:.1f}°–{win_111[1]:.1f}° 区间。")
                else:
                    st.plotly_chart(
                        fig_111,
                        width="stretch",
                        config={"displaylogo": False, "scrollZoom": True},
                    )
                    st.caption(
                        f"窗口主峰：{pk_111:.2f}°｜参考：三方/菱方相常在 {{111}} 出现劈裂，四方相多为单峰。"
                    )
        with z2:
            with st.container(border=True):
                st.markdown(f"**{{200}} 局部放大窗（{win_200[0]:.1f}°–{win_200[1]:.1f}°）**")
                fig_200, pk_200 = _build_zoom_figure(
                    t, v, win_200[0], win_200[1], "#c45d3b"
                )
                if fig_200 is None:
                    st.info(f"当前谱图未覆盖 {win_200[0]:.1f}°–{win_200[1]:.1f}° 区间。")
                else:
                    st.plotly_chart(
                        fig_200,
                        width="stretch",
                        config={"displaylogo": False, "scrollZoom": True},
                    )
                    st.caption(
                        f"窗口主峰：{pk_200:.2f}°｜参考：四方相常现 (002)/(200) 劈裂，立方/准立方接近单峰或弱肩峰。"
                    )

        with st.container(border=True):
            st.markdown("**四晶系相对分数分布（Crystal-system Scores）**")
            order = np.argsort(q)
            fig_bar = go.Figure(
                go.Bar(
                    x=q[order] * 100.0,
                    y=[NAMES_ZH[i] for i in order],
                    orientation="h",
                    marker_color=[
                        "#2464a2" if i == best else "#cbd8e5" for i in order
                    ],
                    text=[f"{q[i]:.1%}" for i in order],
                    textposition="auto",
                )
            )
            fig_bar.update_layout(
                template="plotly_white",
                height=255,
                margin=dict(l=12, r=18, t=8, b=34),
                xaxis=dict(range=[0, 108], title="模型相对分数 (%)"),
                font=dict(color="#42566b"),
            )
            st.plotly_chart(
                fig_bar, width="stretch", config={"displayModeBar": False}
            )

    with right:
        with st.container(border=True):
            st.markdown(
                '<div class="eyebrow">01 / 预测主晶系</div>'
                f'<div class="result">{NAMES_ZH[best]}</div>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            c1.metric("最高相对分", f"{review['top1_score']:.2%}")
            c2.metric("领先差值 Margin", f"{review['margin']:.2%}")
            st.progress(float(q[best]))
            st.caption(
                f"次选晶系：{CLASS_LABELS_ZH[review['top2_class']]}（{review['top2_score']:.2%}）"
            )
            st.caption(
                "注：分数为四晶系（O / T / R / C）间的未校准相对分数，并非严格正确概率；不支持单斜、六方与三斜。"
            )

        with st.container(border=True):
            if review["sidehead_available"]:
                st.markdown(
                    '<div class="eyebrow">02 / 方案 D 双触发复核提示（输出熵 OR 20°–80° 杂相侧头）</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="eyebrow">02 / 轻量复核提示（纯输出熵兜底）</div>',
                    unsafe_allow_html=True,
                )
            css_cls = (
                "alert"
                if review["level"] == "review"
                else ("caution" if review["level"] == "caution" else "ok")
            )
            st.markdown(
                f'<div class="status {css_cls}"><strong>{review["badge"]}</strong>'
                f' · 触发来源：{review["trigger_source"]}</div>',
                unsafe_allow_html=True,
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("输出熵 H", f"{review['entropy']:.3f}")
            m2.metric(
                "20°–80° 侧头分 S",
                f"{review['sidehead_score']:+.3f}" if review["sidehead_available"] else "未启用",
            )
            m3.metric("10–80° 覆盖率", f"{coverage:.1%}")
            ent_tag = "已触发" if review["entropy_flagged"] else "未触发"
            if review["sidehead_available"]:
                sh_tag = "已触发" if review["sidehead_flagged"] else "未触发"
                st.caption(
                    f"相竞争主通道（H > {review['entropy_threshold']:.3f}）：**{ent_tag}** ｜ "
                    f"局部杂相侧头（S > {review['sidehead_threshold']:+.3f}）：**{sh_tag}**"
                )
            else:
                st.caption(
                    f"相竞争主通道（H > {review['entropy_threshold']:.3f}）：**{ent_tag}** ｜ "
                    "局部杂相侧头：未加载或 20°–80° 覆盖不足，已自动回退纯熵兜底"
                )
            if review["reasons"]:
                for r in review["reasons"]:
                    st.warning(r)
            else:
                if review["sidehead_available"]:
                    st.caption(
                        "输出分布集中且 20°–80° 杂相侧头未触发（双通道均通过）。提示仅作复核参考，不构成纯相保证。"
                    )
                else:
                    st.caption(
                        "输出分布集中，未触发熵复核提示。低熵不能排除局部微量杂相，重要样品请结合峰形复核。"
                    )

        if show_single_export:
            with st.container(border=True):
                st.markdown("**03 / 导出本次分析报告**")
                row = item["summary_row"]
                report = item["json_record"]
                st.download_button(
                    "导出 Excel 汇总 (.xlsx)",
                    build_summary_xlsx_bytes([row], EXPORT_COLUMNS),
                    file_name=f"{Path(label).stem}_piezoai.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
                st.download_button(
                    "导出 CSV 表格 (.csv)",
                    build_summary_csv_bytes([row], EXPORT_COLUMNS),
                    file_name=f"{Path(label).stem}_piezoai.csv",
                    mime="text/csv",
                )
                st.download_button(
                    "导出 JSON 详细报告 (.json)",
                    json.dumps(report, indent=2, ensure_ascii=False),
                    file_name=f"{Path(label).stem}_piezoai.json",
                    mime="application/json",
                )


st.markdown(
    """<style>
.stApp{background:#f5f7fa;color:#172b40}
.block-container{max-width:1520px;padding:1.8rem 2.2rem 2.8rem}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #dce4ed}
[data-testid="stHeader"]{background:transparent}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border:1px solid #dce4ed;border-radius:12px}
h1,h2,h3{letter-spacing:-.025em;color:#172b40}
.brand{font-size:32px;font-weight:800;letter-spacing:-1.2px}
.brand span{color:#2464a2}
.eyebrow{font-size:11px;font-weight:700;letter-spacing:1.4px;color:#64778b;text-transform:uppercase}
.result{font-size:28px;font-weight:750;color:#172b40;margin:6px 0 12px}
.status{padding:10px 14px;border-radius:8px;font-size:14px;margin:8px 0 10px}
.status.ok{background:#e9f5ef;color:#1d5e3a;border:1px solid #bfe3cd}
.status.caution{background:#fff8e6;color:#7a5306;border:1px solid #f0d799}
.status.alert{background:#fff0e8;color:#9b3216;border:1px solid #f2bfb0}
.muted{color:#64778b;font-size:13px}
[data-testid="stMetricValue"]{font-size:26px}
.stDownloadButton button{width:100%}
</style>""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="eyebrow">Materials Intelligence / X-Ray Diffraction</div>'
    '<div class="brand">Piezo<span>AI</span></div>',
    unsafe_allow_html=True,
)
try:
    model, head, sidehead = load_model()
except Exception as exc:
    st.error(f"冻结模型加载或哈希校验失败：{exc}")
    st.stop()

st.caption(
    "实验室压电陶瓷 XRD 晶系快速识别 | GEN4 V3.1 冻结编码器 + 四晶系线性头（O / T / R / C）· "
    + ("方案 D 双触发复核已启用" if sidehead is not None else "纯输出熵兜底模式")
)

with st.sidebar:
    st.markdown("### 样品工作区")
    st.caption("01 / 上传衍射谱图（支持单条或批量）")
    uploads = st.file_uploader(
        "拖入 Cu Kα 衍射文件",
        type=list(SUPPORTED_EXTENSIONS),
        accept_multiple_files=True,
    )
    single_custom_name = ""
    if uploads and len(uploads) == 1:
        single_custom_name = st.text_input("样品显示名称（可选）", value="")
    st.caption(
        "直接支持仪器原始格式 `.rasx`、`.raw`（Rigaku FI / Bruker RAW1.01）、`.ras`，"
        "以及带表头或无表头的 `.csv` / `.txt` / `.xy` / `.xye` / `.dat`（单文件 ≤ 20 MB）。"
    )
    st.divider()
    st.caption("02 / 复核提示与局部放大设置")
    entropy_threshold = st.slider(
        "相竞争主阈值：输出熵 H",
        min_value=0.70,
        max_value=1.35,
        value=ENTROPY_DEFAULT,
        step=0.001,
        format="%.3f",
        help=f"主通路四类输出香农熵阈值（默认 {ENTROPY_DEFAULT:.3f}，95% 分位），用于捕获相竞争 / MPB / 四晶系外结构。",
    )
    if sidehead is not None:
        sh_lo, sh_hi = SIDEHEAD_WINDOW_DEG
        sh_default = float(
            CFG.get("optional_sidehead_default_threshold", round(sidehead.default_threshold, 3))
        )
        sidehead_threshold = st.slider(
            f"杂相侧头阈值 S（{sh_lo:.0f}°–{sh_hi:.0f}°）",
            min_value=-0.50,
            max_value=1.50,
            value=sh_default,
            step=0.001,
            format="%.3f",
            help=f"20°–80° 5 种子合成侧头集成得分阈值（默认 {sh_default:.3f}，98.5% 分位），专门捕获主峰之外的局部弱杂峰；与主通路输出熵构成互补 OR 门。",
        )
        st.caption(
            f"已启用方案 D 侧头：`{SIDEHEAD_FILENAME}`（默认阈值 {sh_default:.3f}）"
        )
    else:
        sidehead_threshold = SIDEHEAD_DEFAULT
        st.info(
            f"未检测到可选侧头权重 `{SIDEHEAD_FILENAME}`，已自动回退至纯输出熵复核（H > {entropy_threshold:.3f}）。"
        )
    with st.expander("调整 {111} / {200} 放大区间", expanded=False):
        w111_low, w111_high = st.slider(
            "{111} 区间 (°)",
            min_value=30.0,
            max_value=44.0,
            value=DEFAULT_WINDOW_111,
            step=0.1,
        )
        w200_low, w200_high = st.slider(
            "{200} 区间 (°)",
            min_value=40.0,
            max_value=52.0,
            value=DEFAULT_WINDOW_200,
            step=0.1,
        )
    st.divider()
    st.markdown("**测量与部署口径**")
    st.caption(
        "辐射源：Cu Kα\n\n"
        "主模型窗口：10°–80°\n\n"
        + (
            "复核机制：方案 D 双触发互补门（输出熵 OR 20°–80° 侧头）\n\n"
            if sidehead is not None
            else "复核机制：纯输出熵兜底（未加载侧头权重）\n\n"
        )
        + "本地离线推理 · 冻结权重哈希已校验 · 不上传云端"
    )

if not uploads:
    st.info(
        "请在左侧拖入 1 条或多条 XRD 衍射谱图开始识别（直接支持 `.rasx` / `.raw` / `.ras` / `.csv` / `.txt` / `.xy` / `.xye` / `.dat`）。"
    )
    st.stop()

min_cov = float(CFG["min_observed_training_coverage"])
parsed_items: list[dict] = []
valid_indices: list[int] = []
aligned_batch: list[np.ndarray] = []

for idx, up in enumerate(uploads):
    display_name = (
        single_custom_name.strip()
        if (len(uploads) == 1 and single_custom_name.strip())
        else up.name
    )
    try:
        spec = parse_spectrum_bytes(up.getvalue(), up.name)
        t, v = spec.two_theta, spec.intensity
        mask = (GRID >= t[0] - 0.005) & (GRID <= t[-1] + 0.005)
        n_cov = int(mask[:-1].sum())
        coverage = float(mask[:-1].mean())
        if n_cov < 150:
            raise ValueError(
                f"10°–80° 有效覆盖点数不足（仅 {n_cov}/3500 点，范围 {t[0]:.2f}°–{t[-1]:.2f}°）"
            )
        x_aligned, _ = _to_gen3_aligned(np.interp(GRID, t, v)[None, :], mask[None, :])
        if not np.isfinite(x_aligned).all():
            raise ValueError("预处理后的谱图包含非有限值")
        parsed_items.append(
            {
                "sample": display_name,
                "filename": up.name,
                "status": "OK",
                "format_name": spec.format_name,
                "two_theta": t,
                "intensity": v,
                "coverage": coverage,
            }
        )
        valid_indices.append(idx)
        aligned_batch.append(x_aligned)
    except Exception as exc:
        err_msg = str(exc)
        parsed_items.append(
            {
                "sample": display_name,
                "filename": up.name,
                "status": "ERROR",
                "error": err_msg,
                "summary_row": {
                    "样品名称": display_name,
                    "状态": "失败",
                    "预测晶系": "",
                    "预测晶系(EN)": "",
                    "次选晶系": "",
                    "最高相对分(%)": None,
                    "差值Margin(%)": None,
                    "输出熵H": None,
                    "杂相侧头分S": None,
                    "触发来源": "读取/预处理失败",
                    "复核提示": "读取/预处理失败",
                    "窗口覆盖率(%)": None,
                    "正交(%)": None,
                    "四方(%)": None,
                    "三方(%)": None,
                    "立方(%)": None,
                    "扫描范围(2θ)": "",
                    "解析格式": "",
                    "提示说明": err_msg,
                },
                "json_record": {
                    "sample": display_name,
                    "filename": up.name,
                    "status": "ERROR",
                    "error": err_msg,
                },
            }
        )

if aligned_batch:
    x_tensor = torch.from_numpy(np.concatenate(aligned_batch, axis=0))
    with torch.inference_mode():
        feats = model(x_tensor)["features"].numpy()
        all_scores = head.scores(feats)
    if sidehead is not None:
        spectra_tv = [
            (parsed_items[i]["two_theta"], parsed_items[i]["intensity"])
            for i in valid_indices
        ]
        sidehead_scores = sidehead.score_spectra_20_80(
            model, head, spectra_tv, GRID, _to_gen3_aligned
        )
    else:
        sidehead_scores = [None] * len(valid_indices)
    for batch_pos, item_idx in enumerate(valid_indices):
        item = parsed_items[item_idx]
        q = all_scores[batch_pos]
        review = evaluate_review_hint(
            q,
            CLASSES,
            coverage=item["coverage"],
            min_coverage=min_cov,
            entropy_threshold=entropy_threshold,
            sidehead_score=sidehead_scores[batch_pos],
            sidehead_threshold=sidehead_threshold,
        )
        t = item["two_theta"]
        best_cls = review["top1_class"]
        item["scores"] = q
        item["review"] = review
        reason_text = "；".join(review["reasons"]) if review["reasons"] else "常规通过"
        item["summary_row"] = {
            "样品名称": item["sample"],
            "状态": "成功",
            "预测晶系": CLASS_LABELS_ZH[best_cls],
            "预测晶系(EN)": best_cls.title(),
            "次选晶系": CLASS_LABELS_ZH[review["top2_class"]],
            "最高相对分(%)": round(review["top1_score"] * 100.0, 2),
            "差值Margin(%)": round(review["margin"] * 100.0, 2),
            "输出熵H": round(review["entropy"], 4),
            "杂相侧头分S": (
                round(review["sidehead_score"], 4)
                if review["sidehead_available"] and review["sidehead_score"] is not None
                else None
            ),
            "触发来源": review["trigger_source"],
            "复核提示": review["badge"],
            "窗口覆盖率(%)": round(item["coverage"] * 100.0, 2),
            "正交(%)": round(float(q[0]) * 100.0, 2),
            "四方(%)": round(float(q[1]) * 100.0, 2),
            "三方(%)": round(float(q[2]) * 100.0, 2),
            "立方(%)": round(float(q[3]) * 100.0, 2),
            "扫描范围(2θ)": f"{t[0]:.2f}-{t[-1]:.2f}",
            "解析格式": item["format_name"],
            "提示说明": reason_text,
        }
        item["json_record"] = {
            "sample": item["sample"],
            "filename": item["filename"],
            "status": "OK",
            "format": item["format_name"],
            "scan_range_deg": [round(float(t[0]), 4), round(float(t[-1]), 4)],
            "points": int(len(t)),
            "prediction": best_cls.title(),
            "prediction_zh": CLASS_LABELS_ZH[best_cls],
            "second_choice": review["top2_class"].title(),
            "relative_class_score": float(review["top1_score"]),
            "score_margin": float(review["margin"]),
            "entropy": float(review["entropy"]),
            "entropy_threshold": float(review["entropy_threshold"]),
            "entropy_flagged": bool(review["entropy_flagged"]),
            "sidehead_available": bool(review["sidehead_available"]),
            "sidehead_score": review["sidehead_score"],
            "sidehead_threshold": float(review["sidehead_threshold"]),
            "sidehead_flagged": bool(review["sidehead_flagged"]),
            "trigger_source": review["trigger_source"],
            "review_mode": (
                "plan_d_dual_gate" if review["sidehead_available"] else "entropy_only_fallback"
            ),
            "review_badge": review["badge"],
            "review_flagged": bool(review["entropy_flagged"] or review["sidehead_flagged"]),
            "review_reasons": review["reasons"],
            "coverage": float(item["coverage"]),
            "confidence_calibrated": False,
            "supported_classes": NAMES_EN,
            "head_version": CFG["version"],
            "scores": dict(zip(NAMES_EN, map(float, q))),
            "deployment_status": "research_preview_not_independent_validation",
        }

ok_items = [x for x in parsed_items if x["status"] == "OK"]
err_items = [x for x in parsed_items if x["status"] != "OK"]

if len(parsed_items) == 1:
    st.divider()
    if err_items:
        st.error(f"文件 `{err_items[0]['filename']}` 处理失败：{err_items[0]['error']}")
    else:
        _render_single_detail(
            ok_items[0],
            (w111_low, w111_high),
            (w200_low, w200_high),
            show_single_export=True,
        )
else:
    st.divider()
    n_review = sum(1 for x in ok_items if x["review"]["level"] == "review")
    n_caution = sum(1 for x in ok_items if x["review"]["level"] == "caution")
    n_normal = sum(1 for x in ok_items if x["review"]["level"] == "normal")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("上传总数", len(parsed_items))
    k2.metric("成功识别", len(ok_items))
    k3.metric("常规通过", n_normal)
    k4.metric("建议复核 / 核对", n_review + n_caution)
    k5.metric("解析失败", len(err_items))

    n_ent_only = sum(
        1 for x in ok_items if x["review"]["entropy_flagged"] and not x["review"]["sidehead_flagged"]
    )
    n_sh_only = sum(
        1 for x in ok_items if x["review"]["sidehead_flagged"] and not x["review"]["entropy_flagged"]
    )
    n_dual = sum(
        1 for x in ok_items if x["review"]["entropy_flagged"] and x["review"]["sidehead_flagged"]
    )
    if sidehead is not None:
        st.caption(
            f"方案 D 复核拆解：双通道同时触发 {n_dual} 条 · 仅输出熵（相竞争/MPB）{n_ent_only} 条 · "
            f"仅 20°–80° 侧头（局部弱杂峰）{n_sh_only} 条"
        )
    else:
        st.caption(f"纯输出熵兜底复核触发：{n_ent_only} 条（未加载 20°–80° 侧头权重）")

    with st.container(border=True):
        st.markdown("**批量识别汇总表（Batch Summary）**")
        summary_rows = [x["summary_row"] for x in parsed_items]
        df_summary = pd.DataFrame(summary_rows, columns=EXPORT_COLUMNS)
        st.dataframe(df_summary, width="stretch", hide_index=True)

        e1, e2, e3 = st.columns(3)
        with e1:
            st.download_button(
                "导出 Excel 汇总 (.xlsx)",
                build_summary_xlsx_bytes(summary_rows, EXPORT_COLUMNS),
                file_name="piezoai_batch_summary.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        with e2:
            st.download_button(
                "导出 CSV 汇总 (.csv)",
                build_summary_csv_bytes(summary_rows, EXPORT_COLUMNS),
                file_name="piezoai_batch_summary.csv",
                mime="text/csv",
            )
        with e3:
            batch_json = {
                "head_version": CFG["version"],
                "entropy_threshold": float(entropy_threshold),
                "sidehead_loaded": bool(sidehead is not None),
                "sidehead_version": sidehead.version if sidehead is not None else None,
                "sidehead_threshold": float(sidehead_threshold) if sidehead is not None else None,
                "total": len(parsed_items),
                "ok": len(ok_items),
                "errors": len(err_items),
                "results": [x["json_record"] for x in parsed_items],
            }
            st.download_button(
                "导出 JSON 完整报告 (.json)",
                json.dumps(batch_json, indent=2, ensure_ascii=False),
                file_name="piezoai_batch_report.json",
                mime="application/json",
            )

    if err_items:
        with st.expander(f"查看 {len(err_items)} 条解析/覆盖失败记录", expanded=False):
            for x in err_items:
                st.error(f"`{x['filename']}`：{x['error']}")

    if ok_items:
        st.divider()
        st.markdown("### 单谱详情与 {111} / {200} 局部峰形核对")
        # Sort flagged items first in dropdown so lab members inspect risky spectra first
        priority_map = {"review": 0, "caution": 1, "normal": 2}
        ordered_ok = sorted(
            ok_items,
            key=lambda x: (
                priority_map[x["review"]["level"]],
                -(int(x["review"]["entropy_flagged"]) + int(x["review"]["sidehead_flagged"])),
                -x["review"]["entropy"],
            ),
        )
        labels = [
            f"[{x['review']['badge']} · {x['review']['trigger_source']}] {x['sample']} — "
            f"{CLASS_LABELS_ZH[x['review']['top1_class']]} "
            f"({x['review']['top1_score']:.1%}, H={x['review']['entropy']:.3f}"
            + (
                f", S={x['review']['sidehead_score']:+.3f})"
                if x["review"]["sidehead_available"]
                else ")"
            )
            for x in ordered_ok
        ]
        chosen_idx = st.selectbox(
            "选择样品（已自动将建议复核样品置顶）",
            options=list(range(len(ordered_ok))),
            format_func=lambda i: labels[i],
        )
        _render_single_detail(
            ordered_ok[chosen_idx],
            (w111_low, w111_high),
            (w200_low, w200_high),
            show_single_export=False,
        )
