# PiezoAI v1.0.0 — 独立分发推理说明

## 双模式能力与适用边界
- **辐射源与窗口**：Cu Kα，主分类模型窗口 `10°–80°`（`0.02°` 步长）；压电模式杂相侧头窗口 `20°–80°`。
- **模式一：`piezo` — 压电陶瓷专精模式（默认，4 晶系）**：
  - 覆盖晶系：`Orthorhombic`（正交）、`Tetragonal`（四方）、`Trigonal`（三方）、`Cubic`（立方）。
  - 配备方案 D 双触发互补复核门：主通路输出熵 `H > 1.068`（提示相界共存 MPB/PPT 或四晶系外结构）OR `20°–80°` 侧头得分 `S > 0.431`（提示主峰之外附加弱杂峰）。若缺失侧头权重或 `20°–80°` 覆盖不足 150 个网格点，系统自动无缝回退纯输出熵兜底模式（`review_mode = "entropy_only_fallback"`），主分类结果不变。
- **模式二：`general` — 通用无机晶体模式（7 晶系）**：
  - 覆盖晶系：`Triclinic`（三斜）、`Monoclinic`（单斜）、`Orthorhombic`（正交）、`Tetragonal`（四方）、`Trigonal`（三方）、`Hexagonal`（六方）、`Cubic`（立方），来自基于 154,975 条无机父相训练的 GEN4 V3.1 7 晶系分类头（`gen4_general7_head.onnx`），适用于 Ni、Si、氧化物及常见无机矿物初筛。
  - 通用模式下**彻底关闭**压电告警与复核评级逻辑（`alert_enabled = False`，不触发准立方或相竞争告警，告警相关字段统一置为 `N/A`），仅输出 7 晶系相对匹配分与客观谱图信息。
- **分数口径说明**：输出均为未校准的相对匹配分（总和 100%），不构成严格概率或纯相保证；最终定相请结合标准 PDF 卡片或精修确认。

## 支持输入格式
`.rasx`、`.raw`（Rigaku FI / Bruker RAW1.01）、`.ras`、`.csv`、`.txt`、`.xy`、`.xye`、`.dat`（自动提取最长单调递增 `2θ` 数值段，单文件上限 20 MB）。

## 安装与 CLI 用法

### 方式 A：标准 Python 环境（ONNX 轻量模式，无需 PyTorch）
```bash
pip install -e .
piezoai --verify-only
piezoai sample.rasx
piezoai --mode general sample_Ni.xy
piezoai ./xrd_folder -o ./results --csv summary.csv --json report.json --xlsx summary.xlsx
```

### 方式 B：Windows 免安装绿色便携包（含原生桌面窗口 + CLI）
解压至任意盘符或中文路径后：
- **桌面窗口（推荐，零黑框、不弹浏览器）**：直接双击 `PiezoAI.bat` 打开图形界面，顶部支持一键切换 **「压电陶瓷 (4 晶系)」** 与 **「通用无机晶体 (7 晶系)」**，切换后即时对已加载谱图重新计算刷新；`piezo` 模式默认展示 `{111}` / `{200}` 钙钛矿特征放大窗，`general` 模式自动定位最强双主峰（±2.0°）并支持手动微调区间，算法熵值与阈值微调收纳在默认折叠的「高级参数与算法指标」区域。开发仓库内可直接双击 `Launch_PiezoAI_GUI.bat`（或安装后运行 `piezoai-gui`）。
- **命令行 / 批处理**：
```bat
PiezoAI_CLI.bat --verify-only
PiezoAI_CLI.bat --mode general path\to\scan_or_folder -o path\to\out
```
或直接将单个 XRD 文件/文件夹拖拽到 `DragDrop_PiezoAI.bat` 上执行，结果默认输出至输入目录下的 `piezoai_output`（文件夹）或同级目录（单文件）。

### 常用 CLI 参数
- `--mode {piezo,general}`：默认 `piezo`（压电 4 晶系）；`general` 启用原生 7 晶系通用无机晶体识别。
- `--backend {auto,onnx,pytorch}`：默认 `auto`（优先 `onnxruntime` CPU）。
- `--model-dir <DIR>`：指定模型目录（默认 `./models`）。
- `-o / --output-dir <DIR>`：输出目录（未指定 `--csv/--json/--xlsx` 时默认写出 `piezoai_results.csv` 与 `piezoai_results.json`）。
- `-r / --recursive`：递归扫描子目录。
- `--entropy-threshold <float>` / `--sidehead-threshold <float>`：覆盖默认阈值（压电 `1.068` / `0.431`；通用模式默认熵阈值 `1.150`）。
- `--verify-only`：仅校验模型包 SHA-256 完整性与后端可用性。

## Python API 调用
```python
from piezoai_predictor import PiezoAIPredictor, save_predictions

predictor = PiezoAIPredictor(mode="piezo")  # 或 mode="general"
results = predictor.predict_paths(["./scans"], recursive=False)
save_predictions(results, csv_path="out.csv", json_path="out.json", predictor=predictor)
```

## 输出字段定义
- **统一固定批量导出列（CSV / XLSX，压电与通用模式共用 23 列）**：`样品名称`、`状态`、`分析模式`、`预测晶系`、`预测晶系(EN)`、`次选晶系`、`最高相对分(%)`、`差值Margin(%)`、`输出熵H`、`杂相侧头分S`、`触发来源`、`复核提示`、`窗口覆盖率(%)`、`三斜(%)`、`单斜(%)`、`正交(%)`、`四方(%)`、`三方(%)`、`六方(%)`、`立方(%)`、`扫描范围(2θ)`、`解析格式`、`提示说明`。通用模式下告警列（`输出熵H`、`杂相侧头分S`、`触发来源`、`复核提示`）统一填 `N/A`；压电模式下未覆盖晶系（`三斜(%)`、`单斜(%)`、`六方(%)`）填 `N/A`。
- **JSON 单条核心字段**：`mode`、`alert_enabled`、`status`、`prediction`、`second_choice`、`reference_grade`、`short_hint`、`relative_class_score`、`score_margin`、`entropy`、`entropy_flagged`、`sidehead_available`、`sidehead_score`、`sidehead_flagged`、`trigger_source`、`review_mode`、`review_badge`、`review_flagged`、`review_reasons`、`review_guidance`、`confidence_calibrated`（`false`）、`backend`、`scores`。

## 完整性校验与便携包构建
- 模型清单 [model_bundle.json](models/model_bundle.json) 记录所有文件的 SHA-256，加载时自动校验，哈希不匹配立即拒绝加载。
- 在开发环境中重新构建 Windows 便携包（输出至 `_local/dist_portable/`，不入库）：
```bash
python build_portable.py
```
