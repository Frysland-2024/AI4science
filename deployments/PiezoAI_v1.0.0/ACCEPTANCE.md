# PiezoAI v1.0.0 本地部署与验收记录

- **日期：** 2026-12-13（界面与解析功能更新：2026-12-14）
- **状态：** `DEPLOYED_LOCAL_RESEARCH_PREVIEW`
- **部署路径：** 仓库相对路径 `deployments/PiezoAI_v1.0.0`

## 1. 冻结模型与校验哈希

- **Encoder：** GEN4 V3.1 冻结权重 `gen4_v31_encoder.pt`
  - SHA-256: `14587557f70d09641fbe61b3bed3d128fdd98b02baa948127c7ba2c47b0cbc19`
- **分类头：** 四晶系线性头 `piezoai_four_class_head.npz`（`Orthorhombic` / `Tetragonal` / `Trigonal` / `Cubic`）
  - SHA-256: `3232951664048968dccb5650d61d1281726306e51ad60c876ee7ee93e806f5bc`
- **配置文件：** `deployment.json`（启动时自动校验 Encoder、分类头哈希、四类顺序与 3584 维输入形状）。
- 不部署五晶系候选头，不部署电池分类头；PAW 模块已退役且未集成。

## 2. 应用功能（`app.py` / `piezoai_utils.py`）

- **多格式解析：** 直接读取 `.rasx`、`.raw`（Rigaku FI / Bruker RAW1.01）、`.ras` 以及 `.csv` / `.txt` / `.xy` / `.xye` / `.dat`（单文件 ≤ 20 MB，自动提取最长单调递增 2θ 段）。
- **批量推理与导出：** 支持单条或批量上传，一键导出 UTF-8 BOM CSV 与纯 Python 生成的 XLSX 汇总表。
- **局部峰形放大：** 提供钙钛矿 `{111}`（默认 37.0°–40.0°）与 `{200}`（默认 43.5°–46.5°）可调局部放大视图，辅助人工核查劈裂峰。
- **探索性输出熵复核提示：** 基于四类相对分数的香农熵 `H`（默认阈值 `DEFAULT_ENTROPY_THRESHOLD = 1.068`，侧边栏可调）给出人工复核提示；冻结权重与四类打分逻辑未作修改。

## 3. 验收与回归检查

- [x] Encoder strict `state_dict` 加载与 SHA-256 校验
- [x] 四分类头加载、标签顺序与 3584 维输入形状校验
- [x] 推理 smoke test（输出 `N × 4`、有限、非负、归一化为 1）
- [x] `scripts/test_piezoai_v1.py` 与 `tests/test_piezoai_app_utils.py` 单元测试通过
- [x] 启动路径由 `Path(__file__).resolve().parent` 解析，不依赖 `PIEZOAI_ASSET_DIR` 环境变量
- [x] 本机 Streamlit 服务启动与健康检查通过（`Launch_PiezoAI.bat`，`http://127.0.0.1:8501`）

## 4. 匿名汇总口径与使用限制

- **内部回顾性开发队列（统一口径：135 条单相 Category I + 21 条异常 Category II [5 MPB + 16 杂相]）：**
  - Category I 谱级 Top-1 准确率：**132/135（97.78%）**；全部 3 例错分均为准立方四方→立方混淆。
  - Category II（21 条）单独分析，不并入单相准确率。
  - 纯熵复核提示（`H > 1.068`）：Category I 误报率 **5.19%（7/135）**，Category II 检出 **13/21**。
- **限制：** 以上为内部回顾性结果，不构成独立外部验证。模型输出为四晶系间的未校准相对分数，不是正确概率；不支持单斜、六方、三斜晶系。输出熵提示仅用于提醒人工复核，不构成经校准的 OOD 拒识或纯相保证。原谱、逐谱明细与样品记录仅留本地。
