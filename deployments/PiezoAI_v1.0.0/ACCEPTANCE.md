# PiezoAI v1.0.0 本地部署与验收记录

- **日期：** 2026-12-13（界面与解析功能更新：2026-12-14；方案 D 双触发复核接入：2026-12-15）
- **状态：** `DEPLOYED_LOCAL_RESEARCH_PREVIEW`
- **部署路径：** 仓库相对路径 `deployments/PiezoAI_v1.0.0`

## 1. 冻结模型与校验哈希

- **Encoder：** GEN4 V3.1 冻结权重 `gen4_v31_encoder.pt`
  - SHA-256: `14587557f70d09641fbe61b3bed3d128fdd98b02baa948127c7ba2c47b0cbc19`
- **分类头：** 四晶系线性头 `piezoai_four_class_head.npz`（`Orthorhombic` / `Tetragonal` / `Trigonal` / `Cubic`）
  - SHA-256: `3232951664048968dccb5650d61d1281726306e51ad60c876ee7ee93e806f5bc`
- **配置文件：** `deployment.json` 与 `artifact_hashes.json`（启动时自动校验 Encoder、分类头及可选侧头哈希、四类顺序、3584 维输入形状与默认复核阈值；与 `docs/state/piezoai_current.json` 保持单源同步）。
- **可选方案 D 杂相侧头（默认启用，缺失时自动回退）：** `[20°, 80°]` 五种子纯合成集成 `ood_sidehead_v4_s12.pt`（输入为冻结模型 `Stage 1 + Stage 2` L2 归一化特征与 `h4_entropy` / `h4_energy`，共 1538 维；来源为 `Protocol_A_full10_80_train` 五种子 `20261214–20261218`，可通过 `scripts/export_piezoai_sidehead.py --verify` 逐张量复核打包一致性）
  - SHA-256: `9b39073dc844412ec7ecd06ca1a2482edaae5823761f1d65e49b9a67be0b8079`
  - 默认阈值：`DEFAULT_SIDEHEAD_THRESHOLD = 0.431`（权重元数据原始值 `0.430579`，98.5% 分位，侧边栏可调）
  - 安全与隔离约束：采用 `torch.load(..., weights_only=True)` 加载并校验侧头自身及绑定的 Encoder/分类头 SHA-256；受 `.gitignore`（`*.pt`）约束留存本地；`try ... finally` 保证推理后移除全部 forward hook，冻结主模型与四晶系打分输出零改动；当文件缺失或谱图在 `[20°, 80°]` 覆盖不足时自动无缝回退至纯输出熵复核。
- 不部署五晶系候选头，不部署电池分类头；PAW 模块已退役且未集成。

## 2. 独立推理架构与交付形态（`piezoai_predictor.py` / `piezoai_cli.py` / `piezoai_gui.py` / `models/`）

- **去网页化纯推理内核与原生桌面端：** `PiezoAIPredictor`、`piezoai_cli.py` 与原生 Qt6 桌面窗口 `piezoai_gui.py`（`PySide6-Essentials`）均零 Streamlit/Web 依赖（旧版网页端 `app.py` 与 `Launch_PiezoAI.bat` 已下线清理），默认优先通过 `onnxruntime` CPU 加载 `models/model_bundle.json`（`piezoai_backbone.onnx` + `ood_sidehead_v4_s12.onnx` + `piezoai_four_class_head.npz` + `gen4_general7_head.onnx`），保留 PyTorch 作为可选后端；窗体与标题栏已接入 `icon.png`。
- **独立打包与绿色便携分发：** 提供标准 `pyproject.toml`（CLI 命令 `piezoai`、GUI 命令 `piezoai-gui`）、`README_DEPLOY.md`、`export_onnx.py` 与 `build_portable.py`（组装嵌入式 Python 3.11 + `onnxruntime` / `numpy` / `scipy` + `PySide6-Essentials` + 自包含 `models/` + `icon.png` + 双击桌面启动器 `PiezoAI.bat` 输出至 `_local/dist_portable/`，不入库）。

## 3. 应用功能（`piezoai_utils.py` / `piezoai_cli.py` / `piezoai_gui.py`）

- **多格式解析：** 直接读取 `.rasx`、`.raw`（Rigaku FI / Bruker RAW1.01）、`.ras` 以及 `.csv` / `.txt` / `.xy` / `.xye` / `.dat`（单文件 ≤ 20 MB，自动提取最长单调递增 2θ 段）。
- **批量推理与导出：** 支持单条或批量上传，一键导出 UTF-8 BOM CSV 与纯 Python 生成的 XLSX 汇总表。
- **局部峰形放大：** 提供钙钛矿 `{111}`（默认 37.0°–40.0°）与 `{200}`（默认 43.5°–46.5°）可调局部放大视图，辅助人工核查劈裂峰。
- **方案 D 双触发互补复核提示：** 采用互补 OR 门区分两类风险信号，冻结权重与四类打分逻辑未作修改：
  - 主通路输出熵 `H`（默认 `DEFAULT_ENTROPY_THRESHOLD = 1.068`，95% 分位）：捕获两相共存/相界过渡（组分驱动 MPB / 温度驱动 PPT 相竞争）及支持晶系外结构；
  - `[20°, 80°]` 合成侧头分 `S`（默认 `DEFAULT_SIDEHEAD_THRESHOLD = 0.431`，98.5% 分位）：专门捕获主峰之外的局部弱杂峰；
  - 界面、批量汇总表（`杂相侧头分S`、`触发来源`）及 JSON 报告明确区分触发原因（`双通道（相竞争+弱杂峰）` / `输出熵（相竞争/相界过渡）` / `20°–80°侧头（局部弱杂峰）`）；缺失侧头权重时无缝回退至纯输出熵提示。

## 4. 验收与回归检查

- [x] Encoder strict `state_dict` 加载与 SHA-256 校验
- [x] 四分类头加载、标签顺序与 3584 维输入形状校验
- [x] 推理 smoke test（输出 `N × 4`、有限、非负、归一化为 1）
- [x] `ood_sidehead_v4_s12.pt` `weights_only=True` 安全加载、SHA-256 绑定校验与 `.gitignore` 忽略校验
- [x] ONNX Runtime（CPU）与 PyTorch 数值一致性校验、缺失侧头纯熵兜底、迁移中文路径免 `xrd_robustness` CLI 运行校验通过
- [x] `scripts/test_piezoai_v1.py`、`tests/test_piezoai_app_utils.py` 与 `tests/test_piezoai_predictor_cli.py` 单元测试及无回归校验通过（覆盖有侧头双触发与无权重纯熵兜底分支，主分类输出零漂移）
- [x] 启动路径由 `Path(__file__).resolve().parent` 解析，不依赖 `PIEZOAI_ASSET_DIR` 环境变量
- [x] 本机原生 Qt6 桌面端启动与无头冒烟检查通过（`Launch_PiezoAI_GUI.bat` / `piezoai_gui.py --smoke-test`，依赖 `.venvs/xrd_test` 或按 `pyproject.toml` 配置的 Python 环境；`icon.png` 已接入窗口图标与品牌标志）

## 5. 匿名汇总口径与使用限制

- **统一严格血缘留出交叉验证口径（2026-12-15，133 条主导晶系可信目标 Category I + 23 条两相共存/相界过渡区 Category II [5 组分驱动 MPB + 2 温度驱动 PPT + 16 杂相]）：**
  - **Category I（主导晶系有可靠证据支持，不宣称绝对单相纯度；19 个样品/批次血缘组留一交叉验证）：** 谱级 Top-1 准确率 **129/133（96.99%）**（组等权 **96.71%**，Macro-F1 **0.9440**；65 样品组粒度敏感性 **129/133 [96.99%]**）。4 例错分包括 3 例准立方四方→立方及 1 例跨组三方→四方混淆；立方样本较少（7 条/3 组）。跨项目整项目留出压力测试为 **66/123（53.66%）**（除单一三方/正交密集项目外 7 项目合计 **66/67 [98.51%]**；1 个立方独占项目跳过）。旧版全量拟合回测已废止作为验证准确率。
  - **Category II（Phase-Coexistence / Phase-Boundary Regime，两相共存/相界过渡区，n = 23；严格血缘留出：18 条共享血缘者剔除同血缘 Cat I 后重拟合，其余 5 条使用全量 133 Cat I 头；单独分析、不并入 Category I 准确率）：**
    - **Composition-Driven MPB（组分驱动准同型相界，n = 5）：** Top-1 命中工作共存集合 **4/5（80.00%）**，仅次选符合（部分命中）**1/5**，Top-2 至少命中一种 **5/5（100.00%）**；
    - **Temperature-Driven Phase Coexistence（温度驱动相共存 / PPT，n = 2）：** Top-1 命中共存集合 **2/2（100.00%）**，Top-2 **2/2（100.00%）**（MPB 与 PPT 合并共 7 条：Top-1 **6/7 [85.71%]**，Top-2 **7/7 [100.00%]**）；
    - **Impurity / Secondary Phase（杂相 / 副相，n = 16，按工作主相/宿主）：** Top-1 **11/16（68.75%）**；剔除 3 条低置信正交候选后 **8/13（61.54%）**；23 条与现网部署头 Top-1 一致率为 **20/23（86.96%）**。
  - **纯熵复核提示（`H > 1.068`）：** 现网固定阈值下 Category I 误报率 **4.51%（6/133）**、Category II 检出 **13/23**（**4/5 MPB + 0/2 PPT + 9/16 杂相**；9 折 LOPO 95% 分位校准为 **5.26% [7/133]** 与 **13/23**）。
  - **方案 D 双触发互补门（`H > 1.068` OR `[20°, 80°]` 5 种子纯合成侧头 `S > 0.431`，零真谱参与侧头训练）：** Category I 误报 **8/133（6.02%）**，Category II 检出 **18/23（78.26%：4/5 MPB + 0/2 PPT + 14/16 杂相）**，并拦下 Category I 19 组留出错分中的 **3/4** 条。
- **限制：** 以上为压电 4 晶系模式的内部开发队列分组留出结果，不构成独立外部验证。模型输出为各晶系间的未校准相对分数，不是正确概率；压电专精模式（`piezo`）不支持单斜、六方、三斜晶系（通用无机晶体模式 `general` 通过 `gen4_general7_head.onnx` 覆盖 7 晶系，但不启用压电复核告警）。双触发复核提示仅用于提醒人工复核，不构成经校准的 OOD 拒识或纯相保证。原谱、逐谱明细与样品记录仅留本地。
