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

## 2. 应用功能（`app.py` / `piezoai_utils.py`）

- **多格式解析：** 直接读取 `.rasx`、`.raw`（Rigaku FI / Bruker RAW1.01）、`.ras` 以及 `.csv` / `.txt` / `.xy` / `.xye` / `.dat`（单文件 ≤ 20 MB，自动提取最长单调递增 2θ 段）。
- **批量推理与导出：** 支持单条或批量上传，一键导出 UTF-8 BOM CSV 与纯 Python 生成的 XLSX 汇总表。
- **局部峰形放大：** 提供钙钛矿 `{111}`（默认 37.0°–40.0°）与 `{200}`（默认 43.5°–46.5°）可调局部放大视图，辅助人工核查劈裂峰。
- **方案 D 双触发互补复核提示：** 采用互补 OR 门区分两类风险信号，冻结权重与四类打分逻辑未作修改：
  - 主通路输出熵 `H`（默认 `DEFAULT_ENTROPY_THRESHOLD = 1.068`，95% 分位）：捕获相竞争 / MPB / 支持晶系外结构；
  - `[20°, 80°]` 合成侧头分 `S`（默认 `DEFAULT_SIDEHEAD_THRESHOLD = 0.431`，98.5% 分位）：专门捕获主峰之外的局部弱杂峰；
  - 界面、批量汇总表（`杂相侧头分S`、`触发来源`）及 JSON 报告明确区分触发原因（`双通道（相竞争+弱杂峰）` / `输出熵（相竞争/MPB）` / `20°–80°侧头（局部弱杂峰）`）；缺失侧头权重时无缝回退至纯输出熵提示。

## 3. 验收与回归检查

- [x] Encoder strict `state_dict` 加载与 SHA-256 校验
- [x] 四分类头加载、标签顺序与 3584 维输入形状校验
- [x] 推理 smoke test（输出 `N × 4`、有限、非负、归一化为 1）
- [x] `ood_sidehead_v4_s12.pt` `weights_only=True` 安全加载、SHA-256 绑定校验与 `.gitignore` 忽略校验
- [x] `scripts/test_piezoai_v1.py` 与 `tests/test_piezoai_app_utils.py` 单元测试及无回归校验通过（覆盖有侧头双触发与无权重纯熵兜底分支，主分类输出零漂移）
- [x] 启动路径由 `Path(__file__).resolve().parent` 解析，不依赖 `PIEZOAI_ASSET_DIR` 环境变量
- [x] 本机 Streamlit 服务启动与健康检查通过（`Launch_PiezoAI.bat`，依赖 `.venvs/xrd_test` 或按 `requirements.txt` 配置的 Python 3.11 环境，`http://127.0.0.1:8501`；自动化无头检查可设 `PIEZOAI_HEADLESS=1`）

## 4. 匿名汇总口径与使用限制

- **内部回顾性开发队列（统一口径：135 条单相 Category I + 21 条异常 Category II [5 MPB + 16 杂相]）：**
  - Category I 谱级 Top-1 准确率：**132/135（97.78%）**；全部 3 例错分均为准立方四方→立方混淆。
  - Category II（21 条）单独分析，不并入单相准确率。
  - 纯熵复核提示（`H > 1.068`）：Category I 误报率 **5.19%（7/135）**，Category II 检出 **13/21**。
  - **方案 D 双触发互补门（5 种子零挑种集成，9 折 LOPO 严格盲测，零真谱参与侧头训练/标定）：** Category I 误报 **8/135（5.93%）**，Category II 检出 **18/21（4/5 MPB + 14/16 杂相）**。
- **限制：** 以上为内部回顾性结果，不构成独立外部验证。模型输出为四晶系间的未校准相对分数，不是正确概率；不支持单斜、六方、三斜晶系。双触发复核提示仅用于提醒人工复核，不构成经校准的 OOD 拒识或纯相保证。原谱、逐谱明细与样品记录仅留本地。
