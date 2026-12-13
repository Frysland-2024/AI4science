# PiezoAI v1.0.0 本地部署与验收记录

**日期：2026-12-13**
**状态：DEPLOYED_LOCAL_RESEARCH_PREVIEW**
**部署位置：** repository-relative deployments/PiezoAI_v1.0.0

## 冻结内容

- Encoder：GEN4 V3.1 frozen checkpoint
- 分类头：PiezoAI 四晶系 v0.9.4 候选头（冻结为 v1.0.0 部署权重）
- 支持类别：Orthorhombic / Tetragonal / Trigonal / Cubic
- 不部署五晶系候选头；单斜相扩展未通过独立模拟 lineage 验证。
- 不部署电池分类头。
- 当前版本不启用 OOD/异常谱线自动判定。异常/混相提示留待后续研究，不将未经验证的距离阈值包装成检测能力。

## 冻结权重与 SHA-256

- `gen4_v31_encoder.pt`: `14587557f70d09641fbe61b3bed3d128fdd98b02baa948127c7ba2c47b0cbc19`
- `piezoai_four_class_head.npz`: `3232951664048968dccb5650d61d1281726306e51ad60c876ee7ee93e806f5bc`

部署配置：`deployment.json`。应用启动时校验 Encoder 与分类头哈希；分类头同时校验四类标签顺序、3584 维输入及参数形状。

## 验收结果

- [x] Encoder checkpoint strict state_dict load
- [x] Four-class head load and schema validation
- [x] 3584 维特征输入 smoke test
- [x] 输出形状为 N×4、分数有限且归一化和为 1
- [x] App Python syntax compile
- [x] 新增四分类头单元测试：3 项通过
- [x] 原三分类头回归测试：1 项通过
- [x] Streamlit 服务启动
- [x] HTTP health endpoint 返回 `ok`
- [x] HTTP 首页返回 200

本机访问：`http://127.0.0.1:8501`
启动脚本：`Launch_PiezoAI.bat`

## 科研口径与限制

四分类头开发阶段的历史分组评价为 **129/134（96.27%）**，18 个关联组。它是当前开发候选数据上的分组评价，不是独立外部测试准确率。134 条数据的标签审核尚未全部完成正式批准，样本也不能简单等同于 134 个独立制备样品。该数值可用于内部开发记录，不应在软件界面宣称为独立测试成绩。

界面输出的是四个支持晶系之间的未校准相对分数，不是正确概率。当前不支持单斜、六方、三斜，也不保证单相/纯相判定；遇到支持类别之外的样品应由实验人员结合物相证据复核。当前部署是本机科研预览，不是对外生产服务。

## 暂停范围

本次完成部署验收后，暂时停止继续扩展 PiezoAI：不启动五晶系扩展、不开发 EnergyAI 电池头、不追加新的模型优化或异常检测任务。后续如需恢复，从本目录的冻结权重、配置、哈希及本验收记录继续。


## 启动路径修复（2026-12-13 16:49）

首次启动暴露出应用依赖 `PIEZOAI_ASSET_DIR` 环境变量的问题。已修复为从 `app.py` 自身位置解析部署目录（`Path(__file__).resolve().parent`），不再依赖外部环境变量；同步简化 `Launch_PiezoAI.bat`。使用未设置该环境变量的独立 Streamlit 实例在 8502 端口重新验证：配置文件解析成功、版本号正确、health 返回 `ok`、首页 HTTP 200。原 8501 服务亦返回 health `ok`、HTTP 200。
