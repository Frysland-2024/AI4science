# GEN4.3 PIEZO 独立数据协议 v2（2026-12-13）

**状态：OWNER 确认的应用目标纠偏；有效于本地审计和候选准入。未冻结任何正式 Train/Val/Test 划分，未授权训练、正式评分或批量谱生成。** 机器规则：[gen4_3_data_protocol.json](../gen4_3_data_protocol.json)。GEN4/GEN4.1 的冻结协议保持不变；不干预正在执行的 GEN4.1，不启动 GEN4.2。

## 1. 科研目标与评价口径

GEN4.3 的核心交付是铁电、压电及相关 ABO₃ 材料独立实测 PXRD 谱的七晶系识别准确率、稳定性与实际可用性。通用模型是预训练基础设施，空间群、晶格参数为可独立扩展的任务。未见结构、未见组成、跨材料家族及通用排行榜均不是必须完成的核心交付。

| 评价口径 | 数据隔离 | 科学含义 |
|---|---|---|
| 独立实测域（核心） | 独立样品/批次/测量；不得使用测试派生信息 | 目标材料已知结构条件下的 Sim-to-Real；准确率、晶系召回及实际适用边界 |
| 已知结构独立扰动谱开发验证 | 可与预训练或微调训练同母结构，但禁止共享谱/关联视图 | 领域内训练健康、早停、模型选择、置信度与错误模式 |
| 未见结构泛化（可选） | 排除预训练及微调已见、等价、近邻与未决曝光；研究谱系分组 | 独立结构泛化 |
| 未见材料家族（可选） | 整家族留出，排除相关训练谱系 | 跨家族泛化 |

独立公开来源的同组成、同物相或等价结构，以及预训练已见或旧通用基准重叠结构，不单独构成 GEN4.3 训练 HOLD 理由。实际使用后，受影响的旧基准不能被解释为适配模型独立泛化。报告训练结构覆盖与最近组成，区分已知结构/组成、未见配比和未见材料家族，不混淆证据口径。

为已知结构开发验证建立独立确定性 RNG/视图 ID、完整耦合视图组单角色、谱哈希和数值近重复检查，禁止共享同一模拟谱、增广视图束或从测试获得的参数。按母结构/样品聚类报告不确定性，不将同母结构大量扰动当作独立结构样本。当前仅标记条件资格，尚未生成或冻结这些视图。独立结构评价仍须重新核验具体基座 checkpoint 的曝光、等价及近邻关系；当前没有认证的未见结构组。

## 2. 真实数据隔离（未放宽）

- 禁止最终测试谱参与训练、筛选、早停、超参和模型选择、模拟器标定或任何测试后优化。
- 禁止测试谱精修/反演结构、同样品/同批次 CIF、对应真值及噪声、展宽、背景参数进入训练/开发。
- 同样品、制备批次及重复扫描整体分组，标定、开发、最终实测测试角色分离。
- GTIIT PZT93/7 A4 冻结评价完全保留。2026-12-13 OWNER 明确纠偏：核心实测评价不要求结构互斥。独立公开来源的精确名义 93/7 或等价结构也不因组成/几何重叠单独 HOLD；仍须逐源核对独立发表、许可、物理质量及非同测试样品/批次证据。禁止用 A4 派生材料、修改 A4 或用其信息做开发；新协议不改变旧 GEN4/GEN4.1 冻结评价含义。
- 单相真值评价与多相、杂相、共存及相界压力测试分仓；无唯一可信单相标签不纳入其准确率。
- 同研究、变温、组分系列、近重复及生成父体继续记录谱系，不随机拆分用于未见结构泛化；本审计不实际分配数据。

## 3. 来源与结构准入

来源、权限、质量、晶系/空间群、物理拓扑、曝光、真实测试泄漏风险及验证资格是独立属性。实验 CIF 优先，计算结构单独标识，不能作为实验真实性或热力学稳定性的证据。ABO₃ 化学式不是钙钛矿拓扑证据。沿用 v1 去重和冻结收据；不制造独立结构、不删除原资产。

**部分占位**：针对既有 HOLD 代表逐一使用 pymatgen 重新读取原始结构，保留混合占位/分裂位点及组成；验证对称性、原子间距与 BO₆ 连接。在临时 P1 CIF 中仅赋予唯一非物理标签，验证 GSAS-II 读取元素、坐标、占位、晶胞无改动，使用固定已有 nominal 反射提取接口、零优化周期计算 F²，检查有限、非负及非零反射。GSAS-II 结构因子实现的原子贡献包含占位乘子；GEN4 使用预计算 F² 而不是重新有序化。保留短距离分裂位点的未决几何问题。此检查仅覆盖平均结构的相干 Bragg 模型，不证明局部无序、漫散射、相共存、温度效应或真实域拟合；不得私自有序化、删位点、生成伪实验结构。没有生产谱或标定数据写入。许可单独过门。

**计算结构**：对等待来源许可的 Matminer 代表逐一核对实际 archive 记录 ID、结构 payload hash、组成、标签、晶格坐标和三个对称容差。原始 de Jong Dryad 数据 [10.5061/dryad.n63m4](https://datadryad.org/dataset/doi:10.5061/dryad.n63m4) 的 API 元数据明确 CC0；[Matminer 的具体 Figshare v2 文件](https://api.figshare.com/v2/articles/7108778/versions/2) 明确从该原始 JSON 改编，实际现有归档大小与官方 MD5、Matminer SHA256 匹配。Figshare 自身 license 字段为空；原始 Dryad 下载需登录，本次未进行原始逐结构比对。此来源链支持现有公开改编的结构数据进入**本地科研候选**，必须引用双方和原文，不主张下游全部元数据采用 CC0，不授权再分发。Smidt 对应 Figshare v4 license 字段为空，MIT 软件版权说明不能替代数据许可，继续 HOLD。COD CC0 及 IUCr 原始 CIF 明示研究使用、正确署名的条件沿用。任何受限 CIF 或原始数据不进入 Git。

## 4. v1 → v2 二次审计（已执行）

| 口径 | v1 | v2 |
|---|---:|---:|
| 候选记录 | 1891 | 1891 |
| 全目录非生成几何/SG 去重组（含待审组） | 1609 | 1609 |
| Core/Related | 89 | 89 |
| 实验来源组 / 计算来源组 | 36 / 53 | 36 / 53 |
| 训练候选去重组 | 13 | 47 |
| 实验来源候选（有序/平均占位） | 13 / 0 | 13 / 13 |
| 计算来源候选（本地，具署名及来源条件） | 0 | 21 |
| 已知结构开发验证候选（条件资格） | 0 | 47 |
| 认证未见结构评价组 | 0 | 0 |
| 正式数据划分 | 0 | 0 |

新增 34 组：19 个部分占位代表全部通过 GSAS-II 原子/占位保留和 nominal 反射计算，16 个同时通过保守几何及 BO₆ 核验，其中 13 组许可符合、3 组出版社数据条款未确认；3 组短距离分裂位点继续 HOLD。27 个 Matminer 来源许可候选中，21 个通过更严格的独立结构核验，6 个因对称容差敏感或短距离留待结构复核。没有仅靠曝光放宽批量准入。

47 组候选覆盖：正交 5、四方 8、三方 15、立方 16、单斜 2、三斜 1、六方 0。PZT 8 个实验来源候选（包含高温立方相，不代表全部室温物相）；KNN 2、BNT 3 个实验及 1 个计算；PNN-PZT、PLZT、BNT-BT 仍无候选。16 个计算候选属于 Other ABO₃ 相关域，不应当冒充 PZT 等直接目标。25 组预训练已见/等价、6 个近邻、16 个尚未认证未见；21 个保守谱系块。剩余 42 个目标组：来源条款 22、几何/对称/拓扑 13、分裂位点几何 3、相标签/匹配 2、压力测试专用 2。

小规模、限定已有材料的探索性 Sim-to-Real 迁移在数据候选层面具备条件，但正式训练与验证视图方案仍需授权、来源/样品独立复核和实验域标签确认；无 PNN-PZT/PLZT 覆盖，不能宣称完整实际应用已经解决或实测泛化已证实。优先补目标配比、室温物相、标签缺口与实际使用范围，不追求形式上的全七晶系数量。

## 5. 本地审计与复现

现有 PIEZO-Synthetic 根 manifest.csv 是权威清单。历史 v1 审计文件原样留存，其 v1 manifest 快照和历史 v2 审计矩阵、逐组变化、来源权限及两个物理核验收据位于 gen4_3_audit/revision_v2。候选数量按去重组计算；仅对实际检查的代表放行，不自动释放近重复别名。旧 HOLD 原因和 v1 各项判定均保留。历史 standalone_eval_excluded 字段仅指未见结构独立评价，不禁止已知结构开发验证。

执行入口：`scripts/audit_gen4_3_occupancy.py`（仅显式 --run 时进行有界 CPU 审计），`scripts/audit_gen4_3_piezo_catalogue_v2.py`（默认预览，--apply 才更新权威清单，--recheck-computed 可重检已有计算 payload）。历史 v1 全量程序在 v2 协议下 fail closed，防止覆盖 v1 收据或 v2 清单。24 个 A4 文件与 4 个旧冻结结构库文件按原 SHA256 核验。没有正式划分、训练、测试评分、批量生成、上传私有原始数据或改动其他代模型。

## 6. 定向结构补齐（2026-12-13，已执行）

在 v2 已核验资产基础上追加公开 COD CIF，保留原始文件、SHA256、出处与历史清单。独立实测标签审计结果仅存本地，不在公开仓库存放实验原始数据、样品信息或逐条标签。

| 口径 | v2 历史基线 | 当前累计 |
|---|---:|---:|
| 候选记录 | 1891 | 1901 |
| 非生成几何/SG 去重组 | 1609 | 1618 |
| Core/Related 几何组 | 89 | 98 |
| 实验来源 / 计算来源目标组 | 36 / 53 | 45 / 53 |
| 训练候选去重组 | 47 | 52 |
| 实验来源候选 / 计算来源候选 | 26 / 21 | 31 / 21 |

追加 10 个公开结构文件，5 个经来源、几何和占位检查准入（新增 4 个几何组、另 1 个已有未准入几何组以实验来源成为候选）：PbTiO₃ COD9011192（298.15 K，P4mm）、BiFeO₃ COD4336775（295 K，R3c）、PZT COD1560386（295 K，R3m）、COD1538393（R3m）及 COD2106319（R3c）。后两条未从 CIF 获得确切温度，不能全部宣称室温。3 个 PZT 混合占位结构通过有界 GSAS-II 原子/占位保留及 nominal F² 核验；3 个其他 PZT CIF 因分裂位点过近 HOLD，一个因标称与实占组成冲突 HOLD，PLT 非 PLZT 保留为储备。新候选仍不证明实验谱准确率。

当前候选覆盖正交 5、四方 9、三方 19、立方 16、单斜 2、三斜 1、六方 0。PZT 11、PbTiO₃ 2、BiFeO₃ 2、KNN 2、BNT 4。COD 精确元素组合查询未找到 PNN-PZT / PLZT；PNN-PZT 独立文献补充材料仅含晶格及相比例，不含完整原子坐标；PLZT 有结构文献线索但尚未获合格完整数据。不得用 PZT 或 PLT 代理冒充这两家族的真实 CIF。补充优先级：原作者 CIF、开放存档或经许可的完整晶体学表（坐标、Wyckoff、占位、温度、相组分）；多相文献模型只做明确标识的候选，不能作为单相样品真值。

现有根 manifest.csv 和 23 个派生家族清单已核对；历史 v2 收据保持不变，当前增量收据和覆盖矩阵位于 gen4_3_audit/targeted_supplement_20261213。执行入口：`scripts/audit_gen4_3_targeted_supplement.py`（仅 v2 基线可运行，生成暂存表）、`scripts/apply_gen4_3_targeted_supplement.py`（显式 --apply，核验基线及占位收据）、`scripts/verify_gen4_3_targeted_supplement.py`（读取现行清单和同步派生视图、核验冻结哈希）。不重跑历史 v2 --apply。已核验 28 个冻结文件及新 CIF 哈希。正式划分、训练及评分仍未授权；小规模迁移候选充足，但全目标范围与独立真实真值覆盖不足。

## 2026-12-13: Second admission review of the remaining 46 target groups

The previous 52-candidate snapshot is historical. After exact-source, licensing, symmetry, occupancy and nominal reflection checks, the current authoritative local manifest contains 1,901 records, 1,618 non-generated independent geometry/SG groups, and 98 previously classified Core/Related groups. Of these, 87 are local domain-training candidates (43 experimental-source and 44 computed-source); 35 newly recovered (12 experimental, 23 computed), 11 remain unadmitted. Five of those 11 have insufficient evidence of direct domain relevance; their original target classification remains historical, pending a separate relevance decision. No new CIF records, formal split or training.

- Smidt original MP endpoints: 23 exact original deposited structures verified using DOI 10.6084/m9.figshare.6025634.v4, DataCite version-specific CC BY 4.0, and Figshare deposited file size and MD5. A null license field in the Figshare API does not override the positive exact-version DataCite rights record. Require attribution and preserve provenance; no redistribution in this project. Four original endpoints from failed/defused downstream workflows pass geometry and stable symmetry checks; do not claim validated switching, energetic stability or experimental truth.
- IUCr scientific CIF data: bona fide scientific use with attribution per https://journals.iucr.org/services/copyrightpolicy.html; local research only. Three previously rights-held PZN/PZN-PT groups recovered.
- Six close split-site structures (three KNN, three PZT): compact mutually exclusive partial-site groups preserve total occupancy <=1 and same chemical site role; original coordinates and occupancies unchanged, BO6 connectivity checked with physical-site grouping for audit only. All 13 staged experimental structures pass nominal GSAS-II reflection checks, 12 admitted; production renderer compatibility/equivalence remains a mandatory pre-training gate. Average Bragg is not diffuse scattering or resolved disorder.
- KNN source R3m/R3c disagreement retains stable trigonal system only, excluded from space-group supervision. Independent 295 K Amm2 KNN recovered. Published cubic PZT coexistence component at 513 K is allowed only as isolated simulated component, never as single-phase measured truth.
- Remaining: 3 genuinely tolerance-sensitive crystal-system labels, 1 uncertain Matminer source/identity rights crosswalk, 5 insufficiently substantiated domain relevance (nitrates/carbonate/iodate), 1 KNN source identity/condition ambiguity, 1 PZT nominal/deposited composition conflict. No forced ordering or false labels.

The seven-system candidate coverage is triclinic 1, monoclinic 5, orthorhombic 17, tetragonal 13, trigonal 27, hexagonal 0, cubic 24. PNN-PZT and PLZT still have no admitted independent structures. Known-structure development is conditional on independent perturbation views; no certified unseen-structure cohort. Independent final measured spectra and protected sample/batch/derived-information boundaries remain unchanged. All 28 original frozen source hashes were verified.

Execution: `scripts/audit_gen4_3_remaining_groups.py`, followed by small nominal GSAS-II QA, then `scripts/apply_gen4_3_remaining_groups.py --apply` on the verified previous manifest only. Local audit directory `gen4_3_audit/reassessment_46_20261213` includes a complete 46-row decision ledger, prior manifest snapshot, source rights evidence, physical and nominal reflection checks, candidate and coverage matrices. Historical audit snapshots remain immutable.

## 7. GTIIT PIEZO measured-data inventory and Category II records (current v0.9.8)

The current local PIEZO inventory is v0.9.8: **156 primary scans** plus one auxiliary Zoom-in record ([private sample]), which remains linked to its parent and excluded from primary-scan/category counts. Current primary-scan counts are **Category I 135, Category II 21, Category III 0**. The immediately preceding v0.9.7 snapshot remains immutable at 152 primary scans (Category I 134, Category II 18, Category III 0).

Category I denotes a supported dominant crystal-system label; it does not require proof of absolute single-phase purity. Unconfirmed minor contributions should remain caveats and must not automatically force Category II. Category II includes supported target-phase coexistence and unresolved low-symmetry/multiphase competition; it is not synonymous with unusable data or confirmed foreign impurity.

The four recovered historical PZT scans are assigned to one unallocated same-lab cross-instrument group; one is tetragonal-dominant (Category I), and three are Category II. See the aggregate project note. Do not allocate scans from this group across splits.

The primary research task remains crystal-system recognition. Category II records can support evaluation of whether the predicted crystal system corresponds to a physically supported constituent/main phase, while preserving coexistence uncertainty. Do not silently convert a mixed-phase sample into a unique phase-fraction or space-group label. The private local evidence ledger and original scans remain local; do not copy sample-level private provenance into public materials.

Current authoritative local release: _local/piezo_dataset_20261213_v0_9_8/ (manifest, evidence ledger, Category I/II review tables, phase decisions, report and validation receipt). Current pointer: _local/PIEZO_DATASET_CURRENT.json. Historical versions remain immutable.

## 8. PIEZO Phase-Anomaly Warning (PAW) PoC v0.1 (2026-12-13)

> **PAW MODULE RETIRED; THE FOLLOWING IS HISTORICAL ONLY.** The owner discontinued the standalone PAW module and CIF/host-reference deployment path. Do not treat the experiments below as active product requirements or continue PAW optimization/integration without a new explicit decision. The primary task remains crystal-system prediction.


The user-facing module has exactly two states:
- No apparent phase anomaly ? ???????????
- Phase anomaly suspected ? ??????????

This is a risk warning only. It does not identify the phase, diagnose impurity chemistry, estimate phase fractions, or replace phase adjudication. Do not expose a third state.

A frozen-feature feasibility PoC reuses GEN4 V3.1 without training or modifying its Encoder, seven-class head, benchmark, or splits. It analyzes 152 independent primary scans: Category I=134 reference candidates, Category II=18 known warning-positive cases, Category III=0; one auxiliary Zoom-in is excluded. Each query's Category-I reference pool excludes its own sample_group.

The strongest individual exploratory signal is kNN feature distance (AUC 0.955), followed by LOF-like local density ratio (0.925) and diagonal Mahalanobis distance (0.887). Frozen softmax confidence (0.454) and normalized entropy (0.290) are not suitable standalone warning triggers. A provisional OR rule across group-excluded 95th-percentile Category-I thresholds for kNN, LOF-like density, Mahalanobis distance and top-2 class competition flags 14/18 Category II cases (77.8%) and 15/134 Category I reference candidates (11.2%). [private sample] and [private sample] are both flagged. Four Category II cases are missed.

Category I is a reference candidate pool, not a certified anomaly-free negative set; its 15 alerts must be treated as review candidates, not confirmed false positives. The PoC is not an independent external validation and thresholds are not deployment-ready. Preserve the two-state user interface while continuing validation. Local artifacts are in _local/piezo_phase_anomaly_warning_20261213/. See PAW_v0.1_audit.json for detailed metrics and limitations.

## 2026-12-13: PAW v0.2 group-calibrated warning optimization

The user-facing contract remains exactly two states: **No apparent phase anomaly** / ???????????; **Phase anomaly suspected** / ??????????. v0.1 artifacts and results remain immutable for comparison.

v0.2 reuses the frozen GEN4 V3.1 Encoder features; no retraining, checkpoint changes, source-label edits, benchmark changes or split changes. It removes top-2 classifier competition from the anomaly decision because class ambiguity is not physical evidence of a second phase. The risk score is the maximum of out-of-sample-group empirical percentile ranks for kNN feature distance, LOF-like local density and diagonal Mahalanobis distance. Calibration is performed on the **maximum scan score per pure Category-I sample_group**, not on 134 scans treated as independent negatives. Four mixed I/II groups are excluded from negative calibration.

At the selected conservative 90th-percentile group-maximum operating point (60 pure-I calibration groups; threshold 0.984962), v0.2 flags 4/134 Category-I scans (3.0%) and 11/18 Category-II scans (61.1%). At group level it flags 4/60 pure-I groups (6.7%) and detects 11/17 positive-or-mixed groups (64.7%). Group-bootstrap 95% intervals: pure-I group alert rate [0.015873015873015872, 0.13559322033898305]; positive-or-mixed group detection [0.4, 0.875].

This trades sensitivity for substantially fewer alerts than v0.1's four-metric OR rule. It is a more defensible conservative operating point, not a final optimum. Category I is not certified anomaly-free, and novelty can reflect unusual chemistry or domain shift rather than phase impurity. Seven Category-II scans are missed at this operating point. The threshold sweep is saved as PAW_v0.2_threshold_sweep.json. Continue by auditing false alerts and misses against original diffraction patterns and sample provenance; do not train or change the frozen encoder based on these 152 samples.
