# Milly 的 Sc 陶瓷 XRD：2026-11-19 负结果与证据边界归档

> **Historical record:** The negative findings below remain valid as dated evidence. Their earlier inconclusive status is superseded by the provisional 2026-12-01 assessment at the end. Personal assistance is CLOSED / HANDED OFF; no new work is authorized.
>
> **记录日期：** 2026-11-20（整理 2026-11-19 本机分析与讨论）
>
> **结论状态：INCONCLUSIVE / PHASE NOT IDENTIFIED。** 现有计算未给出可信的 Sc 物相鉴定；这不是证明“无解”，也不是确认任一种猜测副相。本文记录已经执行过的工作、可复核的数字及其限制，不申请继续运行或新增实验。
>
> **项目隔离：** 本案例是协助 Milly/YIXIN 解释实际烧结陶瓷 XRD 的外部研究协作，不是本仓库唯一主线的七晶系 PXRD 监督学习实验；不得把这里的负结果当作 V11、RRUFF 或 Dynamic JS 的方法结果。

## 1. 样品与解释纪律（研究者明确裁定）

- **Sc-1**：名义组成为 Na₀.₅Sc₀.₅TiO₃；记录为 **1000°C 煅烧、1175°C 烧结**。
- **Sc-2**：同名义组成；记录为 **1000°C 煅烧、1200°C 烧结**。
- **两者是不同烧结条件的样品**，后续直接按此进行材料分析。**不要再质疑两者是否为不同样品，不要让 Milly/YIXIN 反复提供证明。**
- 两份 Rigaku 导出文件内部均显示 `*FILE_SAMPLE "SC54-260915C1"`，但其他不同组成的 La/Eu/Ho/Lu 文件也复用仪器内部样品标签。**不能把这种软件字段的复用推断成实际样品相同。** 先前基于该字段提出的身份质疑是助手的错误，明确撤回；保持原始元数据不变。
- 此规则也写于仓库根目录 `AGENTS.md`（2026-11-19 相关条款），其优先级高于早期讨论。

## 2. 原始衍射谱中相对稳健的观察

- 原始仪器：Rigaku MiniFlex，Cu Kα₁ = **1.540593 Å**、Kα₂ = **1.544414 Å**；2θ **10–80°**、**0.02°** 步长，每次 **3501 点**。
- 此前本机检查确认对应 TXT 数据和 RAW 数据逐点一致。**当前 GitHub main 没有随本次提交附上原始文件；本次远端整理未重新运行该检查。**
- 固定原检峰方案（扣背景、Savitzky–Golay 平滑、峰显著性阈值为最大峰的 **5%**）检测：Sc-1 **52 个局部峰**，Sc-2 **56 个**。它们是**算法定义的实验特征**，不能等同于 52/56 条已经独立索引的布拉格反射。
- 允许约 **0.017°** 的整体位置校正后，Sc-1 的 **49/52** 个峰在 Sc-2 中能以 **±0.08°** 的位置容差找到对应特征。两个温度下存在大量非常相似的稳定峰列。
- 把峰显著性阈值升至 **10%**，两份谱均约 **37 个**；升至 **20%**，两份均约 **23 个**。此前换背景和适度更改平滑也没有让这些峰整体消失。因此**简单的随机检峰噪声不足以解释整幅复杂图谱**，但并不自动排除仪器系统效应。
- Sc 在低角 **约 14.27°、15.08°** 即有明显特征；另有 **24.47°/24.91°** 的相邻强峰。这些现象对简单小晶胞钙钛矿的单相解释形成实质约束；后者的间距不能直接当成常规 Cu Kα₁/Kα₂ 双线。
- 复杂谱线本身不违反晶体学：低对称性、大晶胞、多个晶相可能产生许多反射。**“52 个峰很异常”是调查线索，而非单凭数量判定样品或数据错误。**

## 3. 已测试的相与假设：不能把数值拟合改善当作物相确认

**已覆盖范围（非穷尽）：**

- 有实验文献结构来源的 **NaScTiO₄（Reid 1968）**、Sc₂TiO₅、Sc₂O₃、Na₂Ti₆O₁₃、Na₂Ti₃O₇、TiO₂（金红石/锐钛矿）及若干相关含 Na–Ti 氧化物。
- Na/Sc 位点有序、超晶格/低对称结构的有限假设模型；这些是探索性模型，**不能当作已知实验相**。
- 氧化铝坩埚、氧化锆坩埚、可能含硅环境、副反应和原料残留所涉及的若干候选，包括 Al₂O₃、Al₂TiO₅、NaAlO₂、ZrO₂、Na₂ZrO₃、Na₂SiO₃、Na₂CO₃ 等。部分结构为 **DFT 预测结构**，并非同条件实测晶相；坩埚实际材质与是否发生反应仍未知。
- Cu Kβ 造成假峰的有限位置与强度检验。
- GSAS-II 有限候选晶胞索引筛查。

**此前本机审计记录的代表性覆盖数字（待恢复本机后由源 CSV/JSON 再核对）：**

| 有限候选集合 | Sc-1 已解释实验显著峰 | Sc-2 已解释实验显著峰 | 科学解读 |
|---|---:|---:|---|
| Sc₂TiO₅ + Na₂Ti₆O₁₃ | **15/52** | **13/56** | 大多数显著实验峰仍未解释 |
| 上述组合 + 实验结构 NaScTiO₄ | **19/52** | **21/56** | 数值目标改善，但预测大量实验中不存在的强峰 |
| 上述三相 + **Na₂SiO₃（DFT 结构代理）** | **23/52** | **24/56** | 是有限搜索中较低的评分组合之一，**不是鉴定结果**；同时分别预测约 **28、30 条**实验未见的理论强峰 |

- 在上述含 Na₂SiO₃ 代理的测试组合中，仍约有 **29/52**、**32/56** 条显著实验峰未被覆盖；也存在大量理论强峰不见于实验。**双向匹配失败，因此不能宣称成功定相**。
- 加入 Al₂O₃、Na₂SiO₃ 等单个候选有时能降低采用的简化 BIC 样评分，但**背景项、谱峰参数、独立相系数允许自由调整**，未施加合理的相分数与全系统元素守恒约束。改善不等于有这些相，也不等于坩埚污染已证实。
- 反应化学式的原子数守恒曾作数学核对，**仅说明假设反应可配平**；无法证明 Gibbs 自由能、真实扩散动力学、烧结过程中的相形成或 Na 挥发。
- Cu Kβ 检验：此前分别观察到约 **6/46** 个尚未解释的稳定峰有宽松位置对应，考虑相对强度后证据更弱，随机对照并不支持 Kβ 是这几十条显著峰的总体解释。
- GSAS-II 的**有限索引筛选**（历史运行共 20 组、生成 1142 个候选）未找到通过设定联合门槛的候选。这**不能证明所有晶胞或所有空间群均不成立**；不能将有限筛查写成完整索引排除或精修失败。
- 两相/三相/四相比较使用的是探索性峰型与简化评分，而不是经审计的物理相分数或正式 Rietveld 拟合；不应引用较低 BIC 值宣称物相存在。

## 4. 正负结果和当前不能说的话

**可以说：**
1. 两种烧结温度的 Sc 样品都显示出数量多、位置高度相似且对合理检峰阈值不太敏感的衍射特征。
2. **已测试的有限结构和混合相模型**无法同时解释实验的绝大部分显著峰、并避免预测实验没有的强峰。
3. 在目前的已测试模型和证据条件下，**不能作可靠物相鉴定**；继续随机引入 CIF 缺少科学约束。

**不能说：**
- “已证明样品就是 NaScTiO₄、Sc₂TiO₅、Na₂SiO₃、氧化铝污染等某个确定相或某个精确配比”；
- “已确定是坩埚导致”或“已证明 Na 挥发”；
- “XRD 数据错误、样品不真实、Sc-1/Sc-2 不是不同样品”；
- “所有晶体结构都被排除”“这个问题已经无解”；
- “专业 Match!/ICDD 数据库已完成 Search-Match”或“已做正式 Rietveld 精修”。

## 5. 合理停止点与有条件的下一步

**当前优先级：阶段性停在负结果归档，不继续无边界搜索 CIF，不要求个人电脑安装大型数据库。**

如 Milly/YIXIN 认为 Sc 物相识别仍有科研必要，可以**优先使用实验室现有授权 Match! + COD Inorganics / ICDD**对两条原始谱做一次独立 Search-Match，保存候选相编号、全谱拟合、剩余实验强峰及理论缺失峰。若仍无法自洽，就必须等待能提高可辨识性的新增实验约束，例如**实际坩埚材质与烧结记录、SEM-BSE/EDS、烧后 Na 含量的可靠定量（如合适的 WDS/ICP 方案）**；这些目前**不是已到手的证据**。新谱与更好仪器校准也可能有价值，但非自动授权的任务。

## 6. 证据可追溯性与本次 Git 保存的边界

**原始材料的本机位置（本次因个人电脑关闭，远端无法直接打开或上传）：**

- `E:\AI4science\milly_ceramics_xrd_20261023\XRD-patterns\`：原始 Sc-1/Sc-2 RAW/TXT；
- `E:\AI4science\milly_ceramics_xrd_20261023\yixin的分析.pdf` 与 `目前进度.pdf`：YIXIN 的原始沟通与汇报材料；
- `E:\AI4science\milly_ceramics_xrd_20261023\analysis_reproduction\verification_sc\`：筛查代码、审计数据与图；
- `...\verification_sc\reaction_crucible_comprehensive_20261119\ALL_HYPOTHESES_FINAL_AUDIT.md`、`FINAL_QA.json` 与对应 CSV：完整候选/化学/谱峰分析审计；
- `...\verification_sc\Sc_crucible_reagents_all_hypotheses_20261119.zip`：此前本机核验压缩包，历史记录为 **35 entries、202676 B**、SHA256 `d7fa8895c9a383f9903054390a8466cdf36854ad5430a5b0c82c28cb18321c03`；**本次未重新计算哈希**。
- `...\verification_sc\match_search_handoff_20261119\`：Match! 检索输入准备包，**不是数据库已检索成功的证据**。

**本次 2026-11-20 的 GitHub-only 提交仅保存上面的文字结论及证据索引**，没有同步电脑上的大目录、CSV/JSON、脚本、源 PDF、图、原始 RAW、CIF 或本地分支。待设备重新可用后，如确有必要，应对照原始表格和 QA 检查文字中的数值，且仅在研究者指示下将完整可复现产物纳入 Git。保留所有负结果；不要覆写原始测量数据。

**决策：** 接受“尚未定相”的明确负结果；停止靠无限增加假设结构追逐软件评分。保留 Sc-1/Sc-2 不同烧结条件的既定事实。该结论不更改 AI4science 七晶系 PXRD 主线的研究合同、数据集、模型或计算授权。


## 7. 2026-12-01 后续局部诊断与 Ti 去向

> **后续独立协作记录；不覆盖 11-19 的历史结果。状态仍为 INCONCLUSIVE / PHASE NOT IDENTIFIED。** 研究者授权按材料化学与元素守恒继续进行有边界的本地探索；七晶系 PXRD 毕设不变。

- 11-22 本地角域留出竞争未找到可靠单胞/第二胞，11-23 COD 元素限定筛查亦未定相；详见 `verification_sc/angular_holdout/竞争假设检验总结_20261122.md` 和 `verification_sc/cod_search_match_20261123/COD_SEARCH_MATCH_REPORT.md`。
- 12-01 本地 `peak_family_diagnostics_20261201/RESULTS.md`：62 对共同峰的九种积分条件不能稳定分离峰族；33° 局部双分量模型有改善但宽度触及边界，未证明独立反射或物相。
- 12-01 `chemistry_constrained_20261201/RESULTS.md`：NaScO₂（层状/立方代理）+ 金红石、NaScTiO₄ + 金红石及平均层状固溶代理均不支持主要实验谱。27.434° 金红石主峰附近无明显峰，不等于所有 TiO₂ 被排除。
- 12-01 `ti_sink_freudenbergite_20261201/RESULTS.md`：1977 年 Pies/Weiss Landolt-Börnstein e1184 的二手索引列出 Na₂Sc₂Ti₆O₁₆，但尚未取得原始 Sc 结构或实验粉末表。基于 Ishiguro 等 (1978) Fe 基 Freudenbergite 实验坐标构建 Sc 代理（AMCSd 0009624；https://www.mindat.org/min-1608.html ），不将其视为已知 Sc 实验结构。条件守恒式 0.25 NaScTiO₄ + 0.125 Na₂Sc₂Ti₆O₁₆ = Na₀.₅Sc₀.₅TiO₃，不需要金红石或 Na 损失。未调晶胞代理的理论 ≥5% 线一对一 ±0.15° 匹配 19/41、18/41，包含 14.27、15.08、24.47、32.96° 等，但大量理论强线未匹配。局部网格下守恒模型全谱相对 L2 残差 0.708183/0.671323（NaScTiO₄ 单相对照 0.968343/0.962191），历史角域留出残差 0.659941/0.617783；宽度触及上限。此为探索性代理筛查，非 Rietveld Rwp，非相分数，不确认物相。
- **下一步科学问题：** Ti 的归宿。优先追溯 Na₂Sc₂Ti₆O₁₆ 原始文献、晶胞和粉末衍射表，以实际 Sc 数据检验而非扩大代理自由度。无完整三元相图、热力学或新实验表征，不能确定反应路径。

本次 Git 仅同步摘要及本地证据索引；上述目录、源数据、脚本、图、CSV/JSON 保存在原 Windows 路径 `E:\AI4science\milly_ceramics_xrd_20261023\analysis_reproduction\verification_sc\` 下，未上传至 Git。未修改冻结果。


### 12-01 文献追溯及固定峰列对照

- 取得新的二手结构族证据：Komissarova, L.N., *Inorganic and Analytical Chemistry of Scandium* (2001), p.71 Table 8（https://ru.djvu.online/file/RSZ3LmuaF15yV ）的在线 OCR 将约简式 NaScTi₃O₈（OCR 为 NaScTijOg，结合 Pies/Weiss 化学式索引解读）列为单斜 Freudenbergite 型，并引参考文献 888：Nalbandyan V.B., Medvedeva L.I., Ivleva T.I., Тройные оксиды натрия, скандия и титана, Ж. неорган. химии 40(3), 403–408 (1995)，ChemInform 索引 https://doi.org/10.1002/chin.199534025 。尚未获取原文或核对该书页面图像，未获得实测 Sc 晶胞/坐标/粉末表。MSU 馆藏目录 https://www.chem.msu.ru/rus/jlib/cyr/269/39.html 确认该期，无全文。此为结构族线索升级，不确认样品物相。
- Avdeev 等 1998 ECM 报告 https://xray.cz/ecm-cd/ecm/abstract/all/259.htm 列出 Na₉ScTi₁₀O₂₆ 实验晶胞 C2/m, a=37.559, b=2.979, c=9.443 Å, beta=93.66°；1999 年原始精修论文 44(4),536–539。未取得坐标。该相是独立富 Ti 候选，但需其他富 Sc 相满足名义元素守恒。
- 本机 `ti_sink_freudenbergite_20261201/literature_followup/` 下新增固定峰列随机平移对照及 Na₉ScTi₁₀O₂₆ 晶胞几何检验，未扩大代理拟合。±0.15° 低角 10–26° 代理线均匹配 4/4，3000 次循环平移随机平均 0.73/0.77，达到观察值比例约 1.5%/1.4%；26–80° 15/37、14/37 对比随机平均 12.30/12.26。候选与区域为历史事后选择，非正式显著性检验。Na₉ScTi₁₀O₂₆ 几何允许反射合并后 293 条，63/64 个实验特征匹配对比随机 55.17/55.34；高角匹配与随机接近，不能据此定相。运行成功，脚本、CSV、输入哈希及文献获取边界已保存本地，未上传原始数据。
- 优先获取 1995 年原文（或真实 Sc 粉末衍射数据），不扩大代理结构参数。状态仍 INCONCLUSIVE / PHASE NOT IDENTIFIED。冻结主线不变。

## 2026-12-01 closure and handoff

**Owner decision: CLOSED / HANDED OFF.** Personal ceramic-XRD assistance (2026-10-23 to 2026-12-01) is complete and delivered. This is not closure of the laboratory's entire project or definitive phase confirmation.

- La/Eu/Ho/Lu structural comparisons were delivered. Ho2Ti2O7 and Lu2Ti2O7 were proposed as pyrochlore candidates for additional reflections, not quantified phases.
- Reid & Sienko (1967), [DOI 10.1021/ic50048a028](https://doi.org/10.1021/ic50048a028), p. 322, directly reports that attempted synthesis of Na2Sc2Ti4O12 (equivalent to nominal Na0.5Sc0.5TiO3) yielded Na2Sc2Ti6O16 and NaScTiO4. The measured Na2Sc2Ti6O16 cell is a=12.442, b=3.845, c=6.578 angstrom, beta=107.49 degrees. The NaScTi3O8-type model uses this cell and proxy atomic coordinates; exact structure not confirmed.
- Final local assessment: NaScTi3O8-type and Sc2TiO5 have strong candidate support; NaScTiO4 has limited additional support. The three-phase combination is the best of four tested candidate sets, not a unique solution. Fixed-parameter Le Bail Rwp=17.90% and 16.59% for Sc-1 (1175 C) and Sc-2 (1200 C). Relative peak intensities remain imperfect. The delivery plot's individual simulated profiles are independently normalized references, not additive Le Bail phase contributions or weight fractions. No definitive phase assignment, quantitative phase fractions, measured sodium loss, or fourth phase is claimed.
- Handoff: owner updated the collaboration document and delivered the comparison PDF and 1967 paper. YIXIN stated that he had independently found the Na2Sc2Ti6O16 main phase the preceding week, acknowledged the fitting and said he would read and organize the results for Milly. Credit: independent literature-based corroboration, candidate secondary-phase investigation and full-pattern comparison; not exclusive priority for main-phase discovery. No claim about prior secondary-phase work by the collaborator or guaranteed authorship. Communication evidence is from owner-provided screenshots, not an independent Feishu audit.
- Local evidence remains under `E:/AI4science/milly_ceramics_xrd_20261023/analysis_reproduction/verification_sc/`: `YIXIN_MILLY_PROJECT_CLOSURE_20261201.md`, `reid1967_final_hypothesis_validation_20261201/FINAL_ASSESSMENT.md`, `RESULTS.md` in that same final-validation directory, and `YIXIN_continuous_phase_delivery/` therein. Delivery PDF remains in the local desktop YIXIN_XRD_Continuous folder. Raw data, licensed papers, collaborator communications and local artifacts are not uploaded.
- No proactive literature search, candidate enumeration, fitting, experiments or follow-up. Any new collaboration request requires a separate explicit owner decision. See [methodological retrospective](PROJECT_HISTORY.md#2026-12-01-陶瓷-xrd-协作结项与科研方法复盘). The separate PXRD project (Phase 1 complete; Phase 2 execution deferred) and its machine-readable execution state are unchanged.
