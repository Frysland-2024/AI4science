# PXRD 项目结果评价与汇报规范

**状态：** 当前有效，适用于 `Frysland-2024/AI4science` 的 PXRD 同源关系监督分类项目  
**首次生效：** 2026-08-28  
**汇报边界修订：** 2026-09-13  
**对外成果表达修订：** 2026-12-02

**2026-12-04 scope clarification:** All presently reported V9 results and supplements are Phase 1 interim evidence, not sufficient for a standalone paper. Potential scientific value of the observed gains does not imply manuscript readiness. Only completion and review of Phase 2 (V10-V11) results establishes the complete research contribution for paper writing. See [current state](../CURRENT_STATE.md).

## 1. 总原则

项目的主科学判断回答：

> 模拟 OOD、RRUFF few-shot、CNRS 第二真实域、多 seed、逐类行为和必要的可靠性证据，是否共同支持 JS 比匹配的 Dynamic ERM 更稳健？

本项目从 2026-09-13 起正式采用：

```text
Tier A — XRD community-standard performance：必须汇报
Tier B — supporting scientific evidence：按需要汇报
Tier C — strict statistical audit：本地保存，不做常规汇报
Tier D — engineering / reproducibility：本地保存，不做结果汇报
```

> **常规科研汇报只使用 Tier A + Tier B。**  
> **Tier C + Tier D 留在本地 JSON / CSV / audit / config / log / code 中，用于审计、复现和排障。**

这里的“常规汇报”包括：论文 Results 主文、项目总结、技术报告和对外 README headline。

Tier C / D 只有在审稿人、读者或内部核查**明确询问统计审计、复现或工程执行问题**时才调出。

---

### 1.1 对外成果表达：优先相对基准提升（2026-12-02，owner decision）

对申请材料（CV、Form 4、研究计划中的既有成果）、项目简介、汇报 PPT、摘要及简短 headline，**默认优先报告相对于匹配基准模型的相对提升（relative improvement over the baseline），而不是单独报告绝对分数或百分点差**。明确基准、指标、实验域及必要的评价条件；百分比必须注明是 relative improvement，不得混淆为 percentage points。

对越高越好的指标，relative improvement (%) = 100 × (proposed − baseline) / baseline。当跨数据预算总结时，默认先用各预算的模型平均分计算相对提升，再对预先定义的全部预算等权平均；注明平均口径，不只挑选最有利的预算。基准为零时不计算相对提升。正式科研结果表、图及复现材料继续完整保留基准/改进模型绝对值、百分点差及适用的不确定性；在绝对性能较低或其他重要限制影响解释时，不得用相对百分比掩盖该限制。

**已核实的 PXRD 表达示例（匹配 Dynamic ERM vs Dynamic JS，非新实验）：**

| 实验 | 指标与预算 | 各预算相对提升 | 等权平均相对提升 |
|---|---|---|---:|
| 模拟域母结构预算补充实验 | 单因素 OOD Macro-F1；10/25/50/100% 独立训练母结构 | 12.99% / 9.96% / 7.18% / 8.35% | **9.62%（约 10%）** |
| RRUFF-301 真实域历史 few-shot | locked-test Accuracy；每类 1/2/5 个标注样本 | 12.85% / 15.65% / 15.86% | **14.79%（约 15%）** |

数据来源：[母结构预算原始结果 JSON](../../xrd_robustness/reports/parent_budget_efficiency/results.json)、[RRUFF-301 few-shot 原始结果 JSON](../../xrd_robustness/reports/rruff301_fewshot_results.json)。两个百分比是不同指标、不同任务的预算等权平均，不能合并为一个总提升。

推荐简洁英文表述：

> Compared with the matched baseline, the proposed method achieved average relative improvements of approximately 10% in simulated OOD Macro-F1 and 15% in real-domain few-shot classification accuracy across the respective data budgets.

边界：模拟域证据来自已使用 Test 的 post-main 补充实验，说明相同预算下性能提高，不证明节省了多少母结构；RRUFF-301 是已完成的历史 few-shot 证据，不是 zero-shot 或当前正式外部基准，且绝对准确率仍有限。此规则仅改变表达优先级，不改变冻结结果、评估协议、项目状态或科研贡献归属。


### 1.2 发表价值的评价尺度：约 5 个百分点不是天然不足（2026-12-02，owner decision）

**不以主观设定的最低提升幅度否定科研成果。** PXRD / XRD 机器学习领域已发表工作中存在约 5 个百分点的分类性能改善；这种量级可以成为有意义的研究结果，但不是通用发表门槛或录用保证。评价应结合科学问题、方法贡献、匹配基准、公平评估、稳定性、外部域证据及局限性。

同行文献参照（非同一 benchmark，不作直接性能排名）：

- Schopmans, Reiser & Friederich, *Digital Discovery* 2 (2023), 1414–1424, [DOI: 10.1039/D3DD00071K](https://doi.org/10.1039/D3DD00071K)：可检索论文正文显示 ResNet-10 与 ResNet-50 的 ICSD test accuracy 分别为 73.4% 与 79.3%，即 +5.9 pp；这是架构规模比较，不等同于本项目的同源关系监督对照。
- *Interpretable X-ray diffraction spectra analysis using confidence evaluated deep learning enhanced by template element replacement*, *npj Computational Materials* 11, 281 (2025), [DOI: 10.1038/s41524-025-01743-x](https://doi.org/10.1038/s41524-025-01743-x)：可检索的出版方摘要报告分类准确率改善约 5%；仅凭摘要不能确定是相对百分比还是绝对百分点，不将其记作 +5 pp。
- Owner 提供的其余待核验线索：Oviedo et al. (2019)、Tiong et al. (2020)、opXRD (2025)，以及 Schopmans et al. 其他比较中的提升数值。正式引用前核查原文、实验条件和计算口径；本轮未能打开上述两篇论文的完整出版方正文，以上核对限于可检索正文片段、表中数值及摘要。

**本项目的评价修正：** 冻结的五组 matched-seed Dynamic ERM vs Dynamic JS 模拟单因素 OOD 主结果为 Macro-F1 0.65074 → 0.70534（+5.46 pp），不应仅因增幅约 5 pp 而低估其潜在发表价值。结合 RRUFF-301 few-shot、CNRS-318 及各自证据边界评价完整方法贡献；不得将 Macro-F1 与同行 Accuracy 视为同一指标，也不得据此保证发表或声称优于同行。保留 §1.1 的相对提升表达规范，同时保留绝对值、百分点及必要的不确定性。

本记录仅修正科研评价尺度，不改变冻结结果、项目状态、论文尚未就绪、V11 DEFERRED 状态或实验执行授权。

---

**2026-12-04 literature role clarification:** the Schopmans architecture contrast and Xing TER improvement are Phase 1 Related Work/Discussion references only. They are not Phase 2 real-domain score targets, not a publication threshold, and do not require reproduction or new experiments. See [scientific narrative](PXRD_SUPERVISION_FRAMING.md). Phase 2 uses the separate RRUFF literature comparison pool; preserve the distinction between relative improvements and percentage points, and between space-group and crystal-system tasks.

## 2. Tier A — community-standard performance（主结果层）

主结果优先使用：

- Macro-F1 / F1；
- Accuracy / top-1 Accuracy；
- 天然类别不平衡时的 Balanced Accuracy；
- percentage-point improvement；
- few-shot learning curve 与 label efficiency；
- per-class precision / recall / F1、support 和 confusion matrix；
- profile-wise XRD perturbation performance；
- 仅在候选检索或大类别任务需要时使用 Top-k Accuracy。

这一级回答的是：

> **模型到底是不是更会分析 XRD。**

### Simulated OOD

- Primary：mean single-factor OOD Macro-F1；
- 同时报告 Accuracy；
- 报告绝对值和百分点提升；
- profile-wise 结果和 confusion / per-class behavior 用于说明改善发生在哪里；
- 当前 headline：`0.65074 → 0.70534`，mean paired Δ `+0.05460`（`+5.46 pp`）。

### RRUFF-301

- 角色：平衡、人工整理真实域上的 few-shot adaptation / label efficiency；
- K=1/2/5 分别报告 Macro-F1、Accuracy 和百分点差；
- 主图：K-shot learning curve；
- zero-shot 只作诊断起点或补充结果，不支配真实域叙事；
- 因数据已平衡，Balanced Accuracy 不必成为 headline。

### CNRS-318

- 角色：天然不平衡的第二独立真实域，冻结模型 zero-shot external evaluation；
- 类别 support：`21 / 87 / 77 / 41 / 33 / 12 / 47`；
- 主表至少报告 Macro-F1、Balanced Accuracy、Accuracy；
- 同时报告 per-class F1 与 support；
- 当前 performance picture：seed-level Macro-F1 `0.188372±0.026336 → 0.207085±0.021336`，mean paired Δ `+0.018713±0.006754`；pooled Macro-F1 `0.191176→0.209119`、Balanced Accuracy `0.218225→0.238777`、Accuracy `0.200000→0.210063`。

---

## 3. Tier B — supporting scientific evidence（支持结果层）

Tier B **属于可汇报结果**，但它必须服务于 Tier A，而不能替代 Tier A。

使用：

- mean ± sample standard deviation；
- matched-seed 方向一致性，例如 5/5；
- worst-class F1；
- representative failure analysis；
- paired-view consistency / flip rate / confidence variation；
- ECE；
- NLL；
- Brier score；
- predictive entropy；
- confidence behavior；
- 必要时的 uncertainty / rejection analysis。

这些指标回答：

> **主性能结果是否稳定？是否伴随更合理的概率行为？机制证据是否与性能方向一致？**

其中：

- mean ± SD 和 5/5 seed 可以和 Tier A 主指标一起出现；
- failure analysis、per-class behavior 非常值得在 XRD 论文/汇报中展示；
- ECE/NLL/Brier 只说明 probability quality，不是 PXRD 分类社区的主成绩；
- JS consistency / flip rate 等只作为机制支持，不能替代 Accuracy / F1。

CNRS 可以表述为：

> performance improvement is accompanied by improved calibration / probability quality.

当前 pooled ECE `0.682570→0.612420`、NLL `8.319988→6.118566`、Brier `1.433841→1.315606`；绝对 ECE 仍高，说明改善并未消除 sim-to-real reliability gap。

---

## 4. Tier C — strict statistical audit（内部审计层）

包括：

- parent-level paired bootstrap；
- class-stratified paired bootstrap；
- 95% confidence interval；
- paired-seed difference distribution；
- per-class uncertainty；
- uncertainty decomposition；
- p-value（若未来使用）。

### 汇报规则

> **Tier C 默认不进入常规科研汇报。**

保存位置：

- 本地/仓库 JSON；
- CSV；
- analysis output；
- audit report。

只有在以下情形调出：

- 审稿人要求统计不确定性；
- 读者或审稿人专门询问统计证据；
- 内部审计；
- 复核某项结果是否稳定。

`CI crosses zero` 的正确含义仍是：在该 resampling model 下效应估计存在较大不确定性。它不自动等于实验失败、方法无效或 Tier A/B 结果作废。

CNRS 修正后的 class-stratified paired-parent 95% CI `[−0.009339, +0.046107]` 应继续永久保存，但**不放在 headline 结果表或 Results 主表里**。

---

## 5. Tier D — engineering / reproducibility（工程与复现层）

包括：

- hashes / manifests / run records；
- checkpoint SHA；
- exact seed IDs；
- train/validation loss；
- gradient norm / gradient ratio；
- early-stop epoch；
- step count；
- AMP / bfloat16 / fused optimizer；
- GPU / runtime environment；
- 以及完整 config 中的训练和工程参数。

### 汇报规则

> **Tier D 不作为“结果”汇报，只在本地记录与复现时使用。**

论文 Methods / 技术备忘录仍可以从 Tier D 中提取**最小必要复现参数**，例如：

- 2θ 范围、步长、波长；
- 数据 split；
- 扰动范围；
- backbone；
- optimizer；
- learning rate；
- λ_JS；
- batch size / epochs / preprocessing。

但这些参数不得出现在“项目成绩”或 Results 主表中，也不得因为工程记录更详细就被包装成科研贡献。

---

## 6. 避免数学与 AI 工程冗余

- 标准 single-label multiclass 任务中，micro-F1 等于 Accuracy；无需同时 headline。
- 标准 multiclass Balanced Accuracy 等于 mean per-class recall；已有 Balanced Accuracy 时，macro recall 不必重复。
- 平衡/模拟域简洁主表：Macro-F1、Accuracy；Tier B 可附 mean ± SD。
- 天然不平衡真实域简洁主表：Macro-F1、Balanced Accuracy、Accuracy、per-class F1/support。
- Top-k 只用于候选检索或大类别任务。
- loss、梯度、hash、checkpoint、GPU、exact seed 编号等不得因为“数字很多”进入结果页。

---

## 7. 推荐叙事

项目整体结论应主要由 Tier A / B 构成：

> Simulated OOD 的 Accuracy / Macro-F1 提升、RRUFF few-shot 的 label-efficiency learning curve、CNRS 的 Macro-F1 / balanced accuracy / accuracy 改善，以及 matched-seed、逐类、failure analysis 和概率可靠性等支持证据，共同支持 JS 利用同母结构不同测量视图的关系，学到了比匹配 Dynamic ERM 更稳健的模型。

CNRS 常规推荐写法：

> On the naturally imbalanced CNRS experimental domain, JS improves Macro-F1, balanced accuracy and overall accuracy, with positive Macro-F1 changes across all five matched training seeds. The performance gain is accompanied by improved calibration, although absolute real-domain performance remains limited.

严格 bootstrap CI 留在 Tier C 内部审计，除非被明确要求，不主动放入常规汇报主文。

---

## 8. 严谨性底线

“Tier C / D 默认不汇报”不等于允许删除不利证据。

必须继续遵守：

- 不得删除或篡改不利统计结果；
- 不得看完结果后更换指标制造更好结论；
- 不得修改 frozen test 数据或事后删除 CNRS 样本；
- 不得重选 checkpoint、seed 或 `lambda_js`；
- 不得反复重跑到结果满意为止；
- 不得改写历史 raw outputs 或冻结协议；
- Tier C / D 必须可在本地审计记录中追溯。

区别只是：

> **内部完整保留 ≠ 对外每次都展示。**

---

## 9. 文档优先级

关于“哪些结果需要汇报”，当前优先级为：

1. 本文件 `docs/PXRD_RESULT_REPORTING_STANDARD.md`；
2. `xrd_robustness/reports/RESULTS.md` 作为冻结结果事实来源；
3. `docs/PXRD_EVIDENCE_CLOSURE.md` 与相关公开 audit 作为 claim-boundary / evidence 入口；
4. Tier C / D 的 protocol、audit、run record、JSON、manifest 作为审计证据库。

若旧文件把 bootstrap、hash、provenance 或其他内部指标放得比 XRD performance 更高，按当前标准重新组织汇报，但不改动历史原始记录。

本规范来自对 2019–2026 年代表性 PXRD / XRD ML 工作所采用指标的整理，包括 Oviedo et al.、Suzuki et al.、CrystalMELA、Lee et al.、Schopmans et al.、SimXRD-4M、XQueryer 与 RealPXRD-Solver。正式论文的 Related Work 与指标选择说明仍应引用对应原始文献。

---

## 10. 最终口径

> **Tier A + Tier B 才是“要汇报的结果”。**  
> **Tier C + Tier D 是“要保存的证据”，默认留在本地机器可读记录和审计文件中。**

以后生成公开 README、项目总结、技术报告和 Results 表时，默认只读取 Tier A / B 作为输出候选。