# PXRD 项目当前一级定位：监督学习与同源关系监督

**状态：当前有效**  
**日期：2026-09-29**  
**作用：** 统一 README、论文、技术报告与后续公开说明中的项目定位。

**2026-12-04 scope clarification:** This framing describes the completed Phase 1 method and interim evidence (through V9), not a complete standalone paper. The project requires Phase 2 (V10-V11) scale-up, optimization and competitive real-domain evaluation before manuscript writing; Phase 2 execution is deferred. See [current state](../CURRENT_STATE.md).

## Phase 1 scientific narrative (2026-12-04; interim method evidence)

**Materials question:** Can we extract more useful supervision from existing crystal-structure databases without acquiring additional experimental labels? A fixed crystal structure can yield different diffraction observations when peak position, width, texture, background and noise vary. The crystal-system identity is unchanged within the modeled measurement variations; this does not imply invariance to physical phase transformations, mixtures, or all instruments.

**Prior work and our increment:** Physics-informed augmentation and on-the-fly synthetic diffraction generation are established. Schopmans et al. (2023) provide a close domain precedent and the backbone lineage; AugMix (Hendrycks et al., 2020) is the acknowledged direct inspiration for JS consistency. The simulator retains which two perturbed views came from the same parent, a more specific relation than a shared crystal-system label. Use that provenance as explicit relational supervision: simulator = data generator + relationship supervisor. The contribution is the formulation and controlled PXRD evaluation of this information use, not a new divergence, augmentation paradigm or neural architecture. No unverified priority/first claim.

**Controlled test:** V9 compares two-view Dynamic ERM (CE on both views) against Dynamic JS (same CE plus JS between their predictions), with matched ResNet-18-GN, parent split, two-view exposure, perturbations and training budget across five seeds. The experiment isolates the added consistency objective in this setting, rather than confounding it with additional data or a larger model.

| Evidence | Phase 1 result | Interpretation boundary |
| --- | --- | --- |
| Simulated held-out single-factor OOD | Macro-F1 65.074% to 70.534% (+5.46 pp; 5/5 paired seeds) | Strongest controlled method evidence; simulated, not experimental accuracy |
| RRUFF-301 few-shot, K=1/2/5 | Accuracy 29.90/31.20/35.81% to 33.75/36.09/41.49%; Macro-F1 gains +4.33/+4.60/+5.45 pp | Same labeled adaptation budgets; not zero-shot or competitive absolute performance |
| CNRS-318 zero-shot | Seed-mean Macro-F1 18.84% to 20.71% (+1.87 pp); 5/5 positive paired seeds | Directional support only; absolute accuracy about 21%, below majority baseline, corrected paired-parent CI crosses zero |
| Parent-budget supplement | Higher OOD Macro-F1 at all four tested independent-parent budgets | Reused previously evaluated simulated Test; no measured structure-count saving |

**Literature role:** Schopmans, Reiser and Friederich, Digital Discovery 2 (2023), 1414-1424, [DOI](https://doi.org/10.1039/D3DD00071K), Table 1 reports ICSD simulated space-group test accuracy 73.4% (ResNet-10), 79.3% (ResNet-50), 79.9% (ResNet-101); +5.9 pp for the first architecture contrast. This is not the paper's sole contribution or a matched comparison to V9. Xing et al., npj Computational Materials 11, 281 (2025), [DOI](https://doi.org/10.1038/s41524-025-01743-x), abstract reports roughly 5% classification improvement from template element replacement; Fig. 3c contrasts with/without TER. Different task/data and exact percentage convention unresolved; do not label it +5 pp. Publisher search excerpts were checked again on 2026-12-04, but full texts/figure values were not accessible. These are Related Work/Discussion references for the significance of method improvements, not Phase 2 performance competitors or new experiments. Neither proves publishability from a numerical gain alone.

**Narrative bridge:** Phase 1 asks whether the extra relation improves the matched classifier; its answer is favorable within the tested conditions, with a substantial real-domain gap. Phase 2 now requires one same-seed V11 Dynamic JS / Dynamic ERM pair plus the real-PXRD literature comparison and robustness evaluation; see the [380-only plan](../CURRENT_STATE.md). Phase 2 is incomplete/deferred. V9-vs-V11, extra ablations, and seed replication are outside the current plan; any further training requires a new owner decision and revised plan. Neither one pair nor a different-cohort literature row establishes cross-seed stability. The final paper requires both phases and evidence review; this is not manuscript readiness.

**Presentation:** Show a physical same-parent two-view diagram and one compact existing method-effect table/figure (simulated OOD plus few-shot curve; CNRS caveat). Reserve a separate zero-shot real-domain literature performance table for Phase 2. For formal tables keep actual scores, absolute pp and metrics explicit; for short descriptions relative improvements may be used with named baseline, domain and denominator under the reporting standard. Keep material uncertainty visible. No new figure rendering, metrics, experiments or scoring authorized by this narrative.

See [frozen results](../../xrd_robustness/reports/RESULTS.md), [reporting standard](PXRD_RESULT_REPORTING_STANDARD.md), [literature lineage](PXRD_NOVELTY_LITERATURE_LINEAGE.md), and [current state](../CURRENT_STATE.md).

## 1. 一句话定位

> **本项目是 PXRD 七晶系监督学习方法研究：利用在线模拟器保留的母结构 provenance，把同一晶体结构在不同测量条件下生成的谱视为 measurement-equivalent views，并将这种同源关系转化为额外监督。**

项目的核心问题不是“给谱加扰动以后性能掉多少”，而是：

> **同一个晶体数据库和同一个模拟器，除了提供类别标签与更多合成样本，还能否提供样本之间的物理关系，并把这些关系用于训练一个更好的分类器？**

## 2. 方法层级

### 一级任务：监督分类

基础任务始终是 (x\rightarrow y)：(x) 是 PXRD 谱，(y) 是七晶系标签。Dynamic ERM 使用普通类别监督。

### 额外监督：same-parent relationship supervision

对于同一母结构 (s)，在线模拟器可生成 (x_1=g(s,m_1)) 与 (x_2=g(s,m_2))。两条谱不仅具有同一晶系标签，更重要的是它们来自**完全相同的母结构**。

因此模拟器提供两层信息：

1. 类别标签；
2. 母结构同源关系。

本项目使用 JS prediction consistency，把第二层信息显式加入监督目标。

### 方法贡献

> **把 simulator 从 data generator 扩展为 data generator + relationship supervisor。**

这意味着项目重点不是“生成更多谱”，而是**从已有科学数据生成过程中提取更多监督信息**。

## 3. “提高数据库利用效率”应该怎样表述

推荐：supervision efficiency、data utilization efficiency、extracting additional supervision from simulator provenance、provenance-aware relational supervision、measurement-equivalence supervision。

不推荐把它简单写成 “database efficiency”，因为项目没有优化数据库读取、存储或查询速度。

最准确的中文是：

> **提高已有晶体结构数据库的监督信息利用效率。**

也就是从“一个结构只提供类别标签”，扩展为“一个结构同时提供类别标签与多个同源测量视图之间的关系监督”。

## 4. 结果如何描述

1. **模拟域分类与 OOD 泛化提高**：冻结 Test 中 Macro-F1 / Accuracy 提升；
2. **真实域标签效率提高**：RRUFF-301 的 K=1/2/5 few-shot learning curve 整体更高；
3. **独立真实来源的 zero-shot 相对表现提高**：CNRS-318 五个 matched seeds 同方向；
4. **概率质量改善**：ECE / NLL / Brier 与分类指标同向；
5. **结构耦合扰动收益尤其明显**：broadening / texture 的增益较大。

这些是**方法产生的实验结果与泛化证据**，不是项目的一级学科标签。

## 5. 当前推荐标题

英文：**Measurement-Equivalence Supervision from Simulator Provenance for PXRD Classification**

中文：**利用模拟器母结构同源关系监督的 PXRD 七晶系分类**

## 6. 当前推荐研究叙事

晶体结构数据库 → 在线物理模拟 → 保留 parent provenance → 构造 same-parent measurement-equivalent views → 关系监督 → 更充分利用同一数据库 → 更好的分类、跨域泛化与少标签适配。

> **前人已经把在线模拟器发展为高效的数据生成器；本项目进一步利用模拟器已知的母结构来源，把它发展成关系监督的提供者。**

## 7. 术语规则

当前项目介绍、论文摘要、技术报告、README 和对外口述优先使用：supervised learning、structured / relational supervision、simulator provenance、parent identity、measurement equivalence、consistency regularization、data / supervision efficiency、OOD generalization、sim-to-real transfer、few-shot adaptation / label efficiency。

不要再把整个项目的一级定位写成某种“扰动抵抗能力研究”。

## 8. 项目标签分层：以后必须按层级使用

### 8.1 一级标签：项目“是什么”

只保留两个：

- **Supervised Learning / 监督学习**
- **PXRD Crystal-System Classification / PXRD 七晶系分类**

这是项目本体。任何对外介绍都应先从这里开始。

### 8.2 二级标签：方法“做了什么改变”

推荐：

- **Structured Supervision / 结构化监督**
- **Relational Supervision / 关系监督**
- **Simulator-Provenance Supervision / 模拟器来源关系监督**
- **Measurement-Equivalence Supervision / 测量等价关系监督**
- **Consistency Regularization / 一致性正则化**

其中前四项描述的是方法思想，JS consistency 描述具体实现。不要反过来把“JS”本身写成项目一级身份。

### 8.3 三级标签：项目“在哪些设置下被验证”

这些可以使用，但只能作为实验设置或结果维度：

- **OOD generalization**：模拟未见扰动条件下的泛化；
- **Sim-to-Real transfer**：模拟训练到真实实验谱的迁移场景；
- **few-shot adaptation / label efficiency**：仅对应 RRUFF K=1/2/5 真实域适配子实验；
- **zero-shot cross-domain evaluation**：对应 CNRS-318；
- **probabilistic calibration / reliability**：对应 ECE / NLL / Brier 分析。

它们回答的是“方法在哪些条件下有效”，不是“项目属于什么学习范式”。

### 8.4 四级标签：更大的应用与学科背景

可以用于更广泛的研究方向介绍，但不能替代方法定义：

- **AI4Science / Scientific ML**
- **AI for Characterization / AI + 表征**
- **Materials Informatics / AI4Materials**（宽泛背景）

推荐顺序是：

> **AI4Science / AI for Characterization → supervised learning → PXRD classification → relational supervision → JS consistency → OOD / Sim-to-Real / few-shot results**

### 8.5 不再作为当前项目一级标签的词

以下词不是“完全错误”，但不能再用来定义整个项目：

- **robust learning / robustness research**：最多描述扰动条件下的结果性质；
- **representation learning**：可以讨论 learned representation 的分析结果，但当前方法没有显式以 representation-learning objective 为核心；
- **domain adaptation**：只适用于使用目标域标签的 RRUFF few-shot 子实验，不适用于整个主线，更不适用于 CNRS zero-shot；
- **domain generalization**：可以描述特定未见域评测，但不是项目一级身份；
- **physics-informed ML**：容易让人理解为显式物理方程/约束进入优化；当前主线更准确的是 **physics-guided data generation + provenance-aware supervision**；
- **computer vision / CV**：当前输入是 1D PXRD 科学信号，使用 ResNet 不会自动把项目变成 CV；
- **semi-supervised / self-supervised / contrastive learning**：当前主线不属于这些范式。

### 8.6 判断新标签能否使用的规则

以后任何新标签先问四个问题：

1. **它描述的是训练监督来源，还是只描述某个评测？**
2. **它是否对应当前 loss / data / task 的真实改变？**
3. **如果把某个结果表删掉，这个标签是否仍然成立？**
4. **它是不是因为“用了某种模型/指标”才被贴上的？**

只有真正描述任务或训练机制的词，才能升级为项目一级/二级标签。

---

## 9. 代码目录说明

当前代码仍位于 `xrd_robustness/`。这是历史技术目录名，继续保留以避免破坏 Python import、CLI、冻结配置、结果路径、旧 commit/report 链接与复现实验记录。

**目录名不再决定学术 framing。**
