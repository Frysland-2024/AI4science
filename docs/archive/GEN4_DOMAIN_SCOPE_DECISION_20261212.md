# 2026-12-12 导师反馈与科研目标收敛

**2026-12-17 owner decision (supersedes all earlier execution plans below): GEN3, GEN4.1, GEN4.2 and GEN4.3 are TERMINATED.** Frozen artifacts and historical protocols remain intact; no resumption, training or scoring authorized.

**2026-12-13 closure update:** GEN3 semi-retired; full GEN4 split retained for normal Val/Test; legacy OOD historical only; independent MD diagnostic retained. See docs/GEN4_2_CLOSURE_AUDIT_20261213.md. No new held-out scoring or training authorized.

**2026-12-13 OWNER DECISION: LEGACY SIX-PROFILE OOD RETIRED.** Supersedes all earlier prospective selection and optimization instructions. The six artificial OOD profiles have zero weight in new model selection, early stopping, simulator acceptance and optimization. No routine new legacy OOD campaigns. Preserve historical code, frozen scores and protocols for reproducibility; the already running Gen4.1 legacy campaign is not hot-patched. Its independent retrospective selection uses fixed normal train-law validation spectra, pooled single-spectrum crystal-system Macro-F1, lower NLL then earlier step for ties; nominal is diagnostic. This is a mid-run exploratory revision, not preregistered evidence or instrument calibration. No held-out Test or real test data for selection. Gen4.2 must not optimize legacy OOD scores. Future training must explicitly implement the new validation contract before launch. No extra training epochs or new test scoring authorized by this decision.


导师反馈（研究者转述，非独立核实的逐字会议记录）：“做不到通用模型很正常，你那些无机晶体矿物，甚至有机晶体啥的我也不关心。”

最终目标为铁电、压电及相关 ABO3 材料的实测 PXRD 七晶系识别。通用模型是预训练基础设施。允许非目标域性能下降，但不得掩盖目标域退化。

PIEZO 独立实测评价为核心；领域模拟数据用于训练与验证。RRUFF、AlphaDiffract 保留通用能力参考；OPXRD-98 保留历史及已授权评价，不再专项优化。极端 OOD 保留失效边界诊断，不再默认作为未来领域模型的等权优化目标。真实目标域扰动仍需验证。

GEN4.1 原授权、验证、早停及评分协议不变。GEN4.2 暂定为通用模拟器收尾审计，MD、晶格微变形及展宽调整须有独立目标域证据，实施及训练另行批准。GEN4.3 聚焦 PIEZO 领域适配。晶系分类为当前核心交付目标。空间群识别与晶格参数预测保留为可独立发展的领域扩展任务，继承 GEN4 已有实现，根据目标领域实际需求、数据质量、预测精度及剩余科研资源决定是否进一步开展，不构成当前毕设的强制完成条件。

GEN2 审计发现训练谱展宽增加、弱峰可分辨性下降，因果贡献尚未完全隔离。避免未经实验标定叠加扰动。极端展宽在 PIEZO 中的频率尚待统计。

保留历史结果及冻结协议，不使用冻结测试集调参。本决策不授权新增训练、评分、预算、数据划分或模拟器变更。

## 2026-12-13 owner-confirmed GEN4.3 evaluation scope correction

Independent measured PXRD accuracy, stability and practical usability are the core endpoint. Known and independently sourced equivalent structures, including those seen by pretraining, are permitted as domain training candidates; known-structure independent-view development validation is permitted under the separate protocol. Unseen-structure, composition and family generalization are optional evidence only. See [GEN4.3 data protocol v2](archive/GEN4_3_DATA_PROTOCOL.md) for the actual candidate audit, direct real-test information exclusions and source/quality gates. This is not a formal split, training, scoring or simulator campaign authorization; no change to earlier general or frozen real-test protocols.
