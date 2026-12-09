# AI4science — Gen3 + Adaptive JS 单模型执行方案（2026-12-08）
状态：OWNER_CONFIRMED_DESIGN / PLAN_ONLY（2026-12-08 修订）；三视图、每5轮 Val、patience=4、每日01:00–12:00与两晚目标已由研究者确认。此记录本身不启动任务；待研究者向 DOT 下达实施/训练/评分授权并通过新 Stage 0。不得启用旧任务或改旧实验/research_state.json。
基准：本地 main eef467cf6e890ce249c6641d132f66e3547a7512；docs/CURRENT_STATE.md、research_state.json、AGENTS.md。此前 ERM-first/Gen3 决策保留为历史记录；本修订确认下一步采用直接单一三视图 Adaptive JS，不是已执行的科研状态。旧 380 campaign 已终止；_local/v11_lambda12_finish_20261208/CANCELLED_BY_OWNER.json 记录 00:49:50 +08:00 JS12 续跑及其 Test 取消，保留 epoch70，旧任务全部 Disabled。严禁继续旧训练。

## 1. 交付目标与实验边界
以材料学问题为主：利用同一母结构的测量等价关系作为附加监督，得到能在模拟扰动与真实实验谱上竞争的七晶系预测模型。Phase 1 V9 冻结证据提供已有方法对照，下一步集中资源在绝对性能而不是扩大 HPO。既有 Gen2/V11 的 ERM、JS、诊断及负结果原样保留。只计划一个新的 Gen3-A0 Adaptive JS 模型、一随机种子、最多 100 parent epochs（含 2 epoch CE warm-up）；不重新训练独立 ERM、不做固定 lambda 网格、不新增结构或重分数据、不做额外架构/多种子/消融、不购买云算力。无同 Gen3 匹配 ERM，绝不可把新旧模型差值归因于 JS、模拟器、波长或某一个组件；V9 受控证据与 Gen3 整体效果分开叙述。单种子不能声称跨种子稳定性。Phase 2 完整性和论文状态仍需最终证据与 owner 审核。

## 2. Gen3 物理与输入协议（继承 12-08 已确认决策）
- 物理参考：OpenAlphaDiffract 的公开 AlphaDiffract/GSAS-II pipeline（https://github.com/AdvancedPhotonSource/OpenAlphaDiffract；论文 https://doi.org/10.1038/s41524-026-02388-0），锁定实际 upstream commit、环境、原始参数及 license/notice。先在独立环境真实运行原生 20 keV 参考；旧 forensic 记录尚未成功生成原生 GSAS-II 参考，不得把自行编写的近似器称为已复现。再以同一 upstream 机制构建 Cu 参考，明确单位、参数适用性及必要适配。
- 固定输入：Bin Cao SimXRD（https://github.com/Bin-Cao/SimXRD）的网格约定：有效单波长 Cu Kα 1.54184 Å，2θ=10.00+0.02*i°，i=0..3499，最后一点79.98°、恰好3500点；不复用旧 3501 点张量、不把能量转换当平移、不声称 Cu Kα 双线建模。保留 AlphaDiffract/GSAS-II 结构因子、峰形、仪器/样品展宽、背景、噪声与归一化的参考机制。只借 Bin Cao 输入协议，不替换成其 Matgen 展宽。Cu 参数必须通过参考物理适配和独立仪器标准/Train-only 检查确定，不能仅照搬 20 keV 仪器数值。
- GPU-native 定义：离线一次 CPU 生成/校验固定母结构反射信息与常数（同一结构化学/晶格/占位/散射模型不得被近似改变）；压缩、索引且带反射窗口 guard band，内存映射/分片供给 GPU。动态扰动、角度相关 profile、归一化和 noise、三视图绘制到模型前向/反向均在 CUDA 上。不得每步调用 GSAS-II CPU 或将全部数据库展开为 GPU 张量；若上游某个动态项改变反射或结构因子则必须实现其忠实 GPU 计算或明确受限/待审，不能假装静态缓存等价。采用 Gen2 的工程模式（packed store、stream/prefetch、bounded capacity、checkpoint），不沿用旧 Gen2 的物理参数作为 Gen3 依据。保留上游可调用 CPU oracle；不默默回退至 Gen2/旧物理或漏样本。
- 先 Train/Validation 131,723 独立母结构的确定性缓存；记录全部已选母结构 ID、结构/原始哈希、失败明细、缓存 schema 与 SHA-256，Test 的派生生成延后到授权评分。避免重获 154,975 行结构源数据。全部归一化/重采样仅从合法输入生成，不合成缺失实验峰，不使用真实域分数选模拟参数。

## 3. 工程执行与新 Stage 0（每一步授权后实际实施）
S1 原生参考复现：至少每晶系两种 Train-only CIF（简单/复杂），独立抽取固定参数组；输出原生参考及 Cu 适配对照、seed、峰位置、相对/积分强度、峰宽、峰形、低强度/近邻分裂可见性、边缘 10/79.98° 的 off-window 尾部。对参数逐项固定和扫描，验证角度/长度/尺度单位、取向及背景/噪声/归一化顺序；不能复现则停止，不跳过参考而开发一套新的自制物理模型。
S2 CUDA parity：按与 CPU oracle 相同结构及参数生成谱，对 clean 参考的单峰中心、峰形、积分、相对强度、边缘及密集反射逐项做回归；建议初始工程门槛：同一可分辨峰中心差≤0.01°、归一化 L1 相对误差≤1%、全谱 cosine≥0.999；基于原生 CPU 重复误差验证/冻结，并解释不可定义情形与边界值，不能为通过而删除样本。随机算法可不同但固定噪声抽样时必须比较相同噪声参数/可注入噪声张量，否则在预先确定的独立重复模拟中验证分布、SNR 等统计量；不得仅检查 cosine。验证零/极小强度、超密峰、合法长晶胞、空谱、边界、GPU buffer 溢出；保留失败证据、机制修复，测试覆盖所有七晶系。
S3 生产缓存：先做 1000 个代表性 Train parents 工程抽样测 CPU 反射预处理耗时、容量、失败率；据实估计全量构建成本、磁盘/空间。若 GSAS-II/Spglib 原生库崩溃，用独立工作进程、任务清单和按 ID 断点，隔离问题记录；不更改 symprec 标签或静默删除。CPU 固定预计算完成后再封存包含全量 Train/Validation 元数据的缓存，保持原分割。
S4 训练联调：验证基准谱与两条独立随机扰动谱来自同 parent；两条随机视图独立可复现；GPU/CPU loss 数值、FP32 JS stability、lambda=0 准确退化到三 view CE、附加梯度探测不改变正常梯度、不多做 optimizer update、AMP 及梯度裁剪顺序正确；lambda 变化/低 JS 梯度/非有限值/短尾 batch；保存/重启/重跑在可复现容差中一致；模拟 patience、min_delta、best checkpoint、Val 恢复与跨夜截止；确保旧 checkpoint 与 Gen3 schema 不混用。
S5 新 Stage 0（非正式）：在 RTX 4060 Laptop 8GB 上做有界端到端吞吐、peak VRAM、温度、断点恢复和完整六 profile Val 预检；用代表性批次涵盖密峰和容量 worst case，必要时最多一个工程 epoch（不得计入正式训练/选模型），目标阶段 GPU 时间≤1h。分别测完整训练吞吐（含 adaptive probe、随机模拟、开销）及 Val 时间。将实测数据套入 §7 决定最终时间预算；8GB 留安全余量，避免 OOM；若预算超限或任一物理/程序门槛失败，停止工程并审计。旧 Gen2 Stage0 PASS 不能转用为 Gen3 PASS。保存源码 commit、参考版本、配置/缓存/验证/结果哈希及可复现命令；计划文件不能当运行配置。正式审批前 launch fail-closed。

## 4. 冻结拟定正式训练配置（先验；非结果调参）
- Train 108,478 独立 parents、Validation 23,245、Test 23,245；保留原始70/15/15 parent grouping、class ordering 与现存 index；每 epoch 完整 epoch_shuffle，effective parent batch/microbatch=16，6780 optimizer steps，尾批14个（108478 mod16=14），按真实样本均值。不修改原 RNG policy；训练 seed=20261106，Val seed=20260721。fresh init，保存初值 hash；不从旧模型迁移。
- A0 ResNet-18-GN（kernel=9, middle_stride=4），只有适配 3500 点而必要的形状处理；训练 recipe 继承现有冻结 A0：AdamW LR=2e-4、WD=1e-4、100 epoch cosine horizon、5% floor（即 1e-5），batch=16、BF16 若支持否则 FP32，Val FP32；betas/eps/fused/gradient clip/class weighting/确切 scheduler step timing 等以既有正式 A0 源码及配置核实后冻结，不引入 V9 pilot 常 LR/无 clipping 的不同配方。除输入和自适应 loss 外不主动变更超参数；工程必要的 microbatch 调整须保持 effective batch、CE/JS 归约和 optimizer steps，并重新验证。
- 每个母结构生成三条 Gen3 物理谱：一条基准谱 x0（正常测量条件下的名义仪器/样品 profile，合理展宽；不使用理想棒状谱、不额外叠加随机 OOD 扰动；固定并记录参考条件及其噪声/归一化定义），两条 x1/x2 由同一母结构独立采样随机测量条件；三条共享真值标签。训练全程三条均受 CE 监督，验证/测试仍保持冻结的双视图聚合协议，不引入第三条作为 TTA；原 V11 的六类扰动定义保留为验证目标，重新建立有版本号的 Gen3 六 profile（正/负 shift、broadening、noise、background、texture），明确物理对应/支持情况和与旧面板差异。若参考机制不支持某扰动，必须先解决物理定义/审查，不静默伪造或删除。禁止使用这种不同 simulator/grid 面板直接声称可比的提升。

## 5. Adaptive JS（只引入一个关键机制，不再做 HPO）
p0=softmax(z0), p1=softmax(z1), p2=softmax(z2), m=(p0+p1+p2)/3。
L_CE = [CE(z0,y)+CE(z1,y)+CE(z2,y)]/3；L_JS = [KL(p0||m)+KL(p1||m)+KL(p2||m)]/3（均按同 parent batch mean，自然对数、FP32 稳定实现、三 view 都有梯度，非 teacher/student detach）。
L=L_CE + lambda_t*L_JS。
- Epoch 1–2：lambda=0（同一次模型/optimizer 的 CE warm-up；不是独立 ERM run、不能当匹配 baseline）。从第 3 epoch 第一批起，每32 optimizer steps 在同一实际三视图 batch 上，对预先指定的最后共享 ResNet block 参数 W 做两次 autograd.grad（retain graph，FP32 norms、无额外更新；记录 W 参数名与形状），G_CE=||∇_W L_CE||2，G_JS=||∇_W L_JS||2。
- 指数滑动平均两项 norms（首次直接初始化，beta=0.9），lambda_t=stop_gradient(min(12,0.3*EMA(G_CE)/(EMA(G_JS)+1e-8)))。两项 norm 均近零（≤1e-8）时 lambda=0；单 JS norm 极小时 cap 保护；非有限损失/梯度/系数时安全暂停并保留 batch/状态。两次探测之间固定上次 lambda；只做一次组合 loss backward 和 optimizer step；probe 不污染梯度、BN/优化器、RNG 或 graph。lambda_t 本身不参与反传。保持系数在 [0,12]，不要在 epoch 内另设 warmup/ramp/noise gate；不乘重复的 JS scale。不做调 cap/alpha/EMA/interval 的实验。
- alpha=0.3、cap=12、2 epoch warmup、EMA0.9、32步是本次先验保守工程决策，并非 PXRD 最优值。对同一探测梯度的无平滑瞬时比例，理想目标是辅助梯度约为 CE 的30%、cap可能进一步削弱；实际 EMA、低频更新、所选层 proxy 与模型其余层导致实际比例可不同，不能承诺全模型严格≤30%或性能一定升高。记录 raw norms、cosine、实际 lambda、effective ratio=lambda*G_JS/(G_CE+eps)、CE、JS、梯度、LR、吞吐、VRAM和每轮统计；持续高比值/明显负 cosine 只作为诊断，不自动调整 alpha 或关闭 JS（除硬失败停机）。早期低性能也不据真实域调参。
- 文献依据：AugMix (Hendrycks et al., ICLR2020, https://arxiv.org/abs/1912.02781) 官方使用固定 lambda12，其 clean+2aug 为三视图结构先例；原法 CE 仅 clean，本方案三视图等权 CE，且 lambda 自适应，故并非原样复刻；未找到选择12的搜索依据。Tack et al. AAAI2022 https://arxiv.org/abs/2103.04623 提供双视图双监督+JS 先例，任务/扰动不同。VQGAN (Esser et al., CVPR2021, https://arxiv.org/abs/2012.09841) 提供末层梯度范数比、clip及 detach 的先例；GradNorm (Chen et al., ICML2018, https://proceedings.mlr.press/v80/chen18a.html) 提供动态梯度平衡动机，并非相同公式。既有 V11 的固定 lambda25.73/40 随训练推进呈现辅助梯度相对增强，是该设计动机，但不等于已证明梯度冲突或此机制有效。

## 6. 正式运行、验收与最终交付
- 批准后只启动一个新 run-ID，保存源/配置/数据哈希、唯一 seed、环境；阶段 1–2 warm-up，3–100 自适应 JS；每 epoch checkpoint last/恢复信息（模型/optimizer/scheduler、AMP如有、parent cursor/RNG、lambda/EMA/更新步、cache hash、计时）；每5 epoch 完整六 profile（每次139,470 parent-profile evaluations；epoch 5,10,...,100，最多20次），保留 best；预设主指标同权平均 Macro-F1，并列记录各 profile Accuracy/Macro-F1/ECE、worst、per-class confusion。固定 inference protocol 对同 parent 预定双视图概率平均；不反复试不同 TTA。Val 仅做训练/选 checkpoint，不能当 Test。最大 100 epochs；恢复早停：epoch50 的完整 Val 建立早停参考 best，patience=0，从 epoch55 起每5轮检查，主指标为六 profile 未舍入等权 mean Macro-F1（0–1），相对上次有效改善参考值提升≥0.002（0.2 pp）才更新参考并清零计数，否则 patience+1；连续4次未达到有效改善时停止（最早 epoch70）。保存严格数值最高的 eligible best 与用于早停的有效改善参考值、计数为独立状态；即使提升不足0.002，仍可更新严格 best。正式 best checkpoint 预声明在 epoch50–停止时的完整 Val checkpoints 内按未舍入 mean macro-F1 最大、精确平局取最早；早期 Val 曲线一并保存但不拿 Test 选；预算、安全、owner 停止优先，不自动追加训练。跨夜恢复须保留早停状态、最优 checkpoint 与待完成 Val，不重复计数/跳过验证。非有限、安全、断点错误则暂停不换 seed；没有合格 checkpoint 不宣称成功。对标既有 V11 的 78.39% 只做背景（不同模拟器，不是合格门槛/等价成绩），性能承诺以实际同 cohort 外部比较为准。
- 训练完成、权重和适配器及 selection 冻结、获得另行评分授权后，先独立 Synthetic Test（同六类、冻结23,245 parents；不可用其微调）。真实域主基准 InformedXRD 官方 RRUFF-473/RRUFF-325/opXRD-98 等按原冻结协议及标签顺序（以现有规范为准），现有公开对照模型同 cohort 行直接复用可比记录；RRUFF-1036 extended literature reference，CNRS-461 diagnostic。AlphaDiffract 作者 ID/variant 734 已恢复（docs/ALPHADIFFRACT_734_FOLLOWUP_20261207.md），沿用固定全量 cohort，注明作者原输入数组未公开/波长和缺测边界差异、六个受支持类的 macro 口径；作为独立报告行而非制造匹配论文模型输入的假象。GTIIT 如已冻结及授权可作为小样本附录，不是主验收 gate。原始真实谱及 cohort 不改；所有波长/网格转换必须用 Bragg/d-space、保留观测 mask 与缺测支持，不做 CIF 补峰、不按分数筛选/调适配器。旧模型及新适配的已知不同信息量需披露。测试仅运行冻结配置，不以结果启动第二轮训练。
- 最终产物：参考/Gen3 代码和 license、配置 manifest、CPU/GPU parity 与完整 Stage0 receipt、最终及最佳 checkpoint hashes、Train/Val 曲线、lambda/梯度轨迹、独立 Test 与同 cohort benchmark 表/混淆矩阵（如批准评分）、失败与偏差说明；保留全部历史结果。报告以“Phase1 加入关系监督的受控结果 + Phase2 Gen3 整体模型的绝对竞争力”为主；若未达到竞争水平，真实报告失败/局限，不自动 HPO。毕设可交付标准与完整论文标准分别由 owner 审核。

## 7. 资源预算（本地实测基准，不是授权）
机器：RTX 4060 Laptop 8188MiB；读取 12-08 本机 nvidia-smi。
历史实测参考：_local/gen2_target_acceptance_20261205a/receipt.json 的 A0 JS 532.04 parents/s 保守训练速率、完整 Val 66.57s（2095.14 profile-parents/s）；12-07 两次 lambda25.73/40 V9-recipe recovery COMPLETE.json：训练 4348.194/4358.386s（20 full epochs），含 Val 的 active GPU 时间4685.562/4704.359s（各1.30/1.31h），换算实际 Train约499/498 parents/s。上述全是旧 Gen2，不是 Gen3 承诺。
正式 cap：100×108,478=10,847,800 parent exposures（3 views=32,543,400 simulated spectra），678,000 optimizer updates，20×6×23,245=2,789,400 Val parent-profile exposures；较旧 380 epoch 母结构曝光预算缩减73.68%，不等于 GPU FLOPs 同比缩减。2轮 warm-up=216,956 parent exposures，最多98轮 JS，不设备用正式 epoch。E=实际停止的完整 epoch，T_hours(E)=E*108478/(3600*r_train)+floor(E/5)*139470/(3600*r_val)；1.3×T 加30%运行余量，rate 为实测三视图训练 parents/s（包含探测、模拟、训练、端到端开销）与完整双视图 Val profile-parents/s。三视图比双视图多50%视图计算，实际吞吐需 Stage0 测得，以下是假设场景而非测量（100轮最坏情况）：
| Gen3 三视图 Train speed | Val speed | 计算基准(训练+20次Val) | +30%预算 |
| --- | --- | --- | --- |
| 300 | 2000 | 10.43h | 13.56h |
| 250 | 1500 | 12.57h | 16.34h |
| 200 | 1000 | 15.84h | 20.59h |
| 150 | 500 | 21.64h | 28.13h |
正式训练（含 Val）建议 cap 21 active GPU h（含余量），目标在两个 01:00–12:00（北京时间 UTC+08:00）夜间窗口完成，共22小时自然时间；预留约1小时用于获授权的最终评分（如无法纳入剩余窗口则停止并汇报）。新 Stage0 前不能承诺两晚完成；若实测最坏预算大于21h 或实际进度不能满足窗口/上限，先优化工程吞吐、重新测量，否则报告阻塞，不自行减少样本、改模型、加第三晚、调参或延长时间。早停或提前完成即不再运行。已终止旧 nightly job 不得复用；新排程在 owner 授权后建立，第一晚、第二晚均 01:00 启动，11:58前进入安全保存流程，12:00硬截止；保存完整训练游标/Val游标/early-stop状态，下一晚01:00从同一 run-ID 断点继续；不重新初始化、不起重复进程，第二晚结束后禁用本专项 schedule；无另外明确授权不得越窗/自动第三晚。完成后冻结权重再评分；最终独立 scoring 预算另建议≤1h（Gen2 Test 实测11.1min，但 Gen3新实现与真实域适配/IO未测）。有界工程 Stage0 另建议≤1 active GPU h（不计正式训练 epoch）；参考环境、物理实现、CPU缓存预处理/验证所耗时间独立，不计入100 epoch或伪装为已知工期。CPU cache 用1000样本实测速率外推，full train+val 约131723*t_seconds/3600小时÷有效并发；若单样本平均1秒且串行则约36.6h，0.2秒约7.3h，能否并行需实测。这是整个项目的最大不确定成本，不能保证一晚端到端搞定。必要时停止为优化缓存，而不是为赶时间用未经验证的模拟器。
当前预算：计划正式训练≤21h + 授权最终评分≤1h，在两晚共22小时窗口内安排；工程Stage0≤1h 在正式两晚之前另行完成，合计最多约23 active GPU h（CPU工程/缓存另计）；尚待实际授权执行，不授权租赁或新增费用。正式计时与 GPU ledger 单独新建，不继承旧 380 ledger 或剩余预算。

## 8. 执行入口与权限
本文件是已确认设计、尚未执行的方案；DOT 获得 owner 授权后先读最新 main/AGENTS、已终止 receipts 和物理参考，执行 S1→S2→S3→S4→S5 后生成 Stage0 收据/实测预算；没有合格收据或 owner 正式训练授权不得启动 100 epoch。模型冻结、评分授权后执行 final evaluation；不据 Test/真实域结果返回 HPO。
权威计划：docs/GEN3_ADAPTIVE_JS_EXECUTION_PLAN_20261208.md；本地镜像 _local/GEN3_ADAPTIVE_JS_EXECUTION_PLAN_20261208.md。此次仅同步设计文档，不修改结构化实验状态、旧代码、权重、排程或旧结果；DOT 执行时按项目规则提交新实现、配置、测试、收据与真实状态，并验证 Git 同步。

## 9. Gen3 正式结果（2026-12-09）

单次三视图 Adaptive JS 实验在第 70 轮按预设规则早停，并仅凭合成 Validation 冻结第 50 轮模型（六工况平均 Macro-F1 **69.78%**）。训练与 Validation 合计 **6.01 GPU 小时**。下表所有 Gen3 测试结果均在冻结后计算；温度缩放参数只用合成 Validation 拟合。

| 评价队列 | n | V11 ERM85 Top-1 | Gen3 Top-1 | Gen3 Top-2 | Gen3 Macro-F1 | Gen3 Balanced Acc. | Gen3 ECE（原始 → 校准） |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gen3 Synthetic Test | 23,245 | 76.10% (旧模拟器) | 67.71% | 85.30% | 69.82% | 68.96% | 17.93% → 3.74% |
| InformedXRD RRUFF-473 | 473 | 30.44% | 62.58% | 81.18% | 62.84% | 59.67% | 25.68% → 6.95% |
| InformedXRD RRUFF-325 | 325 | 28.92% | 64.31% | 84.00% | 63.63% | 61.52% | 23.18% → 9.38% |
| InformedXRD opXRD-98 | 98 | 17.35% | 40.82% | 55.10% | 45.95% | 50.31% | 50.38% → 33.97% |
| AlphaDiffract 作者名单 RRUFF-734 | 734 | 28.34% | 50.27% | 71.93% | 41.40% | 39.73% | 34.09% → 10.45% |
| RRUFF-1036 | 1,036 | 26.93% | 45.75% | 68.63% | 43.06% | 41.15% | 38.29% → 14.98% |
| CNRS-461 | 461 | 29.07% | 36.01% | 51.19% | 31.70% | 31.78% | 50.14% → 26.36% |

**解读。** Gen3 在六个外部队列上的 Top-1 均高于 V11 ERM85。InformedXRD 的 RRUFF-473 提升 32.14 个百分点，CNRS-461 提升 6.94 个百分点，仍是较难的实验域。本次更新了模拟器、输入适配和训练方法，结果支持整套 Gen3 方案的迁移表现更好，不能单独归因于 Adaptive JS。

**口径。** 本表是七晶系分类，不与 InformedXRD 原论文的 99 消光群成绩混排。RRUFF-325 是 RRUFF-473 的子集，两者均包含计算谱；opXRD 与 CNRS 也不是相互独立的队列。AlphaDiffract 行采用作者名单的 734 个样本，但不等同于复用作者原始 20 keV 输入数组；Macro-F1 与 Balanced Accuracy 按该队列有样本的六类计算。Synthetic Test 汇总合并六种工况（23,245 个独立母结构，各评六次）；V11 的 76.10% 来自旧模拟器，不能用于同卷排名。

## 10. RRUFF-734：公开单模型的同队列配对复测（2026-12-09）

采用[作者公布的 734 条样本名单](https://github.com/AdvancedPhotonSource/OpenAlphaDiffract/issues/4)，使用完全相同的样本身份和七晶系标签（此队列实际覆盖六类），两模型各用原生输入。OpenAlphaDiffract 为 [Materials Project-only 公开单模型](https://huggingface.co/linked-liszt/OpenAlphaDiffract/tree/cb91d3990a6cd1bdacb6ad395b024808dc264212)，不是论文中的 ICSD+MP 集成。公共权重采用作者给出的 Cu 约定转换至 20 keV、5–20°、8,192 点，使用本地重建输入，不声称获得作者原始张量。Gen3 直接复用已冻结的预测。显式 Mo 波长且覆盖完整的敏感性分析（共同 733 条，未补外推）没有改变配对正确数。

| 模型 | Top-1（734） | Top-2（734） | Macro-F1（734） | Top-1（675 实测） | Top-1（59 计算） |
|---|---:|---:|---:|---:|---:|---:|
| OpenAlphaDiffract public single | 60.22% (442/734) | 80.79% | 50.40% | 59.85% | 64.41% |
| Gen3 | 50.27% (369/734) | 71.93% | 41.40% | 49.04% | 64.41% |

公开单模型净高 **9.95 个百分点**：155 条仅 OpenAlphaDiffract 判对，82 条仅 Gen3 判对，287 条都对，210 条都错。净多答对的 73 条全部来自实测组；计算组都是 38/59。立方晶系差距最大：OpenAlphaDiffract 对 98/142，Gen3 对 65/142。

**实测立方谱错分。** 133 条实测立方谱中，36 条仅 OpenAlphaDiffract 判对，55 条两者都对，3 条仅 Gen3 对，39 条都错。前两组在共同角度窗的明显峰数中位数是 6 与 9（相对峰突出度门槛取 3、5、8 时方向一致）。这 36 条均为完整覆盖的 Cu 谱；同轴归一化后，两套模型输入的平滑谱形相关性中位数为 0.9993，匹配峰位偏差中位数为 0，半突出度峰宽与两者判对组接近。Gen3 最常错分成四方、单斜，各 11 条。结果更支持对少峰谱的识别差异，而非普遍缺角、移峰或展宽；矿物家族、训练覆盖与模型差异尚未分离。此分析没有重新训练或选择 Gen3 权重，也不用于调整冻结协议。
