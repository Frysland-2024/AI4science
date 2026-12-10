# V9–V11 PXRD simulator forensic audit (2026-12-07)

**Retain the current V11 baseline; do not wholesale roll back or replace it.** V11 genuinely changes the simulated physics: the same CIFs acquire wider lines and lose some resolvable weak features. This effect survives a line-profile-only control. It is not evidence that its overall simulator is worse, that Gen2 causes the error, or that peak width caused a particular held-out classifier error. The separate V9/V11 same-cohort experiment showed higher V11 ERM Accuracy on all five panels but lower class-balanced metrics on RRUFF-473 and opXRD-98.

## History and original design lineage

| Repository evidence | Mechanism and purpose | What was validated |
|---|---|---|
| dc6c874; V9 frozen a238273 | First visible import of pymatgen ideal stick generation plus Gaussian scalar width, deterministic same-parent views and independent nuisance operators. First import is not the first design date. | V9 paired learning outcomes exist; do not confuse them with direct calibration of every simulator parameter. |
| 6098eac–b166df4 | July V10 label refers to measurement/PAMPT diagnostic, not a proven direct renderer ancestor. | Research diagnostic only. |
| e31327b, 76d0588, 8e184a7 | November V10 *renderer* was a distinct SimXRD-inspired pilot: fixed pseudo-Voigt eta 0.5, two generic angle terms plus legacy width squared, truncation 20 FWHM. Later dispatch fix corrected incorrect routing; ec30f1a invalidates earlier pre-fix comparison. | No backward inference from the invalid comparison. |
| c888e80/a450442; f18c27b/5557445; b43e28d; pin 20a4d978 | Owner brief asked to evaluate established components before scaling. Standalone V11 implements area-normalized TCH and adds size and microstrain to the Caglioti Gaussian width. Peak-referenced intensity/noise scale fixed in b43e28d. | Seven-system numerical smoke, line area/trend and deterministic view checks, not calibration to real domains. |
| a17c199/169e3f0; 07acaac/025ae04/9888f7c; d00f4ff | Native Gen1 then guarded Gen2 GPU packing/overlap. Published project engineering checks find 8–12% throughput gain and bounded native bitwise batch parity; d00f4ff is a later default route change. | Our CPU packed-fallback test is 112/112 byte-identical to Gen1. Neither test establishes all native CUDA branches or scientific realism; no CUDA was run here. |

The researcher request is documented. The precise chooser of the default ranges, constants and correlations is not established. Do not infer human/AI authorship from Git commit author. The retained PyMatGen API is a direct dependency; documented external code inspection is not code adoption; the ML4pXRDs direct port is the classifier backbone, not the simulator.

## Mechanism-to-source audit

| Mechanism | External basis / implementation | V9 to V11 change and remaining issue |
|---|---|---|
| Ideal peaks, wavelength/grid | pymatgen XRDCalculator is directly called. SimXRD Matgen also uses a pymatgen path; WPEM is a separate branch. | V9/V11 start from one effective Cu K-alpha grid, 10–80 degrees 2theta at 0.02 degrees; no explicit doublet. This is not instrument- or wavelength-calibrated transport for every specimen. |
| Grain size, strain and instrument width | [TCH](https://doi.org/10.1107/S0021889887087090), [Caglioti](https://doi.org/10.1016/0369-643X(58)90029-X), Scherrer and Williamson–Hall; comparable terms in [GSAS-II](https://github.com/AdvancedPhotonSource/GSAS-II) are not the same parameters/units. [Schopmans](https://doi.org/10.1039/D3DD00071K) code converts Scherrer radians to degrees and broadens with normalized Gaussian. | V9 uses scalar Gaussian .08–.20 deg. V11 sets W to that draw squared, U=.0012 and V=.0004 deg squared; D uniform 50–200 nm and epsilon 1e-5–2e-4, K=.9, 1.54184 angstrom. V11 checks nm-to-angstrom and radians-to-degree; exact parameter priors are project-defined, not calibration. Adding size/strain to a legacy width could double-allocate broadening if that width represented the whole instrument+sample response; no proof of double counting without measurement provenance. |
| Line profile and intensity | TCH shared-FWHM Gaussian/Lorentz mixture faithfully implements the published mathematical approximation; numerical area handling is project code. | Angle-dependent widths change heights even with equal integrated areas. Controlled two-stick test gives 75/20 deg peak-height ratio 0.848 in V11 versus 1.000 in V9. This is a physical representation change, not per-peak randomization or an arithmetic defect. |
| Peak shift and lattice deformation | Uniform instrument zero-offset is a simple model. [SimXRD](https://github.com/Bin-Cao/SimXRD/tree/821f145ac3f04a1dfe91cc813a31216c14cd74a5) also exposes lattice deformation/shear and separate Matgen/WPEM behavior. | Both V9/V11 shift all peak centres together (p=.5, uniform ±.20 deg when active). No independent line jitter or random lattice-parameter changes in this classifier path. Microstrain broadens; it is not itself a lattice shift. |
| Orientation and relative intensity | March–Dollase is a physical prior; [Oviedo](https://doi.org/10.1038/s41524-019-0196-x) is augmentation prior art, not implementation lineage. SimXRD Matgen uses a different clipped random per-peak/intensity treatment, Debye-like damping and deformation. | V9/V11 apply reflection-aware March–Dollase to low-index candidate orientations (16, p=.7, r=.8–1). Texture changes relative intensities; no generic extra per-peak intensity jitter found in the pinned project path. Independent angle-dependent peak height adds a second route for relative height change. Data do not establish overtexture across real instruments. |
| Background, shot/readout noise and normalization | Project factorized polynomial/background floor and Poisson plus Gaussian readout; [AlphaDiffract V2](https://arxiv.org/html/2603.23367v2) separates GSAS-II generation from training-time measured-noise-informed augmentation. | Shared nominal distributions; V11 normalizes clean rendered peak to one before applying nuisance, unlike V9 sigma reference. Thus matching draw parameters do not yield matching SNR or background fraction. Train polynomial baseline p=.5 amplitude up to .02, count scale log-uniform 2500–40000 and readout 0–2 counts. Not independently measured count calibration. |
| Cutoff and coupled states | Virtual discretized area normalization makes visible edge contributions physically sensible; crop ordering and factorized joint priors are project code. | Peak table only requests centres inside the output window; line convolution can conserve area only for peaks it receives. Sampling uses factorized nuisance RNG and no shared latent instrument/measurement state. Do not equate sampled probabilities to real joint frequencies. |

V11 was independently implemented after documented inspection of SimXRD, GSAS-II, ML4pXRDs and PhaseSmith; a review link is not a source-code import. XQueryer is an external comparator whose published methods use PySimXRD, not the design ancestor established for this project. [InformedXRD](https://arxiv.org/html/2611.01525v1) XRDBench checkpoints use SimXRD train_1; they are not six independent physics pipelines.

## Numerical and physical experiments

- **Matched internal panel:** 14 vetted common training CIFs, two per seven crystal systems, simple and more complex stored cells; eight shared train-profile draws per CIF (112). Common nuisance code and config verified by Git. Full native-summary median half-prominence width 0.145 → 0.198 deg and prominence≥.01 count 49 → 40. With only line rendering changed and shift/texture/background/noise removed: width 0.149 → 0.201 deg and weak-stick proximity 90.6% → 77.8%. Paired per-CIF width increased 14/14; weak proximity declined 11/14 full and 12/14 line-only; strong proximity median remained 100% in both full conditions. Median full weak-proximity delta: -7.0 pp in simple CIFs and -16.1 pp in complex CIFs (seven each). This points to separability rather than mean peak shifts; nearest-peak proximity is not identified intensity recovery.
- **Off-window reproduction (concrete limitation):** in the current ideal peak generator a known cubic pattern has a reflection at 9.96 deg present in a guard-band table and absent in the 10–80 table. With an isolated unit-area test line there, V11 would place 0.378 of its area inside the detector window and contribute 0.881 of the 20-degree reference peak height at the first bin. Existing virtual normalization handles retained off-grid samples but not missing peak centres. This demonstrates a boundary mechanism, not a whole-panel error magnitude. Minimal prospective fix is a peak-table guard band before shifting/convolving, then crop, with regression tests and a versioned contract; no production code changed.
- **Train law:** 4,096 actual sampler calls match nominal p≈.50 shift, .50 background, .70 texture, 1.00 broadening, 1.00 count noise. Median V11 total width at 45 deg is 0.197 deg (P10–P90 0.140–0.247). Under separately simulated top-decile severities for |shift|, width, background, inverse counts and |log r|, 8.30% combine at least two and 0.85% at least three. This characterizes a synthetic prior, not experimental rarity. No reliable real joint metadata for all five knobs was established.

### Public control and real-distribution descriptive panel

We actually ran the unmodified pinned public SimXRD default Matgen evaluator on the same 14 CIFs (three deterministic, native draws each; 42 outputs). Different augmentation priors were intentionally retained, not forced to match our renderer. This restores a representative public code path, not the original 4M generation environment or exact train_1 output. No native AlphaDiffract GSAS-II spectrum was produced: the authors pin Python 3.13 plus the GSAS-II 5.5.2 compiled/runtime chain and instrument settings; the audit host lacked that environment. A hand-built AlphaDiffract stand-in would not be a faithful counterfactual.

| Panel | n | Half-prominence width (strong peaks, deg) | Resolved peak count | P10 level | HF residual proxy |
|---|---:|---:|---:|---:|---:|
| Matched CIF V9 | 112 | 0.1551 | 42 | 0.0007765 | 0.0008482 |
| Matched CIF Gen1 | 112 | 0.2096 | 36 | 0.001312 | 0.0007359 |
| Matched CIF Gen2_CPU_fallback | 112 | 0.2096 | 36 | 0.001312 | 0.0007359 |
| Matched CIF SimXRD native defaults | 42 | 0.6023 | 98.5 | 0.03257 | 0.006168 |
| CNRS-461 | 461 | 0.1554 | 30 | 0.02914 | 0.0004723 |
| opXRD-98 | 98 | 0.1612 | 24.5 | 0.01996 | 0.0007578 |
| RRUFF-473 explicit_calculated_powder | 263 | 0.1459 | 55 | 0 | 7.868e-05 |
| RRUFF-473 powder_description_not_explicitly_calculated | 210 | 0.09924 | 236 | 0.0333 | 0.01173 |
| V11 synthetic ood_broadening | 210 | 0.3326 | 27 | 0.0004827 | 1.987e-05 |
| V11 synthetic ood_noise | 210 | 0.1277 | 54 | 0 | 0.003486 |

Shared feature definition: max scale, 0.02-degree grids, minimum prominence .015 and width two bins; strong prominence .08. Half-prominence width is not a fitted instrumental FWHM. Q10 is not a fitted background; high-frequency roughness includes detector response, interpolation and structure, not true count SNR. Very noisy traces inflate peak counts. RRUFF-473 source flags do not certify measurement status/wavelength row by row, and the official datasets overlap. Metrics describe these groups rather than an identical case mix. The broadening-only OOD panel is intentionally a stress case, not train.

On the overlap window (20 to 79.92 deg) using a separate, documented peak detector, native SimXRD had median P10 0.0493, roughness 0.0067, and apparent strong width 0.0798 deg. The unsmoothed apparent width is sensitive to noise local maxima. Under the documented common seven-point quadratic Savitzky-Golay and 5% prominence rule, the medians are 0.553 deg (SimXRD), 0.159 (V9), 0.216 (Gen1): apparent rankings against SimXRD reverse with the detector. Only V11 > V9 is robust in these controls. SimXRD background and roughness are higher; no universal ranking of disturbance strength or physical fit follows.

The default public Matgen wrapper accepts a sampled zero shift at the high-throughput entry point but does not pass it into that backend; changing only zero shift from -1.5 to +1.5 with RNG reset produced exactly the same spectrum (max difference 0). WPEM forwards it and passed a one-CIF smoke test, not pooled here. A dimensional concern in the pinned Matgen size-to-width route is recorded as a source audit lead, not an assumed bug in the original dataset or a unilateral patch.

## Decisions and next validation

| Choice | Decision and cost |
|---|---|
| Keep current V11/Gen2 baseline | Retain mathematically grounded width models and faster verified execution as the baseline. Freeze current experiment; 0 GPU hours. |
| Simplify/recalibrate V11 | Highest priority. 2 × 2 same CIF, exact sticks and random views: Gaussian vs TCH, each at matched width and at current width. Apply guard band as a separate regression (not in the first shape comparison). Compare weak doublet resolution and conditional width by angle on separate instrument standards; CPU only initially. |
| Restore some V9 | Keep Gaussian as control as it preserves weak features more often. Do not restore the whole recipe or infer wider physics caused score regression: dimensions, priors, model history and cohorts are confounded. CPU initially. |
| Adopt SimXRD wholesale | Not justified. Use the pinned native 42-spectrum run as an independent control with documented environment; do not treat default settings or six derived checkpoints as superiority. Additional small control CPU only. |
| Add calibrated GSAS-II reference | Worth one separate CPU instrument-standard comparison after provisioning native compiled environment. Do not launch model training just to try a simulator. |

If the CPU study isolates a useful change, seek separate authorization for one controlled A0 training pair (same parents, init, optimizer, order, update budget; only linewidth model/range changes). As a cost envelope only, two five-epoch arms are about 40 minutes at recent ~4 minutes/epoch before full validation overhead. Do not tune against the existing real-domain test. Calibrate on external instrument standards or a separate eligible development domain with untouched confirmation held out.

**No production simulator, weights, scorecards, real benchmark labels, or JS training were changed.** The local manifest with SHA-256, source code, public same-CIF outputs and plots supports reproduction; repository synchronization carries aggregate evidence only.

## 2026-12-10：Gen4 背底、择优取向与晶胞扰动复核（已归档；不实施）

**决定：Gen4 模拟器与训练保持现状。** 保留训练中的固定平底、已有 Chebyshev 实现及冻结评价协议。暂不启用额外 March–Dollase 训练增强、不叠加 Debye–Waller 衰减、不加入晶胞变形；本次不重训、不重新评分。

**背底结论：不额外加背景。** 保留 Gen4 训练中的固定平底，不新增随角度变化的背景（如随机 Chebyshev 曲线）。背景形状与随机测量噪声是两回事；原有整谱 Poisson–Gaussian 噪声和背底扰动验证协议保持不变。

**为什么不加：**134 条 GTIIT 陶瓷实测谱的背底起伏中位数约为净主峰高度的 0.44%；三阶 Chebyshev 相对固定平底的留出拟合误差中位数只从 0.185 降到 0.182 个百分点。对当前陶瓷晶系任务，额外叠加未经实测标定的曲线更可能起反作用：人为改变峰间基线和弱峰对比度，给模型增加与晶系无关的变化。薄膜的宽隆起可能来自膜或基底散射，不用来设定陶瓷背景。这是基于谱形的判断，尚未通过分类消融测得准确率下降。

### 本地实测谱的背底形状

在现有索引中去除 109 个同次测量的备选导出、8 个正式实验室队列或同源批次记录、92 个无完整共同角窗的记录，分析了 291 条实测扫描。计数为扫描次数，不等同于独立试样。使用原始强度的共同 20–65° 2θ 区间，不插值、不扣底：18 个 2.5° 区间内各取强度第 20 百分位估计局部低包络；起伏定义为包络的 P90–P10，相对于三点中值滤波后的最强峰减去包络中位数。它不是模拟器的幅度系数。

| 来源（部分分组为大组的子集） | 扫描数 | 起伏中位数 | 起伏 >2% |
| --- | ---: | ---: | ---: |
| 全部 | 291 | 1.95% | 144 |
| 陶瓷项目 | 134 | 0.44% | 11 |
| 其中：压电陶瓷典型项目 | 47 | 0.42% | 0 |
| 其中：反铁电陶瓷项目 | 52 | 1.04% | 6 |
| 电极／ALD | 56 | 7.96% | 56 |
| 聚合物库 | 44 | 38.18% | 37 |
| MXene 库 | 17 | 22.15% | 14 |
| 教学 AACVD 薄膜 | 5 | 19.22% | 5 |
| 其他教学谱 | 5 | <1% | 1 |

陶瓷组起伏的 P10–P90 为 0.33–1.91%，只有 1 条超过 5%；换成局部第 15 或 25 百分位，起伏中位数分别为 0.41% 和 0.48%。按角窗交错留出评估，三阶 Chebyshev 在 53/134 条陶瓷扫描上比平底的平均绝对误差低，在 42/134 条上比直线低。平底与三阶两者的误差中位数分别为 0.185 与 0.182 个百分点；反铁电陶瓷子组为 0.344 与 0.140 个百分点。拟合改进不等于分类收益。薄膜与聚合物的宽信号可能含有样品或基底的漫散射，不等同于仪器背底；缺同几何裸基底对照，不判定 AACVD 宽信号来源，也不拿它定陶瓷增强。原始谱、逐谱统计、图、分析脚本及内部资料继续本地留存。

### 文献和代码核对

- [Schuetzke et al. 2021](https://doi.org/10.1107/S2052252521002402) 在铁矿／水泥多相物相任务训练中，用 TOPAS 生成 March–Dollase（r=0.5–1.5），再叠加 3–5 阶 Chebyshev 背底；这不是七晶系消融。没有找到该论文原始 CNN 权重或完整训练管线。[第一作者后续的 Python 模拟器](https://github.com/jschuetzke/python-powder-diffraction/tree/29f35890d41fc0275832673eb117ee20accb84ea) 有 Chebyshev 实现，不能等同于 2021 TOPAS 原版。论文正文已归档；出版社的 TOPAS 示例附件未能取得。
- [Lee et al. 2023](https://doi.org/10.1002/aisy.202300140) 从 16 个低指数候选中选轴，含织构组使用改写的 March 函数（G1=0.5–0.9），论文称背底为六阶多项式，没有指定 Chebyshev。作者同一 RRUFF 队列的 Small FCN 无织构组 70.53%、含织构组 64.95%，不构成严格单变量对照。报告 74.24% 的 Large FCN 不在[公开发布](https://github.com/socoolblue/Advanced_XRD_Analysis/tree/e78c38dfa7b340d0f4f4477e6c1c82344a0fae25)中；已归档三种 Small FCN、两个 Small Pix2Pix 文件与公开笔记本，并核对校验值。
- [OpenAlphaDiffract](https://arxiv.org/html/2603.23367v2) 的公开生成路径未显示启用非平凡 March–Dollase 或随机曲线背底；GSAS-II 默认 Chebyshev 设置在这里是常数项，Poisson–Gaussian 噪声不等于曲线背底。论文的 RRUFF 输入为已扣底版本。
- [Bin Cao / SimXRD，附录 B.4](https://arxiv.org/html/2406.15469v2#A2.SS4) 与[公开生成代码](https://github.com/Bin-Cao/SimXRD/tree/main/src)：随机峰强扰动不等于按晶向计算的 March–Dollase；六阶随机多项式不等于指定 Chebyshev。代码将一个角度相关的指数因子施加于已算出的峰强；论文描述的位移振幅约 0.01–0.5 Å。论文描述最大 10% 晶格变形，公开接口默认关闭变形，打开后的默认拉伸和剪切参数各为 1%。论文范围、接口默认值、发布数据的逐谱配置不能互相替代。[InformedXRD 的六个公开基线](https://huggingface.co/informedxrd/informedxrd-checkpoints)声明继承 SimXRD 训练协议。

### 如将来重开，优先验证的机制

1. **择优取向**：旧训练档 r=0.8–1.0 是轻档候选，不是实测标定；在 r=0.8，单反射的理论方向修正约 0.72–1.95 倍。旧 OOD 档 r=0.5–0.8 明显更强，不直接转作默认训练增强。若单独验证，保持基准视图干净，只改扰动视图。
2. **Debye–Waller（已核对）**：Gen4 在 GSAS-II 计算结构因子时已计入热衰减，不另加整峰乘子；原生 Uiso 对照见下节。
3. **保晶系晶胞变形**：可研究方向相关的峰位移动，有别于全谱零点偏移和微应变展宽（见 [IUCr](https://onlinelibrary.wiley.com/iucr/itc/Ha/ch1o1v0001/sec1o1o4o1o2/)）。不能照搬三轴独立拉伸及随机剪切并保留旧标签。若验证，先用晶系约束下的小幅晶格变化，例如四方保持 a=b 和直角，再检查对称性与标签一致性。

以上是物理和工程审计，不是待自动执行的实验，也没有证明任一改动能提高真实域准确率。

### Gen4 Debye–Waller 热衰减核对（2026-12-10）

**原有 Gen4 模拟已包含 Debye–Waller 热衰减。** GSAS-II 的 `StructureFactor2` 在计算结构因子时已计入原子位移因子；GPU 渲染使用缓存的 |F|²，不需要再乘一次 SimXRD 的整峰系数。这不是新增训练扰动。

- **反射缓存核对：**12 个覆盖七晶系的 Gen4 训练集 CIF，10–80°（2θ）内按 hkl 对齐的 5,857 条反射，其缓存 |F|² 与建库同期 GSAS-II Stage 0 参考逐项一致。建库参考版本和当前版本分开核对，下面的 Uiso 对照均使用同一版本（5.11.0）。
- **原生单变量对照：**固定 CIF、仪器和渲染设置（Cu 波长 1.54184 Å）。12 个 CIF 导入后的各原子 Uiso 均为 0.010 Å²，再以 0、0.005、0.020、0.030 Å² 分别重算。晶面间距和峰位不变。Uiso 从 0.010 增至 0.020 Å² 后，10–30°、30–55°、55–80° 的 |F|² 比值分别为 **0.970、0.905、0.808**（先按结构取中位数，再跨结构取中位数；归一化前）；高角谱扣除设定常数底后的积分面积比为 0.819。
- **为何不能再乘一遍：**各原子共享同一各向同性位移增量时，强度比为 exp[−16π² ΔU (sin θ / λ)²]。给已经包含 0.010 Å² 的缓存再叠加等效于 0.020 Å² 的全量乘子，结果相当于 0.030 Å²，而非目标 0.020 Å²；高角强度比会降到约 **0.653**。不同原子有不同位移增量或改动各向异性位移参数时，不能用这条全局捷径，应重算结构因子。

**决定：保持 Gen4 原实现，不重复施加热衰减。** 本次是训练集结构上的物理计算核对，不是温度标定或分类性能验证；没有改动模拟器、训练或正式评分。脚本、输入清单和逐结构明细本地留存，Git 记录方法及汇总结果。
