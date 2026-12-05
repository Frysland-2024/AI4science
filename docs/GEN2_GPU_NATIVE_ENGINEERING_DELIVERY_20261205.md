# Gen 2 GPU-Native 工程验收交付（2026-12-05）

> **Historical scope notice (2026-12-05):** Any training budget, launch instruction or receipt described below belongs to its original configuration. The active [380-only paired plan](CURRENT_STATE.md) supersedes it; no reuse as authorization or Stage 0 for the paired schedule. Engineering and frozen historical evidence remain valid within their original scope.


> **状态：工程验收已通过（owner 2026-12-05 接受 Gen 2 为正式执行后端候选），但非正式 Stage 0，非执行授权。** 本文件固化验收证据与决策，不改变 `research_state.json`（Phase 2 仍 DEFERRED，各阶段仍 NOT_RUN）。分支边界：Gen 1 冻结于 `perf/v11-gpu-native-20261205`（commit `169e3f0`，fallback），Gen 2 候选在 `perf/v11-gen2-20261205`（HEAD `025ae04`）。

## 结论摘要

Gen 2 GPU-native 训练后端（`gpu-native-gen2-fp64-two-lane-graph`）在 RTX 4060 Laptop 上完成了工程验收：

- 四架构 A0–A3 **完整 epoch** 跑通；
- **梯度兼容性**（bitwise / cosine）验证通过；
- **中断恢复**（resume）集成验证通过；
- train pack / validation cache **哈希全验**。

吞吐相对 Gen 1 提升约 **+8%~+12%**（A3 完整 epoch +10.95%），**未达 AGENTS.md 设定的 20–30% 探索目标**。owner 已于 2026-12-05 拍板**接受 Gen 2**（正确性证据已齐、零租用成本白赚、不改变科学协议）。

## 验收证据

- 收据：`_local/gen2_target_acceptance_20261205a/receipt.json`
- `status = ENGINEERING_ACCEPTANCE_COMPLETE`；`scope = engineering_acceptance_not_formal_stage0`
- host = LAPTOP-C5BLN5LQ；GPU = NVIDIA GeForce RTX 4060 Laptop GPU
- 时间：2026-12-05 03:15–03:39 UTC（北京时间 11:15–11:39）
- `test_rruff_access = false`（无 RRUFF / Test 访问）

### 四架构完整 epoch（108,478 parents / 6,780 steps）

| 架构 | Train rate (parents/s) | 峰值显存 (GiB) | Validation rate (profile-parents/s) | wall (s) |
| --- | ---: | ---: | ---: | ---: |
| A0 | 532.04 | 0.502 | 2095.14 | 270.46 |
| A1 | 483.90 | 0.506 | 1915.63 | 296.98 |
| A2 | 561.57 | 0.455 | 2125.80 | 258.78 |
| A3 | 591.64 | 0.427 | 2022.01 | 252.33 |

### 科学正确性

- **梯度兼容性**（`gradient_compatibility_probe`，4 batches）：`spectra_bitwise=true`；cosine_abs_diff 1.5e-6 ~ 6.4e-6；gen2 与 reference_repeat 的 rel_l2 同量级（~1e-5）。scope 注明为「有界采样 FP32 learned-state 检查，非新梯度 gate」。
- **中断恢复**（`integrated_resume`）：checkpoint parity（history / model / optimizer / pending_validation / step）全 true；`no_extra_updates=true`（64 steps）。
- **数据/缓存身份**：train pack 全部数组哈希验证通过；validation cache（6 profiles，23,245 parents）哈希通过。

### 科学协议（与 Gen 1 一致，未改变）

- 训练 parents 108,478 / Validation 23,245 / held-out Test 23,245
- effective batch 16 / microbatch 16；precision 原始 BF16
- `formal_execution = LOCKED_PENDING_REVIEWED_STAGE0_AND_GRADIENT_COMPATIBILITY`（梯度兼容性 probe 已通过，但本验收仍是工程级、非正式 Stage 0）

## 收益评估

matched 8,192-exposure 探针（来源：`server_migration/GEN2_RESEARCH.md`）：

| 架构 | Gen 1 (parents/s) | Gen 2 (parents/s) | 提升 |
| --- | ---: | ---: | ---: |
| A0 | 521.48 | 566.33 | +8.6% |
| A1 | 469.61 | 508.37 | +8.3% |
| A2 | 538.43 | 597.95 | +11.1% |
| A3 | 582.72 | 654.87 | +12.4% |

A3 完整 epoch：571.45 → 634.02（**+10.95%**）。

- 探索目标（AGENTS.md）：额外 **20–30%** 吞吐。实际约 +8%~+12%，**未达标**。
- 规划预算（30% 余量）：约 **61.7–75.2 GPU 小时**（900 epoch 协议）。

## 决策（2026-12-05 owner 拍板：接受 Gen 2）

**决定：接受 Gen 2 作为正式 GPU-native 执行后端候选**，替代 Gen 1 的主候选地位；Gen 1 保留在 `169e3f0` 作为 fallback。

- 理由：正确性证据（梯度 bitwise、resume、哈希）已齐；+11% 是零租用成本的白赚（900 epoch 约省 5 小时）；不改变任何科学协议。20–30% 是探索目标而非硬性 gate。
- 已落实：验收结论已写入 `docs/CURRENT_STATE.md`（权威）与 `AGENTS.md`（agent 规则）。
- 分支：`perf/v11-gen2-20261205` 保持独立（不 merge 到 main），待正式 Stage 0 后纳入主路径。
- 正式 Stage 0 前仍待补：**仅「完整正式 runner」一项**。（多小时热验收：98.5 分钟 pilot 温度稳态 46–65°C、零 ≥80°C 样本，owner 认可已足够、不补跑；Validation 各架构速率已在验收 receipt 测毕：A0 2095 / A1 1916 / A2 2126 / A3 2022 profile-parents/s）

## 边界声明

- 本交付**不改变** `research_state.json`：Phase 2 仍 DEFERRED，Stage 0 / HPO / confirmation / final / Test / RRUFF 仍 NOT_RUN。
- 本交付**不授权**任何正式实验、held-out 评分或租用计算。
- Gen 1（`169e3f0`）作为 fallback 保留在其独立分支；Gen 2（`perf/v11-gen2-20261205`）同样保持独立，待正式 Stage 0 后纳入主路径。
