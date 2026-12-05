# 断点恢复验收 — 跨 Agent 接管文档（HANDOFF）

> 任何新 Agent 仅凭本仓库 + 本文件 + 下列状态文件即可继续，无需原 Agent 聊天记录。
> 最后更新：2026-12-05（Stage A–E 已完成）。

## 1. 任务身份

| 字段 | 值 |
| --- | --- |
| task_id | `recovery-acceptance-20261205` |
| task_type | `pxrd-breakpoint-recovery-acceptance`（工程恢复验收，非科研训练） |
| status | Stage A–E 完成；Stage F + 交付 待续 |
| source_commit | `a43c27b8ef5e6d4e1c3d0eaf9e93d6f0b51b3c17`（V11-HPO-Lite 计划批准） |
| updated_at | 2026-12-05T12:45+08:00 |

## 2. 环境锚点

- 仓库：`E:\AI4science`（main 分支）
- Gen2 工作树：`E:\AI4science\_local\gpu_native_gen2_20261205`（分支 `perf/v11-gen2-20261205`，封存提交 `025ae04`）
- Python：`E:\AI4science\.venvs\xrd_test\Scripts\python.exe`（Python 3.11.9, torch 2.13.0+cu126）
- 原始 pilot checkpoint（只读，勿改）：`_local/gen2_continuation_receipts_20261205/pilot/`

## 3. 状态文件映射（字段清单 → 权威文件）

| 统一字段 | 权威位置 |
| --- | --- |
| config_hash | `pilot/pilot.json` → `identity.configs` + `identity.source_hashes`（91 文件 SHA256） |
| data_hash | `pilot/pilot.json` → `identity.data`、`identity.pack`、`identity.panel` |
| checkpoint_path | `pilot/pilot.json` → `trials[*].epochs[*].checkpoint`（22 个） |
| checkpoint_sha256 | `pilot/pilot.json` → `trials[*].epochs[*].checkpoint_sha256`（Stage A 已验证 22/22 一致） |
| completed_steps | 五组优先候选：A0=4 / A1=2 / A2=2 / A3=4 / A3_lambda6=4 epoch（合计 16） |
| committed_exposure | `pilot/pilot.json` → `committed_train_parents`=2,386,516；`committed_validation_profile_parents`=3,068,340 |
| remaining_budget | 本次验收剩余：Stage F + 交付（无正式训练预算，execution DEFERRED） |
| current_stage | `stage_f`（正式继承资格判断） |
| pending_validation | 各 checkpoint `pending_validation`=null（pilot 每 epoch 全量 validation，无遗留） |
| last_error | 已修复：`task.py`/`task_status.py` 相对路径 cwd 依赖（见 scripts/test_task_cwd.py） |
| next_action | 完成 Stage F 判断 + 七项判定汇总 + GitHub 同步 |

## 4. 已完成阶段结论（证据在 `_local/`）

| 阶段 | 结论 | 报告 |
| --- | --- | --- |
| A 静态审计 | PASS | `_local/stage_a_audit_report.json` |
| B 断点恢复 | PASS（bitwise） | `_local/stage_b1_restore_report.json` + `_local/stage_b2_compare_report.json` |
| C 故障注入 | PASS（10/10） | `_local/stage_c_fault_matrix.json` |
| D HPO 任务级恢复 | PASS | `_local/stage_d_hpo_recovery_report.json` |
| E 跨 Agent 接管 | PASS（见下） | 本文件 + `scripts/test_task_cwd.py` |

## 5. resume_command（新 Agent 接管第一步）

```bash
cd E:\AI4science
.venvs\xrd_test\Scripts\python.exe scripts\task.py context          # 全局任务状态 + git 状态
.venvs\xrd_test\Scripts\python.exe scripts\task.py status _local/tasks/gen2_integration   # 查看任务
```

剩余工作 = 完成 **Stage F**（历史 16 epoch 正式继承资格判断）并汇总七项判定，见任务规范 §五 Stage F 与 §八 交付。恢复入口无需重跑 Stage A–E（证据已落盘）。

## 6. 硬边界（任何新 Agent 必须遵守）

- 不启动正式 HPO / Final Training；不访问 Test / RRUFF held-out 数据。
- 不修改原始 pilot checkpoint；不改 `research_state.json`。
- 不擅自合并 Gen2 到 main；不创建未授权 PR。
- 不删除 `_local/` 下的验收证据。
