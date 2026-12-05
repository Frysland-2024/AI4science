# 断点恢复能力验收报告（2026-12-05）

> **Historical scope notice (2026-12-05):** Any training budget, launch instruction or receipt described below belongs to its original configuration. The active [380-only paired plan](CURRENT_STATE.md) supersedes it; no reuse as authorization or Stage 0 for the paired schedule. Engineering and frozen historical evidence remain valid within their original scope.


> 任务：AI4science 长周期科研任务的断点恢复与跨 Agent 接管验收。
> 性质：工程恢复验收，非正式科研训练；未启动 HPO / Final Training，未访问 Test / RRUFF。
> 权威证据：`_local/` 下各 stage 报告（本地、gitignore）；本文件为 git 可跟踪结论摘要。

## 七项判定汇总

| 判定 | 结果 | 关键证据 |
| --- | --- | --- |
| CHECKPOINT_INTEGRITY | **PASS** | 五组优先 checkpoint 字段齐全、SHA256 22/22 一致、step=epoch×6780、model/optimizer/RNG/history/contract 正确（`_local/stage_a_audit_report.json`） |
| PROCESS_RESUME | **PASS** | 真实跨进程恢复（leg1 存盘+退出 → leg2 新进程恢复）成功，no extra updates（`_local/stage_b1_restore_report.json`） |
| NUMERICAL_PARITY | **PASS** | 跨进程恢复 vs 连续训练 **bitwise 一致**：model/optimizer/numpy_rng/step/lr 零差异，loss 零差异；连续运行自身可重复（`_local/stage_b2_compare_report.json`） |
| FAILURE_RECOVERY | **PASS** | 10 个故障场景全部通过（写中断 .partial 无影响、孤儿 checkpoint 不采纳、contract 不匹配拒绝、pending_validation roundtrip 等）（`_local/stage_c_fault_matrix.json`） |
| HPO_RECOVERY | **PASS** | 候选清单/晋级记录/预算账本全部持久化且自洽；已完成候选不重跑；自包含（`_local/stage_d_hpo_recovery_report.json`） |
| CROSS_AGENT_HANDOFF | **PASS** | task.py/task_status.py 从任意 cwd 可接管；HANDOFF 含 15 个必需字段；resume_command 可用（`docs/RECOVERY_ACCEPTANCE_HANDOFF.md`） |
| FORMAL_INHERITANCE | **不继承（0 epoch）** | 历史 16 个 pilot epoch 不计入正式 480 epoch 预算；480 预算不变（`_local/stage_f_inheritance_report.json`） |

## 核心发现

1. **bitwise 跨进程恢复成立**：`save_trial_checkpoint` 保存 model/optimizer/step/best/best_step/numpy_rng/torch_rng/cuda_rngs/history/contract/pending_validation；`restore_trial_checkpoint` 精确恢复全部状态。数据采样从 `(seed, epoch)` 确定性派生（epoch_shuffle），不依赖 numpy rng，断点后可精确重现下一批 parent。
2. **CUDA 训练确定性**：Gen2 后端（lanestail2）在相同初始状态+数据下，连续两次 32 步训练 model SHA256 完全相同（`4aec65f5…`），跨进程恢复达到同一位。
3. **孤儿 checkpoint 语义正确**：`gen2_codesign` 以 `pilot.json` 的 committed epochs 为权威，磁盘上存在但未 committed 的 checkpoint 不被采纳（write-ahead 语义）。
4. **numpy RNG 为 PCG64**，其状态是 128-bit Python int（非 ndarray）；早期 digest 脚本误按 array 序列化导致假差异，已修复为确定性 int 序列化。

## 代码修复（本次验收产出，已提交 main）

- `scripts/task.py`、`scripts/task_status.py`：相对任务路径此前相对于调用者 cwd 解析，跨 Agent 从错误目录接管会 `FileNotFoundError`。现统一解析为相对仓库根目录（cwd 独立）。
- `scripts/test_task_cwd.py`（新增）：回归测试，验证从 scripts/ 与 tmp 目录都能用相对路径读取任务状态（2 passed）。

## 资源记录

- GPU 训练累计：约 8 次小规模运行（8–32 步），单次 wall ~40s（其中 import+数据加载+pool 初始化占绝对大头，实际前向反向 <1s）；GPU 实际训练 <10s，远低于 30 分钟上限。
- 无云算力 / 付费 API 支出；未终止其他进程；未修改原始 pilot checkpoint。
- 全程监测：无 GPU 温度异常、无 OOM。

## 未解决问题与恢复入口

1. **正式 V11-HPO-Lite runner 未实现**（`Implementation pending`）：旧 TPE runner、10/20/50 晋级、equal-exposure 架构屏、campaign/handoff 门、source-bound Stage 0 收据等仍需落地。这是正式执行的前置，非本次工程恢复验收范围。
2. **正式 Stage 0 仍未跑**：Gen2 已接受为工程候选，但正式 Stage 0 的剩余项**只剩「完整正式 runner」一项**（多小时热验收已有 98.5 分钟稳态证据 46–65°C、Validation 各架构速率已测毕，均不再缺）。
3. **恢复入口**：新 Agent 执行 `docs/RECOVERY_ACCEPTANCE_HANDOFF.md` §5 的 resume_command 即可接管；本次验收证据已在 `_local/` 落盘，无需重跑。

## 边界声明

- 未启动正式 HPO / Final Training；未访问或评分 Test / RRUFF held-out 数据。
- 未修改原始 pilot checkpoint；未改 `research_state.json`（Phase 2 仍 DEFERRED，各阶段 NOT_RUN）。
- 未合并 Gen2 到 main；未创建未授权 PR；未提交大 checkpoint 或本地数据。
