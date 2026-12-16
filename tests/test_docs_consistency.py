"""Tests: the guard catches explicit contradictions and ignores archives."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_docs_consistency.py"
spec = importlib.util.spec_from_file_location("doc_guard", SCRIPT)
guard = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(guard)

class DocsGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.put("AGENTS.md", """# AGENTS
## Current research direction (2026-11-09)
**Active:** PXRD seven-crystal-system classification. First complete [Issue #61](https://github.com/example) (readiness); only then consider [Issue #55](https://github.com/example) (HPO).
## Historical policy
The old freeze is archived.
""")
        self.put("docs/CURRENT_STATE.md", """2026-11-09: 没有启动 HPO。
**Decision: RRUFF-Cu1011 is the official prospective PRIMARY seven-system real-domain benchmark**.
""")
        for filename in guard.PUBLIC_DOCS:
            self.put(filename, "# Current project\nPrimary RRUFF-Cu1011 benchmark.\n")

    def put(self, filename, text):
        path = self.root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def issues(self):
        return guard.inspect(self.root)

    def test_current_state_passes(self):
        self.assertEqual(self.issues(), [])

    def test_structured_status_source_does_not_require_legacy_heading(self):
        state = {
            "schema": 3,
            "date": "2026-11-21",
            "direction": "PXRD seven-crystal-system classification",
            "phase1_status": "COMPLETE",
            "phase1_results": "FROZEN",
            "phase2_status": "INCOMPLETE",
            "manuscript_status": "BLOCKED_PENDING_PHASE2",
            "execution": "DEFERRED",
            "local_preflight": "PASS",
            "issue61": "CLOSED_LOCAL_SCOPE",
            "issue55": "OPEN_DEFERRED",
            "benchmark": "RRUFF-Cu1011",
            "stages": {
                "target_stage0": "NOT_RUN",
                "hpo": "NOT_RUN",
                "confirmation": "NOT_RUN",
                "final_training": "NOT_RUN",
                "synthetic_test": "NOT_RUN",
                "rruff_scoring": "NOT_RUN",
            },
        }
        self.put("research_state.json", json.dumps(state, indent=2) + "\n")

        sync_script = Path(__file__).resolve().parents[1] / "scripts/sync_docs.py"
        sync_spec = importlib.util.spec_from_file_location("sync_docs_for_test", sync_script)
        assert sync_spec and sync_spec.loader
        sync = importlib.util.module_from_spec(sync_spec)
        sync_spec.loader.exec_module(sync)
        managed_block = f"{sync.BEGIN}\n{sync.render(state)}\n{sync.END}\n"

        for filename in sync.DOCS:
            heading = "# Fixture\n"
            if filename == "AGENTS.md":
                heading = "# AGENTS\n## Current research status\n"
            elif filename == "docs/CURRENT_STATE.md":
                heading = "# Current state\n"
            self.put(filename, heading + managed_block)

        self.assertEqual(self.issues(), [])

    def test_completed_local_preflight_then_gpu_gate_passes(self):
        self.put("AGENTS.md", """# AGENTS
## Current research direction (2026-11-09)
**Active:** PXRD seven-system classification. Issue #61 local preflight are complete; GPU HPO remains NOT_RUN. The next execution gate is [Issue #55](https://github.com/example): first validate the native Windows target GPU Stage 0, then separately authorize full-parent HPO.
## Historical policy
The old freeze is archived.
""")
        self.assertEqual(self.issues(), [])

    def test_new_sequence_cannot_put_hpo_before_gpu_gate(self):
        self.put("AGENTS.md", """# AGENTS
## Current research direction (2026-11-09)
**Active:** PXRD seven-system classification. Issue #61 local preflight are complete. The next execution gate is [Issue #55](https://github.com/example): first authorize full-parent HPO, then validate Windows GPU Stage 0.
## Historical policy
The old freeze is archived.
""")
        self.assertTrue(any("Stage 0 before" in x for x in self.issues()))

    def test_new_sequence_requires_actual_local_preflight_completion(self):
        self.put("AGENTS.md", """# AGENTS
## Current research direction (2026-11-09)
**Active:** PXRD seven-system classification. Issue #61 local preflight NOT_RUN. The next execution gate is [Issue #55](https://github.com/example): first validate Windows GPU Stage 0, then separately authorize full-parent HPO.
## Historical policy
The old freeze is archived.
""")
        self.assertTrue(any("completed local preflight" in x for x in self.issues()))

    def test_real_repo_docs_consistency(self):
        # Prevent a synthetic-fixture green run while live AGENTS.md fails.
        self.assertEqual(guard.inspect(Path(__file__).resolve().parents[1]), [])

    def test_old_writeup_freeze_fails(self):
        self.put("docs/REVIEWER_GUIDE.md", "RRUFF-Cu1011. No new experiments are in scope.\n")
        self.assertTrue(any("freeze" in x for x in self.issues()))

    def test_old_primary_benchmark_fails(self):
        self.put("README.md", "Our primary RRUFF-1034 benchmark; historical RRUFF-Cu1011.\n")
        self.assertTrue(any("RRUFF-1034" in x and "primary" in x for x in self.issues()))

    def test_archived_cohort_is_not_a_violation(self):
        self.put("README.md", "Primary RRUFF-Cu1011, historical RRUFF-1034 was superseded.\n")
        self.assertEqual(self.issues(), [])

    def test_unrun_v11_completion_fails(self):
        self.put("README.md", "RRUFF-Cu1011. V11 training completed.\n")
        self.assertTrue(any("claimed complete" in x for x in self.issues()))

    def test_phase1_standalone_paper_claim_fails(self):
        self.put("README.md", "RRUFF-Cu1011. Phase 1 is sufficient for a standalone paper.\n")
        self.assertTrue(any("overclaimed" in x for x in self.issues()))

    def test_broken_link_fails(self):
        self.put("README.md", "RRUFF-Cu1011. [missing](docs/nonexistent.md)\n")
        self.assertTrue(any("broken local link" in x for x in self.issues()))

    def test_external_and_anchor_links_are_ignored(self):
        self.put("README.md", "RRUFF-Cu1011. [external](https://example.com) [jump](#top)\n")
        self.assertEqual(self.issues(), [])

    def test_archived_file_is_excluded(self):
        self.put("docs/PROJECT_HISTORY.md", "No new experiments are in scope. Primary RRUFF-1034.\n")
        self.assertEqual(self.issues(), [])

    def test_missing_authority_fails(self):
        (self.root / "AGENTS.md").unlink()
        self.assertTrue(any("required current document" in x for x in self.issues()))

    def test_broken_link_in_agents_or_current_state_fails(self):
        self.put(
            "docs/CURRENT_STATE.md",
            "2026-11-09: 没有启动 HPO。\n"
            "**Decision: RRUFF-Cu1011 is the official prospective PRIMARY seven-system real-domain benchmark**.\n"
            "See [missing](NO_SUCH_DOC.md).\n",
        )
        self.assertTrue(any("broken local link NO_SUCH_DOC.md" in x for x in self.issues()))

    def test_broken_cross_file_anchor_fails(self):
        self.put("docs/TARGET.md", "# Real Heading\n")
        self.put("README.md", "RRUFF-Cu1011. [bad](docs/TARGET.md#nonexistent-anchor)\n")
        self.assertTrue(any("broken local anchor" in x for x in self.issues()))

    def test_machine_specific_absolute_path_fails(self):
        self.put("README.md", "RRUFF-Cu1011. Local checkout at D:\\private_worktree\\data.\n")
        self.assertTrue(any("machine-specific absolute path" in x for x in self.issues()))

    def test_piezoai_metadata_drift_fails(self):
        cfg = {
            "encoder_path": "enc.pt",
            "encoder_sha256": "a" * 64,
            "head_path": "head.npz",
            "head_sha256": "b" * 64,
            "optional_sidehead_path": "sh.pt",
            "optional_sidehead_sha256": "c" * 64,
        }
        self.put("deployments/PiezoAI_v1.0.0/deployment.json", json.dumps(cfg, indent=2) + "\n")
        self.put(
            "deployments/PiezoAI_v1.0.0/artifact_hashes.json",
            json.dumps({"enc.pt": "a" * 64, "head.npz": "b" * 64, "sh.pt": "d" * 64}, indent=2) + "\n",
        )
        self.put(
            "docs/state/piezoai_current.json",
            json.dumps(
                {
                    "deployment_config": "deployments/PiezoAI_v1.0.0/deployment.json",
                    "deployment_config_sha256": "0" * 64,
                    "encoder_sha256": "a" * 64,
                    "head_sha256": "b" * 64,
                    "optional_sidehead_path": "sh.pt",
                    "optional_sidehead_sha256": "c" * 64,
                },
                indent=2,
            )
            + "\n",
        )
        problems = self.issues()
        self.assertTrue(any("deployment_config_sha256" in x for x in problems))
        self.assertTrue(any("artifact_hashes.json mismatch for sh.pt" in x for x in problems))

    def test_superseded_piezoai_metrics_fail(self):
        self.put("README.md", "RRUFF-Cu1011. Category I: 132/135 (97.78%); old 130/135 (96.30%).\n")
        problems = self.issues()
        self.assertTrue(any("132/135" in x for x in problems))
        self.assertTrue(any("97.78%" in x for x in problems))
        self.assertTrue(any("130/135" in x for x in problems))

    def test_piezoai_authoritative_metrics_alignment(self):
        ok_summary = "129/133 (96.99%) Cat I; Cat II MPB 4/5, PPT 2/2, Impurity 11/16 (68.75%).\n"
        self.put("README.md", "RRUFF-Cu1011.\n" + ok_summary)
        self.put(
            "docs/CURRENT_STATE.md",
            "2026-11-09: 没有启动 HPO。\n"
            "**Decision: RRUFF-Cu1011 is the official prospective PRIMARY seven-system real-domain benchmark**.\n"
            + ok_summary,
        )
        self.put("deployments/PiezoAI_v1.0.0/ACCEPTANCE.md", ok_summary)
        self.assertEqual(self.issues(), [])
        self.put("deployments/PiezoAI_v1.0.0/ACCEPTANCE.md", "129/133 (96.99%) only.\n")
        self.assertTrue(any("missing authoritative PiezoAI lineage-CV metric" in x for x in self.issues()))

    def test_piezoai_model_bundle_and_entrypoint_checks(self):
        cfg_text = (
            json.dumps(
                {
                    "encoder_path": "enc.pt",
                    "encoder_sha256": "a" * 64,
                    "head_path": "head.npz",
                    "head_sha256": "b" * 64,
                    "optional_sidehead_path": "sh.pt",
                    "optional_sidehead_sha256": "c" * 64,
                    "entropy_default_threshold": 1.068,
                    "optional_sidehead_default_threshold": 0.431,
                },
                indent=2,
            )
            + "\n"
        )
        self.put("deployments/PiezoAI_v1.0.0/deployment.json", cfg_text)
        cfg_sha = hashlib.sha256(cfg_text.encode("utf-8")).hexdigest()
        self.put(
            "docs/state/piezoai_current.json",
            json.dumps(
                {
                    "deployment_config": "deployments/PiezoAI_v1.0.0/deployment.json",
                    "deployment_config_sha256": cfg_sha,
                    "encoder_sha256": "a" * 64,
                    "head_sha256": "b" * 64,
                    "optional_sidehead_path": "sh.pt",
                    "optional_sidehead_sha256": "c" * 64,
                    "entrypoint": "deployments/PiezoAI_v1.0.0/missing_gui.py",
                },
                indent=2,
            )
            + "\n",
        )
        self.put(
            "deployments/PiezoAI_v1.0.0/models/model_bundle.json",
            json.dumps(
                {
                    "default_entropy_threshold": 1.068,
                    "default_sidehead_threshold": 0.999,
                    "artifacts": {
                        "head_npz": {"sha256": "f" * 64},
                        "encoder_pt": {"sha256": "a" * 64},
                        "sidehead_pt": {"sha256": "c" * 64},
                    },
                },
                indent=2,
            )
            + "\n",
        )
        problems = self.issues()
        self.assertTrue(any("missing entrypoint" in x for x in problems))
        self.assertTrue(any("head_npz.sha256" in x for x in problems))
        self.assertTrue(any("default_sidehead_threshold" in x for x in problems))

if __name__ == "__main__":
    unittest.main()
