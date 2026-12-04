"""No CUDA, private datasets, services, or GPU jobs needed."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / "research_status.py"
SPEC = importlib.util.spec_from_file_location("research_status", SRC)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


class _StudyFixture:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.study = Path(self.tmp.name)

    def save(self, relative, value):
        target = self.study / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value), encoding="utf-8")


class TestResearchStatus(_StudyFixture, unittest.TestCase):
    def test_new_study_is_decision_not_running(self):
        result = mod.summarize(self.study)
        self.assertEqual(result["status"], "NEEDS_DECISION")  # compatibility only
        self.assertEqual(result["attention"], "NONE")
        self.assertEqual(result["phase"], "WAITING_FOR_EXECUTION")
        (self.study / ".study.lock").write_bytes(b"\x00")
        self.assertEqual(mod.summarize(self.study)["live_runner_lock"], "FREE")

    def test_active_held_lock_only_counts_as_running(self):
        self.save("contract.json", {"max_new_trials": 8})
        with patch.object(mod, "_lock_held", return_value=True):
            self.assertEqual(mod.summarize(self.study)["status"], "RUNNING")

    def test_partial_trials_pause_for_review(self):
        self.save("contract.json", {"max_new_trials": 8})
        self.save("trials/hpo_000/result.json", {"status": "completed"})
        result = mod.summarize(self.study)
        self.assertEqual(result["status"], "NEEDS_DECISION")
        self.assertEqual(result["completed_hpo_trials"], 1)

    def test_malformed_result_blocks(self):
        self.save("contract.json", {"max_new_trials": 8})
        self.save("trials/hpo_000/result.json", {"status": "failed"})
        self.assertEqual(mod.summarize(self.study)["status"], "BLOCKED")

    def test_hpo_completion_waits_for_final_authorization(self):
        self.save("contract.json", {"max_new_trials": 2})
        for i in range(2):
            self.save(f"trials/hpo_{i:03d}/result.json", {"status": "completed"})
            self.save(f"trials/confirm_{i}/result.json", {"status": "completed"})
        self.save("final_recommendation.json", {"status": "hpo_and_confirmation_completed", "hpo_trial_count": 2})
        result = mod.summarize(self.study)
        self.assertEqual(result["status"], "NEEDS_DECISION")
        self.assertEqual(result["stage"], "HPO_CONFIRMED")
        self.assertEqual(result["attention"], "REVIEW_WHEN_READY")
        self.assertEqual(result["phase"], "READY_FOR_REFLECTION")

    def test_final_does_not_claim_rruff_complete(self):
        self.save("contract.json", {"max_new_trials": 2})
        for i in range(2):
            self.save(f"trials/hpo_{i:03d}/result.json", {"status": "completed"})
            self.save(f"trials/confirm_{i}/result.json", {"status": "completed"})
        self.save("final_recommendation.json", {"status": "hpo_and_confirmation_completed", "hpo_trial_count": 2})
        self.save("final_training_summary.json", {"status": "final_three_seed_training_completed", "runs": [{"seed": 1}, {"seed": 2}, {"seed": 3}]})
        r = mod.summarize(self.study)
        self.assertEqual(r["status"], "COMPLETED")
        self.assertEqual(r["attention"], "REVIEW_WHEN_READY")
        self.assertIn("Test/RRUFF", r["boundary"])

    def test_results_without_contract_block(self):
        self.save("trials/hpo_000/result.json", {"status": "completed"})
        self.assertEqual(mod.summarize(self.study)["status"], "BLOCKED")

    def test_final_summary_without_trials_blocks(self):
        self.save("contract.json", {"max_new_trials": 2})
        self.save("final_recommendation.json", {"status": "hpo_and_confirmation_completed", "hpo_trial_count": 2})
        self.save("final_training_summary.json", {"status": "final_three_seed_training_completed", "runs": [{"seed": 1}, {"seed": 2}, {"seed": 3}]})
        self.assertEqual(mod.summarize(self.study)["status"], "BLOCKED")

    def test_missing_confirmation_blocks_false_recommendation(self):
        self.save("contract.json", {"max_new_trials": 1})
        self.save("trials/hpo_000/result.json", {"status": "completed"})
        self.save("final_recommendation.json", {"status": "hpo_and_confirmation_completed", "hpo_trial_count": 1})
        self.assertEqual(mod.summarize(self.study)["status"], "BLOCKED")

    def test_unknown_lock_does_not_claim_inactivity(self):
        with patch.object(mod, "_lock_held", return_value=None):
            result = mod.summarize(self.study)
        self.assertEqual(result["phase"], "RUNTIME_UNKNOWN")
        self.assertEqual(result["attention"], "CHECK_WHEN_READY")
        self.assertNotIn("No local study is active", result["next_action"])


class TestResearchDigest(_StudyFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.study = Path(self.tmp.name) / "study"
        self.cursor = Path(self.tmp.name) / "private" / "digest.json"

    def complete_hpo(self):
        self.save("contract.json", {"max_new_trials": 1})
        self.save("trials/hpo_000/result.json", {"status": "completed", "score": 0.5})
        for i in range(2):
            self.save(f"trials/confirm_{i}/result.json", {"status": "completed"})
        self.save("final_recommendation.json", {"status": "hpo_and_confirmation_completed", "hpo_trial_count": 1})

    def message(self):
        return mod.digest(mod.summarize(self.study), self.cursor)

    def test_read_only_status_creates_nothing(self):
        before = list(Path(self.tmp.name).rglob("*"))
        mod.summarize(self.study)
        self.assertEqual(list(Path(self.tmp.name).rglob("*")), before)

    def test_first_idle_and_unchanged_wait_are_silent(self):
        self.assertFalse(self.message()["notify"])
        first = self.cursor.read_bytes()
        self.assertFalse(self.message()["notify"])
        self.assertEqual(self.cursor.read_bytes(), first)

    def test_completion_once_and_revision_visible_without_modifying_evidence(self):
        self.message()
        self.complete_hpo()
        evidence_before = {p: p.read_bytes() for p in self.study.rglob("*.json")}
        message = self.message()
        self.assertTrue(message["notify"])
        self.assertEqual(message["summary"]["phase"], "READY_FOR_REFLECTION")
        self.assertFalse(self.message()["notify"])
        self.assertEqual({p: p.read_bytes() for p in self.study.rglob("*.json")}, evidence_before)
        self.save("trials/hpo_000/result.json", {"status": "completed", "score": 0.4})
        self.assertTrue(self.message()["notify"])
        self.assertFalse(self.message()["notify"])

    def test_running_progress_is_quiet_but_evidence_revisions_are_visible(self):
        self.save("contract.json", {"max_new_trials": 8})
        with patch.object(mod, "_lock_held", return_value=True):
            self.assertFalse(self.message()["notify"])
            self.save("trials/hpo_000/result.json", {"status": "completed", "score": 0.5})
            self.assertFalse(self.message()["notify"])
            self.save("trials/hpo_001/result.json", {"status": "completed"})
            self.assertFalse(self.message()["notify"])
            self.save("trials/hpo_000/result.json", {"status": "completed", "score": 0.4})
            self.assertTrue(self.message()["notify"])

    def test_failure_once_changed_failure_and_recovery_are_visible(self):
        self.save("contract.json", {"max_new_trials": 1})
        self.save("trials/hpo_000/result.json", {"status": "failed", "error": "first"})
        self.assertTrue(self.message()["notify"])
        self.assertFalse(self.message()["notify"])
        self.save("trials/hpo_000/result.json", {"status": "failed", "error": "second"})
        self.assertTrue(self.message()["notify"])
        self.complete_hpo()
        self.assertTrue(self.message()["notify"])
        self.assertEqual(self.message()["summary"]["phase"], "READY_FOR_REFLECTION")

    def test_metadata_whitespace_does_not_look_like_new_evidence(self):
        self.complete_hpo()
        self.message()
        path = self.study / "final_recommendation.json"
        path.write_text(json.dumps(json.loads(path.read_text()), indent=4), encoding="utf-8")
        self.assertFalse(self.message()["notify"])

    def test_cursor_cannot_replace_study_evidence_or_unrelated_files(self):
        self.complete_hpo()
        result = mod.summarize(self.study)
        contract = self.study / "contract.json"
        original = contract.read_bytes()
        with self.assertRaisesRegex(ValueError, "outside"):
            mod.digest(result, contract)
        self.assertEqual(contract.read_bytes(), original)
        unrelated = Path(self.tmp.name) / "notes.json"
        unrelated.write_text('{"keep":true}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "nonmatching"):
            mod.digest(result, unrelated)
        self.assertEqual(unrelated.read_text(), '{"keep":true}')

    def test_cursor_is_bound_to_one_study(self):
        self.message()
        other = mod.summarize(Path(self.tmp.name) / "other-study")
        with self.assertRaisesRegex(ValueError, "nonmatching"):
            mod.digest(other, self.cursor)

    def test_cli_quiet_digest_and_read_only_json(self):
        command = [sys.executable, str(SRC), "--study-dir", str(self.study)]
        plain = subprocess.run(command + ["--json"], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(plain.stdout)["attention"], "NONE")
        self.assertFalse(self.cursor.exists())
        quiet = subprocess.run(command + ["--digest", "--state-file", str(self.cursor)],
                               capture_output=True, text=True, check=True)
        self.assertEqual(quiet.stdout, "")
        self.assertTrue(self.cursor.exists())
        invalid = subprocess.run(command + ["--digest"], capture_output=True, text=True)
        self.assertNotEqual(invalid.returncode, 0)


if __name__ == "__main__":
    unittest.main()
