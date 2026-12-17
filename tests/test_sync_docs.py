import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sync_docs", ROOT / "scripts/sync_docs.py")
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)

class SyncTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = json.loads((ROOT / sync.SOURCE).read_text())
        # The isolated fixture deliberately has no formal result receipt.
        self.state["stages"].update(rruff_scoring="NOT_RUN", informedxrd_scoring="NOT_RUN")
        self.save()
        for name in sync.DOCS:
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("before\n" + sync.BEGIN + "\nstale\n" + sync.END + "\nafter\n")

    def save(self):
        (self.root / sync.SOURCE).write_text(json.dumps(self.state))

    def test_drift_and_idempotence(self):
        pending = sync.changes(self.root)
        self.assertEqual(len(pending), len(sync.DOCS))
        for path, old, new in pending:
            self.assertTrue(new.replace("\r\n", "\n").startswith("before\n"))
            self.assertTrue(new.replace("\r\n", "\n").endswith("\nafter\n"))
            path.write_bytes(new.encode())
        self.assertEqual(sync.changes(self.root), [])
        self.state["phase2_status"] = "INCOMPLETE"
        self.state["manuscript_status"] = "BLOCKED_PENDING_PHASE2"
        self.state["execution"] = "ACTIVE"
        self.state["issue55"] = "OPEN_ACTIVE"
        if self.state["stages"]["final_training"] in {"PARTIAL_PAUSED", "PARTIAL_TERMINATED"}:
            self.state["stages"]["final_training"] = "RUNNING"
        self.save()
        self.assertEqual(len(sync.changes(self.root)), len(sync.DOCS))

    def test_missing_marker(self):
        (self.root / sync.DOCS[-1]).write_text("no markers")
        with self.assertRaises(ValueError):
            sync.changes(self.root)

    def test_duplicate_marker(self):
        p = self.root / sync.DOCS[0]
        p.write_text(p.read_text() + sync.BEGIN)
        with self.assertRaises(ValueError):
            sync.changes(self.root)

    def test_invalid_state(self):
        self.state["manuscript_status"] = "READY_FOR_WRITING"
        self.save()
        with self.assertRaises(ValueError):
            sync.changes(self.root)

    def test_phase2_completion_requires_evidence(self):
        self.state["phase2_status"] = "COMPLETE"
        self.state["manuscript_status"] = "READY_FOR_WRITING"
        self.save()
        with self.assertRaises(ValueError):
            sync.changes(self.root)

    def test_downstream_gate(self):
        self.state["stages"]["target_stage0"] = "NOT_RUN"
        self.state["stages"]["hpo"] = "PASS"
        self.save()
        with self.assertRaises(ValueError):
            sync.changes(self.root)

    def test_target_neutral_stage_schema_keeps_downstream_gate(self):
        self.assertEqual(self.state["schema"], 4)
        self.assertIn("target_stage0", self.state["stages"])
        self.state["stages"]["target_stage0"] = "NOT_RUN"
        self.assertNotIn("cuifa_stage0", self.state["stages"])
        self.state["stages"]["hpo"] = "PASS"
        self.save()
        with self.assertRaises(ValueError):
            sync.load(self.root)
        self.state["stages"]["target_stage0"] = "PASS"
        self.save()
        self.assertEqual(sync.load(self.root)["stages"]["hpo"], "PASS")

    def test_live_repo(self):
        self.assertEqual(sync.changes(ROOT), [])


    def test_informedxrd_role_change_never_authorizes_scoring(self):
        self.assertEqual(sync.load(self.root)["real_domain_roles"]["primary"], "InformedXRD")
        self.state["real_domain_roles"]["formal_scoring_authorized"] = True
        self.save()
        with self.assertRaises(ValueError):
            sync.load(self.root)
        self.state["real_domain_roles"]["formal_scoring_authorized"] = False
        self.state["stages"]["informedxrd_scoring"] = "PASS"
        self.save()
        with self.assertRaises(ValueError):
            sync.load(self.root)

    def test_terminated_campaign_invariants(self):
        self.state["execution"] = "TERMINATED"
        self.state["issue55"] = "OPEN_TERMINATED"
        self.state["stages"]["hpo"] = "PASS"
        self.state["stages"]["final_training"] = "PARTIAL_TERMINATED"
        self.save()
        self.assertEqual(sync.load(self.root)["execution"], "TERMINATED")
        self.assertEqual(sync.load(self.root)["phase2_status"], "TERMINATED")
        self.assertEqual(sync.load(self.root)["manuscript_status"], "NOT_APPLICABLE")
        self.assertNotIn("BLOCKED_PENDING_PHASE2", sync.render(self.state))
        self.state["execution"] = "PAUSED"
        self.save()
        with self.assertRaises(ValueError):
            sync.load(self.root)
