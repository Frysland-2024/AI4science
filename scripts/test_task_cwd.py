"""Regression: task.py / task_status.py resolve relative task folders against the
repo root, not the caller's cwd (cross-agent handoff cwd-independence)."""
import json, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class CwdIndependenceTests(unittest.TestCase):
    def setUp(self):
        self.folder = ROOT / "_local" / "tasks" / f"_test_cwd_{__import__('os').getpid()}"
        shutil.rmtree(self.folder, ignore_errors=True)
        self.folder.mkdir(parents=True)
        (self.folder / "task.json").write_text(json.dumps({"formal_execution": "LOCKED", "cwd": ".", "steps": []}))
        (self.folder / "state.json").write_text(json.dumps({"manifest_sha256": "x", "completed": [], "status": "READY"}))

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def rel(self):
        return self.folder.relative_to(ROOT).as_posix()

    def test_task_status_relative_from_scripts_dir(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "task_status.py"), self.rel()],
                           cwd=ROOT / "scripts", capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("state.json", r.stdout)
        self.assertIn("READY", r.stdout)

    def test_task_status_relative_from_tmp(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "task_status.py"), self.rel()],
                           cwd=tempfile.gettempdir(), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("READY", r.stdout)

if __name__ == "__main__":
    unittest.main()
