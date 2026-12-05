import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from task_runner import run

class RunnerTests(unittest.TestCase):
    def test_success_and_no_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            spec={"formal_execution":"LOCKED","cwd":d,"steps":[{"id":"a","argv":[sys.executable,"-c","from pathlib import Path; p=Path('count'); p.write_text(p.read_text()+'x' if p.exists() else 'x')"],"timeout_seconds":10}]}
            f=p/"task.json"; f.write_text(json.dumps(spec))
            h=hashlib.sha256(f.read_bytes()).hexdigest()
            with self.assertRaises(ValueError): run(p,"wrong")
            run(p,h); run(p,h)
            self.assertEqual((p/"count").read_text(),"x")
            self.assertEqual(json.loads((p/"state.json").read_text())["status"],"COMPLETE")
    def test_failure_stops(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            spec={"formal_execution":"LOCKED","cwd":d,"steps":[{"id":"a","argv":[sys.executable,"-c","raise SystemExit(2)"],"timeout_seconds":10},{"id":"b","argv":[sys.executable,"-c","open('bad','w').close()"],"timeout_seconds":10}]}
            f=p/"task.json"; f.write_text(json.dumps(spec))
            h=hashlib.sha256(f.read_bytes()).hexdigest()
            with self.assertRaises(RuntimeError): run(p,h)
            self.assertFalse((p/"bad").exists())
            self.assertEqual(json.loads((p/"state.json").read_text())["status"],"FAILED")
            with self.assertRaises(RuntimeError): run(p,h)
if __name__=="__main__": unittest.main()
