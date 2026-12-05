import unittest, tempfile, sys, json, subprocess, time
from pathlib import Path
from task_runner import run, sha, load

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)
    def plan(self, code, **extra):
        m=dict(formal_execution='LOCKED',cwd=str(self.p),steps=[dict(id='a',argv=[sys.executable,'-c',code],timeout_seconds=5)])
        m.update(extra)
        (self.p/'task.json').write_text(json.dumps(m))
        return sha(self.p/'task.json')
    def test_agent(self):
        h=self.plan("print('ok')",agent_next='review')
        run(self.p,h)
        self.assertEqual(load(self.p/'state.json')['status'],'WAITING_FOR_AGENT')
    def test_lock(self):
        h=self.plan("print('ok')")
        (self.p/'run.lock').touch()
        with self.assertRaises(FileExistsError): run(self.p,h)
    def test_timeout(self):
        h=self.plan("import time; time.sleep(10)",timeout_seconds=.5)
        with self.assertRaises(TimeoutError): run(self.p,h)
        self.assertEqual(load(self.p/'state.json')['status'],'FAILED')
    def test_output(self):
        h=self.plan("print('ok')")
        m=load(self.p/'task.json')
        m['steps'][0]['outputs']=[{'path':'missing'}]
        (self.p/'task.json').write_text(json.dumps(m))
        with self.assertRaises(ValueError): run(self.p,sha(self.p/'task.json'))
    def test_input_change(self):
        (self.p/'input').write_text('a')
        h=self.plan("print('ok')",inputs=[{'path':'input'}])
        run(self.p,h)
        (self.p/'input').write_text('b')
        with self.assertRaises(ValueError): run(self.p,h)
    def test_formal(self):
        h=self.plan("print('ok')",formal_execution='UNLOCKED')
        with self.assertRaises(ValueError): run(self.p,h)
    def test_corrupt(self):
        h=self.plan("print('ok')")
        (self.p/'state.json').write_text('{')
        with self.assertRaises(ValueError): run(self.p,h)
    def test_detached(self):
        h=self.plan("import time; time.sleep(2); print('done')")
        launcher=Path(__file__).with_name('task.py')
        subprocess.run([sys.executable,str(launcher),'start',str(self.p),'--approve-sha256',h],check=True,capture_output=True)
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            f=self.p/'state.json'
            if f.exists() and load(f)['status']=='COMPLETE' and not (self.p/'run.lock').exists(): return
            time.sleep(.2)
        self.fail('Detached task did not complete')

