"""Bounded engineering task runner; manifest approval is not a sandbox."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import sys
import tempfile

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save(path, data):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(data,f,indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_items(cwd, items):
    evidence=[]
    for item in items:
        p=Path(cwd)/item['path']
        if not p.is_file(): raise ValueError('missing file: '+str(p))
        h=sha(p)
        if 'sha256' in item and h!=item['sha256']: raise ValueError('hash mismatch: '+str(p))
        if 'fields' in item:
            data=load(p)
            for k,v in item['fields'].items():
                if data.get(k)!=v: raise ValueError('field mismatch: '+k)
        evidence.append({'path':str(p),'sha256':h})
    return evidence

def terminate(proc):
    if proc.poll() is not None: return
    if os.name=='nt':
        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=15)
    else:
        import signal
        os.killpg(proc.pid,signal.SIGKILL)
    proc.wait(timeout=15)

def run(folder, approval, retry=False):
    folder=Path(folder).resolve()
    spec=load(folder/'task.json')
    digest=sha(folder/'task.json')
    if approval!=digest: raise ValueError('Explicit task manifest SHA256 approval required')
    if spec.get('formal_execution')!='LOCKED': raise ValueError('Only engineering tasks supported')
    if spec.get('schema_version',1) not in (1,2): raise ValueError('Unsupported schema')
    steps=spec['steps']
    if not steps or len({s['id'] for s in steps})!=len(steps): raise ValueError('Unique nonempty steps required')
    seen=set()
    for s in steps:
        if not isinstance(s['argv'],list) or not s['argv'] or not all(isinstance(x,str) for x in s['argv']): raise ValueError('Invalid argv')
        if not 0<s['timeout_seconds']<=21600: raise ValueError('Bounded timeout required')
        if not set(s.get('depends_on',[]))<=seen: raise ValueError('Dependencies must precede step')
        seen.add(s['id'])
    budget=spec.get('timeout_seconds',sum(s['timeout_seconds'] for s in steps))
    if not 0<budget<=86400: raise ValueError('Invalid total budget')
    lock=folder/'run.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as f: json.dump({'pid':os.getpid(),'started':time.time()},f)
    path=folder/'state.json'
    try:
        state=load(path) if path.exists() else {'manifest_sha256':digest,'completed':[],'elapsed_seconds':0,'evidence':{}}
        if state['manifest_sha256']!=digest: raise ValueError('Manifest changed')
        if state.get('status') in ('RUNNING','INTERRUPTED','CANCELLED','BLOCKED'): raise RuntimeError('Inspect state before recovery')
        if state.get('status')=='FAILED':
            pending=next((s for s in steps if s['id'] not in state['completed']),None)
            if not retry or not pending or not pending.get('idempotent'): raise RuntimeError('Explicit safe retry required')
        if state['completed']!=[s['id'] for s in steps[:len(state['completed'])]]: raise ValueError('Invalid completion prefix')
        inputs=check_items(spec['cwd'],spec.get('inputs',[]))
        if 'inputs' in state and inputs!=state['inputs']: raise ValueError('Input identity changed')
        state['inputs']=inputs
        state.setdefault('evidence',{})
        for s in steps[:len(state['completed'])]:
            actual=check_items(spec['cwd'],s.get('outputs',[]))
            if actual!=state['evidence'].get(s['id'],[]): raise ValueError('Completed output identity changed')
        for s in steps[len(state['completed']):]:
            start=time.monotonic()
            prior=state.get('elapsed_seconds',0)
            state.update(status='RUNNING',next=s['id'],runner_pid=os.getpid(),updated=time.time(),error=None)
            save(path,state)
            proc=None
            try:
                if prior>=budget: raise TimeoutError('Overall budget exhausted')
                with (folder/'execution.log').open('ab',buffering=0) as log:
                    log.write(('\nSTEP '+s['id']+'\n').encode())
                    flags={'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=='nt' else {'start_new_session':True}
                    proc=subprocess.Popen(s['argv'],cwd=spec['cwd'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,**flags)
                    state['child_pid']=proc.pid
                    while True:
                        elapsed=time.monotonic()-start
                        state.update(updated=time.time(),elapsed_seconds=prior+elapsed)
                        save(path,state)
                        if (folder/'cancel.request').exists(): raise InterruptedError('Cancellation requested')
                        if elapsed>=min(s['timeout_seconds'],budget-prior): raise TimeoutError('Time budget exhausted')
                        if proc.poll() is not None: break
                        time.sleep(.2)
                    if proc.returncode: raise RuntimeError('exit code '+str(proc.returncode))
                    state['evidence'][s['id']]=check_items(spec['cwd'],s.get('outputs',[]))
            except BaseException as exc:
                if proc is not None: terminate(proc)
                state.update(status='CANCELLED' if isinstance(exc,InterruptedError) else 'FAILED',error=str(exc),updated=time.time(),elapsed_seconds=prior+time.monotonic()-start)
                save(path,state)
                raise
            state['completed'].append(s['id'])
            state.update(status='READY',next=None,child_pid=None,updated=time.time(),elapsed_seconds=prior+time.monotonic()-start)
            save(path,state)
        state.update(status='WAITING_FOR_AGENT' if spec.get('agent_next') else 'COMPLETE',next=spec.get('agent_next'),updated=time.time())
        save(path,state)
        save(folder/'evidence.json',state['evidence'])
    finally:
        lock.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--approve-sha256',required=True)
    p.add_argument('--retry',action='store_true')
    a=p.parse_args()
    run(a.folder,a.approve_sha256,a.retry)
