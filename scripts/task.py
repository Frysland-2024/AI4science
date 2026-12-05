import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
from task_runner import load, save

ROOT = Path(__file__).resolve().parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inspect(folder):
    s = load(folder/'state.json')
    s['folder'] = str(folder)
    s['lock_present'] = (folder/'run.lock').exists()
    if s.get('status')=='RUNNING':
        s['recovery_note']='Inspect runner and child process identity before clearing any lock; never blindly restart.'
    if (folder/'HANDOFF.md').exists():
        s['handoff']=(folder/'HANDOFF.md').read_text(encoding='utf-8-sig')[:4000]
    if (folder/'task.json').exists():
        m = load(folder/'task.json')
        s['remaining'] = [x['id'] for x in m.get('steps',[]) if x['id'] not in s.get('completed',[])]
        s['formal_execution'] = m.get('formal_execution')
    return s

def verify(folder):
    m = load(folder/'task.json')
    s = load(folder/'state.json')
    if s['manifest_sha256'] != sha(folder/'task.json'):
        raise ValueError('manifest changed')
    cwd = Path(m['cwd'])
    for step in m['steps']:
        if step['id'] not in s['completed']: continue
        for item in step.get('outputs',[]):
            p = cwd/item['path']
            if not p.is_file(): raise ValueError('missing output: '+str(p))
            if 'sha256' in item and sha(p)!=item['sha256']: raise ValueError('output changed: '+str(p))
            if 'fields' in item:
                data=load(p)
                for k,v in item['fields'].items():
                    if data.get(k)!=v: raise ValueError('field mismatch: '+k)
    return s

def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['context','status','verify','logs','start','stop'])
    p.add_argument('folder',nargs='?',type=Path)
    p.add_argument('--approve-sha256')
    a=p.parse_args()
    if a.folder is not None and not a.folder.is_absolute():
        a.folder=ROOT/a.folder
    if a.command=='context':
        tasks=[]
        for f in sorted((ROOT/'_local/tasks').glob('*')):
            if (f/'state.json').exists():
                try: tasks.append(inspect(f))
                except Exception as e: tasks.append({'folder':str(f),'error':str(e)})
        git=subprocess.run(['git','status','--short','--branch'],cwd=ROOT,capture_output=True,text=True,check=True).stdout
        print(json.dumps({'git':git,'tasks':tasks},indent=2))
    elif a.command=='status': print(json.dumps(inspect(a.folder),indent=2))
    elif a.command=='verify': print(json.dumps(verify(a.folder),indent=2))
    elif a.command=='start':
        from task_runner import sha
        folder=a.folder.resolve()
        if a.approve_sha256!=sha(folder/'task.json'): raise ValueError('Approval required')
        flags={'creationflags':subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=='nt' else {'start_new_session':True}
        with (folder/'launcher.log').open('ab') as log:
            child=subprocess.Popen([sys.executable,str(ROOT/'scripts/task_runner.py'),str(folder),'--approve-sha256',a.approve_sha256],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,**flags)
        print(json.dumps({'launcher_pid':child.pid}))
    elif a.command=='stop':
        if not (a.folder/'run.lock').exists(): raise ValueError('No running task')
        (a.folder/'cancel.request').touch()
    else:
        with (a.folder/'execution.log').open('rb') as f:
            f.seek(max(0,(a.folder/'execution.log').stat().st_size-8192))
            print(f.read().decode('utf-8',errors='replace'))
if __name__=='__main__': main()
