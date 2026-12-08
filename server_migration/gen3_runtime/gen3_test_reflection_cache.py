"""Separate post-freeze Synthetic Test cache. This file has an explicit scoring gate."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import argparse,gzip,hashlib,json,os,re,subprocess,sys,time
import numpy as np
from run_pilot1000 import P,sha,put,ensure
from gen3_frozen_scoring import tie_authorization,require_frozen_best
from verify_reflection_nofit import OLD as ORACLE_SHA
from pack_gen3_reflection_store import REFLECTION,CLASS

TEST_PIN='e730a111f5b72032ca217eaf85dbc1004df37e960eecd74fe182954401dab8ef'
TEST_N=23245

def worker(batch,root,run,approval):
    # Verify the explicit scored run before opening staged Test structures.
    tie_authorization(run,run.name,approval,'synthetic_test')
    if root!=run/'synthetic_test'/'cpu_native_cache':
        raise ValueError('Test CPU scratch outside frozen run')
    p=P/'verify_reflection_nofit.py'
    script=p.read_text(encoding='utf-8-sig')
    old="    source=source.replace(anchor,"
    idx=script.index(old)
    # The sealed Test archive includes a historical ID prefix accepted only in this post-freeze path.
    # The original Train-only worker and ID guard remain unchanged.
    id_patch = "    source=source.replace(" + repr(r"re.fullmatch(r'mp-\d+',mid)") + "," + repr(r"re.fullmatch(r'(?:mp|mvc)-\d+',mid)") + ")\n"
    script=script[:idx]+id_patch+script[idx:]
    script=script[:idx]+"""    source=source.replace("row['split']=='train'", "row['split']=='test'")
"""+script[idx:]
    ns=dict(__name__='post_freeze_test_worker',__file__=str(p))
    exec(compile(script,'<post-freeze-native-test>', 'exec'),ns)
    ns['D']=root
    ns['worker'](batch)

def controller(run,approval,shard,workers):
    tie_authorization(run,run.name,approval,'synthetic_test')
    if sha(shard)!=TEST_PIN:
        raise ValueError('immutable Test source hash mismatch')
    root=run/'synthetic_test'/'cpu_native_cache'
    root.mkdir(parents=True,exist_ok=True)
    frozen,_,_,_=require_frozen_best(run,run.name)
    sig=dict(scope='synthetic_test_after_freeze',run_id=run.name,checkpoint_sha256=frozen['checkpoint_sha256'],
             test_archive_sha256=TEST_PIN,oracle_math_sha256=ORACLE_SHA,guard_deg=[.02,130.])
    def stopcheck():
        ensure()
        if (run/'HALT_ADAPTIVE_JS').exists() or (run/'HALT_FINAL_SCORING').exists():
            raise SystemExit('scoring interrupted by scoped stop')
    stopcheck()
    for f in ('outputs','failure','source','scratch','logs','batches'):(root/f).mkdir(exist_ok=True)
    c=root/'TEST_CACHE_CONTRACT.json'
    if c.exists():
        if json.loads(c.read_text())!=sig:raise ValueError('foreign Test cache')
    else:put(c,sig)
    seen={};selected={}
    for split in ('train','validation'):
        inv=P/'receipts'/f'{split}.parents.inventory.jsonl'
        audit=json.loads((P/'receipts/PARENT_INVENTORY.json').read_text())['sources'][split]
        if sha(inv)!=audit['inventory_sha256']:raise ValueError('Train/Validation identity inventory stale')
        for line in inv.read_text().splitlines():
            r=json.loads(line);seen[r['parent_id']]=r['material_id']
    blocker=set(seen.values())
    use=set()
    with gzip.open(shard,'rb') as f:
        for i,raw in enumerate(f,1):
            if i%128==0:stopcheck()
            x=json.loads(raw);mid=x['material_id'];parent=x['parent_structure_id'];system=x['crystal_system']
            if (x['split']!='test' or parent in seen or mid in blocker or mid in use or not re.fullmatch(r'(?:mp|mvc)-\d+',mid)
               or not re.fullmatch(r'[a-f0-9]{64}',parent) or system not in CLASS):
                raise ValueError('frozen Test duplicate, invalid ID or Train/Val overlap')
            use.add(mid)
            was=selected.get(parent)
            if was and system!=was['crystal_system']:raise ValueError('inconsistent label within Test parent')
            if was is None or mid<was['material_id']:
                selected[parent]=dict(x,_archive_record_sha256=hashlib.sha256(raw.rstrip(b'\r\n')).hexdigest())
    if (len(use)!=23246 or len(selected)!=TEST_N):raise ValueError('frozen Test row count mismatch')
    work=sorted(selected.values(),key=lambda r:r['material_id'])
    out=root/'TEST_REFLECTION_MANIFEST.jsonl'
    missing=[]
    t0=time.perf_counter()
    def execute(i,group):
        stopcheck()
        paths=[]
        for row in group:
            fn=root/'source'/f"{row['material_id']}.json"
            put(fn,row);paths.append(fn)
        batch=root/'batches'/f'{i:05d}.txt'
        batch.write_text(''.join(str(p)+'\n' for p in paths),encoding='utf-8')
        with (root/'logs'/f'{i:05d}.log').open('wb') as log:
            args=[sys.executable,'-B','-u',__file__,'--run',str(run),'--approval',str(approval),'--worker',str(batch)]
            process=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=420)
        for p in paths:
            if (root/'outputs'/p.stem/'checked.json').exists():p.unlink()
        return process.returncode
    pending_rows=[r for r in work if not (root/'outputs'/r['material_id']/'checked.json').exists()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups=iter(enumerate(pending_rows[i:i+32] for i in range(0,len(pending_rows),32)))
        tasks={}
        while True:
            while len(tasks)<workers*2:
                nxt=next(groups,None)
                if nxt is None:break
                i,g=nxt;tasks[pool.submit(execute,i,g)]=i
            if not tasks:break
            for f in wait(tasks,return_when=FIRST_COMPLETED).done:
                print('Test CPU native batch',tasks.pop(f),'status',f.result(),flush=True)
            stopcheck()
    tmp=out.with_suffix('.partial')
    with tmp.open('w',encoding='utf-8',newline='\n') as stream:
        for i,r in enumerate(work):
            if i%128==0:stopcheck()
            mid=r['material_id']
            q=root/'outputs'/mid/'checked.json'
            if not q.is_file():missing.append(mid);continue
            j=json.loads(q.read_text())
            if (j['record_sha256']!=r['_archive_record_sha256'] or j['system']!=r['crystal_system']
              or sha(q.with_name('reflections.npz'))!=j['npz_sha256']):
                raise ValueError('Test reflection provenance mismatch')
            stream.write(json.dumps(j,separators=(',',':'))+'\n')
    if missing:
        put(root/'TEST_CPU_FAILURE.json',dict(missing=missing,scope='synthetic_test_after_freeze'))
        raise RuntimeError(f'Test CPU prep missing {len(missing)} parents; no omissions permitted')
    tmp.replace(out)
    receipt=dict(**sig,complete=True,n=TEST_N,manifest_sha256=sha(out),wall_s=time.perf_counter()-t0)
    put(root/'TEST_CPU_COMPLETE.json',receipt)
    print('TEST_CPU_NATIVE_COMPLETE',receipt,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--run',type=Path,required=True)
    a.add_argument('--approval',type=Path,required=True)
    a.add_argument('--shard',type=Path)
    a.add_argument('--worker',type=Path)
    a.add_argument('--workers',type=int,default=10)
    q=a.parse_args()
    if q.worker:worker(q.worker,q.run/'synthetic_test'/'cpu_native_cache',q.run,q.approval)
    elif q.shard:controller(q.run,q.approval,q.shard,q.workers)
    else:a.error('must specify frozen Test shard only after approval and model freeze')
