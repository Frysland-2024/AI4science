"""Bounded, resumable, source-pinned S3 production cache for Train+Validation only."""
from __future__ import annotations
from collections import Counter
import argparse, concurrent.futures as cf, gzip, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import run_pilot1000 as pilot
import verify_reflection_nofit as fast

P=pilot.P
OUT=P/'cache_130_trainval_v1'
SOURCE=P.parent/'cnrs_expansion_20261205/v11_reference_structures'
OUT_NAMES=('scratch','source','outputs','failure','logs','batches')
PLAN={'train':108478,'validation':23245}

def ensure():
    pilot.ensure()

def seal(row, archival, q):
    got=hashlib.sha256(archival.rstrip(b'\r\n')).hexdigest()
    raw=json.loads(archival)
    if (got!=row['record_sha256'] or raw['parent_structure_id']!=row['parent_id']
        or raw['material_id']!=row['material_id'] or raw['split']!=row['split']
        or raw['crystal_system']!=row['system'] or raw['source_structure_fingerprint']!=row['parent_source_hash']):
        raise ValueError('archive/inventory row conflict')
    pilot.put(q, {**raw,'_archive_record_sha256':got})

def worker(batch):
    # Reuse checked native reader and equivalent reflection-only calculation.
    q=pilot.P/'verify_reflection_nofit.py'
    source=q.read_text(encoding='utf-8-sig')
    anchor="    sandbox['PILOT']=D"
    new=anchor+chr(10)+"    sandbox['one']=allow_val(sandbox['one'])"
    assert source.count(anchor)==1
    source=source.replace(anchor,new)
    # Only change accepted scopes; coordinator authenticates each raw row.
    old="    source=source.replace(anchor,"
    at=source.index(old)
    source=source[:at]+"""    source=source.replace("row['split']=='train'", "row['split'] in ('train','validation')")
    source=source.replace("mp-", "(?:mp|mvc)-")
"""+source[at:]
    scope=dict(__name__='cache_worker',__file__=str(q),allow_val=lambda work: work)
    exec(compile(source,'<verified-reflection-worker>','exec'),scope)
    scope['D']=OUT
    scope['worker'](batch)

def controller(workers,limit_batches=None):
    ensure()
    for d in OUT_NAMES:(OUT/d).mkdir(parents=True,exist_ok=True)
    ref=fast.D/'PARITY_REPORT.json'
    j=json.loads(ref.read_text())
    if not j['passed'] or j['tested']!=j['exact'] or j['exact']!=55 or j['pinned_source_sha256']!=fast.OLD:
        raise RuntimeError('fast path exact parity not accepted')
    inventories={}
    inv=json.loads((pilot.REC/'PARENT_INVENTORY.json').read_text())
    stamp=dict(format=1,scope=list(PLAN),sources=inv['sources'],reflection_only_proof=pilot.sha(ref),
        oracle_sha256=fast.OLD,instrument_sha256=pilot.sha(P/'reference/cu_candidate/cu_lab_candidate.instprm'),
        packed_guard_upper_deg=130, worker_sha256=pilot.sha(P/'verify_reflection_nofit.py'))
    contract=OUT/'CACHE_CONTRACT.json'
    if contract.exists():
        if json.loads(contract.read_text())!=stamp:
            raise RuntimeError('existing cache provenance differs; do not silently reuse')
    else:
        pilot.put(contract,stamp)
    for split,count in PLAN.items():
        meta=inv['sources'][split]
        fname=pilot.REC/f'{split}.parents.inventory.jsonl'
        if pilot.sha(fname)!=meta['inventory_sha256'] or pilot.sha(SOURCE/f'{split}_structures.jsonl.gz')!=meta['shard_sha256']:
            raise RuntimeError('frozen dataset hashes changed')
        by_line={r['source_line']:r for r in map(json.loads,fname.read_text().splitlines())}
        assert len(by_line)==count and all(r['split']==split for r in by_line.values())
        inventories[split]=by_line
    assert len({r['material_id'] for d in inventories.values() for r in d.values()})==sum(PLAN.values())
    assert len({r['parent_id'] for d in inventories.values() for r in d.values()})==sum(PLAN.values())
    started=time.perf_counter()
    imported=0
    poolpilot=P/'pilot_130_train1000/outputs'
    def paths():
        nonlocal imported
        for split,rows in inventories.items():
            with gzip.open(SOURCE/f'{split}_structures.jsonl.gz','rb') as arc:
                for i,raw in enumerate(arc,1):
                    if (i%128)==0:ensure()
                    if i not in rows:continue
                    row=rows[i];mid=row['material_id']
                    final=OUT/'outputs'/mid
                    if (final/'checked.json').exists():continue
                    old=(poolpilot/mid/'checked.json') if split=='train' else None
                    if old and old.exists():
                        receipt=json.loads(old.read_text())
                        npz=old.with_name('reflections.npz')
                        assert row['record_sha256']==receipt['record_sha256'] and row['parent_id']==receipt['parent_id']
                        assert pilot.sha(npz)==receipt['npz_sha256']
                        final.mkdir(exist_ok=True)
                        shutil.copyfile(npz,final/'reflections.partial')
                        (final/'reflections.partial').replace(final/'reflections.npz')
                        pilot.put(final/'checked.json',{**receipt,'reuse':'native-pilot'})
                        imported+=1
                        continue
                    p=OUT/'source'/f'{mid}.json'
                    seal(row,raw,p)
                    yield p
    count=0
    def jobs():
        q=[]
        for p in paths():
            q.append(p)
            if len(q)==32:
                yield q;q=[]
        if q:yield q
    def exec_batch(j,pp):
        ensure()
        batch=OUT/'batches'/f'{j:06d}.txt'
        batch.write_text(''.join(str(z)+'\n' for z in pp),encoding='utf-8')
        with (OUT/'logs'/f'{j:06d}.log').open('wb') as log:
            try:
                rc=subprocess.run([sys.executable,'-B','-u',__file__,'--worker',str(batch)],
                                  stdout=log,stderr=subprocess.STDOUT,timeout=420).returncode
            except subprocess.TimeoutExpired:
                rc='timeout'
        missing=[]
        for f in pp:
            if (OUT/'outputs'/f.stem/'checked.json').exists():
                f.unlink()
            else:
                missing.append(f.stem)
        return rc,missing
    failures=[]
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        todo=iter(jobs());pending={}; start_batch=(int(time.time())%10000000)*10000
        while True:
            while len(pending)<workers*2 and (limit_batches is None or count<limit_batches):
                ensure()
                items=next(todo,None)
                if items is None:break
                item=pool.submit(exec_batch,start_batch+count,items)
                pending[item]=count;count+=1
            if not pending:break
            for task in cf.wait(pending,return_when=cf.FIRST_COMPLETED).done:
                idx=pending.pop(task)
                rc,miss=task.result();failures.extend(miss)
                print(json.dumps(dict(batch=idx,return_code=rc,missing=miss,imported=imported,
                   elapsed_s=time.perf_counter()-started,submitted=count)),flush=True)
    if limit_batches is not None:
        print('LIMITED_TEST',count,'failed',len(failures),flush=True)
        if failures:raise SystemExit(1)
        return
    receipts=OUT/'CACHE_MANIFEST.jsonl'
    counts,missing,bytes_n,peak_n=Counter(),[],0,0
    with receipts.with_suffix('.partial').open('w',encoding='utf-8',newline='\n') as stream:
        for split,rows in inventories.items():
            for r in rows.values():
                q=OUT/'outputs'/r['material_id']/'checked.json'
                if not q.exists():
                    missing.append(r['material_id']);continue
                f=q.with_name('reflections.npz')
                a=json.loads(q.read_text())
                assert r['record_sha256']==a['record_sha256'] and r['parent_id']==a['parent_id']
                assert pilot.sha(f)==a['npz_sha256']
                counts[split]+=1
                bytes_n+=f.stat().st_size
                peak_n=max(peak_n,a['reflections'])
                stream.write(json.dumps(dict(**a,split=split),separators=(',',':'))+'\n')
    receipt=dict(verified=counts,expected=PLAN,missing=missing,manifest_sha256=None,worker_failures=failures,
                 packed_bytes=bytes_n,max_reflections=peak_n,wall_s=time.perf_counter()-started,
                 complete=dict(counts)==PLAN,contract_sha256=pilot.sha(contract))
    if receipt['complete']:
        receipts.with_suffix('.partial').replace(receipts)
        receipt['manifest_sha256']=pilot.sha(receipts)
    pilot.put(OUT/'CACHE_STATUS.json',receipt)
    print({k:v for k,v in receipt.items() if k not in ('missing','worker_failures')})
    if missing:raise SystemExit(1)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--worker',type=Path)
    a.add_argument('--workers',type=int,default=10)
    a.add_argument('--limit-batches',type=int)
    q=a.parse_args()
    if q.worker:worker(q.worker)
    else:controller(q.workers,q.limit_batches)
