"""Stress pilot GPU exposure; record and reproduce failures rather than omit rows."""
from pathlib import Path
import json,time
import numpy as np
import torch
from gen3_panel_candidate import Panel,Row
from pack_gen3_reflection_store import REFLECTION
from run_pilot1000 import P,sha,put,ensure
from health_reports import CLASSES
D=P/'pilot_130_train1000'
r=json.loads((D/'PILOT_REPORT.json').read_text())
assert r['verified']==1000 and not r['failed']
p=Panel()
rows=sorted(r['paths_and_hashes'],key=lambda x:x['material_id'])
start=time.perf_counter()
fail=[]
elapsed=[]
parents=0
for b in range(0,len(rows),16):
    ensure()
    x=[]
    for row in rows[b:b+16]:
        f=D/'outputs'/row['material_id']/'reflections.npz'
        assert sha(f)==row['npz_sha256']
        with np.load(f,allow_pickle=False) as z:
            a=np.empty(row['reflections'],dtype=REFLECTION)
            for k,q in [('hkl','hkl'),('mult','multiplicity'),('d','d'),('fsq','fsq')]:a[k]=z[q]
            x.append(Row(row['material_id'],row['parent_id'],CLASSES.index(row['system']),'train',a,z['reciprocal_metric']))
    for j in (0,2,11):
        t0=time.perf_counter()
        try:
            y,labels=p.train(x,j,j*6780+b//16)
            assert y.shape==(3,len(x),3500)
        except Exception as e:
            fail.append(dict(offset=b,epoch=j,message=str(e)))
        elapsed.append(time.perf_counter()-t0);parents+=len(x)
    if b%160==0:print('pilot offset',b,'failure_batches',len(fail),flush=True)
rr=dict(scope='joint GPU stress, frozen Train-only pilot1000, three deterministic draw passes',
        attempted_parents=parents,attempted_spectra=parents*3,failed_batches=len(fail),failures=fail,
        renderer_median_batch_s=float(np.median(elapsed)),wall_s=time.perf_counter()-start)
put(P/'receipts/PILOT1000_THREE_VIEW_STRESS.json',rr)
print({k:v for k,v in rr.items() if k!='failures'},flush=True)
if fail:raise SystemExit(2)
