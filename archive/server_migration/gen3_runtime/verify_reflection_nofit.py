"""Benchmark reflection-only GSAS CPU path against native pilot. Train only."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, json, os, re, subprocess, sys, time, textwrap
import numpy as np
import run_pilot1000 as pilot

P=pilot.P
OLD='f40754b57e7e5da5dafcdbd0a4a7a649549fe03ff994e62e5ba1ab554e49efd0'
NATIVE=P/'pilot_130_train1000'
D=P/'reflection_only_trial_nofit'
OWNER14_SHA='9d7052204214694ac563146315f33b7cc70758f4ffc1992b387bcfbce8e72213'

def install_reflection_only():
    from GSASII import GSASIIstrMath as m
    import inspect
    assert pilot.sha(Path(m.__file__)) == OLD
    source=textwrap.dedent(inspect.getsource(m.getPowderProfile))
    anchor='        badPeak = False\n'
    assert source.count(anchor)==1
    # The unmodified StructureFactor2 and imported phase remain authoritative.
    # Only the PXC/single-phase/single-line native path used by this cache is eligible.
    short = '''        if (histType != 'PXC' or im or Ka2 or len(Histogram['Reflection Lists']) != 1
                or phasePartials or Phase['General'].get('doPawley') or parmDict.get(phfx+'LeBail')):
            raise ValueError('reflection-only mode cannot process this profile')
        for refl in refDict['RefList']:
            refl[4] = 1./np.sqrt(G2lat.calc_rDsq(refl[:3],A))
        _gen3_capture.append(refDict)
        return yc,yb
'''
    m._gen3_capture=[]
    ns={}
    exec(compile(source.replace(anchor,short+anchor), '<pinned-reflection-only>', 'exec'),m.__dict__,ns)
    m.getPowderProfile=ns['getPowderProfile']

def worker(path):
    # Write only to the trial tree; original pilot script and reference are never changed.
    source=(P/'run_pilot1000.py').read_text(encoding='utf-8-sig')
    anchor="        ref_y=np.asarray(h.getdata('ycalc')); assert np.isfinite(ref_y).all() and ref_y.max()>1."
    assert source.count(anchor)==1
    source=source.replace(anchor,"        assert np.isfinite(h.getdata('ycalc')).all()")
    source=source.replace("        rr,=h.reflections().values()", "        from GSASII import GSASIIstrMath"+chr(10)+"        rr,=GSASIIstrMath._gen3_capture")
    source=source.replace("        assert np.isfinite(h.getdata('ycalc')).all()", "        # No rendered spectrum is consumed by the reflection cache.")
    source=source.replace("np.isfinite(ra).all()", "np.isfinite(ra[:,[0,1,2,3,4,9]]).all()")
    sandbox={'__name__':'reflection_only_worker','__file__':str(P/'run_pilot1000.py')}
    exec(compile(source,'<pilot-cache-worker>', 'exec'),sandbox)
    sandbox['PILOT']=D
    install_reflection_only()
    from GSASII import GSASIIstrMain, GSASIIstrMath, GSASIIscriptable
    def nofit(g):
        g.index_ids()
        GSASIIstrMath._gen3_capture.clear()
        GSASIIstrMain.DoNoFit(g.filename,g.histograms()[0].name)
        if len(GSASIIstrMath._gen3_capture)!=1:
            raise RuntimeError('expected exactly one phase reflection table')
    GSASIIscriptable.G2Project.do_refinements = nofit
    sandbox['worker'](path)

def run():
    pilot.ensure()
    receipt=P/'receipts/HEALTH_GATE_14_TRAIN_PARENT_MANIFEST.json'
    assert pilot.sha(receipt)==OWNER14_SHA
    items=json.loads((NATIVE/'PILOT_REPORT.json').read_text())['paths_and_hashes']
    selected={i['material_id'] for i in json.loads(receipt.read_text())['parents']}
    for system in sorted({i['system'] for i in items}):
        rows=sorted([i for i in items if i['system']==system],key=lambda i:(i['reflections'],i['material_id']))
        selected.update(x['material_id'] for x in rows[:2]+rows[len(rows)//2:len(rows)//2+2]+rows[-2:])
    keys=sorted(selected)
    for rel in ('outputs','failure','scratch','batches','logs'):
        (D/rel).mkdir(parents=True,exist_ok=True)
    batches=[keys[k:k+8] for k in range(0,len(keys),8)]
    def exec_one(t):
        j, ids=t
        pilot.ensure()
        batch=D/'batches'/f'{j}.txt'
        batch.write_text(''.join(str(NATIVE/'source'/f'{i}.json')+'\n' for i in ids))
        with (D/'logs'/f'{j}.txt').open('wb') as log:
            result=subprocess.run([sys.executable,'-B','-u',__file__,'--worker',str(batch)],stdout=log,stderr=subprocess.STDOUT,timeout=240)
        return result.returncode
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rc=list(pool.map(exec_one, enumerate(batches)))
    rows=[]
    for mid in keys:
        p=NATIVE/'outputs'/mid/'reflections.npz'
        q=D/'outputs'/mid/'reflections.npz'
        row={'material_id':mid,'verified':False}
        if p.exists() and q.exists():
            with np.load(p,allow_pickle=False) as ref,np.load(q,allow_pickle=False) as trial:
                cols={}
                for key in ('hkl','multiplicity','fsq','d','reciprocal_metric'):
                    a,b=ref[key],trial[key]
                    cols[key]={'exact':bool(np.array_equal(a,b))}
                    if a.shape==b.shape:
                        cols[key]['max_abs_delta']=float(np.max(np.abs(a.astype(float)-b.astype(float))))
                row['columns']=cols
                row['verified']=all(col['exact'] for col in cols.values())
                row['native_seconds']=json.loads(p.with_name('checked.json').read_text())['elapsed_s']
                row['fast_seconds']=json.loads(q.with_name('checked.json').read_text())['elapsed_s']
        rows.append(row)
    ok=all(r['verified'] for r in rows) and not any(rc)
    comparable=[z for z in rows if z['verified']]
    report=dict(scope='Train-only; native full refinement vs fixed reflection-only path',tested=len(keys),
        exact=len(comparable),passed=ok,wall_s=time.perf_counter()-start,rc=rc,rows=rows,pinned_source_sha256=OLD,
        median_paired_speedup=float(np.median([z['native_seconds']/z['fast_seconds'] for z in comparable])) if comparable else None)
    pilot.put(D/'PARITY_REPORT.json',report)
    print({k:v for k,v in report.items() if k!='rows'})
    if not ok: raise SystemExit(1)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--worker',type=Path)
    q=a.parse_args()
    if q.worker:worker(q.worker)
    else:run()
