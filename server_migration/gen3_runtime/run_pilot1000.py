"""Resumable bounded GSAS-II CPU cache pilot on the preselected 1000 Train parents."""
from __future__ import annotations
from pathlib import Path
import argparse, concurrent.futures, gzip, hashlib, json, os, re, statistics, subprocess, sys, tempfile, time, traceback

P=Path(__file__).resolve().parent; PILOT=P/'pilot_130_train1000'; REC=P/'receipts'
CIF_TOL=2.e-7

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8');tmp.replace(p)
def ensure():
    if (P/'STOP_BY_OWNER').exists():raise SystemExit('Owner stopped pilot')

def one(q):
    import numpy as np
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    from GSASII import GSASIIscriptable,GSASIIlattice
    ensure(); start=time.perf_counter()
    row=json.loads(q.read_text(encoding='utf-8')); x=row['structure']; mid=row['material_id']
    assert re.fullmatch(r'mp-\d+',mid) and row['split']=='train'
    dest=PILOT/'outputs'/mid;dest.mkdir(parents=True,exist_ok=True)
    result=dest/'checked.json'
    if result.exists():
        r=json.loads(result.read_text())
        assert r['record_sha256']==row['_archive_record_sha256'] and sha(dest/'reflections.npz')==r['npz_sha256']
        return
    st=Structure.from_dict(x)
    def rows():
        for v in st:
            for sp,fr in v.species.items():
                if not hasattr(sp,'symbol') or not np.isfinite(fr) or fr<=0.:
                    raise ValueError('nonphysical species/occupancy; no automatic deletion')
                yield sp.symbol,np.asarray(v.frac_coords),float(fr)
    intended=list(rows())
    def compare_atoms(atoms):
        available=[(a.element,np.asarray(a.coordinates),float(a.occupancy)) for a in atoms]
        if len(available)!=len(intended):
            raise ValueError(f'expanded sites differ: {len(available)} vs {len(intended)}')
        for sym,xy,f in intended:
            i=next((i for i,(ss,zz,g) in enumerate(available) if sym==ss and abs(f-g)<CIF_TOL
                and np.max(np.abs((xy-zz)-np.rint(xy-zz)))<CIF_TOL),None)
            if i is None:raise ValueError(f'site/occupancy altered by native CIF reader: {sym} {xy} {f}')
            available.pop(i)
    with tempfile.TemporaryDirectory(prefix='oracle_',dir=PILOT/'scratch') as tmp:
        td=Path(tmp); cif=td/'source.cif'
        CifWriter(st,symprec=None,significant_figures=12).write_file(cif)
        cifhash=sha(cif)
        g=GSASIIscriptable.G2Project(newgpx=td/'kernel.gpx')
        ph=g.add_phase(str(cif),phasename=mid,fmthint='CIF')
        compare_atoms(ph.atoms())
        cell=np.asarray(ph.data['General']['Cell'][1:7])
        assert np.allclose(cell,st.lattice.parameters,atol=CIF_TOL,rtol=0.)
        G,_=GSASIIlattice.cell2Gmat(cell)
        ip=P/'reference/cu_candidate/cu_lab_candidate.instprm'
        h=g.add_simulated_powder_histogram('Cu cache pilot',str(ip),.02,130.,Npoints=6500,phases=[ph],scale=1.,wavelength=1.54184)
        h.data['Sample Parameters'].update({'Type':'Bragg-Brentano','Shift':[0.,False],'Transparency':[0.,False],
                          'SurfRoughA':[1.,False],'SurfRoughB':[0.,False]})
        ph.setSampleProfile(h,'s','i',.65,LGmix=1.)
        ph.setSampleProfile(h,'m','u',2300.,10000.,[0,0,1],1.)
        ph.HAPvalue('Scale',1.)
        g.data['Controls']['data']['max cyc']=0
        g.do_refinements()
        rr,=h.reflections().values()
        ra=np.asarray(rr['RefList'])
        assert ra.ndim==2 and ra.shape[1]==15 and len(ra)>0 and np.isfinite(ra).all()
        assert np.all(ra[:,4]>0.) and np.all(ra[:,9]>=0.) and np.any(ra[:,9]>0.)
        ref_y=np.asarray(h.getdata('ycalc')); assert np.isfinite(ref_y).all() and ref_y.max()>1.
        n=dest/'reflections.npz'
        with (dest/'reflections.partial').open('wb') as f:
            np.savez_compressed(f,hkl=ra[:,:3].astype(np.int32),d=ra[:,4],multiplicity=ra[:,3].astype(np.int32),
                   fsq=ra[:,9],reciprocal_metric=G)
        (dest/'reflections.partial').replace(n)
        put(result,dict(status='ok',material_id=mid,parent_id=row['parent_structure_id'],system=row['crystal_system'],
                  source_structure_fingerprint=row['source_structure_fingerprint'],record_sha256=row['_archive_record_sha256'],
                  cif_sha256=cifhash,n_sites=len(st),n_atoms=len(intended),reflections=len(ra),npz_sha256=sha(n),
                  packed_bytes=n.stat().st_size,elapsed_s=time.perf_counter()-start,guard_nominal=[.02,130.],
                  defensible_check='explicit fractional sites/occupancies and lattice compared after native import'))

def worker(listfile):
    for x in listfile.read_text().splitlines():
        p=Path(x)
        try:
            one(p)
        except Exception as e:
            put(PILOT/'failure'/f'{p.stem}.json',dict(status='failed',material_id=p.stem,error=str(e),traceback=traceback.format_exc()))

def coordinator(max_workers=4):
    ensure()
    start=time.perf_counter()
    for p in ('source','outputs','scratch','failure','batches','logs'):(PILOT/p).mkdir(parents=True,exist_ok=True)
    pr=REC/'train.pilot1000.inventory.jsonl'
    rec=json.loads((REC/'PARENT_INVENTORY.json').read_text())
    assert sha(pr)==rec['pilot_sha256'] and rec['pilot_n']==1000
    rows={r['source_line']:r for r in map(json.loads,pr.read_text().splitlines())}
    gz=P.parent/'cnrs_expansion_20261205/v11_reference_structures/train_structures.jsonl.gz'
    assert sha(gz)==rec['sources']['train']['shard_sha256']
    targets=[]
    with gzip.open(gz,'rb') as f:
        for lineno,raw in enumerate(f,1):
            if lineno not in rows:continue
            q=rows[lineno]; r=json.loads(raw)
            digest=hashlib.sha256(raw.rstrip(b'\r\n')).hexdigest()
            assert digest==q['record_sha256'] and q['material_id']==r['material_id'] and q['parent_id']==r['parent_structure_id']
            p=PILOT/'source'/(q['material_id']+'.json')
            if not p.exists():put(p,{**r,'_archive_record_sha256':digest})
            targets.append(p)
    assert len(targets)==1000
    todos=[q for q in targets if not (PILOT/'outputs'/q.stem/'checked.json').exists()]
    batches=[todos[k:k+8] for k in range(0,len(todos),8)]
    n=len(batches)
    def execute(index,values):
        ensure()
        path=PILOT/'batches'/f'batch_{index:04d}.txt'
        path.write_text('\n'.join(str(q) for q in values)+'\n')
        log=PILOT/'logs'/f'batch_{index:04d}.stdout.txt';err=log.with_suffix('.stderr.txt')
        with log.open('wb') as out, err.open('wb') as er:
            try:r=subprocess.run([sys.executable,'-B','-u',__file__,'--worker',str(path)],stdout=out,stderr=er,timeout=240)
            except subprocess.TimeoutExpired:return index,'timeout',[q.stem for q in values]
        return index,r.returncode,[q.stem for q in values]
    batch_rc=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        jobs={pool.submit(execute,i,v):i for i,v in enumerate(batches)}
        for f in concurrent.futures.as_completed(jobs):
            b,code,ids=f.result();batch_rc.append(dict(batch=b,returncode=code,material_ids=ids))
            print(f'Batch {b+1}/{n}: {code}',flush=True)
    good=[]; failed=[]
    for tp in targets:
        receipt=PILOT/'outputs'/tp.stem/'checked.json'
        if not receipt.exists():
            failed.append(tp.stem);continue
        r=json.loads(receipt.read_text());assert sha(receipt.parent/'reflections.npz')==r['npz_sha256']
        good.append(r)
    w=time.perf_counter()-start
    total_bytes=sum(x['packed_bytes'] for x in good)
    put(PILOT/'PILOT_REPORT.json',dict(scope='1000 predetermined Train parents with candidate guard, not full cache',attempted=1000,workers=max_workers,
        verified=len(good),failed=failed,wall_seconds=w,parent_rows_per_wall_s=len(good)/w,aggregate_packed_bytes=total_bytes,
        median_parent_cputime_s=statistics.median(q['elapsed_s'] for q in good) if good else None,
        max_reflections=max((r['reflections'] for r in good),default=0),batch_rc=batch_rc,
        paths_and_hashes=good))
    print('PILOT_VERIFIED',len(good),'FAILED',len(failed),'WALL_SECONDS',w,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--worker',type=Path);a.add_argument('--workers',type=int,default=4);q=a.parse_args()
    if q.worker:worker(q.worker)
    else:coordinator(q.workers)
