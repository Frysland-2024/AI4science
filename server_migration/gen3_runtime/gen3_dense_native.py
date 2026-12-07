"""Pinned CPU guard-length challenge on dense frozen Train pilot members."""
from pathlib import Path
import tempfile, os, json
import numpy as np
from pymatgen.io.cif import CifWriter
from pymatgen.core import Structure
from GSASII import GSASIIscriptable as g2,GSASIIlattice as lat,GSASIIstrMath
from run_pilot1000 import P, sha, put, ensure
from verify_reflection_only import OLD
A=P/'pilot_130_train1000'; O=P/'dense_native_train'
assert sha(Path(GSASIIstrMath.__file__))==OLD
raw=json.loads((A/'PILOT_REPORT.json').read_text())['paths_and_hashes']
rows=[max((r for r in raw if r['system']==s),key=lambda r:(r['reflections'],r['material_id'])) for s in sorted({r['system'] for r in raw})]
O.mkdir(exist_ok=True)
ip=P/'reference/cu_candidate/cu_lab_candidate.instprm'
cases=[]
for q in rows:
    mid=q['material_id']
    z=json.loads((A/'source'/f'{mid}.json').read_text())
    assert z['split']=='train' and z['_archive_record_sha256']==q['record_sha256']
    st=Structure.from_dict(z['structure'])
    for upper in (130,160):
        ensure()
        out=O/f'{mid}_{upper}.npz'
        with tempfile.TemporaryDirectory(prefix='g3dense_',dir=O) as tmp:
            T=Path(tmp); c=T/'source.cif'
            CifWriter(st,symprec=None,significant_figures=12).write_file(c)
            assert sha(c)==q['cif_sha256']
            g=g2.G2Project(newgpx=T/'dense.gpx')
            ph=g.add_phase(str(c),phasename=mid,fmthint='CIF')
            h=g.add_simulated_powder_histogram('Cu guarded',str(ip),.02,upper,Npoints=round(upper/.02),
                                               phases=[ph],scale=1.,wavelength=1.54184)
            h.data['Sample Parameters'].update({'Type':'Bragg-Brentano','Shift':[0.,False],
                    'Transparency':[0.,False],'SurfRoughA':[1.,False],'SurfRoughB':[0.,False],'Gonio. radius':200.})
            # Old predeclared strongest native broadening control: same inputs at both guards.
            ph.setSampleProfile(h,'s','i',.1,LGmix=1.)
            ph.setSampleProfile(h,'m','u',10000.,10000.,[0,0,1],1.)
            ph.HAPvalue('Scale',1.)
            h.data['Background'][0][3:6]=[1.,0.,0.]
            g.data['Controls']['data']['max cyc']=0
            g.do_refinements()
            x=np.asarray(h.getdata('x')); y=np.asarray(h.getdata('ycalc')); b=np.asarray(h.getdata('background'))
            rr,=h.reflections().values(); rr=np.asarray(rr['RefList'])
            mask=(x>=9.999999)&(x<=79.980001)
            assert np.isfinite(y).all() and np.max(y[mask])>0 and np.isfinite(rr).all()
            G,_=lat.cell2Gmat(ph.data['General']['Cell'][1:7])
            ins=np.array([float(h.InstrumentParameters[k][1]) for k in ('U','V','W','X','Y','Z','Polariz.','Azimuth','SH/L')])
            part=out.with_suffix('.partial')
            with part.open('wb') as f:
                np.savez_compressed(f,axis=x[mask],ycalc=y[mask],baseline=b[mask],reflection=rr,G=G,instrument=ins)
            part.replace(out)
            cases.append(dict(id=mid,system=q['system'],up=upper,reflections=len(rr),sha256=sha(out)))
            print(mid,upper,len(rr),flush=True)
reps=[]
for q in rows:
    mid=q['material_id']
    with np.load(O/f'{mid}_130.npz',allow_pickle=False) as a,np.load(O/f'{mid}_160.npz',allow_pickle=False) as b:
        ys,yt=(z['ycalc']-z['baseline'] for z in [a,b])
        e=float(np.abs(ys-yt).sum()/np.abs(yt).sum())
    reps.append(dict(id=mid,system=q['system'],relative_l1=e))
put(O/'DENSE_GUARD_RECEIPT.json',dict(scope='seven frozen pilot Train highest reflection counts (one per system), broadening control',
    cases=cases,relative_guard_error=reps,worst_relative_l1=max(r['relative_l1'] for r in reps)))
print(reps,flush=True)
