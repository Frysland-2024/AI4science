"""Build the pinned native Cu nominal reference for the owner-frozen 14 Train parents."""
from pathlib import Path
import hashlib,json,tempfile
import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from GSASII import GSASIIscriptable, GSASIIlattice
import run_pilot1000 as pilot
from verify_reflection_only import OWNER14_SHA, OLD
from GSASII import GSASIIstrMath
P=pilot.P
manifest=P/'receipts/HEALTH_GATE_14_TRAIN_PARENT_MANIFEST.json'
out=P/'stage0_train14_native'
pilot.ensure()
assert pilot.sha(manifest)==OWNER14_SHA
assert pilot.sha(Path(GSASIIstrMath.__file__))==OLD
inst=P/'reference/cu_candidate/cu_lab_candidate.instprm'
rows=json.loads(manifest.read_text())['parents']
assert len(rows)==14 and len({r['material_id'] for r in rows})==14 and all(r['split']=='train' for r in rows)
assert all(sum(r['system']==s for r in rows)==2 for s in {r['system'] for r in rows})
out.mkdir(exist_ok=True)
cases=[]
for row in rows:
    pilot.ensure()
    mid=row['material_id']
    base=P/'pilot_130_train1000'
    raw=json.loads((base/'source'/f'{mid}.json').read_text())
    cache=json.loads((base/'outputs'/mid/'checked.json').read_text())
    assert (row['record_sha256']==raw['_archive_record_sha256']==cache['record_sha256']
         and row['parent_id']==raw['parent_structure_id']==cache['parent_id']
         and row['system']==raw['crystal_system']==cache['system'])
    for upper in (130,160):
        with tempfile.TemporaryDirectory(prefix='g3nom_',dir=out) as tmp:
            tmp=Path(tmp); cif=tmp/'parent.cif'
            CifWriter(Structure.from_dict(raw['structure']),symprec=None,significant_figures=12).write_file(cif)
            assert pilot.sha(cif)==cache['cif_sha256']
            g=GSASIIscriptable.G2Project(newgpx=tmp/'native.gpx')
            phase=g.add_phase(str(cif),phasename=mid,fmthint='CIF')
            h=g.add_simulated_powder_histogram('Cu bracket',str(inst),.02,float(upper),Npoints=int(round(upper/.02)),
                    phases=[phase],scale=1.,wavelength=1.54184)
            h.data['Sample Parameters'].update({'Type':'Bragg-Brentano','Shift':[0.,False],
                    'Transparency':[0.,False],'SurfRoughA':[1.,False],'SurfRoughB':[0.,False],'Gonio. radius':200.})
            phase.setSampleProfile(h,'s','i',.65,LGmix=1.)
            phase.setSampleProfile(h,'m','u',2300.,10000.,[0,0,1],1.)
            phase.HAPvalue('Scale',1.)
            hap,=phase.data['Histograms'].values()
            hap['Pref.Ori.'][1]=1.
            h.data['Background'][0][3:6]=[1.,0.,0.]
            g.data['Controls']['data']['max cyc']=0
            g.do_refinements()
            x=np.asarray(h.getdata('x')); y=np.asarray(h.getdata('ycalc')); b=np.asarray(h.getdata('background'))
            rr,=h.reflections().values(); rr=np.asarray(rr['RefList'])
            assert np.isfinite(rr).all() and np.isfinite(y).all() and y.max()>0
            cut=(x>=9.999999)&(x<=79.980001)
            assert np.allclose(x[cut],10+.02*np.arange(3500),rtol=0.,atol=1e-10)
            G,_=GSASIIlattice.cell2Gmat(phase.data['General']['Cell'][1:7])
            V=np.array([float(h.InstrumentParameters[k][1]) for k in ('U','V','W','X','Y','Z','Polariz.','Azimuth','SH/L')])
            dest=out/f'{mid}_{upper}.npz'
            part=dest.with_suffix('.partial')
            with part.open('wb') as f:
                np.savez_compressed(f,axis=x[cut],ycalc=y[cut],background=b[cut],reflection=rr,
                                    metric=G,instrument=V)
            part.replace(dest)
            cases.append(dict(material_id=mid,system=row['system'],guard_upper_deg=upper,parent_record_sha256=row['record_sha256'],
                              cif_sha256=cache['cif_sha256'],reference=dest.name,reference_sha256=pilot.sha(dest)))
            print(mid,row['system'],upper,len(rr),flush=True)
pilot.put(out/'NATIVE_REFERENCE_RECEIPT.json',dict(scope='train',kind='candidate nominal; not Stage 0 pass',
    manifest_sha256=OWNER14_SHA,instrument_sha256=pilot.sha(inst),native_math_sha256=OLD,cases=cases))
