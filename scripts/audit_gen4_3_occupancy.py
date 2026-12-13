#!/usr/bin/env python3
"""Bounded GEN4.3 partial-occupancy forward-model QA. No training, fitted data or saved spectra."""
import argparse,csv,json,hashlib,os,subprocess,sys,tempfile,warnings,math
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,obj):
    p=Path(p);tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8");os.replace(tmp,p)

def worker(args):
    sys.path.insert(0,str(args.gsas_root))
    from GSASII import GSASIIscriptable as G2,GSASIIstrMath
    import numpy as np
    todo=json.loads(args.work.read_text())
    results=[]
    for job in todo:
        r={"structure_id":job["structure_id"],"payload_sha256":job["payload_sha256"]}
        try:
            p=Path(job["cif"])
            g=G2.G2Project(newgpx=str(p.with_suffix(".gpx")))
            ph=g.add_phase(str(p),phasename="occupancyQA",fmthint="CIF")
            desired=job["atoms"]
            avail=[(a.element,np.asarray(a.coordinates),float(a.occupancy)) for a in ph.atoms()]
            assert len(avail)==len(desired),(len(avail),len(desired))
            for el,xy,occ in desired:
                i=next((i for i,(e,z,f) in enumerate(avail) if e==el and abs(f-occ)<2.e-7 and np.max(abs((np.asarray(xy)-z)-np.rint(np.asarray(xy)-z)))<2.e-7),None)
                assert i is not None,("GSAS atom mismatch",el,occ)
                avail.pop(i)
            cell=np.asarray(ph.data["General"]["Cell"][1:7])
            assert np.allclose(cell,job["lattice"],atol=2.e-7,rtol=0)
            # Same fixed nominal reflection extraction contract as GEN3/GEN4, no measured data.
            h=g.add_simulated_powder_histogram("nominal occupancy QA",str(args.instrument),.02,130.,Npoints=6500,phases=[ph],scale=1.,wavelength=1.54184)
            h.data["Sample Parameters"].update({"Type":"Bragg-Brentano","Shift":[0.,False],"Transparency":[0.,False],"SurfRoughA":[1.,False],"SurfRoughB":[0.,False]})
            ph.setSampleProfile(h,"s","i",.65,LGmix=1.)
            ph.setSampleProfile(h,"m","u",2300.,10000.,[0,0,1],1.)
            ph.HAPvalue("Scale",1.)
            g.data["Controls"]["data"]["max cyc"]=0
            g.do_refinements()
            ra,=h.reflections().values(); ra=np.asarray(ra["RefList"]); y=np.asarray(h.getdata("ycalc"))
            assert ra.ndim==2 and len(ra)>0 and ra.shape[1]==15 and np.isfinite(ra).all()
            assert (ra[:,4]>0).all() and (ra[:,9]>=0).all() and (ra[:,9]>0).any() and np.isfinite(y).all() and y.max()>1
            r.update(renderer_status="PASS",atom_count=len(desired),reflections=int(len(ra)),positive_fsq=int((ra[:,9]>0).sum()),gsas_source_sha256=sha(GSASIIstrMath.__file__),instrument_sha256=sha(args.instrument))
        except Exception as e:r.update(renderer_status="FAIL",error=repr(e))
        results.append(r);write(args.result,results)
        print("OCCUPANCY_RESULT",r,flush=True)

def main(args):
    import numpy as np
    from pymatgen.io.cif import CifParser,CifWriter
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    import gzip
    with args.baseline.open(encoding="utf-8-sig",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["gen4_3_admission"]=="HOLD_OCCUPANCY_RENDERER_QA" and r["domain_relevance"] in ("Core","Related")]
    assert len(rows)<=25 and len(rows)>0
    # Independent parse of actual representative source. No mutation of source or saved rendered spectrum.
    results=[]
    with tempfile.TemporaryDirectory(prefix="gen43_occ_") as td:
        tmp=Path(td);jobs=[]
        for i,r in enumerate(rows):
            res={"structure_id":r["structure_id"],"duplicate_group":r["duplicate_group"],"family":r["material_family"],"payload_sha256":r["payload_sha256"],"source_sha256":r["source_sha256"],"license_status":r["license_status"]}
            try:
                source=Path(r["source_path"])
                assert sha(source)==r["source_sha256"],"source hash differs"
                with warnings.catch_warnings(record=True) as ws:
                    s=CifParser(source).parse_structures(primitive=False,on_error="raise")[0]
                    sg1=SpacegroupAnalyzer(s,symprec=.001).get_space_group_number()
                    sg2=SpacegroupAnalyzer(s,symprec=.01).get_space_group_number()
                ck="|".join(f"{k}:{v:.7f}" for k,v in sorted(s.composition.element_composition.fractional_composition.get_el_amt_dict().items()))
                assert ck==r["composition_key"] and sg1==sg2==int(r["space_group"])
                assert len(s)==int(r["site_count"]) and (not s.is_ordered) and s.volume>0 and np.isfinite(s.frac_coords).all()
                atoms=[(el.symbol,list(map(float,v.frac_coords)),float(occ)) for v in s for el,occ in v.species.items()]
                assert all(0<occ<=1 for _,_,occ in atoms)
                assert all(sum(v.species.values())<=1.000001 for v in s)
                d=s.distance_matrix.copy();np.fill_diagonal(d,np.inf)
                min_d=float(d.min())
                close=int(np.count_nonzero(d<1.3)//2)
                # Conservative disorder topology: B-site mixed species at one point allowed.
                # Split-site/short-pair ambiguities remain HOLD; no site deletion or ordered proxy.
                bspecies={"Ti","Zr","Nb","Zn","Mg","Ni","Fe"}
                isb=lambda v: bool(set(el.symbol for el in v.species)&bspecies) and all(el.symbol in bspecies for el in v.species)
                iso=lambda v: all(el.symbol=="O" for el in v.species)
                bcounts=[];ocounts=[]
                for v in s:
                    if isb(v): bcounts.append(sum(1 for n in s.get_neighbors(v,2.65) if iso(n) and n.nn_distance>=1.3))
                    if iso(v): ocounts.append(sum(1 for n in s.get_neighbors(v,2.65) if isb(n) and n.nn_distance>=1.3))
                motif=bool(bcounts and ocounts and all(x==6 for x in bcounts) and all(x==2 for x in ocounts))
                res.update(parse_status="PASS",sg_001=sg1,sg_01=sg2,source_sites=len(s),disordered_sites=sum(not v.is_ordered for v in s),min_site_distance_A=min_d,close_pair_count=close,BO6_corner_link_evidence=motif,B_O_counts=bcounts,O_B_counts=ocounts,parser_warnings=[str(w.message)[:300] for w in ws])
                f=tmp/f"qa{i}.cif"
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",UserWarning)
                    cw=CifWriter(s,symprec=None,significant_figures=12)
                # Unique temporary labels are not physical changes; retain every element, site and occupancy.
                for block in cw.cif_file.data.values():
                    labels=block.data["_atom_site_label"]
                    block.data["_atom_site_label"]=[f"A{j+1}" for j in range(len(labels))]
                cw.write_file(f)
                jobs.append(dict(structure_id=r["structure_id"],payload_sha256=r["payload_sha256"],cif=str(f),atoms=atoms,lattice=s.lattice.parameters))
            except Exception as e:res.update(parse_status="FAIL",error=repr(e))
            results.append(res)
        write(tmp/"jobs.json",jobs)
        env=os.environ.copy()
        gsas_home=args.gsas_python.resolve().parent
        env["PATH"]=os.pathsep.join([str(gsas_home),str(gsas_home/"Library/bin"),str(gsas_home/"Scripts"),env.get("PATH","")])
        for k in ("VIRTUAL_ENV","PYTHONHOME","PYTHONPATH"):env.pop(k,None)
        cp=subprocess.run([str(args.gsas_python),str(Path(__file__).resolve()),"--worker","--work",str(tmp/"jobs.json"),"--result",str(tmp/"results.json"),"--gsas-root",str(args.gsas_root),"--instrument",str(args.instrument)],timeout=300,env=env)
        gs={r["structure_id"]:r for r in json.loads((tmp/"results.json").read_text())} if (tmp/"results.json").is_file() else {}
        for x in results:
            x.update(gs.get(x["structure_id"],{"renderer_status":"NOT_COMPLETED"}))
            x["geometry_and_occupancy_ready"]=bool(x.get("parse_status")=="PASS" and x.get("renderer_status")=="PASS" and x.get("BO6_corner_link_evidence") and x.get("close_pair_count")==0)
        write(args.result,{"scope":"Bounded independent source parse and nominal GSAS-II Fsq/interface QA; no empirical calibration, saved spectra, splitting or training","candidate_groups":len(results),"worker_exit":cp.returncode,"baseline_sha256":sha(args.baseline),"results":results})
        print("SUMMARY",[(r["structure_id"],r.get("parse_status"),r.get("renderer_status"),r.get("close_pair_count"),r.get("BO6_corner_link_evidence"),r["geometry_and_occupancy_ready"]) for r in results],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--worker",action="store_true")
    p.add_argument("--run",action="store_true")
    p.add_argument("--baseline",type=Path)
    p.add_argument("--gsas-python",type=Path)
    p.add_argument("--gsas-root",type=Path,required=True)
    p.add_argument("--instrument",type=Path,required=True)
    p.add_argument("--work",type=Path)
    p.add_argument("--result",type=Path,required=True)
    a=p.parse_args()
    if a.worker: worker(a)
    elif a.run: main(a)
    else:p.error("Explicit --run is required")
