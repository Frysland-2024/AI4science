"""Reproduce frozen Cu1011 spectra from original ZIPs; no model or gate approval."""
import argparse, ast, collections, csv, hashlib, json, re, zipfile
from pathlib import Path
import numpy as np

def sha(data): return hashlib.sha256(data).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--dif',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); base=a.evidence
    freeze_path=base/'RRUFF_CU1011_PRIMARY_SELECTION_FREEZE_20261104.json'
    if sha(freeze_path.read_bytes())!='d258e3f85506e91867e2d9aebd73b77e2f777636bc6a8b722ebe28bf52129455':
        raise RuntimeError('Freeze bytes changed')
    freeze=json.loads(freeze_path.read_text(encoding='utf-8-sig'))
    for e in (freeze['source_and_model_input_manifest'],freeze['model_input_file'],freeze['label_quality_limits']['quality_flag_csv'],freeze['label_quality_limits']['RAW_DIF_crosscheck']):
        if sha((base/e['name']).read_bytes())!=e['sha256']: raise RuntimeError('Frozen artifact changed: '+e['name'])
    def rows(name):
        with (base/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
    records=rows(freeze['source_and_model_input_manifest']['name'])
    flags=rows(freeze['label_quality_limits']['quality_flag_csv']['name'])
    assert len(records)==len(flags)==1011 and {r['sample_variant_id'] for r in records}=={r['sample_id'] for r in flags}
    # Use exact historical parser functions, not its top-level output-writing code.
    source=base/'audit_rruff1034_source_physics_v2.py'
    if sha(source.read_bytes())!='c6b2cc0bef2e27e9d02e4b8b287dc560e12fd930426ebd867752031a00cb81f8':
        raise RuntimeError('Historical replay parser changed')
    tree=ast.parse(source.read_text(encoding='utf-8-sig'))
    names={'RE_NUM','XY_RE','META_RE','WAVELEN_RE','DIF_RE','L_CU','L_MO'}
    funcs={'sha','meta','parse','radiate','repair_axes','is_dense'}
    nodes=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in funcs) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets))]
    env={'np':np,'re':re,'hashlib':hashlib}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),env)
    grid=np.round(10+.02*np.arange(3501,dtype=np.float64),8)
    rad=collections.Counter(); labels=collections.Counter(); mismatches=[]; exceptions=[]; repairs=duplicates=0
    with np.load(base/freeze['model_input_file']['name'],allow_pickle=False) as z,zipfile.ZipFile(a.raw) as rz,zipfile.ZipFile(a.dif) as dz:
        assert list(z['sample_ids'])==[r['sample_variant_id'] for r in records] and z['observation_mask'].all()
        frozen=z['xrd_input']; systems=z['crystal_system_labels']
        for i,r in enumerate(records):
            sid=r['sample_variant_id']; raw=rz.read(r['raw_member']); dif=dz.read(r['dif_member'])
            assert sha(raw)==r['raw_sha256'] and sha(dif)==r['dif_sha256'],sid
            md=env['meta'](raw); assert md.get('RRUFFID')==r['base_rruff_id'],sid
            radiation=env['radiate'](md); rad[radiation]+=1
            assert radiation!='Mo_explicit_description',sid
            match=env['WAVELEN_RE'].search(dif.decode('utf8','replace'))
            assert match and abs(float(match.group(1))-1.541838)<.01,sid
            xy=env['parse'](raw); step=float(np.median(np.diff(xy[:,0])))
            x,y,rep,agg,ok=env['repair_axes'](xy,step if step>0 else .01)
            repairs+=bool(rep); duplicates+=agg
            assert ok and env['is_dense'](x) and x[0]<=grid[0]+1e-8 and x[-1]>=grid[-1]-1e-8,sid
            arr=np.maximum(0,np.interp(grid,x,y)); arr=(arr/arr.max()).astype(np.float32)
            if not np.array_equal(arr,frozen[i]): mismatches.append({'id':sid,'max_abs':float(np.max(np.abs(arr-frozen[i])))})
            assert r['final_candidate_system']==systems[i],sid
            if r['dif_derived_system'] != systems[i] and r['label_evidence_tier'].startswith('A_'): raise RuntimeError('Standard DIF system mismatch: '+sid)
            labels[r['label_evidence_tier']]+=1
            if not r['label_evidence_tier'].startswith('A_'): exceptions.append({'id':sid,'sg':r['dif_space_group'],'system':r['final_candidate_system'],'raw_system':r['raw_cell_system'],'tier':r['label_evidence_tier']})
    # Independent space-group dictionary check, not a re-refinement of mineral structures.
    import gemmi
    import spglib
    def norm(symbol): return symbol.replace(" ","").replace("_","").lower()
    def system(number):
        for limit,name in ((2,"triclinic"),(15,"monoclinic"),(74,"orthorhombic"),(142,"tetragonal"),(167,"trigonal"),(194,"hexagonal"),(230,"cubic")):
            if number<=limit: return name
    hall=collections.defaultdict(set)
    for i in range(1,531):
        t=spglib.get_spacegroup_type(i)
        for name in (t.international_short,t.international_full,*t.international.split("=")):
            hall[norm(name)].add(t.number)
    resolved={}
    for row in exceptions:
        sg=row["sg"]
        if sg not in resolved:
            g=gemmi.find_spacegroup_by_name(sg.replace("_",""))
            if g:
                resolved[sg]={"library":"Gemmi","canonical":g.xhm(),"family":g.crystal_system_str(),"number":g.number}
            else:
                nums=hall[norm(sg)]
                systems={system(n) for n in nums}
                if len(systems)!=1:
                    raise RuntimeError("Unresolved space-group alias: "+sg)
                resolved[sg]={"library":"spglib Hall setting table","numbers":sorted(nums),"family":next(iter(systems))}
        if resolved[sg]["family"]!=row["system"]: raise RuntimeError("Alias crystal-system conflict: "+row["id"])
        row["independent_dictionary"]=resolved[sg]
    report={'independent_alias_dictionary_check':{'n_rows':len(exceptions),'n_distinct_symbols':len(resolved),'resolved':resolved,'gemmi':gemmi.__version__,'spglib':spglib.__version__},'status':'SOURCE_REPLAY_PASS' if not mismatches else 'SOURCE_REPLAY_MISMATCH','n':1011,'radiation_counts':dict(rad),'label_tiers':dict(labels),'cell_flags':sum(r['cell_problem_review_flag']=='True' for r in flags),'mixture_tiers':dict(collections.Counter(r['Lee_minor_mixture_quality_tier'] for r in flags)),'repaired_rows':repairs,'duplicate_theta_groups':duplicates,'spectral_mismatches':mismatches,'label_exceptions':exceptions,'model_inference':False,'historical_parser_sha256':sha(source.read_bytes()),'scientific_limit':'Reference-based labels; inferred RAW wavelength is not independently measured. No new owner disposition implied.'}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf8') as f: json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ('label_exceptions','spectral_mismatches')},indent=2))
    print('mismatches',len(mismatches),mismatches[:3])
    if mismatches: raise SystemExit(1)

if __name__=='__main__': main()
