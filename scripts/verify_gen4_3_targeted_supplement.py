#!/usr/bin/env python3
"""Reconcile derived views from the verified targeted intake without regenerating v2."""
import csv,json,hashlib,os,collections as C
from pathlib import Path
D=Path('_local/PIEZO-Synthetic')
O=D/'gen4_3_audit/targeted_supplement_20261213'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rd(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def wr(p,rr,fields=None):
    fields=fields or list(rr[0]);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
    os.replace(t,p)
def main():
    manifest=D/'manifest.csv';r=js(O/'integration_receipt.json')
    assert sha(manifest)==r['manifest_after_sha256']
    rows=rd(manifest);old=rd(O/'manifest_before_targeted.csv')
    assert len(rows)==1901 and len(old)==1891
    assert sha(O/'manifest_before_targeted.csv')==r['manifest_before_sha256']
    reps=[x for x in rows if x['record_id']==x['group_representative'] and x['duplicate_group'] and x['generated'].lower()!='true']
    assert len(reps)==len({x['duplicate_group'] for x in reps})==1618
    target=[x for x in reps if x['domain_relevance'] in ('Core','Related')]
    train=[x for x in reps if x['gen4_3_admission']=='TRAIN_CANDIDATE_LOCAL']
    assert len(target)==98 and len(train)==52
    exp=[x for x in target if x['source_type'].startswith('experimental_')]
    for f in {x['family'] for x in rows}:
        assert f and '/' not in f and '\\' not in f
        p=D/'families'/f/'manifest.csv'
        rr=[x for x in rows if x['family']==f];wr(p,rr);assert rd(p)==rr
    systems=['triclinic','monoclinic','orthorhombic','tetragonal','trigonal','hexagonal','cubic']
    fams=sorted({x['material_family'] for x in target}|{'PNN-PZT','PLZT','BNT-BT'})
    wr(O/'independent_geometry_groups.csv',reps);wr(O/'target_group_decisions.csv',target);wr(O/'train_candidate_groups.csv',train)
    for name,k in [('crystal_system','crystal_system'),('space_group','space_group'),('source','source_type')]:
        pairs=[(f,s) for f in fams for s in systems] if k=='crystal_system' else sorted({(x['material_family'],x[k]) for x in target})
        wr(O/('coverage_family_'+name+'.csv'),[dict(family=f,value=s,geometry_groups=sum(x['material_family']==f and x[k]==s for x in target),experimental_groups=sum(x['material_family']==f and x[k]==s for x in exp),candidate_groups=sum(x['material_family']==f and x[k]==s for x in train)) for f,s in pairs])
    wr(O/'family_summary.csv',[dict(family=f,total=sum(x['material_family']==f for x in target),experimental=sum(x['material_family']==f for x in exp),computed=sum(x['material_family']==f and x['source_type']=='computed' for x in target),train_exp=sum(x['material_family']==f and x['source_type'].startswith('experimental_') for x in train),train_computed=sum(x['material_family']==f and x['source_type']=='computed' for x in train)) for f in fams])
    for name,keys,rr in [('pretraining_usage_matrix',['pretraining_group_assessment','known_structure_validation_eligibility','unseen_structure_validation_eligibility'],target),('source_admission_matrix',['source_type','gen4_3_admission'],target),('legacy_hold_outcome_matrix',['legacy_hold_reason','gen4_3_admission_v1','gen4_3_admission'],rows)]:
        wr(O/(name+'.csv'),[dict(zip(keys,k),count=n) for k,n in sorted(C.Counter(tuple(x[j] for j in keys) for x in rr).items())])
    guard=js(D/'gen4_3_audit/integrity_receipt.json')
    guard={**guard['frozen_A4'],**guard['gen4_frozen_structure_sources']}
    assert all(sha(p)==h for p,h in guard.items())
    assert all(sha(x['source_path'])==x['source_sha256'] for x in rows[-10:])
    (D/'README.md').write_text('# PIEZO-Synthetic catalogue authority\nRoot manifest.csv and derived family manifests: v2 plus targeted public-COD intake 20261213. Historical gen4_3_audit/revision_v2 is unchanged; current combined coverage, admission, label readback and integration receipts are in gen4_3_audit/targeted_supplement_20261213. Candidate eligibility only; no formal train/val/test assignment or training.\n',encoding='utf-8')
    (O/'final_readback.json').write_text(json.dumps(dict(manifest_sha256=sha(manifest),candidate_rows=len(rows),independent_groups=len(reps),target_groups=len(target),experimental_target_groups=len(exp),computed_target_groups=len(target)-len(exp),train_groups=len(train),family_views_verified=len({x['family'] for x in rows}),frozen_files_verified=len(guard),new_source_hashes_verified=10,formal_splits=False,training=False),indent=2)+'\n',encoding='utf-8')
    print((O/'final_readback.json').read_text())
if __name__=='__main__':main()
