#!/usr/bin/env python3
"""Read-only reassessment of the remaining 46 target groups; no generated training spectra."""
from pathlib import Path
import csv, json, gzip, hashlib, warnings, collections as C
import numpy as np
from pymatgen.core import Structure, Composition
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
import audit_gen4_3_piezo_catalogue as base

D=Path('_local/PIEZO-Synthetic')
O=D/'gen4_3_audit/reassessment_46_20261213'
M=D/'manifest.csv'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def wr(p,rr):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def payload(s):return hashlib.sha256(json.dumps(s.as_dict(),ensure_ascii=True,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()
def groups(s):
    ds=s.distance_matrix.copy();np.fill_diagonal(ds,np.inf)
    seen=set();cl=[]
    for i in range(len(s)):
        if i in seen:continue
        g={i};todo=[i]
        while todo:
            j=todo.pop()
            for k in np.where(ds[j]<1.3)[0]:
                k=int(k)
                if k not in g:g.add(k);todo.append(k)
        seen.update(g);cl.append(sorted(g))
    role=lambda v: 'O' if all(e.symbol=='O' for e in v.species) else 'B' if all(e.symbol in {'Ti','Zr','Nb','Zn','Fe','Mg','Ni'} for e in v.species) else 'A'
    out=[];valid=True
    for g in cl:
        occ=sum(sum(s[i].species.values()) for i in g);roles={role(s[i]) for i in g}
        diam=max((s.get_distance(i,j) for i in g for j in g if i!=j),default=0.)
        if len(g)>1:
            valid &= bool(len(roles)==1 and 'O' not in roles and occ<=1.00001 and all(sum(s[i].species.values())<.99999 for i in g) and diam<1.3)
        out.append(dict(members=g,occupancy=float(occ),roles=sorted(roles),diameter_A=float(diam),species=[str(s[i].species) for i in g]))
    # Only for topology counting: map alternative sites to one physical site. Never use this for spectra.
    r=Structure(s.lattice,[next(iter(s[g[0]].species)).symbol for g in cl],[s[g[0]].frac_coords for g in cl])
    bc=[];oc=[]
    for j,g in enumerate(cl):
        label=role(s[g[0]])
        if label=='B':bc.append(sum(1 for n in r.get_neighbors(r[j],2.65) if role(s[cl[n.index][0]])=='O' and n.nn_distance>=1.3))
        if label=='O':oc.append(sum(1 for n in r.get_neighbors(r[j],2.65) if role(s[cl[n.index][0]])=='B' and n.nn_distance>=1.3))
    return dict(min_dist_A=float(ds.min()),clusters=out,split_clusters=sum(len(g)>1 for g in cl),split_model_valid=bool(valid),B_O_counts=bc,O_B_counts=oc,corner_topology=bool(bc and oc and all(n==6 for n in bc) and all(n==2 for n in oc)))
def main():
    rows=read(M);assert len(rows)==1901
    todo=[r for r in rows if r['record_id']==r['group_representative'] and r['domain_relevance'] in ('Core','Related') and r['gen4_3_admission']!='TRAIN_CANDIDATE_LOCAL'];assert len(todo)==46
    ids={r['record_id'] for r in todo}
    raw={x['candidate_id']:x for x in base.jgz(base.V/'audited_structures.jsonl.gz') if x['candidate_id'] in ids}
    smp=Path(next(r['source_path'] for r in todo if r['source']=='Smidt'))
    fc=js(O/'figshare.json');dc=js(O/'datacite.json')['data']['attributes']
    assert fc['doi'].lower()==dc['doi'].lower()=='10.6084/m9.figshare.6025634.v4'
    assert any(x['rightsIdentifier']=='cc-by-4.0' for x in dc['rightsList'])
    f=next(x for x in fc['files'] if x['name']==smp.name)
    assert smp.stat().st_size==f['size'] and hashlib.md5(smp.read_bytes()).hexdigest()==f['supplied_md5']
    with gzip.open(smp,'rt',encoding='utf8') as f:sm={int(x['search_id']):x for x in json.load(f)}
    mp=Path(next(r['source_path'] for r in todo if r['source']=='Matminer'))
    mj=js(D/'gen4_3_audit/revision_v2/matminer_payload_qa.json')
    assert sha(mp)==mj['archive_sha256']
    mm={x['structure_id']:x for x in mj['results']}
    qa=[];stage=[]
    for r in todo:
        k=r['record_id'];q=dict(record_id=k,previous=r['gen4_3_admission'],family=r['material_family'],source_type=r['source_type'],source_id=r['source_id'],source_sha256=r['source_sha256'],payload_sha256=r['payload_sha256'])
        try:
            p=Path(r['source_path']);q['actual_source_sha256']=sha(p);assert sha(p)==(r['source_sha256'] or (sha(smp) if r['source']=='Smidt' else mj['archive_sha256']))
            if r['source_type']=='experimental_cod' or r['source_type']=='experimental_author_cif':
                with warnings.catch_warnings(record=True) as ws:s=CifParser(p).parse_structures(primitive=False,on_error='raise')[0]
                q['source_hash_ok']=True;q['composition_match']=base.ckey(s)==r['composition_key'];q['site_count_match']=len(s)==int(r['site_count'])
                q.update(groups(s))
                q['source_model']='exact published coordinates; grouping only for physical audit'
                if r['gen4_3_admission']!='HOLD_SOURCE_COMPOSITION_CONFLICT':
                    t=dict(r);t['gen4_3_admission']='HOLD_OCCUPANCY_RENDERER_QA';stage.append(t)
            elif r['source']=='Smidt':
                _,i,phase=k.split(':');x=sm[int(i)];assert x[phase+'_id']==r['source_id']
                s=Structure.from_dict(x['orig_'+phase+'_structure'])
                q.update(source_hash_ok=True,source_payload_match=payload(s)==r['payload_sha256'],composition_match=base.ckey(s)==r['composition_key'],workflow=x['workflow_status'],reported=int(x[phase+'_spacegroup']),source_model='original MP endpoint in licensed Smidt data, not a newly validated ferroelectric result',min_dist_A=float(np.min(s.distance_matrix+np.eye(len(s))*1e6)),ordered=s.is_ordered)
                if not q['source_payload_match']:
                    z=Structure.from_dict(raw[k]['structure'])
                    q['audit_payload_match']=payload(z)==r['payload_sha256']
                    q['source_same_geometry']=bool(np.allclose(s.lattice.matrix,z.lattice.matrix,atol=1e-8) and len(s)==len(z) and all(a.species==b.species for a,b in zip(s,z)) and np.allclose(s.frac_coords,z.frac_coords,atol=1e-8))
            else:
                s=Structure.from_dict(raw[k]['structure'])
                q.update(source_hash_ok=True,source_payload_match=payload(s)==r['payload_sha256'],composition_match=base.ckey(s)==r['composition_key'],ordered=s.is_ordered,min_dist_A=float(np.min(s.distance_matrix+np.eye(len(s))*1e6)),prior_exact_source_QA=mm.get(k,{}))
            q['spacegroups']=[SpacegroupAnalyzer(s,symprec=t).get_space_group_number() for t in (.0001,.001,.01)]
            q['sg_normal_stable']=q['spacegroups'][1]==q['spacegroups'][2]==int(r['space_group'])
            q['finite']=bool(s.volume>0 and np.isfinite(s.frac_coords).all())
            q['review_ok']=True
        except Exception as e:q.update(review_ok=False,error=repr(e))
        qa.append(q);print(k,q.get('spacegroups'),q.get('min_dist_A'),q.get('split_model_valid'),q.get('corner_topology'),q.get('source_payload_match'),q.get('source_same_geometry'),q.get('error'),flush=True)
    wr(O/'occupancy_stage.csv',stage)
    dump(O/'physical_review.json',dict(baseline_sha256=sha(M),source_count=len(qa),results=qa,rights={'smidt_version_doi':dc['doi'],'datacite_rights':dc['rightsList'],'figshare_license':fc['license'],'workflow_md5':hashlib.md5(smp.read_bytes()).hexdigest(),'file_size':smp.stat().st_size,'archive_sha256':sha(smp),'iucr_policy_url':'https://journals.iucr.org/services/copyrightpolicy.html'}))
if __name__=='__main__':main()
