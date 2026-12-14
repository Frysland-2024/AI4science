#!/usr/bin/env python3
"""Bounded targeted intake following v2. Stage candidates before any authority mutation."""
import csv, json, hashlib, os, sys, warnings, collections as C
from pathlib import Path
import numpy as np
from pymatgen.core import Structure, Composition
from pymatgen.io.cif import CifParser, CifFile
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.structure_matcher import StructureMatcher
import audit_gen4_3_piezo_catalogue as base

ROOT=Path.cwd()
D=ROOT/'_local/PIEZO-Synthetic'
O=D/'gen4_3_audit/targeted_supplement_20261213'
M=D/'manifest.csv'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def write(p,rows,fields=None):
    fields=fields or list(rows[0])
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def dump(p,obj): Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def payload(s):return hashlib.sha256(json.dumps(s.as_dict(),sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()
def go():
    rows=read(M)
    assert len(rows)==1891, 'Requires untouched v2 baseline'
    assert len({r['record_id'] for r in rows})==len(rows)
    fields=list(rows[0])
    strict=StructureMatcher(ltol=.03,stol=.08,angle_tol=1,primitive_cell=True,scale=False)
    loose=StructureMatcher(ltol=.08,stol=.20,angle_tol=3,primitive_cell=True,scale=True)
    want={'9011192':('PbTiO3',99,'298.15'),'2102945':('PZT',161,'298'),'1560386':('PZT',160,'295'),'2106319':('PZT',161,''),'1538393':('PZT',160,''),'1525910':('PZT',161,''),'1513333':('PZT',99,''),'1532044':('PZT',99,'room temperature (publication title)'),'4336775':('BiFeO3',161,'295'),'1531401':('PLT',221,'')}
    topofn=base.topology_fn()
    fetched={}; details=[]; added=[]
    for p in sorted((O/'public_raw').glob('*.cif')):
        id=p.stem
        if id not in want:continue
        fam,decl,temp=want[id]
        a,title,doi=base.source_bibliography(p)
        q={'id':id,'family':fam,'declared_sg':decl,'condition':temp,'authors':a,'title':title,'doi':doi,'source_sha256':sha(p),'source_url':'https://www.crystallography.net/cod/'+id+'.cif','license':'COD_CC0'}
        try:
            with warnings.catch_warnings(record=True) as ws:
                s=CifParser(p).parse_structures(primitive=False,on_error='raise')[0]
                sg=SpacegroupAnalyzer(s,symprec=.001).get_space_group_number()
                sg2=SpacegroupAnalyzer(s,symprec=.01).get_space_group_number()
            mat=s.distance_matrix.copy();np.fill_diagonal(mat,np.inf)
            topo=topofn(s)[0].replace('PERO_VSKITE','PEROVSKITE')
            dis=sum(not x.is_ordered for x in s)
            bset={'Ti','Zr','Nb','Fe','Ni'}
            isb=lambda v: all(el.symbol in bset for el in v.species)
            iso=lambda v: all(el.symbol=='O' for el in v.species)
            bc=[sum(1 for n in s.get_neighbors(v,2.65) if iso(n) and n.nn_distance>=1.3) for v in s if isb(v)]
            oc=[sum(1 for n in s.get_neighbors(v,2.65) if isb(n) and n.nn_distance>=1.3) for v in s if iso(v)]
            motif=bool(bc and oc and all(x==6 for x in bc) and all(x==2 for x in oc))
            if motif:topo='PEROVSKITE_CORNER_SHARING_BO6_MOTIF'
            block=next(iter(CifFile.from_file(p).data.values())).data
            declared=Composition(block['_chemical_formula_sum']).element_composition.fractional_composition
            actual=s.composition.element_composition.fractional_composition
            chemistry_ok=all(abs(declared[e]-actual[e])<.002 for e in set(declared.elements)|set(actual.elements))
            q.update(declared_formula=str(block['_chemical_formula_sum']),chemistry_match=chemistry_ok,B_O_counts=bc,O_B_counts=oc)
            if id=='1538393': q['doi']='10.1016/0038-1098(69)90429-3'
            if id=='2106319': q['doi']='10.1107/S0567740878004926'
            q.update(sg=sg,sg2=sg2,composition=s.composition.formula,composition_key=base.ckey(s),sites=len(s),disorder=dis,minimum_pair_A=float(mat.min()),topology=topo,occupancy_max=max(sum(x.species.values()) for x in s),warnings=[str(w.message)[:300] for w in ws])
            q['structural_pass']=bool(sg==sg2==decl and mat.min()>=1.3 and q['occupancy_max']<=1.000001 and np.isfinite(s.frac_coords).all() and s.volume>0 and 'CORNER_SHARING' in topo and a and title and chemistry_ok)
            fetched[id]=s
        except Exception as e:q.update(structural_pass=False,error=repr(e))
        details.append(q)
    dump(O/'structure_screen.json',details)
    for q in details: print(q['id'],q.get('sg'),q.get('sg2'),q.get('disorder'),q.get('minimum_pair_A'),q.get('topology'),q['structural_pass'],flush=True)
    # Existing source structures from already verified v1 archive, with CIF fallback (v0.4).
    keys={base.ckey(s) for s in fetched.values()}
    old=[r for r in rows if r['composition_key'] in keys and r['duplicate_group'] and r['generated'].lower()!='true']
    oldids={r['record_id'] for r in old}
    stored={}
    for z in base.jgz(base.V/'audited_structures.jsonl.gz'):
        if z['candidate_id'] in oldids and z.get('structure'):stored[z['candidate_id']]=Structure.from_dict(z['structure'])
    gaps=[]
    for r in old:
        k=r['record_id']
        if k not in stored:
            try:stored[k]=CifParser(r['source_path']).parse_structures(primitive=False,on_error='raise')[0]
            except Exception as e:gaps.append((k,repr(e)))
    receipt,splits,aliases,famcomp,sel,hashes=base.archive_index(keys,set())
    ref=C.defaultdict(list)
    for mid,(s,sg) in sel.items():ref[base.ckey(s)].append((mid,s,sg))
    newgroups=[]
    for q in details:
        id=q['id'];s=fetched.get(id);fam=q['family'];rid='targetCOD:'+id
        if s is None:continue
        ck=base.ckey(s);sg=q['sg'];p=O/'public_raw'/(id+'.cif')
        eq=[];near=[];de=[];ne=[]
        for r in old:
            k=r['record_id']
            if r['composition_key']!=ck or k not in stored:continue
            t=stored[k]
            try:
                if int(r['space_group'] or 0)==sg and strict.fit(s,t):de.append(r['duplicate_group'])
                elif loose.fit(s,t):ne.append(r['duplicate_group'])
            except Exception as e:gaps.append((rid,k,repr(e)))
        for other,t,rr in newgroups:
            if ck==base.ckey(t):
                if sg==int(rr['space_group']) and strict.fit(s,t):de.append(rr['duplicate_group'])
                elif loose.fit(s,t):ne.append(rr['duplicate_group'])
        for mid,t,g in ref[ck]:
            try:
                if g==sg and strict.fit(s,t):eq.append(mid)
                elif loose.fit(s,t):near.append(mid)
            except Exception as e:gaps.append((rid,mid,repr(e)))
        du=sorted(set(de))
        q.update(existing_duplicate_groups=du,near_groups=sorted(set(ne)),pretraining_equivalent=eq,pretraining_near=near,pretraining_composition_matches=dict(C.Counter(splits[mid] for mid,_,_ in ref[ck])))
        status='HOLD_OCCUPANCY_RENDERER_QA' if q['structural_pass'] and q['disorder'] else 'TRAIN_CANDIDATE_LOCAL' if q['structural_pass'] else 'HOLD_GEOMETRY_SYMMETRY_OR_TOPOLOGY'
        reason='Independent public COD structural source, CC0; exact source review; no final measured sample or spectrum used. Known-structure development only; no formal split.'
        if fam=='PLT':status='KEEP_RESERVE_OR_OUT_OF_SCOPE';reason='La-substituted PbTiO3 endmember, not PLZT or PNN-PZT; reserve, not substitution for missing family.'
        if du:
            usable=any(r['duplicate_group'] in du and r['gen4_3_admission']=='TRAIN_CANDIDATE_LOCAL' for r in rows)
            if usable or not q['structural_pass']:
                status='HOLD_DUPLICATE_ALIAS';reason='Matched existing same-composition same-SG geometry; not a new independent group; historical group retained.'
            else:
                reason+=' Existing duplicate group had no admitted record; experimental source upgrades its usable representation without increasing independent geometry count.'
        if not q.get('chemistry_match'):
            status='HOLD_SOURCE_COMPOSITION_CONFLICT';reason='CIF formula and occupancy-derived composition disagree; not corrected or relabeled.'
        elif q.get('minimum_pair_A',0)<1.3 and fam!='PLT':
            status='HOLD_SPLIT_SITE_GEOMETRY_REVIEW';reason='Distinct sites less than 1.3 A; unresolved local/split occupancy, no ordering or deletion.'
        if len(du)>1 or any(g[0]==rid for g in gaps):status='HOLD_PHASE_OR_MATCH_REVIEW';reason='Multiple duplicate groups or matcher failure; needs reconciliation.'
        g=du[0] if du else rid
        ids=[r for r in rows if r['duplicate_group']==g] if du else []
        lineage=next((r['lineage_group'] for r in rows if r['material_family']==fam and r['lineage_group']),rid)
        seen='verified_id_or_equivalent' if any(splits[m]=='train' for m in eq) else 'related_geometry_only' if any(splits[m]=='train' for m in near) else 'unverified_not_certified_unseen'
        r={k:'' for k in fields}
        r.update(record_id=rid,structure_id=rid,family=fam,material_family=fam,formula=s.composition.formula,composition=s.composition.formula,composition_key=ck,composition_normalized=json.dumps(base.normalized_comp(s),sort_keys=True),crystal_system=base.system(sg),space_group=sg,space_group_symprec_0_01=q['sg2'],source='targeted_cod',source_id='COD'+id,source_path=str(p),source_metadata_original=str(p),local_ref=str(p),source_sha256=q['source_sha256'],payload_sha256=payload(s),source_ref=q['source_url'],source_present='True',source_type='experimental_cod',source_authors=q['authors'],source_title=' '.join(q['title'].split()),DOI=q['doi'],author_metadata_status='published_metadata',license_status='COD_CC0',source_rights_evidence='COD public domain CC0, acknowledge originating authors',quality='TARGETED_SOURCE_SCREEN',quality_status='PASS_TARGETED_STRUCTURE_SCREEN' if q['structural_pass'] else 'HOLD_STRUCTURE_SCREEN',topology_evidence=q['topology'],verified_BO6_topology='CORNER_SHARING' in q['topology'],condition=q['condition'],structural_evidence_notes='; '.join(q['warnings']),site_count=q['sites'],disordered_sites=q['disorder'],occupancy_sum_max=q['occupancy_max'],domain_relevance='Reserve' if fam=='PLT' else 'Core',domain_subtrack='target_ABO3',source_model_is_pressure_only='False',generated='False',phase_source_conflict='False',group_id=g,duplicate_group=g,lineage=lineage,lineage_group=lineage,group_representative=ids[0]['group_representative'] if ids and status=='HOLD_DUPLICATE_ALIAS' else rid,pretrained_seen=seen,pretraining_group_assessment=seen,gen4_equivalent_ids=';'.join(eq),gen4_near_ids=';'.join(near),gen4_same_comp_counts=json.dumps(q['pretraining_composition_matches']),pretraining_relationship_basis='frozen archive exact-composition strict/near match; no unseen claim',old_valtest_relationship='equivalent_or_near' if any(splits[m] in ('validation','test') for m in eq+near) else 'same_composition' if any(splits[m] in ('validation','test') for m,_,_ in ref[ck]) else 'not_detected_in_scope',protected_eval_exact_composition='False',direct_real_test_risk='Independent COD public source; no local-lab test-derived material',legacy_hold_reason='NOT_IN_V2_BASELINE',legacy_quality='NOT_IN_V2_BASELINE',audit_version='targeted_20261213',gen4_3_protocol_version='v2-targeted',admission=status,gen4_3_admission=status,admission_reason=reason,split_eligibility='TRAIN_OR_KNOWN_STRUCTURE_DEV_CANDIDATE__NO_FORMAL_ASSIGNMENT' if status=='TRAIN_CANDIDATE_LOCAL' else 'HOLD_OR_RESERVE',known_structure_validation_eligibility='CONDITIONAL_INDEPENDENT_VIEWS' if status=='TRAIN_CANDIDATE_LOCAL' else 'NO',unseen_structure_validation_eligibility='NOT_CERTIFIED_UNSEEN',unseen_family_validation_eligibility='NOT_CERTIFIED_UNSEEN',standalone_eval_excluded='YES',gen4_3_training_candidate_type='EXPERIMENTAL_ORDERED' if status=='TRAIN_CANDIDATE_LOCAL' else '',gen4_3_v2_reassessment='NEW_TARGETED_PUBLIC_SOURCE')
        q['status']=status
        added.append(r);newgroups.append((id,s,r))
    dump(O/'structure_screen.json',details)
    dump(O/'stage_receipt.json',{'baseline_manifest_sha256':sha(M),'baseline_rows':len(rows),'archive_hashes':hashes,'matcher_gaps':gaps,'source_count':len(details),'candidate_rows':len(added),'status_counts':dict(C.Counter(r['gen4_3_admission'] for r in added)), 'no_formal_split':True})
    write(O/'staged_manifest_rows.csv',added,fields)
    print('STAGED',[(r['source_id'],r['gen4_3_admission'],r['duplicate_group']) for r in added],flush=True)
if __name__=='__main__':go()
