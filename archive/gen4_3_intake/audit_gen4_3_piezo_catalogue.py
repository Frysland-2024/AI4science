
#!/usr/bin/env python3
"""Audit the existing PIEZO catalogue. No model, rendering, or split assignment."""
import argparse, collections as C, csv, gzip, hashlib, io, json, math, os, re, warnings
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from pymatgen.core import Structure, Composition
from pymatgen.io.cif import CifParser, CifFile
from pymatgen.analysis.structure_matcher import StructureMatcher
warnings.filterwarnings('ignore',category=UserWarning)
ROOT=Path.cwd(); L=ROOT/'_local'; D=L/'PIEZO-Synthetic'
V=L/'piezo_dataset_20261212_v0_3_audit'; V4=L/'piezo_dataset_20261212_v0_4'
R=D/'gen4_3_audit'; SPL=L/'gen4_multitask_physics_20261209/split_80_10_10'
ARC=L/'cnrs_expansion_20261205/v11_reference_structures'
RULE=ROOT/'docs/state/gen4_3_data_protocol.json'

SYS=['triclinic','monoclinic','orthorhombic','tetragonal','trigonal','hexagonal','cubic']
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def jout(p,x):put(p,(json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def put(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp43');t.write_bytes(b);os.replace(t,p)
def wr(p,rows):
    rows=list(rows)
    if not rows:put(p,b'');return
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,list(dict.fromkeys(k for a in rows for k in a)));w.writeheader();w.writerows(rows)
    put(p,s.getvalue().encode('utf-8-sig'))
def jgz(p):
    with gzip.open(p,'rt',encoding='utf-8') as f:
        for l in f:yield json.loads(l)
def yes(v):return str(v).lower()=='true'
def system(sg):
    return next((s for n,s in zip([2,15,74,142,167,194,230],SYS) if 0<sg<=n),'')
def ckey(s):
    a=s.composition.element_composition.fractional_composition
    return '|'.join(f'{k}:{v:.7f}' for k,v in sorted(a.get_el_amt_dict().items()))
def from_formula(s):
    a=Composition(s).element_composition.fractional_composition
    return '|'.join(f'{k}:{v:.7f}' for k,v in sorted(a.get_el_amt_dict().items()))
def normalized_comp(s):
    a=s.composition.element_composition.get_el_amt_dict()
    return {k:v*3/a['O'] for k,v in a.items() if k!='O'} if 'O' in a else {}
class DSU:
    def __init__(self,keys):self.p={x:x for x in keys}
    def find(self,x):
        while x!=self.p[x]:
            self.p[x]=self.p[self.p[x]];x=self.p[x]
        return x
    def join(self,a,b):
        a,b=sorted((self.find(a),self.find(b)))
        if a!=b:self.p[b]=a
def topology_fn():
    # Load only the pure function from the earlier local screening implementation.
    import ast
    text=(V/'topology_screen.py').read_text(encoding='utf-8-sig')
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='topology')
    ns={'np':np,'collections':C}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'topology_screen.py','exec'),ns)
    return ns['topology']
def family(s,old):
    elems=set(s.composition.element_composition.get_el_amt_dict())
    exact={frozenset(x.split()):fam for x,fam in [
        ('Ba Ti O','BaTiO3'),('Pb Ti O','PbTiO3'),('Pb Zr O','PbZrO3'),
        ('K Nb O','KNbO3'),('Na Nb O','NaNbO3'),('Bi Fe O','BiFeO3'),
        ('Li Nb O','LiNbO3'),('Li Ta O','LiTaO3'),('Si O','SiO2'),('Zn O','ZnO'),('Al N','AlN'),
        ('Bi Na Ti O','BNT'),('Bi Na Ba Ti O','BNT-BT'),('Pb La Zr Ti O','PLZT'),
        ('Pb Zr Ti O','PZT'),('Pb Ni Nb Zr Ti O','PNN-PZT'),('K Na Nb O','KNN'),
        ('Pb Zn Nb O','PZN'),('Pb Zn Ti Nb O','PZN-PT'),('Pb Mg Nb O','PMN'),('Pb Mg Ti Nb O','PMN-PT')]}
    if frozenset(elems) in exact:return exact[frozenset(elems)]
    if {'K','Na','Nb','O'}.issubset(elems):return 'KNN-derived'
    if {'Pb','Zr','Ti','O'}.issubset(elems):return 'PZT-derived'
    if old=='ABO3_stoichiometry_other':return 'Other ABO3'
    if old=='BiTiO3':return 'Bi-Ti oxide'
    return old or 'Other'
def old_license(r,t):
    x=r['reuse_terms']
    if r['source_id'].startswith('COD'):return 'COD_CC0'
    if t=='generated':return 'parent_terms_inherited'
    if t=='reconstructed':return 'review_reconstruction_rights'
    if 'Matminer' in x or r['source']=='Smidt':return 'dataset_terms_unconfirmed_for_this_payload'
    if r['source_id'].startswith('mp-'):return 'source_release_terms_unconfirmed'
    return 'unconfirmed'
def g43_fields(old,s,rid,typ,license_,sg,sg2,topo,q,notes,condition=''):
    doi=old.get('doi','')
    record={k:v for k,v in old.items() if k!='doi'}
    return dict(record,structure_id=rid,material_family=family(s,old['family']) if s else (old['family'] or 'Unclassified'),
        composition=old['formula'],composition_key=ckey(s) if s else '',space_group=sg,space_group_symprec_0_01=sg2,
        crystal_system=system(sg),source_type=typ,DOI=doi,license_status=license_,
        source_path=old['local_ref'],legacy_hold_reason=old['admission'],legacy_quality=old['quality'],
        topology_evidence=topo,quality_status=q,condition=condition,structural_evidence_notes=notes)
def source_bibliography(path):
    try:
        for block in CifFile.from_file(path).data.values():
            a=block.data.get('_publ_author_name','')
            t=block.data.get('_publ_section_title','')
            doi=block.data.get('_journal_paper_doi','')
            if a or t or doi:
                join=lambda x:'; '.join(map(str,x)) if isinstance(x,list) else str(x).strip()
                return join(a),join(t),join(doi).strip("'")
    except (ValueError,TypeError,IndexError,KeyError,OSError):
        pass
    return '','',''
def archive_index(comps,known):
    receipt=json.loads((SPL/'SPLIT_RECEIPT.json').read_text(encoding='utf-8-sig'))
    fp=SPL/receipt['manifest_file']; hash_={str(fp):sha(fp)}
    assert next(iter(hash_.values()))==receipt['manifest_sha256']
    splits={}; famcomp=C.defaultdict(list)
    for x in jgz(fp):
        mid=x['material_id']; assert mid not in splits; splits[mid]=x['split']
        try:k=from_formula(x['formula'])
        except (ValueError,AttributeError,TypeError):continue
        if k in comps:famcomp[k].append(mid)
    assert C.Counter(splits.values())==receipt['counts']
    aliases=json.loads((SPL/'aliases.json').read_text(encoding='utf-8-sig'))
    if isinstance(aliases,dict):
        aliases={k:v for k,v in aliases.items() if isinstance(v,str) and v in splits}
    elif isinstance(aliases,list):aliases={r['alias_material_id']:r['canonical_material_id'] for r in aliases if r['canonical_material_id'] in splits}
    else:aliases={}
    wanted=known|{m for x in famcomp.values() for m in x}
    selected={}
    for name,h in receipt['source_archives_sha256'].items():
        p=ARC/name; hash_[str(p)]=sha(p);assert hash_[str(p)]==h
        with gzip.open(p,'rt',encoding='utf8') as f:
            for line in f:
                m=re.match(r'\s*\{\s*"material_id"\s*:\s*"([^"]+)"',line)
                if m and m[1] in wanted and m[1] in splits:
                    x=json.loads(line);selected[m[1]]=(Structure.from_dict(x['structure']),int(x.get('spacegroup_number') or 0))
    return receipt,splits,aliases,famcomp,selected,hash_

def analyse(frozen_eval_dir):
    proto=json.loads(RULE.read_text(encoding='utf-8-sig'))
    if proto.get('schema')!='ai4science.gen4_3_data_protocol.v1':
        raise SystemExit('Historical v1 audit: current protocol is v2. Use scripts/audit_gen4_3_piezo_catalogue_v2.py; do not overwrite v1 receipts or v2 authority.')
    if frozen_eval_dir is None or not frozen_eval_dir.is_dir():
        raise SystemExit('Provide an existing local-only frozen evaluation directory with --frozen-eval-dir or AI4SCIENCE_FROZEN_EVAL_DIR.')
    assert proto['execution']['training'] is False and proto['execution']['formal_splits_frozen'] is False
    historical=R/'legacy_manifest_before_gen43.csv'
    m=read(historical if historical.exists() else D/'manifest.csv')
    a={x['candidate_id']:x for x in read(V/'candidate_inventory_enriched.csv')}
    b={'v0.4:'+x['id']:x for x in read(V4/'records/structure_intake.csv')}
    assert len(m)==len(a)+len(b) and {x['record_id'] for x in m}==a.keys()|b.keys()
    raw={x['candidate_id']:x for x in jgz(V/'audited_structures.jsonl.gz')}
    assert raw.keys()==a.keys()
    for pth,h in [(x['path'],x['sha256']) for x in read(V/'source_asset_receipts.csv') if not any(y in x['path'] for y in ('public_experimental','ferroai'))]:
        assert sha(Path(pth))==h,pth
    rec={x['key']:x for x in read(V4/'records/source_receipts.csv')}
    for x in rec.values():assert sha(V4/x['original'])==x['sha256']
    topo4=topology_fn()
    res={}; ss={}; v4ids=set(); side={}; provenance={}; warnings_=[]
    for old in m:
        k=old['record_id']; p=Path(old['local_ref']); x=(a.get(k) or b[k]); s=None
        if k in a:
            z=raw[k];assert z['source_id']==x['source_id'] and z['quality']==x['quality']
            if x['source_sha256']:assert sha(p)==x['source_sha256'],p
            if z.get('structure'):s=Structure.from_dict(z['structure']);assert ckey(s)==x['composition_key']
            sid=x['source_id']; tier=x['tier']
            t='generated' if yes(x['generated']) else 'experimental_cod' if sid.startswith('COD') else 'reconstructed' if ('reconstruct' in sid or 'proxy' in sid or 'literature' in sid) else 'computed'
            license_=old_license(x,t); q=x['quality']; sg=int(x['sg_001'] or 0); sg2=int(x['sg_01'] or 0); topo=x['topology_screen']
            notes=';'.join(filter(None,[x['notes'],x['issue_flags']]))
            # Merge source-layer metadata from existing manifest; do not change legacy status.
            old=dict(old,doi=x['doi'],source_ref=x['source_ref'],historical_gen4_matches=x['gen4_match_ids'],historical_gen4_match_splits=x['gen4_match_splits'])
            side[k]=(x['parent_hint'],x['lineage_group'])
            phase_conflict=sid=='COD2300498'
        else:
            v4ids.add(k);assert sha(p)==x['sha256']
            s=CifParser(p).parse_structures(primitive=False,on_error='raise')[0]
            assert ckey(s)==x['composition_key'] and len(s)==int(x['sites'])
            sg=int(x['sg_001']);sg2=int(x['sg_01'])
            q='PASS_ORDERED_PARSED_RECEIPT' if s.is_ordered and float(x['shortest_site_distance_A'])>=1.3 and sg==sg2 else 'REVIEW_OCCUPANCY_OR_GEOMETRY'
            topo=topo4(s)[0].replace('PERO_VSKITE','PEROVSKITE')
            t='experimental_author_cif' if x['source_tier']=='AUTHOR_EXPERIMENTAL_CIF' else 'reconstructed'
            pub=rec.get(x['source_key'],{})
            if 'bona fide research' in x['license']:
                license_='IUCr_RESEARCH_ONLY_ATTRIBUTE'
            elif pub and 'bona fide research' in (V4/pub['original']).read_text(encoding='latin1')[:6000].lower():
                license_='IUCr_RESEARCH_ONLY_ATTRIBUTE'
            elif 'CC BY 4.0 article' in x['license']:
                license_='article_CC_BY_reconstructed_local'
            else:license_='publisher_research_rights_not_established'
            old=dict(old,doi=x['doi'],source_ref=pub.get('url','https://doi.org/'+x['doi']),historical_gen4_matches='',historical_gen4_match_splits='')
            notes=x['notes'];side[k]=('',x['lineage']);phase_conflict=('ABSTRACT_R3c_VS' in notes)
        rr=g43_fields(old,s,k,t,license_,sg,sg2,topo,q,notes,x.get('temp_K',''))
        if s:
            assert np.isfinite(s.frac_coords).all() and np.isfinite(s.lattice.matrix).all() and s.volume>0
            ss[k]=s
            rr.update(site_count=len(s),disordered_sites=sum(not z.is_ordered for z in s),occupancy_sum_max=round(max(sum(z.species.values()) for z in s),7),
                      composition_normalized=json.dumps(normalized_comp(s),sort_keys=True))
            rr['payload_sha256']=hashlib.sha256(json.dumps(s.as_dict(),ensure_ascii=True,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()
        else:rr.update(site_count='',disordered_sites='',occupancy_sum_max='',composition_normalized='',payload_sha256='')
        source_cif=None
        if t=='experimental_cod':source_cif=p
        if k in b and rec.get(x['source_key']):source_cif=V4/rec[x['source_key']]['original']
        authors,title,metadata_doi=source_bibliography(source_cif) if source_cif else ('','','')
        if not authors and k in a and x['source'] in ('Matminer','Smidt'):
            authors='de Jong et al.' if x['source']=='Matminer' else 'Smidt et al.'
        rr.update(source_authors=authors,source_title=' '.join(title.split()),source_metadata_original=str(source_cif or ''),
                  author_metadata_status='published_metadata' if authors else 'not_recovered')
        if not rr['DOI'] and metadata_doi.startswith('10.') and '/' in metadata_doi:rr['DOI']=metadata_doi
        rr['phase_source_conflict']=phase_conflict
        rr['pretraining_relationship_basis']=''
        res[k]=rr
    # Use the original published v0.3 structural duplicate edges. Add new cross-version edges,
    # never use v0.4 linked_v03_groups (same chemistry) as equality.
    dup=DSU(ss)
    ed=[]; bins=C.defaultdict(list); oldgroups=C.defaultdict(list); payloads={}
    strict=StructureMatcher(ltol=.03,stol=.08,angle_tol=1,primitive_cell=True,scale=False,attempt_supercell=False)
    loose=StructureMatcher(ltol=.08,stol=.20,angle_tol=3,primitive_cell=True,scale=True,attempt_supercell=False)
    for k,s in ss.items():
        x=res[k]; c=x['composition_key'];sg=x['space_group']
        if k in a and x['group_id']:oldgroups[(x['group_id'],sg)].append(k)
        if x['source_type']!='generated': bins[(c,sg)].append(k)
        h=x['payload_sha256']
        if (h,sg) in payloads:dup.join(k,payloads[h,sg])
        else:payloads[h,sg]=k
    for inds in oldgroups.values():
        for k in inds[1:]:dup.join(inds[0],k)
    failed=set()
    for k in sorted(v4ids & ss.keys()):
        x=res[k]
        for j in bins[x['composition_key'],x['space_group']]:
            if j==k or dup.find(j)==dup.find(k) or (j in v4ids and j>k):continue
            try:
                if strict.fit(ss[k],ss[j]):dup.join(k,j);ed.append(dict(a=k,b=j,method='strict_composition_SG_geometry'))
            except (ValueError,TypeError,ArithmeticError) as e:failed.update([k,j]);warnings_.append(dict(stage='cross_version',a=k,b=j,why=str(e)))
    print('dedup cross-version edges',len(ed),flush=True)
    # A4 is used only as a scope rule, not read into calculations. Hash the existing frozen files for preservation check.
    frozen_files=[f for f in frozen_eval_dir.rglob('*') if f.is_file()]
    if not frozen_files:raise SystemExit('Frozen evaluation directory is empty; preservation hashing cannot continue.')
    guard={str(f):sha(f) for f in frozen_files}
    core={'BaTiO3','PbTiO3','PZT','PNN-PZT','PLZT','PbZrO3','KNbO3','NaNbO3','KNN','BNT','BiFeO3','BNT-BT'}
    related={'KNN-derived','PZT-derived','PZN','PZN-PT','PMN','PMN-PT'}
    separate={'LiNbO3','LiTaO3','AlN','ZnO','SiO2'}
    # Experimental source evidence does not imply phase purity or ordered simulation readiness.
    for k,r in res.items():
        fam=r['material_family']; sx=ss.get(k);cn=json.loads(r['composition_normalized'] or '{}')
        k4=k.startswith('v0.4:'); press=any(t in r['structural_evidence_notes'] for t in ('COEXIST','COMPONENT'))
        valid_ab=bool(cn and 1.97<=sum(cn.values())<=2.03)
        motif=r['topology_evidence']=='PEROVSKITE_CORNER_SHARING_BO6_MOTIF'
        experimental=r['source_type'].startswith('experimental_')
        supported_disorder=experimental and r['disordered_sites'] and valid_ab and fam in core|related and not press
        # Source-supported names may be retained as domain anchors but a disordered formula is not a topology PASS.
        domain='Quarantine' if sx is None or (r['occupancy_sum_max']!='' and r['occupancy_sum_max']>1.00001) else (
            'Core' if fam in core and (motif or supported_disorder) else (
            'Related' if (fam in core|related and (motif or supported_disorder or (experimental and valid_ab))) or motif else (
            'Reserve' if fam in separate or (r['source']=='Matminer' and r['legacy_quality']=='PASS_STRUCTURAL_SCREEN') else 'Out-of-scope')))
        # SiO2 is only a reserve if credible piezoelectric alpha-quartz; other SiO2 phases are not selected.
        if fam=='SiO2' and r['space_group'] not in (152,154):domain='Out-of-scope'
        if fam in separate and domain=='Reserve':r['domain_subtrack']='non_perovskite_functional_reference'
        else:r['domain_subtrack']='target_ABO3' if domain in ('Core','Related') else 'not_selected_target'
        protected=(fam in ('PZT','PZT-derived') and 'Zr' in cn and 'Ti' in cn and abs(cn['Zr']/(cn['Zr']+cn['Ti'])-.93)<.0001)
        r.update(domain_relevance=domain,protected_eval_exact_composition=protected,
                 source_model_is_pressure_only=press,verified_BO6_topology=motif)
    cmpcomps={r['composition_key'] for r in res.values() if r['domain_relevance'] in ('Core','Related') and r['source_type']!='generated'}
    qaref=read(V4/'records/gen4_full_train_chemistry_parent_QA.csv')
    known={r['source_id'] for r in res.values() if re.fullmatch(r'mp-\d+',r['source_id'] or '')}|{r['material_id'] for r in qaref}
    receipt,splits,aliases,famcomp,sel,hashes=archive_index(cmpcomps,known)
    index=C.defaultdict(list)
    for mid,(s,sg) in sel.items():index[ckey(s)].append((mid,s,sg))
    newedges=[]; group_members=C.defaultdict(list)
    for k,r in res.items():
        group=dup.find(k) if k in ss else ''
        r['duplicate_group']=group
        if group:group_members[group].append(k)
        r['pretraining_group_assessment']=''
        mid=aliases.get(r['source_id'],r['source_id'])
        hs={i for i in r['historical_gen4_matches'].split(';') if i in splits}
        r['pretrained_seen_historical_near']='train' in {splits[i] for i in hs}
        if mid in splits:hs.add(mid)
        candidates=index[r['composition_key']] if r['domain_relevance'] in ('Core','Related') and r['source_type']!='generated' else []
        exact_matches=[];near_matches=[]
        if candidates and k in ss:
            for i,t,sg in candidates:
                if i==mid:
                    exact_matches.append(i);continue
                # Do not erase distinct phase labels: near geometry across SG blocks evaluation but is not identity.
                try:
                    if strict.fit(ss[k],t):
                        if sg==r['space_group']:exact_matches.append(i)
                        else:near_matches.append(i)
                    elif loose.fit(ss[k],t):near_matches.append(i)
                except (ValueError,TypeError,ArithmeticError) as e:failed.add(k);warnings_.append(dict(stage='pretrain',a=k,b=i,why=str(e)))
        r['pretrained_seen']='verified_id_or_equivalent' if (splits.get(mid)=='train' or any(splits[i]=='train' for i in exact_matches)) else (
            'related_geometry_only' if r['pretrained_seen_historical_near'] or any(splits[i]=='train' for i in near_matches) else (
            'no_exact_composition_match_in_screen' if r['composition_key'] in cmpcomps and not any(splits[i]=='train' for i in famcomp[r['composition_key']]) and k not in failed else (
            'not_found_among_exact_composition_candidates' if candidates and k not in failed else 'unverified')))
        r['pretraining_relationship_basis']='frozen canonical material ID incl aliases, archived geometry and/or exact composition screen; no assertion of unseen'
        r['gen4_equivalent_ids']=';'.join(sorted(set(exact_matches)|({mid} if mid in splits else set())))
        r['gen4_near_ids']=';'.join(sorted(set(near_matches)|hs))
        r['gen4_same_comp_counts']=json.dumps(dict(C.Counter(splits[i] for i,_,_ in candidates)),sort_keys=True)
        r['old_valtest_relationship']='equivalent_or_near' if any(splits[i] in ('validation','test') for i in set(exact_matches)|set(near_matches)|hs) else (
            'same_composition_or_legacy_lineage' if any(splits[i] in ('validation','test') for i,_,_ in candidates) or 'HOLD_' in r['legacy_hold_reason'] else 'not_detected_in_scope')
        if k in failed:r['quality_status']+=';MATCHER_REVIEW'
        for i in exact_matches:
            if splits[i] in ('validation','test'):newedges.append(dict(structure_id=k,benchmark='GEN4_'+splits[i],material_id=i,evidence='equivalent'))
        for i in set(near_matches)|hs:
            if splits[i] in ('validation','test'):newedges.append(dict(structure_id=k,benchmark='GEN4_'+splits[i],material_id=i,evidence='near_or_legacy_witness'))
    print('matched archive structures',len(sel),flush=True)
    # Lineage/transitive split blocks connect prior lineage, same paper/DOI in a family,
    # duplicate, and full related chemistry. This is deliberately conservative: not an IID design.
    famlin={'BaTiO3':'BaTiO3','PbTiO3':'lead_zirconate_titanate','PbZrO3':'lead_zirconate_titanate','PZT':'lead_zirconate_titanate','PZT-derived':'lead_zirconate_titanate','PLZT':'lead_zirconate_titanate','PNN-PZT':'lead_zirconate_titanate',
            'KNN':'alkali_niobate','KNN-derived':'alkali_niobate','KNbO3':'alkali_niobate','NaNbO3':'alkali_niobate',
            'BNT':'bismuth_alkali_titanate','BNT-BT':'bismuth_alkali_titanate','PZN-PT':'lead_relaxor','PMN-PT':'lead_relaxor','PZN':'lead_relaxor','PMN':'lead_relaxor'}
    lineage=DSU(res)
    kmap={}
    for k,r in res.items():
        aa,bb=side[k]; f=r['material_family']; chem=famlin.get(f,f)
        tags=[]
        if r['duplicate_group']:tags.append(('duplicate',r['duplicate_group']))
        if aa:tags.append(('parent_or_pair',aa))
        if bb:tags.append(('legacy',bb))
        if r['DOI'] and r['source_type'] not in ('computed','generated'):tags.append(('study_family',r['DOI'],chem))
        if f in famlin:tags.append(('whole_family',chem))
        elif r['composition_key']:tags.append(('same_composition',r['composition_key']))
        for k2 in tags:
            if k2 in kmap:lineage.join(k,kmap[k2])
            else:kmap[k2]=k
    for k,r in res.items():r['lineage_group']=lineage.find(k)
    for group,kk in group_members.items():
        strong=any(res[k]['pretrained_seen']=='verified_id_or_equivalent' for k in kk)
        related_=any(res[k]['pretrained_seen']=='related_geometry_only' for k in kk)
        for k in kk:
            if strong:res[k]['pretraining_group_assessment']='seen_or_equivalent'
            elif related_:res[k]['pretraining_group_assessment']='near_pretraining'
            else:res[k]['pretraining_group_assessment']='screen_only_not_verified_unseen'
    for k,r in res.items():
        t=r['source_type']; dom=r['domain_relevance']; sig=r['quality_status']
        if dom=='Quarantine' or t=='generated' or k not in ss:
            dec='QUARANTINE' if t!='generated' else 'GENERATED_PARENT_LOCK'
        elif r['protected_eval_exact_composition']:dec='HOLD_EVAL_FROZEN_BOUNDARY'
        elif dom not in ('Core','Related'):dec='KEEP_RESERVE_OR_OUT_OF_SCOPE'
        elif r['phase_source_conflict'] or k in failed:dec='HOLD_PHASE_OR_MATCH_REVIEW'
        elif r['source_model_is_pressure_only']:dec='PRESSURE_STUDY_ONLY'
        elif t=='reconstructed':dec='HOLD_RECONSTRUCTION_REVIEW'
        elif r['disordered_sites']:dec='HOLD_OCCUPANCY_RENDERER_QA'
        elif not r['verified_BO6_topology'] or not sig.startswith('PASS') or not r['crystal_system'] or r['space_group']!=r['space_group_symprec_0_01']:dec='HOLD_GEOMETRY_SYMMETRY_OR_TOPOLOGY'
        elif r['license_status'] not in ('COD_CC0','IUCr_RESEARCH_ONLY_ATTRIBUTE'):dec='HOLD_SOURCE_TERMS'
        else:dec='TRAIN_CANDIDATE_LOCAL'
        descr={
          'QUARANTINE':'Missing or invalid payload / overoccupied site', 'GENERATED_PARENT_LOCK':'Existing synthetic variants excluded from independent counts',
          'HOLD_EVAL_FROZEN_BOUNDARY':'Exact frozen evaluation composition reserved pending explicit independent-source protocol decision; never use frozen batch or fitted targets',
          'KEEP_RESERVE_OR_OUT_OF_SCOPE':'Not admitted to core transfer; reserve disposition explicitly retained',
          'HOLD_PHASE_OR_MATCH_REVIEW':'Source phase conflict or matcher error',
          'PRESSURE_STUDY_ONLY':'Published component/coexistence; not a pure-phase target',
          'HOLD_RECONSTRUCTION_REVIEW':'Reconstructed coordinates are not deposited experimental CIF',
          'HOLD_OCCUPANCY_RENDERER_QA':'Retain occupancies and split sites; no automatic ordering, site deletion or training admission',
          'HOLD_GEOMETRY_SYMMETRY_OR_TOPOLOGY':'Geometric, topology or symmetry gate not satisfied',
          'HOLD_SOURCE_TERMS':'No file-specific or applicable local research terms verified',
          'TRAIN_CANDIDATE_LOCAL':'Validated source, rights, ordered geometry and domain topology; no formal split; old validation/test overlap disclosed',
        }
        r.update(gen4_3_admission=dec,admission_reason=descr[dec],split_eligibility=(
          'TRAIN_CANDIDATE_ONLY__NO_FORMAL_SPLIT' if dec=='TRAIN_CANDIDATE_LOCAL' else 'PRESSURE_ONLY_UNFROZEN' if dec=='PRESSURE_STUDY_ONLY' else 'NO_SPLIT_ASSIGNED'))
        r['legacy_hold_reassessment']='RECOVERED_TRAIN_CANDIDATE' if dec=='TRAIN_CANDIDATE_LOCAL' and r['legacy_hold_reason'] in ('HOLD_FROZEN_RELATED_LINEAGE','HOLD_FROZEN_SAME_COMPOSITION_LINEAGE','HOLD_EXACT_COMPOSITION_IN_FROZEN_HELDOUT') else dec
        r['standalone_eval_excluded']='YES'
        r['pretrained_seen']=r['pretrained_seen'] if r['pretraining_group_assessment']!='seen_or_equivalent' or r['pretrained_seen']=='verified_id_or_equivalent' else 'seen_via_duplicate_group'
    # Distinct non-generated geometry/SG groups; choose best admissible representative if possible.
    def ranking(k):return (res[k]['gen4_3_admission']!='TRAIN_CANDIDATE_LOCAL',not res[k]['source_type'].startswith('experimental_'),res[k]['license_status']!='COD_CC0',res[k]['source_type']=='reconstructed',k)
    distinct=[]
    for kk in group_members.values():
        use=[k for k in kk if res[k]['source_type']!='generated']
        if not use:continue
        rep=min(use,key=ranking); distinct.append(res[rep])
        for k in kk:res[k]['group_representative']=rep
    assert all(sha(Path(f))==h for f,h in guard.items())
    return m,list(res.values()),distinct,ed,newedges,warnings_,guard,hashes,rec,qaref,splits,sel

def output(args):
    frozen_eval_dir=Path(args.frozen_eval_dir).expanduser().resolve() if args.frozen_eval_dir else None
    m,rows,reps,edges,old_edges,errors,guard,hashes,src,qaref,splits,sel=analyse(frozen_eval_dir)
    target=[x for x in reps if x['domain_relevance'] in ('Core','Related')]
    train=[x for x in target if x['gen4_3_admission']=='TRAIN_CANDIDATE_LOCAL']
    study=lambda x:x['DOI'] or x['source_id']
    dc=lambda xs,k:dict(C.Counter(x[k] for x in xs))
    exp=[x for x in target if x['source_type'].startswith('experimental_')]
    exptrain=[x for x in train if x['source_type'].startswith('experimental_')]
    inv_by=C.defaultdict(list)
    for x in rows:
        if x['duplicate_group']:inv_by[x['duplicate_group']].append(x)
    recovered=[x for x in train if any(j['legacy_hold_reassessment']=='RECOVERED_TRAIN_CANDIDATE' for j in inv_by[x['duplicate_group']])]
    extra=[]
    for row in qaref:
        mid=row['material_id'];s,sg=sel[mid];assert splits[mid]=='train'
        x=family(s,row['family'])
        matches=[r['duplicate_group'] for r in rows if r['duplicate_group'] and mid in r['gen4_equivalent_ids'].split(';')]
        extra.append(dict(row,topic_family=x,verified_pretraining_split='train',
                          crosswalk_candidate_groups=';'.join(sorted(set(matches))),reference_only='YES',
                          disposition='Existing train reference, not an added independent PIEZO record or eval candidate.'))
    output_checks=dict(
        source_rows=len(rows),historical_pass_rows=sum(x['legacy_quality']=='PASS_STRUCTURAL_SCREEN' for x in rows),
        historical_eligible_groups=len({x['group_id'] for x in rows if x['audit_version']=='v0.3' and x['legacy_quality']=='PASS_STRUCTURAL_SCREEN' and not yes(x['generated'])}),
        old_v03_hold_rows=dc([x for x in rows if x['audit_version']=='v0.3' and 'HOLD' in x['legacy_hold_reason']],'legacy_hold_reason'),
        by_source_rows=dc(rows,'source_type'),catalogue_groups=len(reps),catalogue_group_by_relevance=dc(reps,'domain_relevance'),
        experimental_group_any_source_in_target=sum(any(j['source_type'].startswith('experimental_') for j in inv_by[x['duplicate_group']]) for x in target),
        target_groups=len(target),target_physical_BO6_groups=sum(x['verified_BO6_topology'] for x in target),
        target_experimental_groups_preferred=len(exp),target_groups_by_type=dc(target,'source_type'),
        catalogue_groups_by_source=dc(reps,'source_type'),
        target_groups_by_admission=dc(target,'gen4_3_admission'),
        train_candidate_groups=len(train),train_candidate_experimental_groups=len(exptrain),
        train_candidate_source_studies=len({study(x) for x in train}),train_candidate_split_blocks=len({x['lineage_group'] for x in train}),
        train_candidate_systems=dc(train,'crystal_system'),train_candidate_family=dc(train,'material_family'),
        target_experimental_family=dc(exp,'material_family'),train_candidate_experimental_family=dc(exptrain,'material_family'),
        recovered_legacy_hold_groups=len(recovered),recovered_legacy_hold_rows=sum(x['legacy_hold_reassessment']=='RECOVERED_TRAIN_CANDIDATE' for x in rows),
        recovered_legacy_hold_family=dc(recovered,'material_family'),
        pretrain_audit_scope='exact composition archive screening for Core/Related plus explicit identity and prior witnesses; no certification of unseen',
        train_candidate_pretraining_relationship=dc(train,'pretraining_group_assessment'),
        train_candidate_old_eval_relationship=dc(train,'old_valtest_relationship'),
        old_eval_witnesses_for_admitted_records=sum(x['structure_id'] in {r['structure_id'] for r in rows if r['gen4_3_admission']=='TRAIN_CANDIDATE_LOCAL'} for x in old_edges),
        archive_comparator_structures=len(sel),cross_version_strict_edges=len(edges),matcher_warnings=len(errors),
        frozen_A4_verified=len(guard),frozen_split_files_verified=len(hashes),existing_gen4_references=len(extra),
        formal_train_val_test_assignments=0,training=False,scoring=False,data_generation=False)
    assert all(r['standalone_eval_excluded']=='YES' for r in rows)
    assert all(not x['protected_eval_exact_composition'] and x['license_status'] in ('COD_CC0','IUCr_RESEARCH_ONLY_ATTRIBUTE') for x in train)
    assert len({r['structure_id'] for r in rows})==len(m)
    # Preserve the incumbent source table byte-for-byte before replacing the authoritative view.
    if args.apply:
        if not (R/'legacy_manifest_before_gen43.csv').is_file():
            put(R/'legacy_manifest_before_gen43.csv',(D/'manifest.csv').read_bytes())
        wr(D/'manifest.csv',rows)
        for fam in sorted({r['family'] for r in rows}):
            name=fam or 'Unclassified'
            assert re.fullmatch(r'[A-Za-z0-9_-]+',name)
            sub=D/'families'/name/'manifest.csv'
            wr(sub,[r for r in rows if r['family']==fam])
            assert [x['structure_id'] for x in read(sub)]==[x['structure_id'] for x in rows if x['family']==fam]
        assert len(read(D/'manifest.csv'))==len(rows)
    else:
        wr(R/'candidate_manifest_review.csv',rows)
    wr(R/'independent_geometry_groups.csv',reps)
    wr(R/'train_candidate_groups.csv',train)
    wr(R/'legacy_hold_reassessment.csv',[x for x in rows if 'HOLD' in x['legacy_hold_reason']])
    wr(R/'cross_version_geometry_edges.csv',edges)
    wr(R/'legacy_eval_structure_witnesses.csv',old_edges)
    wr(R/'matcher_warnings.csv',errors)
    wr(R/'existing_gen4_reference_crosswalk.csv',extra)
    for nm,key in [('coverage_family_crystal_system','crystal_system'),('coverage_family_space_group','space_group'),('coverage_family_source','source_type')]:
        pairs=sorted({(x['material_family'],str(x[key])) for x in target})
        if key=='crystal_system':
            pairs=[(fam,cs) for fam in sorted({x['material_family'] for x in target}) for cs in SYS]
        wr(R/(nm+'.csv'),[dict(family=f,value=v,geometry_groups=sum((x['material_family'],str(x[key]))==(f,v) for x in target),
                 experimental_groups=sum((x['material_family'],str(x[key]))==(f,v) for x in exp),
                 train_candidates=sum((x['material_family'],str(x[key]))==(f,v) for x in train)) for f,v in pairs])
    for nm,t,keys in [('legacy_hold_outcome_matrix',rows,['legacy_hold_reason','legacy_hold_reassessment']),
                       ('pretrain_usage_matrix',reps,['pretraining_group_assessment','gen4_3_admission']),
                       ('target_source_admission_matrix',target,['source_type','gen4_3_admission'])]:
        wr(R/(nm+'.csv'),[dict(zip(keys,k),count=n) for k,n in sorted(C.Counter(tuple(x[i] for i in keys) for x in t).items())])
    gaps=[]
    for f in ['BaTiO3','PbTiO3','PZT','PNN-PZT','PLZT','PbZrO3','KNbO3','NaNbO3','KNN','BNT','BNT-BT','BiFeO3']:
        ex=sorted({x['crystal_system'] for x in exp if x['material_family']==f}); tc=sorted({x['crystal_system'] for x in train if x['material_family']==f})
        priorities={'PZT':'room-temperature independent composition/occupancy and measured R/O/monoclinic phases; no A4-derived material',
                    'PNN-PZT':'primary experimental CIF or full coordinates with occupancy and batch-free provenance',
                    'PLZT':'experimental occupancy and vacancy model, phase-specific primary CIF',
                    'KNN':'resolve deposited/claimed trigonal discrepancy; validate rendering mixed and split sites',
                    'BNT':'validate split-site rendering and preserve disorder rather than invent ordered structure',
                    'BNT-BT':'independent phase-specific R/T occupancy evidence beyond nominal proxies',
                    'BaTiO3':'separate study-level R/O/T/C anchors and verify publisher data rights for one temperature series'}
        gaps.append(dict(family=f,experimental_systems=';'.join(ex),train_candidate_systems=';'.join(tc),
                         followup=priorities.get(f,'source-verified independent experimental anchors for needed phases') if not tc or f in priorities else 'retain audited anchors; no automatic download'))
    wr(R/'targeted_gaps.csv',gaps)
    jout(R/'summary.json',output_checks)
    jout(R/'integrity_receipt.json',dict(frozen_A4=guard,gen4_frozen_structure_sources=hashes,
         input_legacy_catalogue_sha256=sha(R/'legacy_manifest_before_gen43.csv') if args.apply else sha(D/'manifest.csv'),
         input_candidate_v03_sha256=sha(V/'candidate_inventory_enriched.csv'),
         input_geometry_v03_sha256=sha(V/'audited_structures.jsonl.gz'),
         input_v04_sha256=sha(V4/'records/structure_intake.csv'),protocol_sha256=sha(RULE),executed_apply=args.apply))
    if args.apply:
        put(D/'README.md',('''# PIEZO-Synthetic — catalogue authority
The root manifest.csv is authoritative; family manifests are derived views. Source assets, historical columns and old audit files are retained. gen4_3_audit holds the baseline snapshot, full audit, group and use matrices, HOLD decisions, coverage gaps and the integrity receipt. The old candidate records and references were not copied into a second structure database. No splits frozen. See tracked docs/GEN4_3_DATA_PROTOCOL.md.
''').encode())
    assert all(sha(Path(f))==h for f,h in guard.items())
    print(json.dumps(output_checks,ensure_ascii=False,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--apply',action='store_true',help='Update the existing local authority without modifying historical inputs.')
    ap.add_argument('--frozen-eval-dir',default=os.environ.get('AI4SCIENCE_FROZEN_EVAL_DIR'),help='Local-only directory to hash for the frozen-evaluation preservation check; can also be set with AI4SCIENCE_FROZEN_EVAL_DIR.')
    output(ap.parse_args())
