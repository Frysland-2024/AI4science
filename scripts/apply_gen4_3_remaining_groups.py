#!/usr/bin/env python3
"""Apply evidence-backed candidate eligibility only; retain complete history and frozen tests."""
import argparse
import collections as C
import shutil
from audit_gen4_3_remaining_groups import D,O,M,sha,read,js,dump
from apply_gen4_3_targeted_supplement import wr

BASE='003a3302ccfe9c899e197c92736d7fe494374a3d596a55a30adb3341d6588106'
def main(apply):
    assert sha(M)==BASE
    rows=read(M)
    previous=[dict(r) for r in rows]
    physical=js(O/'physical_review.json')
    assert physical['baseline_sha256']==BASE and len(physical['results'])==46
    occ=js(O/'occupancy_qa.json')
    assert occ['worker_exit']==0 and occ['baseline_sha256']==sha(O/'occupancy_stage.csv')
    qa={x['structure_id']:x for x in occ['results']}
    evidence={x['record_id']:x for x in physical['results']}
    guard=js(D/'gen4_3_audit/integrity_receipt.json')
    guard={**guard['frozen_A4'],**guard['gen4_frozen_structure_sources']}
    assert all(sha(p)==h for p,h in guard.items())
    changes=[]
    for r in rows:
        k=r['record_id']
        if k not in evidence:continue
        q=evidence[k];old=dict(r)
        assert q['review_ok'] and sha(r['source_path'])==q['actual_source_sha256']
        assert r['record_id']==r['group_representative'] and r['protected_PZT93_7_exact_composition']=='False'
        good=q['finite'] and q['composition_match'] and q['sg_normal_stable']
        yes=False;reason='';typ='';license=r['license_status'];rights=r['source_rights_evidence']
        if r['source']=='Smidt':
            license='FIGSHARE_V4_DATACITE_CC_BY_4_0_LOCAL_ATTRIBUTION'
            rights='DataCite exact version DOI 10.6084/m9.figshare.6025634.v4 CC BY 4.0; exact Figshare deposited file size and MD5 matched; source article DOI 10.1038/s41597-020-0407-9; local attribution only, retain source provenance.'
            if k=='Smidt:307:polar':
                reason='NaIO3 iodate not established as perovskite or directly relevant; reserve pending physical relevance evidence.'
            else:
                yes=bool(good and q['source_payload_match'] and q['ordered'] and q['min_dist_A']>=1.3 and q['reported']==int(r['space_group']) and r['verified_BO6_topology']=='True')
                reason='Exact original MP endpoint verified against deposited payload, composition, reported symmetry and geometry. Prior workflow status '+q['workflow']+'; not evidence of converged ferroelectric switching or experimental phase stability.'
                typ='COMPUTED_LOCAL_WITH_ATTRIBUTION'
                if not yes:reason='Original endpoint quality or identity not certified; '+reason
        elif r['source']=='Matminer':
            if k in ('Matminer:507','Matminer:548','Matminer:549','Matminer:680'):
                reason='Nitrate/carbonate chemistry not established as target perovskite; short covalent bonds are not automatically collisions. Reserve pending relevance.'
            elif k=='Matminer:128':
                reason='Geometry payload matches and computed symmetry stable, but source license/identity crosswalk not independently established for this endpoint.'
            else:
                reason='Exact audited geometry matches but crystal system is tolerance-sensitive: '+str(q['spacegroups'])+' at 0.0001/0.001/0.01; no forced symmetrization.'
        else:
            a=qa.get(k,{})
            if r['source_type']=='experimental_author_cif':
                assert r['DOI'].startswith('10.1107/')
                license='IUCr_RESEARCH_ONLY_ATTRIBUTE'
                rights='IUCr copyright policy permits bona fide scientific reuse of CIF scientific data with attribution; https://journals.iucr.org/services/copyrightpolicy.html; original article DOI '+r['DOI']+'; local research only.'
            yes=bool(good and q['site_count_match'] and q['split_model_valid'] and q['corner_topology'] and a.get('parse_status')=='PASS' and a.get('renderer_status')=='PASS' and a.get('payload_sha256')==r['payload_sha256'] and a.get('source_sha256')==r['source_sha256'] and license in ('COD_CC0','IUCr_RESEARCH_ONLY_ATTRIBUTE'))
            reason='Independent published source coordinates and occupancies unchanged; symmetry and BO6 check passed; nominal GSAS-II reflection QA passed. Average Bragg only, production renderer equivalence required before training.'
            typ='EXPERIMENTAL_AVERAGE_BRAGG'
            if q['split_clusters']:
                reason+=' Close alternatives are mutually exclusive same-role partial sites with total occupancy <=1; physical grouping used for audit only.'
            if k=='v0.1:10':
                reason+=' Published R3c vs deposited R3m conflict: both trigonal; seven-system training only; not space-group supervision.'
            if k=='v0.4:nb5132_II':reason+=' Article identifies 295 K Amm2 phase II.'
            if k=='v0.4:kd5056_PZT0.05-513K_phase1':
                reason+=' Published cubic component of coexistence at 513 K; simulate isolated component only; not a single-phase real truth label.'
            if k=='v0.4:jo5013_NaKBiTiNbO-Amm2':
                yes=False;reason='Source material identity and condition unresolved; retain separate pressure/source-context review.'
            if k=='targetCOD:2102945':
                yes=False;reason='Published nominal and deposited composition disagreement unresolved; no altered source CIF.'
            if not yes and k not in ('v0.4:jo5013_NaKBiTiNbO-Amm2','targetCOD:2102945'):reason='Failed a specific source/geometry/render gate; '+reason
        r.update(license_status=license,source_rights_evidence=rights,gen4_3_protocol_version='v2-reassessment-46',gen4_3_v2_reassessment='REASSESSED_46_20261213',admission_reason=reason)
        if yes:
            r.update(gen4_3_admission='TRAIN_CANDIDATE_LOCAL',gen4_3_training_candidate_type=typ,quality_status='PASS_REASSESSMENT_SEVEN_SYSTEM',verified_BO6_topology='True',split_eligibility='TRAIN_OR_KNOWN_STRUCTURE_DEV_CANDIDATE__NO_FORMAL_ASSIGNMENT',known_structure_validation_eligibility='CONDITIONAL_ELIGIBLE_FRESH_INDEPENDENT_PERTURBATIONS_NO_SHARED_VIEWS',direct_real_test_risk='NO_DIRECT_TEST_DERIVATION_DETECTED_IN_INDEPENDENT_PUBLIC_SOURCE__RECHECK_BEFORE_FREEZE',standalone_eval_excluded='YES')
            if typ.startswith('EXPERIMENTAL'):r['occupancy_renderer_qa']='PASS_GSAS_ORIGINAL_SITES_NOMINAL_FSQ_REASSESSMENT'
            else:r['computed_payload_qa']='PASS_EXACT_DEPOSITED_ORIGINAL_ENDPOINT'
        changes.append(dict(record_id=k,duplicate_group=r['duplicate_group'],family=r['material_family'],composition=r['composition'],source_type=r['source_type'],old_admission=old['gen4_3_admission'],old_reason=old['admission_reason'],old_license=old['license_status'],new_admission=r['gen4_3_admission'],new_reason=reason,new_license=license,source_sha256=q['actual_source_sha256'],spacegroups=str(q['spacegroups']),source_id=r['source_id'],DOI=r['DOI'],legacy_hold_reason=r['legacy_hold_reason']))
    assert len(changes)==46
    reps=[r for r in rows if r['record_id']==r['group_representative'] and r['duplicate_group'] and r['generated'].lower()!='true']
    target=[r for r in reps if r['domain_relevance'] in ('Core','Related')]
    train=[r for r in reps if r['gen4_3_admission']=='TRAIN_CANDIDATE_LOCAL']
    assert len(reps)==1618 and len(target)==98 and len({r['duplicate_group'] for r in train})==len(train)
    assert len({r['duplicate_group'] for r in rows if r['gen4_3_admission']=='TRAIN_CANDIDATE_LOCAL'})==len(train)
    recovered=[c for c in changes if c['new_admission']=='TRAIN_CANDIDATE_LOCAL']
    exp=lambda r:r['source_type'].startswith('experimental_')
    print('RECOVERED',len(recovered),C.Counter(c['source_type'] for c in recovered))
    print('TRAIN',len(train),sum(exp(r) for r in train),sum(r['source_type']=='computed' for r in train))
    print('HOLD',[(c['record_id'],c['new_reason']) for c in changes if c['new_admission']!='TRAIN_CANDIDATE_LOCAL'])
    if not apply:return
    assert sha(M)==BASE and not (O/'manifest_before_reassessment.csv').exists()
    shutil.copy2(M,O/'manifest_before_reassessment.csv')
    wr(O/'reassessment_ledger.csv',changes)
    wr(O/'independent_geometry_groups.csv',reps)
    wr(O/'target_group_decisions.csv',target)
    wr(O/'train_candidate_groups.csv',train)
    fams=sorted({r['material_family'] for r in target}|{'PNN-PZT','PLZT','BNT-BT'})
    systems=['triclinic','monoclinic','orthorhombic','tetragonal','trigonal','hexagonal','cubic']
    for name,k in [('crystal_system','crystal_system'),('space_group','space_group'),('source','source_type')]:
        pairs=[(f,s) for f in fams for s in systems] if k=='crystal_system' else sorted({(r['material_family'],r[k]) for r in target})
        wr(O/('coverage_family_'+name+'.csv'),[dict(family=f,value=s,geometry_groups=sum(r['material_family']==f and r[k]==s for r in target),experimental_groups=sum(r['material_family']==f and r[k]==s and exp(r) for r in target),candidate_groups=sum(r['material_family']==f and r[k]==s for r in train)) for f,s in pairs])
    wr(O/'family_summary.csv',[dict(family=f,total=sum(r['material_family']==f for r in target),experimental=sum(r['material_family']==f and exp(r) for r in target),train_exp=sum(r['material_family']==f and exp(r) for r in train),train_computed=sum(r['material_family']==f and not exp(r) for r in train)) for f in fams])
    for name,keys,rr in [('pretraining_usage_matrix',['pretraining_group_assessment','known_structure_validation_eligibility','unseen_structure_validation_eligibility'],target),('source_admission_matrix',['source_type','gen4_3_admission'],target),('legacy_hold_outcome_matrix',['legacy_hold_reason','gen4_3_admission_v1','gen4_3_admission'],rows)]:
        wr(O/(name+'.csv'),[dict(zip(keys,k),count=n) for k,n in sorted(C.Counter(tuple(r[j] for j in keys) for r in rr).items())])
    wr(M,rows,list(rows[0]))
    assert read(M)==rows
    assert all(a==b for a,b in zip(previous,rows) if a['record_id'] not in evidence)
    for a,b in zip(previous,rows):
        assert all(a[k]==b[k] for k in ['legacy_hold_reason','gen4_3_admission_v1','group_representative','duplicate_group','source_path','payload_sha256','admission'])
    for f in sorted({r['family'] for r in rows}):
        z=D/'families'/f/'manifest.csv'; rr=[r for r in rows if r['family']==f];wr(z,rr);assert read(z)==rr
    assert all(sha(p)==h for p,h in guard.items())
    summary=dict(candidate_records=len(rows),independent_groups=len(reps),target_groups=len(target),prior_train_groups=52,recovered_groups=len(recovered),train_groups=len(train),train_experimental=sum(exp(r) for r in train),train_computed=sum(r['source_type']=='computed' for r in train),remaining_hold=98-len(train),recovered_source=dict(C.Counter(c['source_type'] for c in recovered)),crystal_systems=dict(C.Counter(r['crystal_system'] for r in train)),family_views_verified=len({r['family'] for r in rows}),frozen_files_verified=len(guard),manifest_before_sha256=BASE,manifest_after_sha256=sha(M),formal_splits=False,training=False,final_test_scoring=False)
    dump(O/'summary.json',summary)
    (D/'README.md').write_text('# PIEZO-Synthetic catalogue authority\nRoot manifest.csv and family views: v2, targeted intake, then 46-group reassessment 20261213. Current admission/coverage: gen4_3_audit/reassessment_46_20261213. Earlier audit receipts unchanged. Candidate eligibility only; no formal split or training.\n',encoding='utf8')
    print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');main(p.parse_args().apply)
