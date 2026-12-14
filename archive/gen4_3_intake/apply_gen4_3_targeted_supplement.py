#!/usr/bin/env python3
"""Apply the bounded public-COD intake after source, archive and occupation checks."""
import csv,json,hashlib,os,shutil,collections as C,argparse
from pathlib import Path

D=Path('_local/PIEZO-Synthetic')
O=D/'gen4_3_audit/targeted_supplement_20261213'
M=D/'manifest.csv'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rd(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def wr(p,rows,fields=None):
    fields=fields or list(rows[0])
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def dump(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main(apply):
    receipt=js(O/'stage_receipt.json')
    baseline=rd(M)
    assert sha(M)==receipt['baseline_manifest_sha256'] and len(baseline)==1891
    assert not receipt['matcher_gaps']
    for p,h in receipt['archive_hashes'].items():assert sha(p)==h,p
    current=rd(O/'staged_manifest_rows.csv')
    assert len(current)==10 and len({r['record_id'] for r in current})==10
    screen={r['id']:r for r in js(O/'structure_screen.json')}
    occ=js(O/'occupancy_qa.json')
    assert occ['baseline_sha256']==sha(O/'staged_manifest_rows.csv')
    assert occ['worker_exit']==0
    qa={r['structure_id']:r for r in occ['results']}
    historical_ids={r['record_id'] for r in baseline}
    assert not historical_ids.intersection(r['record_id'] for r in current)
    changes=[]
    for r in current:
        assert sha(r['source_path'])==r['source_sha256']
        q=screen[r['source_id'][3:]]
        assert q['source_sha256']==r['source_sha256']
        if r['gen4_3_admission']=='HOLD_OCCUPANCY_RENDERER_QA':
            a=qa[r['record_id']]
            assert a['payload_sha256']==r['payload_sha256'] and a['source_sha256']==r['source_sha256']
            if a['geometry_and_occupancy_ready']:
                r.update(gen4_3_admission='TRAIN_CANDIDATE_LOCAL',admission='TRAIN_CANDIDATE_LOCAL',gen4_3_training_candidate_type='EXPERIMENTAL_AVERAGE_BRAGG',occupancy_renderer_qa='PASS_GSAS_ATOM_OCCUPANCY_AND_NOMINAL_FSQ',known_structure_validation_eligibility='CONDITIONAL_INDEPENDENT_VIEWS',split_eligibility='TRAIN_OR_KNOWN_STRUCTURE_DEV_CANDIDATE__NO_FORMAL_ASSIGNMENT',admission_reason=r['admission_reason']+' Exact source coordinates and occupancies retained; small nominal GSAS reflection QA passed; average Bragg only.')
        if r['gen4_3_admission']=='TRAIN_CANDIDATE_LOCAL':
            assert q['structural_pass'] and q['chemistry_match']
            if int(r['disordered_sites']):assert r['record_id'] in qa and qa[r['record_id']]['geometry_and_occupancy_ready']
            assert not any(x['duplicate_group']==r['duplicate_group'] and x['gen4_3_admission']=='TRAIN_CANDIDATE_LOCAL' for x in baseline)
            for x in baseline:
                if x['duplicate_group']==r['duplicate_group']:
                    changes.append(dict(record_id=x['record_id'],field='group_representative',before=x['group_representative'],after=r['record_id'],reason='New independent experimental record is admitted representative of existing geometry group; prior row status retained.'))
                    x['group_representative']=r['record_id']
    new=baseline+current
    def eligible_reps(rr):
        eligible=[r for r in rr if r['gen4_3_admission']=='TRAIN_CANDIDATE_LOCAL']
        reps=[r for r in eligible if r['record_id']==r['group_representative']]
        assert len(reps)==len({r['duplicate_group'] for r in eligible})==len({r['duplicate_group'] for r in reps})
        return reps
    def counts(rr):
        eligible=eligible_reps(rr)
        group=lambda a:len({r['duplicate_group'] for r in a if r['duplicate_group'] and r['generated'].lower()!='true'})
        return dict(candidate_records=len(rr),non_generated_geometry_groups=group(rr),target_geometry_groups=group([r for r in rr if r['domain_relevance'] in ('Core','Related')]),train_candidate_groups=len(eligible),experimental_candidate_groups=sum(r['source_type'].startswith('experimental_') for r in eligible),computed_candidate_groups=sum(r['source_type']=='computed' for r in eligible),systems=dict(C.Counter(r['crystal_system'] for r in eligible)),families=dict(C.Counter(r['material_family'] for r in eligible)))
    before=counts(baseline);after=counts(new)
    print('BEFORE',before);print('AFTER',after)
    train=eligible_reps(new)
    byf=C.defaultdict(list)
    for r in train:byf[r['material_family']].append(r)
    family=[]
    for f in sorted(set(byf)|{'PNN-PZT','PLZT','BNT-BT'}):
        pr=byf[f];family.append(dict(material_family=f,train_candidate_groups=len(pr),experimental_groups=sum(r['source_type'].startswith('experimental_') for r in pr),computed_groups=sum(r['source_type']=='computed' for r in pr),crystal_systems=';'.join(sorted({r['crystal_system'] for r in pr}))))
    def cross(column):
        vals=C.Counter((r['material_family'],r[column]) for r in train)
        return [dict(material_family=f,**{column:x},candidate_groups=v) for (f,x),v in sorted(vals.items())]
    if apply:
        assert sha(M)==receipt['baseline_manifest_sha256']
        backup=O/'manifest_before_targeted.csv'
        assert not backup.exists()
        shutil.copy2(M,backup)
        assert sha(backup)==receipt['baseline_manifest_sha256']
        wr(O/'intake_admission.csv',current)
        if changes:wr(O/'representative_pointer_changes.csv',changes)
        wr(O/'family_summary.csv',family)
        wr(O/'coverage_family_crystal_system.csv',cross('crystal_system'))
        wr(O/'coverage_family_space_group.csv',cross('space_group'))
        wr(O/'coverage_family_source.csv',cross('source_type'))
        wr(O/'train_candidate_groups.csv',train)
        wr(M,new,list(new[0]))
        reread=rd(M)
        assert len(reread)==len(new) and counts(reread)==after
        old=rd(backup);assert len(old)==1891
        diff={(a['record_id'],k) for a,b in zip(old,reread) for k in a if a[k]!=b[k]}
        assert diff=={(x['record_id'],x['field']) for x in changes}
        dump(O/'integration_receipt.json',dict(before=before,after=after,added_records=len(current),admitted_new_groups=sum(r['gen4_3_admission']=='TRAIN_CANDIDATE_LOCAL' for r in current),intake_statuses=dict(C.Counter(r['gen4_3_admission'] for r in current)),manifest_before_sha256=sha(backup),manifest_after_sha256=sha(M),old_row_pointer_changes=changes,archive_hashes_verified=len(receipt['archive_hashes']),formal_splits_assigned=False,formal_training=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');main(p.parse_args().apply)
