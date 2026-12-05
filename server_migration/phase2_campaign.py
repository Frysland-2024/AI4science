"""Current read-only 380-only plan; legacy campaign internals are regression references.

No provider API, no Stage0 fabrication, no score-driven decisions.
Use --plan for the current budget; formal execution is locked pending the paired backend.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

import phase2_delivery as delivery
import one_click_v11 as runner
from cloud_budget import CloudBudget, LocalTimeBudget, load_local_time_approval

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'server_runs/v11_a0_js_optuna'
STAGES = ['hpo_confirmation', 'final', 'synthetic_test', 'rruff', 'export']


def verify_campaign(path):
    path = Path(path).resolve()
    row = delivery.read(path)
    if (row.get('schema') != 'v11-phase2-campaign-v1' or row.get('approved') is not True
            or not isinstance(row.get('approved_by'), str) or not row['approved_by'].strip()
            or not row.get('date') or row.get('stages') != STAGES):
        raise RuntimeError('A single explicit owner-approved campaign is required')
    files = {}
    target = row.get('execution_target','cloud')
    if target not in ('local','cloud'):
        raise RuntimeError('Unknown campaign execution target')
    required = ['stage0', 'source_snapshot', 'manifest', 'inputs', 'provenance', 'labels']
    if target == 'local':
        load_local_time_approval(path)
        if 'budget' in row.get('files', {}):
            raise RuntimeError('Local campaign does not use a cloud rental budget')
    else:
        required.insert(0,'budget')
    if 'source_review' in row.get('files', {}): required.append('source_review')
    for key in required:
        entry = row.get('files', {}).get(key, {})
        file = (path.parent / entry.get('path', '')).resolve()
        if not file.is_file() or delivery.sha256(file) != entry.get('sha256'):
            raise RuntimeError('Campaign file missing or changed: ' + key)
        files[key] = file
    return row, files


def write_derived(path, row, campaign_path, campaign):
    value = {**row, 'authorization_source': 'derived_from_single_owner_campaign',
             'campaign_sha256': delivery.sha256(campaign_path),
             'approved_by': campaign['approved_by'], 'owner': campaign['approved_by'],
             'date': campaign['date']}
    if path.exists():
        if delivery.read(path) != value:
            raise RuntimeError('Existing derived receipt differs: ' + str(path))
    else:
        runner.write_json(path, value)
    return path


def validate_rruff_review(files):
    """A single campaign may accept reviewed limits; no invented owner sign-off."""
    for key, gate in [('provenance','measurement_provenance'),('labels','label_exceptions')]:
        row=delivery.read(files[key])
        if row.get('gate')!=gate or not row.get('date') or not row.get('disposition'):
            raise RuntimeError('Missing real RRUFF evidence disposition: '+gate)
        if row.get('status')=='APPROVED' and row.get('owner'):
            continue  # legacy explicit approval
        if row.get('status')!='REVIEWED_WITH_LIMITATIONS' or 'source_review' not in files:
            raise RuntimeError('Missing reviewed source evidence: '+gate)
        report=delivery.read(files['source_review'])
        aliases=report.get('independent_alias_dictionary_check',{})
        if (row.get('source_review_sha256')!=delivery.sha256(files['source_review'])
            or row.get('manifest_sha256')!=delivery.sha256(files['manifest'])
            or row.get('inputs_sha256')!=delivery.sha256(files['inputs'])
            or report.get('status')!='SOURCE_REPLAY_PASS' or report.get('n')!=1011
            or report.get('spectral_mismatches')!=[] or report.get('model_inference') is not False
            or aliases.get('n_rows')!=134 or aliases.get('n_distinct_symbols')!=24
            or report.get('radiation_counts')!={'unspecified_source_assumed_Cu_from_DIF':1011}
            or report.get('cell_flags')!=34):
            raise RuntimeError('RRUFF source replay evidence not complete or changed')
    return True


def _run_historical_campaign(campaign_path, output):
    campaign_path = Path(campaign_path).resolve()
    campaign, f = verify_campaign(campaign_path)
    campaign_sha = delivery.sha256(campaign_path)
    delivery.evaluation_source_identity(f['source_snapshot'])
    local = campaign.get('execution_target','cloud') == 'local'
    opposite = 'cloud_budget_ledger.json' if local else 'local_time_ledger.json'
    if (STUDY/opposite).exists():
        raise RuntimeError('Existing study uses another execution target; reviewed migration required')
    config = None if local else delivery.read(f['budget'])
    if not local and config['gpu_count'] != 1:
        raise RuntimeError('This serial campaign requires a single-GPU instance')
    approved_hours = load_local_time_approval(campaign_path) if local else config['max_gpu_hours']
    def open_budget():
        return (LocalTimeBudget(STUDY/'local_time_ledger.json', approved_hours) if local
                else CloudBudget(STUDY/'cloud_budget_ledger.json', config))
    # Do not let user-configurable training overrides silently alter frozen science.
    budget = open_budget()
    def guard(stage, *, refresh=True):
        nonlocal budget
        if refresh:
            if delivery.sha256(campaign_path) != campaign_sha:
                raise RuntimeError('Campaign authorization changed during execution')
            verify_campaign(campaign_path)
            budget = open_budget()
        if budget.check(stage):
            budget.request_stop(stage)
            raise RuntimeError('Campaign time cap reached; local process paused' if local else 'Campaign budget reached; process stopped, billing not confirmed stopped')
    guard('campaign_preflight')
    # Validate RRUFF provenance dispositions, not model scores. The campaign
    # cannot automatically invent missing scientific evidence or dispositions.
    validate_rruff_review(f)
    from xrd_robustness.evaluation.rruff_cu1011 import MANIFEST_SHA256, INPUTS_SHA256
    if delivery.sha256(f['manifest']) != MANIFEST_SHA256 or delivery.sha256(f['inputs']) != INPUTS_SHA256:
        raise RuntimeError('Campaign RRUFF inputs differ from frozen cohort')
    source = delivery.read(f['stage0'])
    stage0_sha = delivery.sha256(f['stage0'])
    budget_fields = ({'execution_target':'local','approved_gpu_hours':approved_hours} if local else
                     {'cloud_budget_config_sha256':delivery.sha256(f['budget'])})
    plan = subprocess.run([sys.executable, str(ROOT/'server_migration/one_click_v11.py'), '--mode', 'plan',
                           '--max-gpu-hours', str(approved_hours)], check=True, capture_output=True, text=True)
    events = [json.loads(line) for line in plan.stdout.splitlines() if line.startswith('{')]
    science = next(e['contract'] for e in events if e.get('event') == 'PLAN_ONLY')
    runner.verify_target_stage0_receipt(f['stage0'], science)
    estimate = runner.estimate_cuifa_hpo_gpu_hours(source['train_parents_per_second'],
        source['validation_profile_parents_per_second'], 8)
    # Include three final seeds, not merely HPO, in the pre-spend estimate.
    train_rate = source['train_parents_per_second']
    val_rate = source['validation_profile_parents_per_second']
    total_estimate = estimate + 1.3*(3*100*108478/train_rate + 30*6*23245/val_rate)/3600
    if local:
        remaining = approved_hours-budget.snapshot['elapsed_wall_hours']
    else:
        fraction = 1-config['safety_margin_fraction']
        remaining = min((approved_hours*fraction-budget.snapshot['gpu_hours']),
                        (config['max_amount']*fraction-budget.snapshot['amount'])/config['hourly_rate'])
    if not (STUDY/'contract.json').exists() and remaining < total_estimate:
        raise RuntimeError(f'Budget below measured core estimate: {remaining:.2f} vs {total_estimate:.2f} hours, excluding scoring/transfer')
    receipt_dir = STUDY / 'campaign_receipts'
    receipt_dir.mkdir(parents=True, exist_ok=True)
    # Store the exact single authorization and linked evidence in the study.
    auth_copy = receipt_dir/'owner_campaign.json'
    raw = campaign_path.read_bytes()
    if auth_copy.exists() and auth_copy.read_bytes() != raw:
        raise RuntimeError('Existing campaign approval differs; do not silently change scope')
    if not auth_copy.exists():
        auth_copy.write_bytes(raw)
    def derive(name, row):
        return write_derived(receipt_dir/(name+'.json'), row, campaign_path, campaign)
    def train(mode, approval):
        guard(mode)
        argv = [sys.executable, str(ROOT/'server_migration/one_click_v11.py'), '--mode', mode,
                '--stage0-receipt', str(f['stage0']),
                '--max-gpu-hours', str(approved_hours),
                '--hpo-approval' if mode=='run' else '--final-approval', str(approval)]
        if local:
            argv += ['--execution-target','local']
        else:
            argv += ['--cloud-budget-config',str(f['budget'])]
        subprocess.run(argv, check=True)
    hpo = derive('hpo', {'schema':'ai4science-v11-hpo-approval-v1',
        'decision':'APPROVE_CUIFA_V11_HPO' if source['schema']=='ai4science-cuifa-stage0-v1' else 'APPROVE_V11_HPO',
        'stage0_receipt_sha256':stage0_sha, 'runner_sha256':source['runner_sha256'],
        **budget_fields, 'approved_gpu_hours':approved_hours})
    rec = STUDY/'final_recommendation.json'
    if not rec.exists():
        train('run', hpo)
    if not rec.exists():
        raise RuntimeError('HPO/confirmation incomplete; no downstream scoring')
    final = derive('final', {'schema':'ai4science-v11-final-approval-v1','decision':'APPROVE_V11_FINAL',
        'stage0_receipt_sha256':stage0_sha,'recommendation_sha256':delivery.sha256(rec),
        'contract_sha256':delivery.sha256(STUDY/'contract.json'),**budget_fields})
    if not (STUDY/'final_training_summary.json').exists():
        train('final', final)
    guard('freeze')
    delivery.freeze(STUDY)
    delivery.prepare_test(STUDY, f['source_snapshot'])
    freeze_sha = delivery.sha256(STUDY/'delivery/model_freeze.json')
    test_approval = derive('synthetic_test', {'stage':'synthetic_test','approved':True,
        'model_freeze_sha256':freeze_sha, 'evaluation_contract_sha256':delivery.sha256(STUDY/'delivery/test_contract.json')})
    test_score = STUDY/'delivery/test/score.json'
    if not test_score.exists():
        guard('synthetic_test')
        delivery.score_test(STUDY,test_approval,f['source_snapshot'],budget_check=lambda: guard('synthetic_test', refresh=False))
    guard('rruff_prepare')
    delivery.prepare_rruff(STUDY,f['manifest'],f['inputs'],f['source_snapshot'])
    # Owner's one approval pins the reviewed evidence and authorizes the retained
    # cohort with these explicitly documented limitations. Never mark an audit itself
    # as owner-approved before the campaign is actually authorized.
    accepted={}
    for key in ('provenance','labels'):
        review=delivery.read(f[key])
        accepted[key]=f[key] if review.get('status')=='APPROVED' else derive(
            key+'_accepted', {**review,'status':'APPROVED','reviewed_evidence_sha256':delivery.sha256(f[key])})
    rruff = derive('rruff', {'stage':'rruff','approved':True,'model_freeze_sha256':freeze_sha,
        'evaluation_contract_sha256':delivery.sha256(STUDY/'delivery/rruff_contract.json'),
        'synthetic_test_score_sha256':delivery.sha256(test_score),
        'evidence_sha256':{'measurement_provenance':delivery.sha256(accepted['provenance']),'label_exceptions':delivery.sha256(accepted['labels'])}})
    if not (STUDY/'delivery/rruff/score.json').exists():
        guard('rruff')
        with runner.exclusive_file_lock(STUDY/'.study.lock'):
            delivery.score_rruff(STUDY,f['manifest'],f['inputs'],rruff,accepted['provenance'],accepted['labels'],
                                 source_snapshot=f['source_snapshot'],budget_check=lambda: guard('rruff', refresh=False))
    guard('export')
    attachments=[f[k] for k in ('budget','stage0','provenance','labels','source_review') if k in f]
    if local:
        attachments.append(STUDY/'local_time_ledger.json')
    result = delivery.export(STUDY, output, attachments=attachments)
    budget = open_budget()
    budget.request_stop('campaign_completed')
    print(json.dumps({'delivery':result,'billing_status':budget.snapshot['billing_status']},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    from phase2_paired_plan import LEGACY_BLOCK, load_plan
    p.add_argument('--plan',action='store_true',help='read-only current 380-only paired plan')
    p.add_argument('--campaign',type=Path,help='legacy argument, blocked')
    p.add_argument('--output',type=Path,help='legacy argument, blocked')
    a=p.parse_args()
    if not a.plan or a.campaign is not None or a.output is not None:
        p.error(LEGACY_BLOCK)
    print(json.dumps(load_plan(),indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
