"""One owner-approved, budget-bounded JS campaign; derive stage receipts automatically.

No provider API, no Stage0 fabrication, no score-driven decisions.
Run on the prepared target, after real Stage0, with a single approved campaign JSON.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

import phase2_delivery as delivery
import one_click_v11 as runner
from cloud_budget import CloudBudget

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
    for key in ('budget', 'stage0', 'source_snapshot', 'manifest', 'inputs', 'provenance', 'labels'):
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


def run_campaign(campaign_path, output):
    campaign_path = Path(campaign_path).resolve()
    campaign, f = verify_campaign(campaign_path)
    campaign_sha = delivery.sha256(campaign_path)
    delivery.evaluation_source_identity(f['source_snapshot'])
    config = delivery.read(f['budget'])
    if config['gpu_count'] != 1:
        raise RuntimeError('This serial campaign requires a single-GPU instance')
    # Do not let user-configurable training overrides silently alter frozen science.
    budget = CloudBudget(STUDY / 'cloud_budget_ledger.json', config)
    def guard(stage, *, refresh=True):
        nonlocal budget
        if refresh:
            if delivery.sha256(campaign_path) != campaign_sha:
                raise RuntimeError('Campaign authorization changed during execution')
            verify_campaign(campaign_path)
            budget = CloudBudget(STUDY / 'cloud_budget_ledger.json', config)
        if budget.check(stage):
            budget.request_stop(stage)
            raise RuntimeError('Campaign budget reached; process stopped, billing not confirmed stopped')
    guard('campaign_preflight')
    # Validate RRUFF provenance dispositions, not model scores. The campaign
    # cannot automatically invent missing scientific evidence or dispositions.
    for key, gate in [('provenance', 'measurement_provenance'), ('labels', 'label_exceptions')]:
        row = delivery.read(f[key])
        if row.get('gate') != gate or row.get('status') != 'APPROVED' or not all(row.get(k) for k in ('owner','date','disposition')):
            raise RuntimeError('Missing real RRUFF evidence disposition: ' + gate)
    from xrd_robustness.evaluation.rruff_cu1011 import MANIFEST_SHA256, INPUTS_SHA256
    if delivery.sha256(f['manifest']) != MANIFEST_SHA256 or delivery.sha256(f['inputs']) != INPUTS_SHA256:
        raise RuntimeError('Campaign RRUFF inputs differ from frozen cohort')
    source = delivery.read(f['stage0'])
    approved_hours = config['max_gpu_hours']
    stage0_sha = delivery.sha256(f['stage0'])
    budget_sha = delivery.sha256(f['budget'])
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
                '--stage0-receipt', str(f['stage0']), '--cloud-budget-config', str(f['budget']),
                '--max-gpu-hours', str(approved_hours),
                '--hpo-approval' if mode=='run' else '--final-approval', str(approval)]
        subprocess.run(argv, check=True)
    hpo = derive('hpo', {'schema':'ai4science-v11-hpo-approval-v1',
        'decision':'APPROVE_CUIFA_V11_HPO' if source['schema']=='ai4science-cuifa-stage0-v1' else 'APPROVE_V11_HPO',
        'stage0_receipt_sha256':stage0_sha, 'runner_sha256':source['runner_sha256'],
        'cloud_budget_config_sha256':budget_sha, 'approved_gpu_hours':approved_hours})
    rec = STUDY/'final_recommendation.json'
    if not rec.exists():
        train('run', hpo)
    if not rec.exists():
        raise RuntimeError('HPO/confirmation incomplete; no downstream scoring')
    final = derive('final', {'schema':'ai4science-v11-final-approval-v1','decision':'APPROVE_V11_FINAL',
        'stage0_receipt_sha256':stage0_sha,'recommendation_sha256':delivery.sha256(rec),
        'contract_sha256':delivery.sha256(STUDY/'contract.json'),'cloud_budget_config_sha256':budget_sha})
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
    rruff = derive('rruff', {'stage':'rruff','approved':True,'model_freeze_sha256':freeze_sha,
        'evaluation_contract_sha256':delivery.sha256(STUDY/'delivery/rruff_contract.json'),
        'synthetic_test_score_sha256':delivery.sha256(test_score),
        'evidence_sha256':{'measurement_provenance':delivery.sha256(f['provenance']),'label_exceptions':delivery.sha256(f['labels'])}})
    if not (STUDY/'delivery/rruff/score.json').exists():
        guard('rruff')
        with runner.exclusive_file_lock(STUDY/'.study.lock'):
            delivery.score_rruff(STUDY,f['manifest'],f['inputs'],rruff,f['provenance'],f['labels'],
                                 source_snapshot=f['source_snapshot'],budget_check=lambda: guard('rruff', refresh=False))
    guard('export')
    result = delivery.export(STUDY, output, attachments=[f[k] for k in ('budget','stage0','provenance','labels')])
    budget = CloudBudget(STUDY/'cloud_budget_ledger.json',config)
    budget.request_stop('campaign_completed')
    print(json.dumps({'delivery':result,'billing_status':budget.snapshot['billing_status']},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    with runner.exclusive_file_lock(STUDY/'.campaign.lock'):
        run_campaign(a.campaign,a.output)


if __name__=='__main__':
    main()
