import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud_budget import CloudBudget


def config():
    return {"hourly_rate": 4.0, "gpu_count": 2, "max_gpu_hours": 8.0,
            "max_amount": 20.0, "safety_margin_fraction": 0.1,
            "billing_started_at": 1000.0, "initial_gpu_hours": 1.0,
            "initial_amount": 2.0, "stop_instance": "mock"}


def test_restart_accumulates_wall_time_and_detects_cost_limit(tmp_path):
    ledger = tmp_path / 'budget.json'
    b = CloudBudget(ledger, config(), now=1000.0)
    assert not b.check('hpo', now=2800.0)
    # A separate interpreter simulates a process restart and idle billing time.
    script = 'import json,sys; from cloud_budget import CloudBudget; b=CloudBudget(sys.argv[1],json.loads(sys.argv[2]),now=4600); print(json.dumps(b.snapshot))'
    result = subprocess.run([sys.executable, '-c', script, str(ledger), json.dumps(config())],
                            cwd=str(Path(__file__).resolve().parents[1]), capture_output=True, text=True, check=True)
    row = json.loads(result.stdout)
    assert row['gpu_hours'] == pytest.approx(3.0)
    assert row['amount'] == pytest.approx(6.0)
    restarted = CloudBudget(ledger, config(), now=4600.0)
    assert restarted.check('final', now=15400.0)
    assert restarted.snapshot['gpu_hours'] == pytest.approx(9.0)
    restarted.request_stop('final')
    assert restarted.snapshot['stop_request']['status'] == 'SIMULATED_ONLY'
    assert restarted.snapshot['billing_status'] == 'ASSUMED_RUNNING'


def test_safety_margin_and_changed_billing_identity_fail_closed(tmp_path):
    ledger = tmp_path / 'ledger.json'
    b = CloudBudget(ledger, config(), now=1000)
    assert b.check('confirmation', now=12160)  # 7.2 GPU hours, cap after margin
    altered = {**config(), 'hourly_rate': 1}
    with pytest.raises(ValueError, match='billing identity'):
        CloudBudget(ledger, altered, now=12160)
    with pytest.raises(ValueError, match='clock'):
        b.check('hpo', now=1000)


def test_invalid_config_fails_closed(tmp_path):
    for bad in ({**config(), 'hourly_rate': float('nan')},
                {**config(), 'safety_margin_fraction': 1.0},
                {**config(), 'stop_instance': 'real'}):
        with pytest.raises(ValueError):
            CloudBudget(tmp_path / 'budget.json', bad, now=1000)


def test_budget_pause_checkpoints_before_mock_instance_stop():
    import one_click_v11 as runner
    events = []
    class Budget:
        def check(self, stage):
            events.append(('check', stage))
            return True
        def request_stop(self, stage):
            events.append(('stop', stage))
    with pytest.raises(runner.V11BudgetPause):
        runner.pause_v11_at_safe_boundary(None, 4, 3, lambda: events.append(('checkpoint', 4)),
                                          cloud_budget=Budget(), stage='final')
    assert events == [('check', 'final'), ('checkpoint', 4), ('stop', 'final')]


def test_formal_cli_requires_cloud_budget_config():
    script = Path(__file__).resolve().parents[1] / 'one_click_v11.py'
    for stage in ('run', 'final'):
        result = subprocess.run([sys.executable, str(script), '--mode', stage], capture_output=True, text=True)
        assert result.returncode != 0
        assert '--cloud-budget-config is required' in result.stderr


def test_flush_interval_and_abrupt_process_exit_keep_billed_time(tmp_path):
    ledger = tmp_path / 'crash.json'
    cfg = {**config(), 'flush_interval_seconds': 60}
    b = CloudBudget(ledger, cfg, now=1000)
    b.check('hpo', now=1100)
    before = json.loads(ledger.read_text())
    b.check('hpo', now=1140)
    assert json.loads(ledger.read_text()) == before
    b.check('hpo', now=1160)
    assert json.loads(ledger.read_text())['last_checked_at'] == 1160
    script = ('import json,os,sys; from cloud_budget import CloudBudget; '
              'b=CloudBudget(sys.argv[1],json.loads(sys.argv[2]),now=1170); '
              'b.check("hpo",now=1180); os._exit(7)')
    result = subprocess.run([sys.executable, '-c', script, str(ledger), json.dumps(cfg)],
                            cwd=str(Path(__file__).resolve().parents[1]))
    assert result.returncode == 7
    resumed = CloudBudget(ledger, cfg, now=2800)
    assert resumed.snapshot['gpu_hours'] == pytest.approx(2.0)
    assert resumed.snapshot['amount'] == pytest.approx(4.0)



def test_budget_config_requires_exact_owner_approved_bytes(tmp_path):
    import hashlib
    from cloud_budget import load_approved_budget_config
    budget, approval = tmp_path / 'budget.json', tmp_path / 'approval.json'
    budget.write_text(json.dumps(config()), encoding='utf-8')
    approval.write_text(json.dumps({'cloud_budget_config_sha256': hashlib.sha256(budget.read_bytes()).hexdigest()}), encoding='utf-8')
    assert load_approved_budget_config(budget, approval) == config()
    budget.write_text(json.dumps({**config(), 'max_amount': 100}), encoding='utf-8')
    with pytest.raises(RuntimeError, match='owner approval'):
        load_approved_budget_config(budget, approval)
    with pytest.raises(RuntimeError, match='owner approval'):
        load_approved_budget_config(budget, None)

def test_stage_cap_cannot_be_exceeded_by_larger_total_budget(tmp_path):
    cfg = {**config(), 'max_gpu_hours': 100, 'max_amount': 1000}
    b = CloudBudget(tmp_path / 'ledger.json', cfg, now=1000)
    b.stage_gpu_hours_limit = 4
    assert not b.check('hpo', now=2000)
    assert b.check('confirmation', now=6000)
    assert b.snapshot['active_gpu_hours_limit'] == 4

def test_trial_resume_completes_pending_final_validation_without_extra_update(tmp_path,monkeypatch):
    """Use real CPU checkpoint I/O with a tiny fixture, not a scientific run."""
    import numpy as np
    import torch
    from types import SimpleNamespace
    import one_click_v11 as r
    class TorchCPU:
        def __getattr__(self,key):
            if key=="device": return lambda *a,**kw: torch.device("cpu")
            if key=="cuda": return SimpleNamespace(is_available=lambda:True,
                manual_seed_all=lambda seed:None,is_bf16_supported=lambda:False)
            return getattr(torch,key)
    class Tiny(torch.nn.Module):
        parameter_count=6000000
        def __init__(self,cfg):
            super().__init__();self.w=torch.nn.Parameter(torch.tensor([0.]))
    class Pool:
        def __init__(self,*a,**kw): self.prefetch_batches=1;self.pending={}
        def submit(self,key,*a,**kw):self.pending[key]=(np.ones((1,3),np.float32),np.ones((1,3),np.float32),np.zeros(1,np.int64))
        def get(self,key):return self.pending.pop(key)
        def close(self):pass
    class Budget:
        reached=False
        def check(self,stage):return self.reached
        def request_stop(self,stage):pass
    b=Budget();updates=[];evaluations=[]
    def update(model,opt,*a,**kw):
        with torch.no_grad():model.w.add_(1)
        updates.append(1);return 1.,.5,.5,1.
    def validate(*a,**kw):
        evaluations.append(1)
        if len(evaluations)==1:
            b.reached=True
            kw["budget_check"]()
        return {p:{"macro_f1":.5} for p in r.VALIDATION_OOD_PROFILES}
    monkeypatch.setattr(r,"V11PairPrefetchPool",Pool)
    monkeypatch.setattr(r,"paired_optimizer_step",update)
    monkeypatch.setattr(r,"validate",validate)
    monkeypatch.setattr(r,"factory",lambda *a:None)
    monkeypatch.setattr(r,"contract",lambda argv:{})
    args=SimpleNamespace(batch_size=1,microbatch_size=1,sampling_mode="epoch_shuffle",eval_every=50,
        prefetch_workers=1,prefetch_batches=1,native_threads=1,worker_peak_cache=1,validation_bf16=False,_cloud_budget=b)
    libs=(np,TorchCPU(),torch.nn.functional,None,None,None,None,Tiny,lambda **kw:kw,None,None)
    records=[SimpleNamespace(material_id="fixture",label=0)]
    params={"lambda_js":4.,"middle_stride":4,"kernel_size":9}
    call=lambda:r.trial_run("gpu_micro_smoke",params,123,50,tmp_path,records,records,{}, {},libs,args)
    with pytest.raises(r.V11BudgetPause):call()
    checkpoint=tmp_path/"trials/gpu_micro_smoke/last.pt"
    saved=torch.load(checkpoint,weights_only=False)
    assert saved["step"]==50 and saved["pending_validation"]["step"]==50 and saved["history"]==[]
    assert len(updates)==50 and len(evaluations)==1
    b.reached=False
    result=call()
    assert result["completed_steps"]==50 and result["best_step"]==50
    assert len(updates)==50 and len(evaluations)==2
    saved=torch.load(checkpoint,weights_only=False)
    assert saved["pending_validation"] is None and saved["history"][0]["step"]==50

def test_local_time_no_money_and_resume(tmp_path):
    from cloud_budget import LocalTimeBudget
    p=tmp_path/"local.json"
    b=LocalTimeBudget(p,2,now=1000)
    assert not b.check("hpo",now=4600)
    resumed=LocalTimeBudget(p,2,now=4600)
    assert resumed.check("hpo",now=8200)
    assert resumed.snapshot["elapsed_wall_hours"]==2
    assert "amount" not in resumed.snapshot
    assert resumed.snapshot["billing_status"]=="NOT_APPLICABLE_LOCAL"
    resumed.request_stop("hpo")
    assert resumed.snapshot["stop_request"]["status"]=="LOCAL_TRAINING_PAUSE_ONLY"
    with pytest.raises(ValueError): LocalTimeBudget(p,1,now=8200)
    with pytest.raises(ValueError): resumed.check("hpo",now=1000)
    renewed=LocalTimeBudget(p,3,now=8200)
    assert not renewed.check("hpo",now=8200)


def test_local_explicit_approval(tmp_path):
    from cloud_budget import load_local_time_approval
    p=tmp_path/"approval.json"
    for value in ({}, {"approved_gpu_hours":5},
                  {"execution_target":"local","approved_gpu_hours":0},
                  {"execution_target":"local","approved_gpu_hours":True},
                  {"execution_target":"local","approved_gpu_hours":3,"cloud_budget_config_sha256":"x"}):
        p.write_text(json.dumps(value))
        with pytest.raises(RuntimeError): load_local_time_approval(p)
    p.write_text(json.dumps({"execution_target":"local","approved_gpu_hours":3}))
    assert load_local_time_approval(p)==3


def test_local_formal_cli_requires_approval_not_cloud_config():
    script=Path(__file__).resolve().parents[1]/"one_click_v11.py"
    for stage in ("run","final"):
        result=subprocess.run([sys.executable,str(script),"--mode",stage,"--execution-target","local"],capture_output=True,text=True)
        assert result.returncode!=0 and "Local execution requires independent owner approval" in result.stderr
        result=subprocess.run([sys.executable,str(script),"--mode",stage,"--execution-target","local","--cloud-budget-config","x"],capture_output=True,text=True)
        assert result.returncode!=0 and "does not accept cloud rental budget" in result.stderr
