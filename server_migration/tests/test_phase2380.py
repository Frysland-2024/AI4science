import pathlib
import sys
import subprocess
import time
from hashlib import sha256
from datetime import datetime, timezone, timedelta
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import phase2380_runtime as rt
from hpo_lite_driver import run_cpu_fixture
from hpo_lite_evidence import read_ledger
from cross_process_lock import process_lock
from hpo_lite_night_budget import OffPeakBudget, permitted


def test_fixed_budget_and_durable_hpo_schedule(tmp_path):
    first=run_cpu_fixture(tmp_path,max_new_receipts=3)
    assert first["charged"]==30
    done=run_cpu_fixture(tmp_path)
    assert done["charged"]==180 and done["winner"]=="A0-anchor"
    assert done["new"]==11


def test_hpo_lock_releases_after_hard_exit_and_replays_uncommitted_candidate(tmp_path):
    root=tmp_path/"crash-recovery"
    root.mkdir()
    ready=root/"backend-ready"
    server=pathlib.Path(__file__).resolve().parents[1]
    code="""import pathlib,sys,time
from hashlib import sha256
sys.path.insert(0,sys.argv[1])
from cross_process_lock import process_lock
from hpo_lite_4x2 import next_stage
root=pathlib.Path(sys.argv[2])
with process_lock(root/"study.lock"):
    job=next_stage([])["jobs"][0]
    artifact=root/(job["candidate"]+"-"+str(job["target"])+".fixture")
    payload=repr(job).encode()
    artifact.write_bytes(payload)
    pathlib.Path(sys.argv[3]).write_text("ready",encoding="utf8")
    time.sleep(60)
"""
    proc=subprocess.Popen([sys.executable,"-c",code,str(server),str(root),str(ready)])
    try:
        deadline=time.monotonic()+10
        while not ready.exists() and proc.poll() is None and time.monotonic()<deadline:
            time.sleep(.05)
        assert ready.exists()
        proc.terminate()
        proc.wait(timeout=10)
        with process_lock(root/"study.lock",timeout=2):
            pass
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    ident=sha256(b"CPU fixture only; not V11 production evidence").hexdigest()
    done=run_cpu_fixture(root)
    rows=read_ledger(root/"ledger.json",ident)
    assert done["phase"]=="complete" and done["charged"]==180
    assert len(rows)==14
    assert len({(r["candidate"],r["target"]) for r in rows})==len(rows)
    assert len(list(root.glob("*.fixture")))==14

def test_pair_convergence_at_common_boundary():
    js={e:.70 for e in range(10,81,10)}
    erm={e:.69 for e in range(10,81,10)}
    assert rt.pair_plan(js,erm)=={"arm":None,"target":80}
    assert rt.pair_plan(js,{e:v for e,v in erm.items() if e<80})=={"arm":"erm","target":80}
    assert rt.pair_plan(js,erm|{80:.75})=={"arm":"js","target":90}
    with pytest.raises(ValueError):
        rt.pair_plan(js,{10:.6})
    with pytest.raises(ValueError):
        rt.pair_plan({20:.7},erm)


def test_heldout_only_mock_and_two_arms():
    d={"scope":"fixture","frozen":True,"reserve_decision":"none","source":"d"*64,
       "arms":{a:{"checkpoint_sha256":"a"*64,"selected_epoch":60} for a in rt.ARMS}}
    for domain in ("synthetic_test","rruff_cu1011"):
        assert rt.scoring_contract(d,domain,fixture=True)["heldout_accessed"] is False
        with pytest.raises(ValueError,match="locked"):
            rt.scoring_contract(d,domain)
    with pytest.raises(ValueError):
        rt.scoring_contract(d|{"reserve_decision":"approve"}, "rruff_cu1011", fixture=True)


def test_immutable_receipts_and_old_gate_denied(tmp_path):
    a=tmp_path/"approval.json"
    b=tmp_path/"stage0.json"
    rt.publish(a,{"decision":"APPROVE_V11_HPO_LITE_480"})
    rt.publish(b,{"schema":"old","status":"PASS"})
    with pytest.raises(ValueError,match="historical"):
        rt.verify_gate(a,b,source="1"*64,target={},backend=rt.BACKENDS[0])
    with pytest.raises(ValueError):
        rt.publish(a,{"decision":"changed"})


def test_safe_local_pause_and_budget_resume(tmp_path):
    start=datetime(2026,12,5,10,57,57,tzinfo=timezone(timedelta(hours=8)))
    wall=[start];mono=[20.]
    assert permitted(start)
    b=OffPeakBudget(tmp_path/"clean.json",1,"a"*64,wall=lambda:wall[0],mono=lambda:mono[0],ac=lambda:True)
    assert not b.check("stage")
    wall[0]+=timedelta(seconds=3);mono[0]+=3
    assert b.check("stage")
    b.close()
    wall[0]=start+timedelta(days=1)
    b=OffPeakBudget(tmp_path/"clean.json",1,"a"*64,wall=lambda:wall[0],mono=lambda:mono[0],ac=lambda:True)
    assert b.data["used_seconds"]==3
    b.close()

    crash_start=datetime(2026,12,5,1,1,tzinfo=timezone(timedelta(hours=8)))
    wall2=[crash_start];mono2=[100.]
    crash=OffPeakBudget(tmp_path/"crash.json",1,"b"*64,wall=lambda:wall2[0],mono=lambda:mono2[0],ac=lambda:True)
    wall2[0]+=timedelta(seconds=7);mono2[0]+=7
    assert not crash.check("stage")
    assert crash.data["active"]["elapsed_seconds"]==7
    # Simulate power loss by discarding the object without close(); downtime is not charged.
    wall2[0]=crash_start+timedelta(days=1,seconds=7)
    resumed=OffPeakBudget(tmp_path/"crash.json",1,"b"*64,wall=lambda:wall2[0],mono=lambda:mono2[0],ac=lambda:True)
    assert resumed.data["used_seconds"]==12
    assert resumed.data["history"][0]["observed_active_seconds"]==7
    assert resumed.data["history"][0]["unverified_tail_upper_bound_seconds"]==5
    resumed.close()


def test_erm_loss_is_exactly_paired_ce_and_not_default_weight_zero():
    import torch
    from torch.nn import functional as F
    import one_click_v11 as runner
    params=runner.v11_architecture_trial_params("A0",0)
    with pytest.raises(ValueError):runner.resolve_v11_trial_params(params)
    assert runner.resolve_v11_trial_params(params,allow_matched_erm=True)["lambda_js"]==0
    a=torch.tensor([[.1,.9]],requires_grad=True)
    b=torch.tensor([[.8,.2]],requires_grad=True)
    y=torch.tensor([1])
    actual,ce,js=runner.loss_js(a,b,y,0.0,torch,F)
    reference=(F.cross_entropy(a,y)+F.cross_entropy(b,y))/2
    assert actual is ce and js.item()==0 and torch.equal(actual,reference)
    assert all(torch.equal(x,z) for x,z in zip(torch.autograd.grad(actual,(a,b)),
                                              torch.autograd.grad(reference,(a,b))))

def test_simulated_scoring_export_and_literature_schema(tmp_path):
    fixture={"scope":"fixture","frozen":True,"reserve_decision":"none","source":"d"*64,
             "arms":{a:{"checkpoint_sha256":"c"*64,"selected_epoch":60} for a in rt.ARMS}}
    samples={"js":{"labels":[0,1,6,6],"predictions":[0,1,6,6]},
             "erm":{"labels":[0,1,6,6],"predictions":[0,1,6,1]}}
    export=rt.simulated_score_export(fixture,"rruff_cu1011",samples)
    assert export["heldout_accessed"] is False
    assert export["checkpoint_source"]=="paired_validation_export.arms.selected_checkpoint"
    assert export["scores"]["js"]["accuracy"]==1.0
    assert len(export["scores"]["js"]["confusion_matrix"])==7
    assert len(export["scores"]["js"]["per_crystal_system"])==7
    assert export["delta"]["accuracy"]==.25
    assert export["scores"]["js"]["macro_f1"]==pytest.approx(3/7)
    record={"citation":"Example et al. (2026)","dataset":"fixture","class_order":rt.CRYSTAL_SYSTEMS,
            "metric":"accuracy","metric_definition":"top-1 correct / all","value":.8,"uncertainty":None,"notes":"fixture only"}
    assert rt.literature_comparison_record(record)["schema"]=="ai4science-v11-literature-comparison-v1"
    bad=record|{"class_order":tuple(reversed(rt.CRYSTAL_SYSTEMS))}
    with pytest.raises(ValueError):rt.literature_comparison_record(bad)
    rt.publish(tmp_path/"export.json",export)
    assert rt.read(tmp_path/"export.json")==export
    samples["erm"]["labels"]=[1,0,6,6]
    with pytest.raises(ValueError):rt.simulated_score_export(fixture,"synthetic_test",samples)
