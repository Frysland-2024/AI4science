import pathlib
import sys
from datetime import datetime, timezone, timedelta
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import phase2380_runtime as rt
from hpo_lite_driver import run_cpu_fixture
from hpo_lite_night_budget import OffPeakBudget, permitted


def test_fixed_budget_and_durable_hpo_schedule(tmp_path):
    first=run_cpu_fixture(tmp_path,max_new_receipts=3)
    assert first["charged"]==30
    done=run_cpu_fixture(tmp_path)
    assert done["charged"]==180 and done["winner"]=="A0-anchor"
    assert done["new"]==11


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
    d={"scope":"fixture","frozen":True,"reserve_decision":"none",
       "arms":{a:{"checkpoint_sha256":"a"*64} for a in rt.ARMS}}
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
    b=OffPeakBudget(tmp_path/"ledger.json",1,"a"*64,wall=lambda:wall[0],mono=lambda:mono[0],ac=lambda:True)
    assert not b.check("stage")
    wall[0]+=timedelta(seconds=3);mono[0]+=3
    assert b.check("stage")
    b.close()
    wall[0]=start+timedelta(days=1)
    b=OffPeakBudget(tmp_path/"ledger.json",1,"a"*64,wall=lambda:wall[0],mono=lambda:mono[0],ac=lambda:True)
    assert b.data["used_seconds"]==3
    b.close()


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

def test_simulated_scoring_export(tmp_path):
    fixture={"scope":"fixture","frozen":True,"reserve_decision":"none",
             "arms":{a:{"checkpoint_sha256":"c"*64} for a in rt.ARMS}}
    samples={"js":{"labels":[0,1,0,1],"predictions":[0,1,0,1]},
             "erm":{"labels":[0,1,0,1],"predictions":[0,1,1,0]}}
    export=rt.simulated_score_export(fixture,"rruff_cu1011",samples)
    assert export["heldout_accessed"] is False and export["delta"]==.5
    rt.publish(tmp_path/"export.json",export)
    assert rt.read(tmp_path/"export.json")==export
    samples["erm"]["labels"]=[1,0,1,0]
    with pytest.raises(ValueError):rt.simulated_score_export(fixture,"synthetic_test",samples)
