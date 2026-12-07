import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import phase2380_heldout as heldout
from phase2380_runtime import canonical, digest, publish


def approval(contract,evidence):
    return dict(schema="v11-paired380-heldout-approval-v1",approved=True,domain=contract["domain"],
                evaluation_contract_sha256=canonical(contract),evidence_sha256=evidence,
                owner="FIXTURE_ONLY",date="2026-12-05")


def test_train_approval_is_never_a_scoring_approval():
    identity={"domain":"synthetic_test","frozen":"fixture"}
    for invalid in ({"schema":"v11-paired380-local-owner-launch-v1","heldout_scoring":False},
                    approval({"domain":"rruff_1036"},{})):
        with pytest.raises(RuntimeError,match="separate owner approval"):
            heldout.authorize(identity,invalid,{})
    heldout.authorize(identity,approval(identity,{}),{})


def test_missing_or_invalid_approval_cannot_touch_evaluators(tmp_path,monkeypatch):
    gate={"domain":"synthetic_test","evaluation_commit":"fixture-only"}
    monkeypatch.setattr(heldout,"pair_contract",lambda study,domain:gate)
    fail=lambda *a:pytest.fail("held-out evaluator must never be entered")
    monkeypatch.setattr(heldout,"synthetic",fail)
    a=tmp_path/"approval.json"; a.write_text('{"approved":true}')
    with pytest.raises(RuntimeError,match="separate owner approval"):
        heldout.run(tmp_path,SimpleNamespace(domain="synthetic_test",approval=a))
    assert not (tmp_path/"heldout_paired380").exists()


def test_same_pair_required_before_rruff(tmp_path):
    c=dict(training_source="a"*64,training_identity_sha256="b"*64,validation_export_sha256="c"*64,
           arms={"js":{"checkpoint_sha256":"d"*64},"erm":{"checkpoint_sha256":"e"*64}})
    out=tmp_path/"heldout_paired380"/"synthetic_test"
    out.mkdir(parents=True)
    p=out/"score.json"
    profiles=heldout.load_plan()["pair"]["validation_profiles"]
    cc=dict(c,domain="synthetic_test",n=23245,profiles=profiles)
    auth=out/"approval.json"
    auth.write_text(json.dumps(approval(cc,{})))
    publish(out/"contract.json",cc)
    score=dict(profiles={k:{"macro_f1":0.5} for k in profiles},mean_ood_macro_f1=0.5)
    row=dict(c,schema=heldout.SCORE_SCHEMA,status="complete",domain="synthetic_test",n=23245,
             approval_sha256=digest(auth),contract_sha256=canonical(cc),
             scores={"js":score,"erm":score},heldout_accessed=True)
    publish(p,row)
    assert heldout.rruff_prerequisite(tmp_path,c)==digest(p)
    with pytest.raises(RuntimeError,match="same-pair"):
        heldout.rruff_prerequisite(tmp_path,dict(c,training_source="2"*64))
    auth.write_text(auth.read_text()+" ")
    with pytest.raises(RuntimeError,match="same-pair"):
        heldout.rruff_prerequisite(tmp_path,c)


def test_score_exports_two_fixture_arms_and_refuses_replay(tmp_path,monkeypatch):
    import one_click_v11
    import numpy
    import torch
    c={"domain":"synthetic_test","n":7,"fixture":True}
    monkeypatch.setattr(heldout,"pair_contract",lambda study,domain:c)
    monkeypatch.setattr(one_click_v11,"ctx_libraries",lambda:(numpy,torch))
    def fixture_only(study,contract,args,libs,device):
        assert contract["fixture"] and study==tmp_path
        return {"js":{"macro_f1":0.8},"erm":{"macro_f1":0.7}},{"macro_f1":0.1},None
    monkeypatch.setattr(heldout,"synthetic",fixture_only)
    a=tmp_path/"fixture_approval.json"
    a.write_text(json.dumps(approval(c,{})))
    args=SimpleNamespace(domain="synthetic_test",approval=a)
    result=heldout.run(tmp_path,args)
    score=tmp_path/"heldout_paired380"/"synthetic_test"/"score.json"
    assert result==json.loads(score.read_text())
    assert result["scores"]["js"]["macro_f1"]==0.8 and result["paired_js_minus_erm"]["macro_f1"]==0.1
    with pytest.raises(FileExistsError):
        heldout.run(tmp_path,args)


def test_real_model_config_and_two_frozen_torch_checkpoints(tmp_path):
    import one_click_v11 as runner
    libs=runner.ctx_libraries()
    _,torch,_,_,_,_,_,Model,Config,_,_=libs
    contract={"arms":{}}
    for arm,weight in (("js",12.0),("erm",0.0)):
        params=runner.v11_architecture_trial_params("A0",weight)
        model=Model(runner.v11_model_config(params,Config,allow_matched_erm=(arm=="erm")))
        dest=tmp_path/"trials"/("paired_"+arm)/"best.pt"
        dest.parent.mkdir(parents=True)
        torch.save({"model":model.state_dict(),"step":50*heldout.STEPS,
                    "contract":{"paired_arm":arm,"params":params}},dest)
        contract["arms"][arm]={"architecture":"A0","lambda_js":weight,"selected_epoch":50,
                              "checkpoint_sha256":digest(dest)}
        import gc
        del model
        gc.collect()
        loaded=heldout.load_model(tmp_path,arm,contract,libs)
        assert type(loaded) is Model
        contract["arms"][arm]["architecture"]="A1"
        with pytest.raises(RuntimeError,match="recipe"):
            heldout.load_model(tmp_path,arm,contract,libs)


def test_repository_home_agrees_for_canonical_and_linked_worktree():
    from phase2380_runtime import HOME, SOURCE, repository_home
    assert repository_home(SOURCE) == repository_home(HOME)
    assert (HOME / ".git").exists()

def test_rruff_1036_rejects_previous_cohort_gate(tmp_path,monkeypatch):
    """A former Cu1011 decision cannot authorize the new cohort."""
    study=tmp_path/"study";study.mkdir()
    contract=dict(domain="rruff_1036",manifest_sha256="a"*64,inputs_sha256="b"*64)
    monkeypatch.setattr(heldout,"pair_contract",lambda study,domain:contract)
    proof=tmp_path/"proof.json"
    proof.write_text(json.dumps(dict(gate="measurement_provenance",status="APPROVED",
                       owner="FIXTURE",date="2026-12-07",disposition="fixture",
                       manifest_sha256="c"*64,inputs_sha256="d"*64)))
    a=tmp_path/"approval.json";a.write_text("{}")
    with pytest.raises(ValueError,match="invalid RRUFF owner gate"):
        heldout.run(study,SimpleNamespace(domain="rruff_1036",approval=a,provenance=proof,labels=proof,
                                         manifest=None,inputs=None))
    assert not (study/"heldout_paired380").exists()


def test_synthetic_gen2_requires_cuda_before_reading_test(monkeypatch):
    import phase2_delivery
    monkeypatch.setattr(phase2_delivery,"load_test_records",lambda *a:pytest.fail("Test inputs opened"))
    with pytest.raises(RuntimeError,match="requires the approved CUDA Gen2"):
        heldout.synthetic(None,{"renderer":heldout.SYNTHETIC_RENDERER},None,None,SimpleNamespace(type="cpu"))


def test_gen2_parity_pass_and_failure_use_validation_only():
    import torch
    from phase2380_synthetic_gen2 import parity_gate
    rows = [SimpleNamespace(split="validation")]
    model = lambda x: {"logits": x}
    source = torch.tensor([[2., 1., 0., 0., 0., 0., 0.]])
    ref = (source, source, torch.tensor([0]))
    adapter = SimpleNamespace(torch=torch,device=torch.device("cpu"),fac=object(),profiles=("ood_noise",),
                              reference=lambda group,*a,**kw: ref)
    def render(group,*a,**kw):
        assert group[0].split=="validation"
        adapter.gpu_parents += len(group)
        return ref
    adapter.render=render
    assert parity_gate(adapter,rows,{},model)["status"]=="PASS"
    adapter.render=lambda *a,**kw: (source.roll(1,1),source.roll(1,1),ref[2])
    with pytest.raises(RuntimeError,match="refusing Test access"):
        parity_gate(adapter,rows,{},model)
