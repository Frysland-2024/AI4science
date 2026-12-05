import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import phase2_campaign as campaign
import phase2_delivery as delivery

def test_single_approval_pins_every_input_and_derives_receipts(tmp_path):
    files={}
    for key in ('budget','stage0','source_snapshot','manifest','inputs','provenance','labels'):
        p=tmp_path/key
        p.write_text(key)
        files[key]={'path':key,'sha256':delivery.sha256(p)}
    path=tmp_path/'campaign.json'
    obj={'schema':'v11-phase2-campaign-v1','approved':True,'approved_by':'fixture',
         'date':'test','stages':campaign.STAGES,'files':files}
    path.write_text(json.dumps(obj))
    row,paths=campaign.verify_campaign(path)
    assert paths['budget']==tmp_path/'budget'
    receipt=tmp_path/'receipt.json'
    campaign.write_derived(receipt,{'stage':'final'},path,row)
    assert delivery.read(receipt)['authorization_source']=='derived_from_single_owner_campaign'
    assert delivery.read(receipt)['campaign_sha256']==delivery.sha256(path)
    with pytest.raises(RuntimeError,match='differs'):
        campaign.write_derived(receipt,{'stage':'test'},path,row)
    paths['budget'].write_text('changed')
    with pytest.raises(RuntimeError,match='budget'):
        campaign.verify_campaign(path)

def test_campaign_no_implicit_execution_authorization(tmp_path):
    p=tmp_path/'campaign.json'
    p.write_text(json.dumps({'schema':'v11-phase2-campaign-v1','approved':False}))
    with pytest.raises(RuntimeError,match='owner-approved'):
        campaign.verify_campaign(p)

@pytest.mark.parametrize("failure", [None,"hpo","budget","tamper"])
@pytest.mark.parametrize("local", [False,True])
def test_campaign_mocked_end_to_end(tmp_path,monkeypatch,failure,local):
    # All artifacts are disposable fixture data. No real model, held-out data or cloud service.
    import subprocess
    from types import SimpleNamespace
    from xrd_robustness.evaluation import rruff_cu1011
    study=tmp_path/"study"
    monkeypatch.setattr(campaign,"STUDY",study)
    files={}
    for key in ("budget","stage0","source_snapshot","manifest","inputs","provenance","labels"):
        p=tmp_path/key
        value={"dummy":key}
        if key=="budget":
            import time
            value={"hourly_rate":1,"max_gpu_hours":10,"max_amount":10,
                   "billing_started_at":time.time(),"initial_gpu_hours":0,"initial_amount":0,
                   "safety_margin_fraction":0.1,"gpu_count":1,"stop_instance":"mock"}
            if failure=="budget": value["initial_amount"]=10
        if key=="stage0":
            value={"schema":"ai4science-target-stage0-v1","runner_sha256":"fixture",
                   "train_parents_per_second":1000000,"validation_profile_parents_per_second":1000000}
        if key in ("provenance","labels"):
            value={"gate":"measurement_provenance" if key=="provenance" else "label_exceptions",
                   "status":"APPROVED","owner":"fixture","date":"fixture","disposition":"fixture only"}
        p.write_text(json.dumps(value))
        files[key]={"path":key,"sha256":delivery.sha256(p)}
    auth=tmp_path/"campaign.json"
    row={"schema":"v11-phase2-campaign-v1","approved":True,"approved_by":"fixture",
         "date":"test","stages":campaign.STAGES,"files":files}
    if local:
        del files["budget"]
        row.update(execution_target="local",approved_gpu_hours=0.0001 if failure=="budget" else 10)
    auth.write_text(json.dumps(row))
    monkeypatch.setattr(rruff_cu1011,"MANIFEST_SHA256",files["manifest"]["sha256"])
    monkeypatch.setattr(rruff_cu1011,"INPUTS_SHA256",files["inputs"]["sha256"])
    monkeypatch.setattr(delivery,"evaluation_source_identity",lambda *a:{"source_git_commit":"fixture"})
    monkeypatch.setattr(campaign.runner,"verify_target_stage0_receipt",lambda *a:None)
    stages=[]
    def write(name,value=None):
        p=study/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(value or {"fixture":True}))
    def run(argv,**kwargs):
        mode=argv[argv.index("--mode")+1]
        if mode=="plan": return SimpleNamespace(stdout=json.dumps({"event":"PLAN_ONLY","contract":{}}))
        if local:
            assert argv[argv.index("--execution-target")+1]=="local"
            assert "--cloud-budget-config" not in argv
            approval=delivery.read(Path(argv[argv.index("--hpo-approval" if mode=="run" else "--final-approval")+1]))
            assert approval["execution_target"]=="local" and approval["approved_gpu_hours"]==10
        stages.append(mode)
        if mode=="run" and failure!="hpo":
            write("contract.json");write("final_recommendation.json")
            if failure=="tamper": (tmp_path/"inputs").write_text("changed")
        if mode=="final": write("final_training_summary.json")
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(campaign.subprocess,"run",run)
    def freeze(*a): stages.append("freeze");write("delivery/model_freeze.json")
    def prepare_test(*a): write("delivery/test_contract.json")
    def test(*a,**kw): stages.append("test");kw["budget_check"]();write("delivery/test/score.json")
    def prepare_rruff(*a): write("delivery/rruff_contract.json")
    def score(*a,**kw): stages.append("rruff");kw["budget_check"]();write("delivery/rruff/score.json")
    def export(*a,**kw): stages.append("export");return {"fixture":True}
    for name,func in [("freeze",freeze),("prepare_test",prepare_test),("score_test",test),("prepare_rruff",prepare_rruff),("score_rruff",score),("export",export)]:
        monkeypatch.setattr(delivery,name,func)
    if failure is None:
        campaign._run_historical_campaign(auth,tmp_path/"out.zip")
        assert stages==["run","final","freeze","test","rruff","export"]
        ledger=delivery.read(study/("local_time_ledger.json" if local else "cloud_budget_ledger.json"))
        assert ledger["billing_status"]==("NOT_APPLICABLE_LOCAL" if local else "ASSUMED_RUNNING")
        assert ledger["stop_request"]["status"]==("LOCAL_TRAINING_PAUSE_ONLY" if local else "SIMULATED_ONLY")
    else:
        with pytest.raises(RuntimeError): campaign._run_historical_campaign(auth,tmp_path/"out.zip")
        assert "test" not in stages and "rruff" not in stages and "export" not in stages

def test_reviewed_rruff_limits_bind_exact_report(tmp_path):
    files={}
    for key in ("manifest","inputs"):
        p=tmp_path/key;p.write_text(key);files[key]=p
    report=tmp_path/"source_review.json"
    row={"status":"SOURCE_REPLAY_PASS","n":1011,"spectral_mismatches":[],"model_inference":False,
         "independent_alias_dictionary_check":{"n_rows":134,"n_distinct_symbols":24},
         "radiation_counts":{"unspecified_source_assumed_Cu_from_DIF":1011},"cell_flags":34}
    report.write_text(json.dumps(row));files["source_review"]=report
    for key,gate in [("provenance","measurement_provenance"),("labels","label_exceptions")]:
        p=tmp_path/(key+".json");files[key]=p
        p.write_text(json.dumps({"gate":gate,"status":"REVIEWED_WITH_LIMITATIONS","date":"fixture",
            "disposition":"fixture, not actual evidence","source_review_sha256":delivery.sha256(report),
            "manifest_sha256":delivery.sha256(files["manifest"]),"inputs_sha256":delivery.sha256(files["inputs"])}))
    assert campaign.validate_rruff_review(files)
    row["spectral_mismatches"]=[{"id":"fixture"}]
    report.write_text(json.dumps(row))
    with pytest.raises(RuntimeError,match="source replay"): campaign.validate_rruff_review(files)
