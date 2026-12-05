"""Single local V11 paired-380 entry. Default: read-only plan; no Test/RRUFF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if os.environ.get("AI4SCIENCE_ROOT"):
    raise RuntimeError("AI4SCIENCE_ROOT override is not permitted by paired380")
import one_click_v11 as runner
from hpo_lite_driver import replay
from hpo_lite_evidence import exact_rung_score, read_ledger
from hpo_lite_night_budget import OffPeakBudget, NoNightWindow, local_now, permitted, windows_ac
from hpo_lite_snapshot import freeze_checkpoint
from phase2_paired_plan import load_plan, paired_receipt_is_matched, reserve_recommendation
from phase2380_runtime import (
    ARMS, BACKENDS, DATA, ENGINEERING, FROZEN_MANIFEST, FROZEN_PANEL_CANONICAL, FROZEN_PANEL_FILE,
    HERE, HOME, PACK, PANEL, SOURCE, STAGE0_SCHEMA, STEPS, STUDY, Session, canonical, digest,
    pair_plan, publish, read, verify_gate,
)

SIM = runner.XRD/"configs/simulation.v11_tch_pseudo_voigt.json"
HISTORICAL_RECEIPT = HOME/"_local/gen2_target_acceptance_20261205a/receipt.json"


def arguments(mode, backend, hours=40, *, arm=None):
    return SimpleNamespace(mode=mode,train_backend=backend,execution_target="local",
        native_source_manifest=DATA,native_train_pack=PACK,batch_size=16,microbatch_size=16,
        sampling_mode="epoch_shuffle",prefetch_workers=12,prefetch_batches=4,native_threads=1,
        worker_peak_cache=64,validation_bf16=False,hpo_steps=50*STEPS,confirm_steps=0,
        final_steps=100*STEPS,eval_every=4 if mode=="paired380_engineering" else 10*STEPS,
        trials=8,max_gpu_hours=hours,stage0_rung_unit_steps=4,paired_arm=arm)


def source_identity(backend):
    from native_runner_adapter import native_contract
    names=("phase2380_campaign.py","phase2380_runtime.py","phase2380_acceptance.py","phase2_paired_plan.py","phase2_paired_plan.json",
           "one_click_v11.py","hpo_lite_4x2.py","hpo_lite_driver.py","hpo_lite_evidence.py",
           "hpo_lite_snapshot.py","hpo_lite_night_budget.py","train_microbatch.py","v11_prefetch.py",
           "tests/test_phase2380.py")
    if tuple(load_plan()["pair"]["validation_profiles"])!=tuple(runner.VALIDATION_OOD_PROFILES):
        raise ValueError("Validation profiles differ from the frozen plan")
    hashes={n:digest(HERE/n) for n in names}
    xrd=runner.XRD/"src/xrd_robustness"
    for p in sorted(xrd.rglob("*.py")):
        hashes[p.relative_to(SOURCE).as_posix()]=digest(p)
    for p in sorted(xrd.rglob("*.cu")):
        hashes[p.relative_to(SOURCE).as_posix()]=digest(p)
    if digest(DATA)!=FROZEN_MANIFEST or digest(PANEL/"panel_index.json")!=FROZEN_PANEL_FILE:
        raise ValueError("Train/synthetic Validation source indexes changed")
    return canonical({"source":hashes,"training":FROZEN_MANIFEST,"panel_index":FROZEN_PANEL_FILE,
        "simulator":digest(SIM),"native":native_contract(PACK,FROZEN_MANIFEST,gen2=backend==BACKENDS[0]),
        "historical_engineering_receipt":digest(HISTORICAL_RECEIPT)})


def target_identity():
    import torch
    if sys.platform!="win32" or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("one local Windows RTX 4060 is required")
    name=torch.cuda.get_device_name(0)
    if "RTX 4060 Laptop GPU" not in name or not torch.cuda.is_bf16_supported():
        raise RuntimeError("local RTX 4060 Laptop BF16 target required")
    import numpy as np
    return dict(host=socket.gethostname(),gpu=name,torch=torch.__version__,numpy=np.__version__,
                cuda=torch.version.cuda,python=sys.version.split()[0],
                capability=list(torch.cuda.get_device_capability(0)))


def input_data(*, verify_arrays=True):
    libs=runner.ctx_libraries()
    np,_,_,load_records,*_=libs
    train,val,_=runner.full_parent_disjoint_records(DATA,load_records(DATA))
    index=read(PANEL/"panel_index.json")
    if set(index["entries"])!=set(runner.VALIDATION_OOD_PROFILES) or runner.canonical_digest(index)!=FROZEN_PANEL_CANONICAL:
        raise ValueError("frozen synthetic Validation index changed")
    accepted=read(HISTORICAL_RECEIPT)["checks"]
    if (accepted["train_pack"]["source_manifest_sha256"]!=FROZEN_MANIFEST or
            accepted["validation_cache"]["panel_file_sha256"]!=FROZEN_PANEL_FILE):
        raise ValueError("accepted Gen2 provenance disagrees with frozen inputs")
    pack_meta=read(PACK/"pack_manifest.json")
    if verify_arrays:
        for name, meta in pack_meta["files"].items():
            f=PACK/name
            if Path(name).name!=name or f.stat().st_size!=meta["bytes"] or digest(f)!=meta["sha256"]:
                raise ValueError("packed Train array identity changed")
    panels={}
    for profile in runner.VALIDATION_OOD_PROFILES:
        paths=[PANEL/(profile+"."+suffix+".npy") for suffix in ("first","second")]
        if verify_arrays and [digest(p) for p in paths]!=index["entries"][profile]["sha256"]:
            raise ValueError("frozen Validation arrays changed")
        panels[profile]=tuple(np.load(p,mmap_mode="r",allow_pickle=False) for p in paths)
        if any(a.shape!=(23245,3501) or a.dtype!=np.float32 for a in panels[profile]):
            raise ValueError("unexpected Validation array shape or precision")
    return libs,train,val,panels,read(SIM)


def pair_observations(roots):
    samples=[]
    for root in roots:
        files=list(root.glob("paired_view_step_*.json"))
        samples.append((read(root/"paired_initialization.json")["sha256"],
                        {p.name:read(p)["sha256"] for p in files}))
    if samples[0]!=samples[1] or not samples[0][1]:
        raise ValueError("pair initialization or observed view schedule differs")
    return samples[0][0],canonical(samples[0][1])


def _history(root, steps, limit):
    contents=read(root/"history.json")
    return {x["step"]//steps:exact_rung_score(contents,x["step"],runner.VALIDATION_OOD_PROFILES)
            for x in contents if x["step"]<=limit}


def _tree_equal(a,b,torch):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if type(a) is not type(b):
        return False
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(_tree_equal(a[k],b[k],torch) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(_tree_equal(x,y,torch) for x,y in zip(a,b))
    return a==b


def stage0_probe(backend):
    target=target_identity()
    source=source_identity(backend)
    evidence=ENGINEERING/backend/source[:16]
    evidence.mkdir(parents=True,exist_ok=False)
    deadline=time.monotonic()+420
    libs,train,val,panels,sim=input_data()
    _,torch,*_=libs
    val=val[:64]
    panels={k:tuple(p[:len(val)] for p in pair) for k,pair in panels.items()}
    arm_dirs={a:evidence/a for a in ARMS}
    def test(arm,location,step):
        args=arguments("paired380_engineering",backend,arm=arm)
        params=runner.v11_architecture_trial_params("A0",12.0 if arm=="js" else 0.0)
        return runner.trial_run("gpu_micro_smoke",params,load_plan()["pair"]["seed"],40,location,
            train,val,{},sim,libs,args,validation_panels=panels,
            validation_panel_index_sha256=FROZEN_PANEL_CANONICAL,session_deadline=deadline,rung_stop_step=step)
    runs={}
    for arm in ARMS:
        runs[arm]=[test(arm,arm_dirs[arm],s) for s in (4,8)]
    straight=evidence/"reference_js"
    direct=test("js",straight,8)
    roots=[arm_dirs[a]/"trials/gpu_micro_smoke" for a in ARMS]
    init,views=pair_observations(roots)
    refs=straight/"trials/gpu_micro_smoke"
    pair_observations([roots[0],refs])
    resumed,ref=(torch.load(p/"last.pt",map_location="cpu",weights_only=False) for p in (roots[0],refs))
    if not _tree_equal(resumed,ref,torch):
        differing=[k for k in resumed if not _tree_equal(resumed[k],ref[k],torch)]
        raise RuntimeError("exact resume mismatch: "+str(differing))
    if (any([x["completed_steps"] for x in runs[a]] != [4,8] for a in ARMS) or
            direct["completed_steps"]!=8 or source_identity(backend)!=source):
        raise RuntimeError("engineering bounds or source identity changed")
    probe=dict(status="PASS",source=source,target=target,backend=backend,paired_steps=[4,8],
        initialization_match=True,view_stream_match=True,resume_exact=True,full_inputs_verified=True,
        initialization_sha256=init,sampled_view_stream_sha256=views,validation_probe_parents=64,
        arm_checkpoint_sha256={a:runs[a][-1]["last_checkpoint_sha256"] for a in ARMS},
        reference_checkpoint_sha256=direct["last_checkpoint_sha256"],heldout_accessed=False,
        formal_epochs=0)
    publish(evidence/"probe.json",probe)
    print(json.dumps({"engineering_receipt":str(evidence/"probe.json"),"source":source,"status":"BOUNDED_PROBE_PASS"}))


def official_run(approval,stage0,backend):
    if not permitted(local_now()) or not windows_ac():
        raise NoNightWindow("Windows local window/AC gate closed")
    target=target_identity()
    source=source_identity(backend)
    approval,stage0=approval.resolve(strict=True),stage0.resolve(strict=True)
    hours=verify_gate(approval,stage0,source=source,target=target,backend=backend)
    ctx=Session(approval,stage0,source,target,backend,digest(approval),digest(stage0))
    plan=load_plan()
    if any((HOME/"_local"/p).exists() for p in ("dot_hpolite_formal_study_20261205","dot_hpolite_night_study_20261205")):
        raise RuntimeError("historical study must be reviewed before arming a new campaign")
    STUDY.mkdir(exist_ok=True)
    with runner.exclusive_file_lock(STUDY/".paired380.lock"):
        publish(STUDY/"identity.json",dict(source=source,target=target,backend=backend,
                    approval_sha256=ctx.approval_hash,stage0_sha256=ctx.stage0_hash,policy=plan["epochs"]))
        budget=OffPeakBudget(STUDY/"active_local_budget.json",hours,ctx.approval_hash)
        try:
            runner.pause_v11_at_safe_boundary(None,0,0,lambda:None,cloud_budget=budget,stage="preflight")
            libs,train,val,panels,sim=input_data()
            _,torch,*_=libs
            def trial(name,params,seed,mode,max_epoch,target_epoch,arm=None):
                if source_identity(backend)!=source:
                    raise RuntimeError("frozen campaign source changed")
                runner.pause_v11_at_safe_boundary(None,0,0,lambda:None,cloud_budget=budget,stage=name)
                args=arguments(mode,backend,hours,arm=arm)
                args.paired380_session=ctx
                args._cloud_budget=budget
                return runner.trial_run(name,params,seed,max_epoch*STEPS,STUDY,train,val,{},sim,libs,args,
                    validation_panels=panels,validation_panel_index_sha256=FROZEN_PANEL_CANONICAL,
                    rung_stop_step=target_epoch*STEPS)
            def hpo(job):
                name=job["candidate"]
                folder=STUDY/"trials"/name
                last=folder/"last.pt"
                start,end=job["start"],job["target"]
                if start and not last.is_file():
                    raise RuntimeError("promoted checkpoint missing")
                if last.is_file():
                    saved=torch.load(last,map_location="cpu",weights_only=False)
                    at=int(saved["step"]);del saved
                    if not start*STEPS <= at <= end*STEPS or (start and at==start*STEPS and digest(last)!=digest(STUDY/job["resume"])):
                        raise RuntimeError("resume checkpoint not at the authorized rung")
                params=runner.v11_architecture_trial_params(job["architecture"],job["weight"])
                row=trial(name,params,plan["hpo"]["seed"],"paired380_hpo",50,end)
                score=exact_rung_score(read(folder/"history.json"),end*STEPS,runner.VALIDATION_OOD_PROFILES)
                if row["completed_steps"]!=end*STEPS or row["rung_score"]!=score:
                    raise RuntimeError("incomplete exact HPO result")
                sha=row["last_checkpoint_sha256"]
                return dict(candidate=name,start=start,target=end,score=score,
                    checkpoint=freeze_checkpoint(STUDY,name,end,last,sha),checkpoint_sha256=sha)
            hpo_result=replay(STUDY,source,hpo)
            if hpo_result["phase"]!="complete" or hpo_result["charged"]!=180:
                raise RuntimeError("fixed 180-epoch HPO has not finished")
            winner=hpo_result["winner"]
            arch,label=winner.split("-")
            weight=plan["hpo"]["lambda_values"][0 if label=="anchor" else 1]
            publish(STUDY/"winner.json",dict(source=source,candidate=winner,architecture=arch,lambda_js=weight,
                    ledger_sha256=digest(STUDY/"ledger.json")))
            roots={a:STUDY/"trials"/("paired_"+a) for a in ARMS}
            histories=read_paired_ledger(STUDY, source, roots)
            while True:
                job=pair_plan(histories["js"],histories["erm"])
                arm,epoch=job["arm"],job["target"]
                if arm is None:
                    init,views=pair_observations([roots[a] for a in ARMS])
                    break
                row=trial("paired_"+arm,runner.v11_architecture_trial_params(arch,weight if arm=="js" else 0.0),
                    plan["pair"]["seed"],"paired380_final",100,epoch,arm)
                elapsed=read(roots[arm]/"history.json")
                if row["completed_steps"]!=epoch*STEPS or row["rung_score"]!=exact_rung_score(
                        elapsed,epoch*STEPS,runner.VALIDATION_OOD_PROFILES):
                    raise RuntimeError("invalid paired segment result")
                publish(STUDY/"paired_rungs"/f"{epoch:03}_{arm}.json",
                    dict(source=source,epoch=epoch,arm=arm,rung_score=row["rung_score"],
                         history_prefix_sha256=canonical([x for x in elapsed if x["step"]<=epoch*STEPS]),
                         checkpoint_sha256=row["last_checkpoint_sha256"]))
                histories[arm][epoch]=row["rung_score"]
                if arm=="erm":
                    pair_observations([roots[a] for a in ARMS])
            export=make_export(source,backend,arch,weight,epoch,init,views,roots,histories,plan)
            publish(STUDY/"paired_validation_export.json",export)
            budget.request_stop("base_validation_complete")
        finally:
            budget.close("session_exit")


def read_paired_ledger(study, source, roots):
    histories={a:{} for a in ARMS}
    d=study/"paired_rungs"
    actual={p.name for p in d.glob("*.json")}
    known=set()
    for epoch in range(10,101,10):
        for arm in ARMS:
            name=f"{epoch:03}_{arm}.json"
            if name not in actual:
                if known!=actual:
                    raise RuntimeError("paired ledger contains future, renamed or noncontiguous segments")
                return histories
            job=pair_plan(histories["js"],histories["erm"])
            if job!={"arm":arm,"target":epoch}:
                raise RuntimeError("paired ledger violates common-stop protocol")
            row=read(d/name)
            result=read(roots[arm]/f"result_step_{epoch*STEPS}.json")
            history=read(roots[arm]/"history.json")
            checked=dict(source=source,epoch=epoch,arm=arm,
                rung_score=exact_rung_score(history,epoch*STEPS,runner.VALIDATION_OOD_PROFILES),
                history_prefix_sha256=canonical([x for x in history if x["step"]<=epoch*STEPS]),
                checkpoint_sha256=result["last_checkpoint_sha256"])
            if row!=checked or result["rung_score"]!=row["rung_score"]:
                raise RuntimeError("paired ledger source, score or resume identity changed")
            histories[arm][epoch]=row["rung_score"]
            known.add(name)
    if known!=actual:
        raise RuntimeError("unexpected paired ledger artifact")
    return histories


def make_export(source,backend,arch,weight,epoch,init,views,roots,histories,plan):
    arms={}
    for arm in ARMS:
        root=roots[arm]
        result=read(root/f"result_step_{epoch*STEPS}.json")
        sha=digest(root/"best.pt")
        if result["best_checkpoint_sha256"]!=sha or not 50*STEPS<=result["best_step"]<=epoch*STEPS:
            raise RuntimeError("eligible selected checkpoint is missing or changed")
        config=read(root/"contract.json")
        recipe=dict(config)
        recipe["params"]={k:v for k,v in config["params"].items() if k!="lambda_js"}
        recipe.pop("paired_arm")
        arms[arm]=dict(arm=arm,seed=plan["pair"]["seed"],architecture=arch,
            train_sha256=FROZEN_MANIFEST,validation_sha256=FROZEN_PANEL_CANONICAL,simulator_sha256=digest(SIM),
            initial_state_sha256=init,view_stream_sha256=views,shared_recipe_sha256=canonical(recipe),
            ce_on_both_views=True,completed_epochs=epoch,lambda_js=weight if arm=="js" else 0.0,
            checkpoint_sha256=sha,selected_epoch=result["best_step"]//STEPS,
            validation_at_stop=histories[arm][epoch],selected_validation=result["best_validation_ood_macro_f1"])
    if not paired_receipt_is_matched(arms["js"],arms["erm"]):
        raise RuntimeError("pair scientific comparability could not be established")
    last={arm:next(row for row in read(roots[arm]/"history.json") if row["step"]==epoch*STEPS) for arm in ARMS}
    deltas=[last["js"]["profiles"][p]["macro_f1"]-last["erm"]["profiles"][p]["macro_f1"]
            for p in runner.VALIDATION_OOD_PROFILES]
    recent=[histories["js"][e]-histories["erm"][e] for e in (epoch-20,epoch-10,epoch)]
    reserve=reserve_recommendation(dict(domain="synthetic_validation",matched_exposure=True,stable=True,
        js_only_instability=False,augmentation_evidence_gap=False,profile_deltas=deltas,recent_means=recent))
    return dict(schema="v11-paired380-validation-export",source=source,backend=backend,arms=arms,
        epochs=dict(hpo=180,js=epoch,erm=epoch,total=180+2*epoch,reserve=0),
        single_seed=True,heldout_accessed=False,profile_deltas=deltas,reserve_advice_not_authorization=reserve)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--run",action="store_true")
    modes.add_argument("--stage0-probe",action="store_true")
    modes.add_argument("--identity",action="store_true")
    p.add_argument("--backend",choices=BACKENDS,default=BACKENDS[0])
    p.add_argument("--approval",type=Path)
    p.add_argument("--stage0",type=Path)
    a=p.parse_args(argv)
    if a.run:
        if not a.approval or not a.stage0 or not a.approval.is_file() or not a.stage0.is_file():
            p.error("formal launch requires distinct owner approval and fresh source-bound paired380 Stage 0")
        try:
            official_run(a.approval,a.stage0,a.backend)
        except (NoNightWindow,runner.V11BudgetPause) as stop:
            print(json.dumps(dict(status="SAFE_PAUSE_NO_NEW_FORMAL_WORK",reason=str(stop))))
    elif a.approval or a.stage0:
        p.error("approval arguments only belong to the guarded formal entry")
    elif a.stage0_probe:
        stage0_probe(a.backend)
    elif a.identity:
        print(json.dumps(dict(source=source_identity(a.backend),target=target_identity(),backend=a.backend)))
    else:
        print(json.dumps(load_plan(),indent=2))


if __name__=="__main__":
    main()
