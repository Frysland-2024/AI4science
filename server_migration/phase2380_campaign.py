"""Single local V11 paired-380 entry. Default: read-only plan; no Test/RRUFF."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if os.environ.get("AI4SCIENCE_ROOT"):
    raise RuntimeError("AI4SCIENCE_ROOT override is not permitted by paired380")
import one_click_v11 as runner
from hpo_lite_driver import replay
from hpo_lite_evidence import exact_rung_score, read_ledger
from hpo_lite_night_budget import OffPeakBudget, NoNightWindow, local_now, permitted, windows_ac
from hpo_lite_snapshot import freeze_checkpoint
from phase2_paired_plan import load_plan, paired_receipt_is_matched
from phase2380_runtime import (
    ARMS, BACKENDS, DATA, ENGINEERING, FROZEN_MANIFEST, FROZEN_PANEL_CANONICAL, FROZEN_PANEL_FILE,
    HERE, HOME, PACK, PANEL, PEAK_MANIFEST, FROZEN_PEAK_MANIFEST, SOURCE, STAGE0_SCHEMA, STEPS, STUDY, Session, canonical, digest,
    pair_plan, publish, read, verify_gate,
)

SIM = runner.XRD/"configs/simulation.v11_tch_pseudo_voigt.json"
HISTORICAL_RECEIPT = HOME/"_local/gen2_target_acceptance_20261205a/receipt.json"


def arguments(mode, backend, hours=40, *, arm=None, rung_unit_steps=4):
    return SimpleNamespace(mode=mode,train_backend=backend,execution_target="local",
        native_source_manifest=DATA,native_train_pack=PACK,batch_size=16,microbatch_size=16,
        sampling_mode="epoch_shuffle",prefetch_workers=12,prefetch_batches=4,native_threads=1,
        worker_peak_cache=64,validation_bf16=False,hpo_steps=50*STEPS,confirm_steps=0,
        final_steps=100*STEPS,eval_every=(rung_unit_steps if mode=="paired380_rate_probe"
            else 4 if mode=="paired380_engineering" else 10*STEPS),
        trials=8,max_gpu_hours=hours,stage0_rung_unit_steps=rung_unit_steps,paired_arm=arm)


def source_commit():
    return subprocess.check_output(["git","rev-parse","HEAD"],cwd=SOURCE,text=True).strip()


def require_clean_revision():
    commit=source_commit()
    dirty=subprocess.check_output(["git","status","--porcelain"],cwd=SOURCE,text=True)
    if dirty.strip():
        raise RuntimeError("formal and Stage 0 runs require a clean committed source tree")
    return commit

def source_identity(backend):
    from native_runner_adapter import native_contract
    if tuple(load_plan()["pair"]["validation_profiles"])!=tuple(runner.VALIDATION_OOD_PROFILES):
        raise ValueError("Validation profiles differ from the frozen plan")
    hashes={}
    for base in (HERE,runner.XRD/"src"):
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".py",".cu"):
                hashes[p.relative_to(SOURCE).as_posix()]=digest(p)
    for rel in ("server_migration/phase2_paired_plan.json","scripts/sync_docs.py",
                "scripts/check_docs_consistency.py","xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json",
                "server_migration/register_v11_paired380_daily.ps1","AGENTS.md","research_state.json",
                "README.md","docs/CURRENT_STATE.md","docs/PROJECT_HISTORY.md",
                "docs/RESEARCH_WORKFLOW.md","server_migration/README.md"):
        p=SOURCE/rel
        if p.is_file():
            hashes[rel]=digest(p)
    if (digest(DATA)!=FROZEN_MANIFEST or digest(PEAK_MANIFEST)!=FROZEN_PEAK_MANIFEST
            or digest(PANEL/"panel_index.json")!=FROZEN_PANEL_FILE):
        raise ValueError("Train/synthetic Validation source indexes changed")
    return canonical({"source":hashes,"training":FROZEN_MANIFEST,"peak_manifest":FROZEN_PEAK_MANIFEST,"panel_index":FROZEN_PANEL_FILE,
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


def _packed_manifest_records(path):
    """Read frozen split metadata without requiring the already-packed NPZ files."""
    from xrd_robustness.training.runner import PeakRecord, _label_from_row
    source=Path(path).resolve(strict=True)
    records=[]
    seen=set()
    roots={split:(source.parent/split).resolve() for split in ("train","validation")}
    with source.open(encoding="utf-8") as f:
        for line_number,raw in enumerate(f,1):
            if not raw.strip():
                continue
            row=json.loads(raw)
            if not isinstance(row,dict):
                raise ValueError(f"manifest line {line_number} is not an object")
            material_id=str(row.get("material_id","")).strip()
            split=str(row.get("split","")).strip()
            raw_path=row.get("peak_table_path")
            if not material_id or material_id in seen or split not in roots:
                raise ValueError(f"invalid or duplicate packed manifest identity at line {line_number}")
            if not isinstance(raw_path,str) or not raw_path.strip():
                raise ValueError(f"missing peak table path at line {line_number}")
            peak_path=Path(raw_path)
            if not peak_path.is_absolute():
                peak_path=source.parent/peak_path
            peak_path=peak_path.resolve()
            if peak_path.suffix.lower()!=".npz" or not peak_path.is_relative_to(roots[split]):
                raise ValueError(f"peak path escapes frozen {split} partition at line {line_number}")
            label=_label_from_row(row,line_number)
            records.append(PeakRecord(material_id,label,split,peak_path))
            seen.add(material_id)
    if not records or not any(r.split=="train" for r in records):
        raise ValueError("frozen manifest has no Train records")
    return records


def _verify_packed_source_provenance(pack_meta):
    if (pack_meta.get("format")!="v11-train-packed-invariants-v1"
            or pack_meta.get("split")!="train" or pack_meta.get("parents")!=108478
            or pack_meta.get("source_manifest_sha256")!=FROZEN_MANIFEST
            or pack_meta.get("source_peak_manifest_sha256")!=FROZEN_PEAK_MANIFEST
            or pack_meta.get("all_source_hashes_and_shapes_verified") is not True
            or pack_meta.get("no_rendered_spectra") is not True):
        raise ValueError("packed Train provenance does not match the frozen source manifests")
    import csv
    rows={}
    with PEAK_MANIFEST.open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            material_id=row["material_id"]
            if material_id in rows:
                raise ValueError("duplicate material in frozen peak manifest")
            rows[material_id]=row
    index_path=PACK/"index.jsonl"
    packed_ids=set()
    with index_path.open(encoding="utf-8") as f:
        for raw in f:
            item=json.loads(raw)
            material_id=item["material_id"]
            manifest_row=rows.get(material_id)
            if material_id in packed_ids or manifest_row is None:
                raise ValueError("packed Train ID is duplicated or absent from the frozen peak manifest")
            bounds=item["bounds"]
            if (item["source_sha256"]!=manifest_row["sha256"]
                    or bounds["positions"][1]!=int(manifest_row["peak_count"])
                    or bounds["candidate_indices"][1]!=int(manifest_row["reflection_family_count"])):
                raise ValueError("packed Train source hash or shape differs from its frozen peak manifest")
            packed_ids.add(material_id)
    if len(packed_ids)!=108478:
        raise ValueError("packed Train index has the wrong independent-parent count")


def input_data(*, verify_arrays=True):
    libs=runner.ctx_libraries()
    np,*_=libs
    train,val,_=runner.full_parent_disjoint_records(DATA,_packed_manifest_records(DATA))
    index=read(PANEL/"panel_index.json")
    if set(index["entries"])!=set(runner.VALIDATION_OOD_PROFILES) or runner.canonical_digest(index)!=FROZEN_PANEL_CANONICAL:
        raise ValueError("frozen synthetic Validation index changed")
    accepted=read(HISTORICAL_RECEIPT)["checks"]
    if (accepted["train_pack"]["source_manifest_sha256"]!=FROZEN_MANIFEST or
            accepted["validation_cache"]["panel_file_sha256"]!=FROZEN_PANEL_FILE):
        raise ValueError("accepted Gen2 provenance disagrees with frozen inputs")
    pack_meta=read(PACK/"pack_manifest.json")
    _verify_packed_source_provenance(pack_meta)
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


def full_validation_probe(source,commit,backend,target,arms,records,panels,sim,libs,evidence,deadline):
    np,torch,F,_,_,render_pair_batch,build_online_view_factory,Model,ModelConfig,Sampler,metrics=libs
    if len(records)!=23245 or tuple(sorted(panels))!=tuple(sorted(runner.VALIDATION_OOD_PROFILES)):
        raise RuntimeError("full frozen Validation parents and six profiles are required")
    if any(tuple(x.shape)!=(23245,3501) for pair in panels.values() for x in pair):
        raise RuntimeError("full frozen Validation arrays are required")
    val_factory=runner.factory(sim,20260721,Sampler,build_online_view_factory)
    rows={}
    checkpoint_hashes={}
    for arm,location in arms.items():
        params=runner.v11_architecture_trial_params("A0",12.0 if arm=="js" else 0.0)
        model=Model(runner.v11_model_config(params,ModelConfig,allow_matched_erm=arm=="erm")).to("cuda")
        checkpoint=location/"trials/gpu_micro_smoke/last.pt"
        checkpoint_hashes[arm]=digest(checkpoint)
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        model.load_state_dict(saved["model"]);del saved
        model.eval()
        started=time.monotonic()
        def check_bound():
            if time.monotonic()>deadline:
                raise RuntimeError("bounded Stage 0 full Validation deadline exceeded")
        result=runner.validate(model,records,{},val_factory,torch.device("cuda"),libs,16,
            runner.VALIDATION_OOD_PROFILES,panels=panels,use_bf16=False,budget_check=check_bound)
        if set(result)!=set(runner.VALIDATION_OOD_PROFILES):
            raise RuntimeError("not all six frozen Validation profiles were evaluated")
        for profile in runner.VALIDATION_OOD_PROFILES:
            row=result[profile]
            if any(not isinstance(row.get(k),(int,float)) or not math.isfinite(row[k]) or not 0<=row[k]<=1
                   for k in ("accuracy","macro_f1")):
                raise RuntimeError("full Validation produced nonfinite or invalid metrics")
        rows[arm]=round(time.monotonic()-started,3)
        del model,result
        torch.cuda.empty_cache()
    receipt=dict(status="PASS",source=source,source_commit=commit,target=target,backend=backend,
        both_arms=["js","erm"],checkpoint_sha256_by_arm=checkpoint_hashes,profiles=list(runner.VALIDATION_OOD_PROFILES),
        parents_per_profile=len(records),views_per_parent=2,elapsed_seconds_by_arm=rows,
        metrics_discarded=True,formal_epochs=0,heldout_accessed=False)
    publish(evidence/"full_validation.json",receipt)
    return receipt

def stage0_probe(backend):
    if not windows_ac():
        raise RuntimeError("Stage 0 engineering requires local AC power")
    commit=require_clean_revision()
    target=target_identity()
    source=source_identity(backend)
    base=ENGINEERING/backend/source[:16]
    evidence=base/"attempts"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"-"+str(os.getpid()))
    evidence.mkdir(parents=True,exist_ok=False)
    if source_commit()!=commit:
        raise RuntimeError("Stage 0 commit changed after clean-tree preflight")
    deadline=time.monotonic()+1800
    libs,train,val,panels,sim=input_data()
    full_val,full_panels=val,panels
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
            direct["completed_steps"]!=8 or source_identity(backend)!=source or source_commit()!=commit):
        raise RuntimeError("engineering bounds, commit or source identity changed")
    full_validation=full_validation_probe(source,commit,backend,target,arm_dirs,full_val,full_panels,sim,libs,evidence,deadline)
    rate_args=arguments("paired380_rate_probe",backend,arm="erm",rung_unit_steps=256)
    rate_dir=evidence/"erm_rate_probe"
    rate=runner.trial_run("gpu_micro_smoke",runner.v11_architecture_trial_params("A0",0.0),
        load_plan()["pair"]["seed"],256,rate_dir,train,val,{},sim,libs,rate_args,
        validation_panels=panels,validation_panel_index_sha256=FROZEN_PANEL_CANONICAL,
        session_deadline=deadline,rung_stop_step=256)
    training_seconds=float(rate.get("training_seconds",0.0))
    if rate.get("completed_steps")!=256 or not math.isfinite(training_seconds) or training_seconds<=0:
        raise RuntimeError("bounded ERM throughput measurement is incomplete")
    rate_trial_dir=rate_dir/"trials/gpu_micro_smoke"
    rate_result=rate_trial_dir/"result_step_256.json"
    rate_checkpoint=rate_trial_dir/"last.pt"
    throughput=dict(status="PASS",source=source,source_commit=commit,target=target,backend=backend,arm="erm",
        optimizer_updates=256,sampled_parents=4096,training_seconds=training_seconds,
        parents_per_second=4096/training_seconds,profile_validation_rows=64,
        checkpoint_sha256=digest(rate_checkpoint),result_sha256=digest(rate_result),
        formal_epochs=0,heldout_accessed=False)
    publish(evidence/"erm_throughput.json",throughput)
    probe=dict(status="PASS",source=source,source_commit=commit,target=target,backend=backend,paired_steps=[4,8],
        initialization_match=True,view_stream_match=True,resume_exact=True,full_inputs_verified=True,
        initialization_sha256=init,sampled_view_stream_sha256=views,validation_probe_parents=64,
        full_validation_sha256=digest(evidence/"full_validation.json"),
        erm_throughput_sha256=digest(evidence/"erm_throughput.json"),
        arm_checkpoint_sha256={a:runs[a][-1]["last_checkpoint_sha256"] for a in ARMS},
        reference_checkpoint_sha256=direct["last_checkpoint_sha256"],heldout_accessed=False,
        formal_epochs=0)
    publish(evidence/"probe.json",probe)
    print(json.dumps({"engineering_receipt":str(evidence/"probe.json"),"source":source,"source_commit":commit,"status":"BOUNDED_PROBE_PASS"}))


def campaign_complete(source,study=STUDY):
    path=Path(study)/"paired_validation_export.json"
    if not path.is_file():
        return False
    row=read(path)
    epochs=row.get("epochs",{})
    if (row.get("schema")!="v11-paired380-validation-export" or row.get("source")!=source
            or row.get("heldout_accessed") is not False or row.get("single_seed") is not True
            or epochs.get("hpo")!=180 or epochs.get("reserve")!=0
            or type(epochs.get("js")) is not int or epochs["js"]<50 or epochs["js"]>100
            or epochs["js"]%10 or epochs.get("erm")!=epochs["js"]
            or epochs.get("total")!=180+2*epochs["js"]
            or set(row.get("arms",{}))!=set(ARMS)):
        raise ValueError("existing paired export is incomplete or bound to a different campaign; refusing replay")
    for arm in ARMS:
        item=row["arms"][arm]
        if (item.get("arm")!=arm or not isinstance(item.get("checkpoint_sha256"),str)
                or len(item["checkpoint_sha256"])!=64
                or type(item.get("selected_epoch")) is not int
                or not 50<=item["selected_epoch"]<=epochs["js"]):
            raise ValueError("existing paired export lacks frozen selected checkpoints; refusing replay")
    return True


def official_run(approval,stage0,backend):
    source=source_identity(backend)
    if campaign_complete(source):
        print(json.dumps(dict(status="COMPLETED_ALREADY_NOOP",source=source,formal_training_restarted=False)))
        return
    if not permitted(local_now()) or not windows_ac():
        raise NoNightWindow("Windows local window/AC gate closed")
    commit=require_clean_revision()
    target=target_identity()
    approval,stage0=approval.resolve(strict=True),stage0.resolve(strict=True)
    hours=verify_gate(approval,stage0,source=source,source_commit=commit,target=target,backend=backend)
    ctx=Session(approval,stage0,source,commit,target,backend,digest(approval),digest(stage0))
    plan=load_plan()
    if any((HOME/"_local"/p).exists() for p in ("dot_hpolite_formal_study_20261205","dot_hpolite_night_study_20261205")):
        raise RuntimeError("historical study must be reviewed before arming a new campaign")
    STUDY.mkdir(exist_ok=True)
    from cross_process_lock import process_lock
    with process_lock(STUDY/".paired380.lock"):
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
    comparison=dict(schema="v11-paired380-comparison-manifest-v1",source=source,
        seed=plan["pair"]["seed"],architecture=arch,lambda_js=weight,common_stop_epoch=epoch,
        validation_profiles=list(runner.VALIDATION_OOD_PROFILES),
        rung_scores={arm:{str(e):histories[arm][e] for e in sorted(histories[arm])} for arm in ARMS},
        stopping_rule=plan["pair"]["early_stop"],heldout_accessed=False)
    reserve=dict(proposal=None,status="NOT_EVALUATED",authorized=False,
        domain="synthetic_validation",reason="The frozen plan does not define operational evidence rules for JS-only instability or an augmentation evidence gap.")
    return dict(schema="v11-paired380-validation-export",source=source,backend=backend,arms=arms,
        epochs=dict(hpo=180,js=epoch,erm=epoch,total=180+2*epoch,reserve=0),
        single_seed=True,heldout_accessed=False,profile_deltas=deltas,
        paired_comparison_manifest=comparison,reserve_advice_not_authorization=reserve)




def status_snapshot():
    """Read-only handoff for a new agent; never creates or launches a study."""
    plan=load_plan()
    state={"formal_status":"DEFERRED","formal_launch_enabled":False,"budgets":plan["epochs"],
           "study_exists":STUDY.exists(),"completion":"not_started",
           "hpo":{"receipts":0,"phase":"not_started"},
           "paired":{"completed_rungs":[],"common_epoch":0},"active_runtime":None,
           "resume_command":"python server_migration/phase2380_campaign.py --run --backend gpu-native-gen2 --approval <owner-approval.json> --stage0 <stage0.json>"}
    identity=STUDY/"identity.json"
    if identity.is_file():
        row=read(identity);source=row.get("source")
        if (STUDY/"paired_validation_export.json").is_file():
            state["completion"]="completed_noop" if campaign_complete(source) else "invalid_export_blocked"
        ledger=STUDY/"ledger.json"
        if ledger.is_file():
            history=read_ledger(ledger,source)
            from hpo_lite_4x2 import next_stage
            schedule=next_stage(history)
            state["hpo"]={"receipts":len(history),"phase":schedule["phase"],
                          "charged_epochs":schedule["charged"],"next_candidates":[x["candidate"] for x in schedule["jobs"]]}
        rung_dir=STUDY/"paired_rungs"
        rungs=sorted(p.name for p in rung_dir.glob("*.json")) if rung_dir.is_dir() else []
        state["paired"]={"completed_rungs":rungs,"common_epoch":max(
            [int(x.split("_")[0]) for x in rungs],default=0)}
        budget=STUDY/"active_local_budget.json"
        if budget.is_file():
            b=read(budget)
            active=b.get("active")
            state["active_runtime"]={"used_seconds":b.get("used_seconds"),
                "uncertain_tail_upper_bound_seconds":None if active is None else active.get("uncertain_tail_upper_bound_seconds"),
                "active":active is not None}
    return state

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--run",action="store_true")
    modes.add_argument("--stage0-probe",action="store_true")
    modes.add_argument("--identity",action="store_true")
    modes.add_argument("--status",action="store_true")
    modes.add_argument("--validate-launch",action="store_true")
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
    elif a.validate_launch:
        if not a.approval or not a.stage0 or not a.approval.is_file() or not a.stage0.is_file():
            p.error("launch validation requires explicit owner approval and fresh Stage 0 files")
        try:
            commit=require_clean_revision()
            source=source_identity(a.backend)
            target=target_identity()
            hours=verify_gate(a.approval,a.stage0,source=source,source_commit=commit,target=target,backend=a.backend)
        except Exception as exc:
            p.error(str(exc))
        print(json.dumps(dict(valid=True,source=source,source_commit=commit,target=target,
                              backend=a.backend,approved_gpu_hours=hours,formal_training_started=False)))
    elif a.approval or a.stage0:
        p.error("approval arguments only belong to guarded formal or validation entry")
    elif a.stage0_probe:
        stage0_probe(a.backend)
    elif a.identity:
        print(json.dumps(dict(source=source_identity(a.backend),source_commit=source_commit(),
                              target=target_identity(),backend=a.backend)))
    elif a.status:
        print(json.dumps(status_snapshot(),indent=2,ensure_ascii=False))
    else:
        print(json.dumps(load_plan(),indent=2))


if __name__=="__main__":
    main()
