"""Bounded, resumable exploratory co-design pilot. Never formal HPO or Stage0.
Only frozen Train and six-profile Validation; every attempt is journaled.
New batch/LR/lambda configurations are explicitly distinct scientific variants.
"""
import argparse,hashlib,json,math,os,subprocess,sys,time,gc,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import numpy as np
import torch
from torch.nn import functional as F
from one_click_v11 import (V11_ARCHITECTURES,VALIDATION_OOD_PROFILES,
    full_parent_disjoint_records,loss_js,save_trial_checkpoint,restore_trial_checkpoint)
from native_runner_adapter import NativeRunnerPool,sha
from gen2_multilane import MultiLanePool
from gen2_physical import ParallelPhysicalPipeline
from gen2_pipeline import ExposurePipeline,LargeBatchGraph
from graph_paired_step import CudaGraphPairedStep
from gpu_native_train_pipeline import GpuNativeTrainPipeline
from train_microbatch import paired_optimizer_step
from validation_cached_fast import cached_probabilities
from v11_prefetch import sample_parent_indices
from xrd_robustness.packed_peak_store import PackedTrainStore
from xrd_robustness.training.runner import load_peak_records,build_online_view_factory
from xrd_robustness.physics import PhysicsParameterSampler
from xrd_robustness.models.ml4pxrd_resnet1d import ML4PXRDResNet1D,ML4PXRDResNet1DConfig
from xrd_robustness.evaluation.metrics import classification_metrics

SEED=20260711
ANCHOR=25.7305
EPOCH16=6780
CONFIGS=[dict(id=f"{arch}_b16_anchor",arch=arch,batch=16,lr=2e-4,weight=ANCHOR)
         for arch in ("A3","A0","A1","A2")]+[
    dict(id="A3_b32_sqrtlr",arch="A3",batch=32,lr=2e-4*math.sqrt(2),weight=ANCHOR),
    dict(id="A3_b64_sqrtlr",arch="A3",batch=64,lr=4e-4,weight=ANCHOR),
    dict(id="A3_b16_lambda6",arch="A3",batch=16,lr=2e-4,weight=6.),
    dict(id="A3_b16_lr2x",arch="A3",batch=16,lr=4e-4,weight=ANCHOR)]
class BudgetStop(RuntimeError):pass
def atomic(p,obj):
    t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8");t.replace(p)
def log(p,row):
    with p.open("a",encoding="utf8") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
def telemetry():
    keys=("temperature.gpu","power.draw","clocks.sm","clocks.mem","utilization.gpu","memory.used")
    x=subprocess.check_output(["nvidia-smi","--query-gpu="+",".join(keys),"--format=csv,noheader,nounits"],text=True,timeout=10)
    v=[float(y.strip()) for y in x.strip().split(",")]
    if len(v)!=len(keys):raise RuntimeError("GPU telemetry unavailable")
    return dict(zip(keys,v))
def make_pool(sim,store,backend,b):
    def fac():return build_online_view_factory(PhysicsParameterSampler.from_mapping({**sim,"run_seed":SEED}),sim)[0]
    if b!=16:return NativeRunnerPool(ExposurePipeline(fac(),store,sim["line_profile"],render_chunk=b))
    if backend=="lanestail2":
        return MultiLanePool([ParallelPhysicalPipeline(fac(),store,sim["line_profile"],workers=1,tail=True) for _ in range(2)])
    return NativeRunnerPool(GpuNativeTrainPipeline(fac(),store,sim["line_profile"]))
def load_panels(a,valid):
    idx=json.loads((a.panel/"panel_index.json").read_text(encoding="utf8"));i=idx["identity"]
    assert i["parent_count"]==len(valid)==23245
    assert i["source_manifest_sha256"]==sha(a.data)
    assert i["parent_ids_sha256"]==hashlib.sha256("\n".join(r.material_id for r in valid).encode()).hexdigest()
    assert i["profiles"]==list(VALIDATION_OOD_PROFILES)
    assert i["simulation_config_sha256"]==sha(a.data.parents[2]/"configs/simulation.v11_tch_pseudo_voigt.json")
    out={}
    for profile in VALIDATION_OOD_PROFILES:
        p=[a.panel/(profile+"."+v+".npy") for v in ("first","second")]
        assert [sha(x) for x in p]==idx["entries"][profile]["sha256"]
        out[profile]=tuple(np.load(x,mmap_mode="r",allow_pickle=False) for x in p)
        assert all(x.shape==(23245,3501) and x.dtype==np.float32 for x in out[profile])
    return out
def execute(a):
    torch.set_num_threads(1)
    assert torch.cuda.is_bf16_supported()
    start=time.time();report_path=a.output/"pilot.json";journal=a.output/"journal.jsonl"
    records,valid,_=full_parent_disjoint_records(a.data,load_peak_records(a.data))
    assert len(records)==108478 and len(valid)==23245
    store=PackedTrainStore(a.pack)
    assert list(store.index)==[r.material_id for r in records]
    assert store.receipt["source_manifest_sha256"]==sha(a.data) and store.receipt["all_source_hashes_and_shapes_verified"]
    panels=load_panels(a,valid);labels=[r.label for r in valid]
    sim=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    # Bind the full tracked+new implementation code, not private data.
    files=[p for p in (ROOT/"server_migration").glob("*.py")]
    files+=list((ROOT/"xrd_robustness/src/xrd_robustness").rglob("*.py"))
    files+=list((ROOT/"xrd_robustness/src/xrd_robustness").glob("*.cu"))
    identity={"engineering_only":True,"not_formal_hpo":True,"no_test_rruff":True,
        "source_hashes":{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)},
        "data":sha(a.data),"panel":sha(a.panel/"panel_index.json"),"pack":sha(a.pack/"pack_manifest.json"),
        "backend":a.backend,"seed":SEED,"configs":CONFIGS,"screen_epochs":2,"promote_epochs":4,
        "schedule":"100 reference epoch cosine, exposure indexed, 5% floor",
        "promotion":"top2 by epoch2 mean six-profile macro-F1 plus A3 anchor if absent; tie by ID",
        "validation":"full six frozen profiles FP32 batch16 every epoch; no held-out"}
    if report_path.exists():
        report=json.loads(report_path.read_text(encoding="utf8"))
        if report["identity"]!=identity:raise RuntimeError("Identity mismatch; no implicit restart")
        if report["status"]=="COMPLETE_EXPLORATORY_NOT_FORMAL_HPO":return
    else:
        report={"identity":identity,"started_at":start,"max_seconds":a.max_seconds,"trials":{},"promoted":None}
    deadline=min(report["started_at"]+report["max_seconds"],a.deadline)
    def save():atomic(report_path,report)
    def event(kind,**kw):
        log(journal,{"time":time.time(),"event":kind,**kw})
        print(kind,json.dumps(kw,allow_nan=False),flush=True)
    last_telemetry=0;hot=0
    def guard(trial,step):
        nonlocal last_telemetry,hot
        if time.time()>=deadline:raise BudgetStop("WALL_BUDGET")
        if time.time()-last_telemetry>=30:
            g=telemetry();last_telemetry=time.time()
            log(a.output/"telemetry.jsonl",{"time":last_telemetry,"trial":trial,"step":step,**g})
            hot=hot+1 if g["temperature.gpu"]>=85 else 0
            if g["temperature.gpu"]>=90 or hot>=3:raise BudgetStop("GPU_THERMAL_LIMIT")
    def trial(cfg,target):
        ident=cfg["id"];b=cfg["batch"];nper=(len(records)+b-1)//b
        d=a.output/ident;d.mkdir(exist_ok=True)
        row=report["trials"].setdefault(ident,{"config":cfg,"epochs":[],"attempts":[]})
        if len(row["epochs"])>=target:return
        attempt={"start":time.time(),"target_epochs":target,"resume_epoch":len(row["epochs"]),"status":"STARTED"}
        row["attempts"].append(attempt);save();event("ATTEMPT",trial=ident,**attempt)
        torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
        strides,kernel=V11_ARCHITECTURES[cfg["arch"]]
        m=ML4PXRDResNet1D(ML4PXRDResNet1DConfig(model_id="18",stage_transition_strides=strides,residual_kernel_size=kernel)).cuda().train()
        opt=torch.optim.AdamW(m.parameters(),lr=cfg["lr"],weight_decay=1e-4)
        rng=np.random.default_rng(SEED);perms={}
        contract={"engineering_pilot":identity,"config":cfg}
        # Only committed epochs may resume; an orphan checkpoint is not adopted.
        epoch0=len(row["epochs"])
        if epoch0:
            ck=d/row["epochs"][-1]["checkpoint"]
            assert sha(ck)==row["epochs"][-1]["checkpoint_sha256"]
            step,_,_,hist=restore_trial_checkpoint(ck,model=m,optimizer=opt,rng=rng,expected_contract=contract,device="cuda",torch=torch)
            assert step==epoch0*nper and len(hist)==epoch0
        pool=None
        try:
            for epoch in range(epoch0,target):
                guard(ident,epoch*nper)
                pool=make_pool(sim,store,a.backend,b);graph=None;nxt=epoch*nper
                loss_sum=np.zeros(4);seen=0;train0=time.time();torch.cuda.reset_peak_memory_stats()
                for step in range(epoch*nper,(epoch+1)*nper):
                    guard(ident,step)
                    while nxt<(epoch+1)*nper and len(pool.pending)<pool.prefetch_batches:
                        ix,ep=sample_parent_indices(rng,len(records),b,nxt,sampling_mode="epoch_shuffle",sampling_seed=SEED,permutation_cache=perms)
                        assert ep==epoch
                        refstep=ep*EPOCH16+(nxt%nper)*(b//16)
                        rows=[records[int(k)] for k in ix]
                        pool.pending[nxt]=[(tuple(rows),ep,refstep),None,None]
                        if not pool.paused:pool._launch(nxt)
                        nxt+=1
                    pair=pool.get(step)
                    x,y,t=tuple((v if torch.is_tensor(v) else torch.from_numpy(v).pin_memory()).to("cuda",non_blocking=True) for v in pair)
                    for g in opt.param_groups:
                        g["lr"]=cfg["lr"]*(.05+.95*.5*(1+math.cos(math.pi*(epoch*EPOCH16+(step%nper)*b/16)/(100*EPOCH16))))
                    if len(t)!=b:
                        pool.suspend();graph=None
                        metrics=paired_optimizer_step(m,opt,x,y,t,lambda_js=cfg["weight"],microbatch_size=b,loss_fn=loss_js,torch=torch,F=F,amp=True)
                    else:
                        if graph is None:
                            pool.suspend()
                            graph=CudaGraphPairedStep(m,opt,x,y,t,lambda_js=cfg["weight"],loss_fn=loss_js,amp=True) if b==16 else LargeBatchGraph(m,opt,x,y,t,loss_fn=loss_js,weight=cfg["weight"],micro=b)
                        pool.resume();metrics=graph(x,y,t)
                    torch.cuda.current_stream().synchronize()
                    if not np.isfinite(metrics).all():raise RuntimeError("Nonfinite training metrics")
                    loss_sum+=np.asarray(metrics)*len(t);seen+=len(t)
                    attempt["uncommitted_train_parents"]=seen
                    if (step+1)%512==0:
                        save();event("TRAIN_PROGRESS",trial=ident,epoch=epoch+1,step=step+1,parents=seen)
                assert seen==len(records)
                fallback=pool.fallbacks if isinstance(pool,MultiLanePool) else pool.pipeline.memory_bound_cpu_fallbacks
                pool.close();pool=None;graph=None
                train_s=time.time()-train0;v0=time.time();scores={}
                for profile,arr in panels.items():
                    attempted=0
                    def check_validation():
                        nonlocal attempted
                        guard(ident,(epoch+1)*nper)
                        count=min(16,len(valid)-attempted)
                        attempted+=count
                        attempt["validation_profile_parents_attempted"]=attempt.get("validation_profile_parents_attempted",0)+count
                        if attempted%1024==0:save()
                    event("VALIDATION_PROFILE_START",trial=ident,epoch=epoch+1,profile=profile)
                    probs=cached_probabilities(m,*arr,batch_size=16,use_bf16=False,optimized=False,budget_check=check_validation)
                    met=classification_metrics(labels,probs.argmax(1).tolist(),probabilities=probs,num_classes=7)
                    scores[profile]={k:float(met[k]) for k in ("macro_f1","accuracy","ece")}
                    save();event("VALIDATION_PROFILE",trial=ident,epoch=epoch+1,profile=profile,metrics=scores[profile],parents=len(valid))
                item={"epoch":epoch+1,"train_parents":seen,"train_seconds":train_s,"validation_seconds":time.time()-v0,
                    "train_parents_per_second":seen/train_s,"train_loss_ce_js_norm":(loss_sum/seen).tolist(),
                    "profiles":scores,"mean_macro_f1":float(np.mean([z["macro_f1"] for z in scores.values()])),
                    "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"fallback_batches":fallback}
                # Immutable unique file names avoid overwriting prior attempts.
                ck=d/f"epoch{epoch+1:02d}_attempt{len(row['attempts']):02d}.pt"
                save_trial_checkpoint(ck,model=m,optimizer=opt,step=(epoch+1)*nper,best=item["mean_macro_f1"],
                    best_step=(epoch+1)*nper,numpy_rng_state=rng.bit_generator.state,
                    history=row["epochs"]+[item],contract=contract,device="cuda",torch=torch)
                item.update(checkpoint=ck.name,checkpoint_sha256=sha(ck),committed_at=time.time())
                row["epochs"].append(item);attempt["uncommitted_train_parents"]=0;save();event("EPOCH_COMMITTED",trial=ident,**item)
            attempt["status"]="COMPLETE"
        except BaseException as e:
            attempt["status"]="STOPPED" if isinstance(e,BudgetStop) else "FAILED"
            attempt["error"]=str(e);event("TRIAL_STOP",trial=ident,error=str(e))
            raise
        finally:
            if pool is not None:pool.close()
            attempt["end"]=time.time();attempt["wall_seconds"]=attempt["end"]-attempt["start"]
            save();del m,opt;gc.collect();torch.cuda.empty_cache()
    report["status"]="RUNNING_EXPLORATORY_NOT_FORMAL_HPO";save()
    try:
        for c in CONFIGS:
            try:trial(c,2)
            except BudgetStop:raise
            except Exception as e:event("FAILED_CONFIGURATION",trial=c["id"],error=str(e))
        if report["promoted"] is None:
            eligible=[c for c in CONFIGS if len(report["trials"].get(c["id"],{}).get("epochs",[]))>=2]
            ranked=sorted(eligible,key=lambda c:(-report["trials"][c["id"]]["epochs"][1]["mean_macro_f1"],c["id"]))
            report["promoted"]=[c["id"] for c in ranked[:2]]
            if any(c["id"]=="A3_b16_anchor" for c in eligible) and "A3_b16_anchor" not in report["promoted"]:report["promoted"].append("A3_b16_anchor")
            save();event("PROMOTION",ids=report["promoted"],eligible=[c["id"] for c in eligible])
        for ident in report["promoted"]:
            try:trial(next(c for c in CONFIGS if c["id"]==ident),4)
            except BudgetStop:raise
            except Exception as e:event("FAILED_PROMOTION",trial=ident,error=str(e))
        report["status"]="COMPLETE_EXPLORATORY_NOT_FORMAL_HPO"
    except BudgetStop as e:
        report["status"]="STOPPED_BUDGET_OR_THERMAL";report["stop_reason"]=str(e)
    finally:
        report["wall_seconds_since_start"]=time.time()-report["started_at"]
        report["attempt_seconds_total"]=sum(q.get("wall_seconds",0) for r in report["trials"].values() for q in r["attempts"])
        report["committed_train_parents"]=sum(e["train_parents"] for r in report["trials"].values() for e in r["epochs"])
        report["committed_validation_profile_parents"]=sum(len(r["epochs"]) for r in report["trials"].values())*139470
        report["uncommitted_train_parents"]=sum(q.get("uncommitted_train_parents",0) for r in report["trials"].values() for q in r["attempts"])
        report["all_attempted_validation_profile_parents"]=sum(q.get("validation_profile_parents_attempted",0) for r in report["trials"].values() for q in r["attempts"])
        for r in report["trials"].values():
            elapsed=0.;t2a={}
            for e in r["epochs"]:
                elapsed+=e["train_seconds"]+e["validation_seconds"]
                e["cumulative_train_validation_seconds"]=elapsed
                for threshold in (.3,.4,.5,.6,.7):
                    if e["mean_macro_f1"]>=threshold:
                        t2a.setdefault(str(threshold),elapsed)
            r["time_to_macro_f1_threshold_seconds"]=t2a
            r["all_attempt_wall_seconds"]=sum(q.get("wall_seconds",0) for q in r["attempts"])
        report["formal_adoption_allowed"]=False
        save()
def main():
    p=argparse.ArgumentParser()
    for k in ("data","pack","panel","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--backend",choices=("gen1","lanestail2"),required=True)
    p.add_argument("--max-seconds",type=int,default=10800)
    p.add_argument("--deadline",type=float,required=True)
    a=p.parse_args()
    if not 600<=a.max_seconds<=14400 or not time.time()<a.deadline<=time.time()+21600:raise ValueError("Invalid pilot budget")
    a.output.mkdir(parents=True,exist_ok=True);lock=a.output/"active.lock"
    with lock.open("x",encoding="utf8") as f:f.write(str(os.getpid()))
    try:execute(a)
    finally:lock.unlink(missing_ok=True)
if __name__=="__main__":main()
