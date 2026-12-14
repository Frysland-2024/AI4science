"""Provider-neutral target acceptance. Never author owner approval or open held-out scores."""
import argparse
import json
import math
import os
import tempfile
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import one_click_v11 as runner

ROOT=runner.ROOT
STUDY=ROOT/"server_runs/v11_a0_js_optuna"

def run_checked(argv, log, deadline):
    remaining=deadline-time.monotonic()
    if remaining<=0: raise TimeoutError("Stage 0 time cap reached")
    with log.open("x",encoding="utf8") as stream:
        subprocess.run(argv,stdout=stream,stderr=subprocess.STDOUT,check=True,cwd=ROOT,timeout=remaining)

def real_v11_resume_probe(train, sim, libs, guard):
    """Two disposable physical batches, exact replay of checkpoint and prefetch."""
    from v11_prefetch import V11PairPrefetchPool, sample_parent_indices
    from train_microbatch import paired_optimizer_step
    np,torch,F,_,_,_,_,Model,Config,_,_=libs
    device=torch.device("cuda")
    seed=20260711
    old_deterministic=torch.are_deterministic_algorithms_enabled()
    old_benchmark=torch.backends.cudnn.benchmark
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    def create():
        model=Model(Config(model_id="18")).to(device).train()
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
        return model,opt
    def render(rng,step):
        indices,epoch=sample_parent_indices(rng,len(train),16,step,sampling_mode="epoch_shuffle",sampling_seed=seed,permutation_cache={})
        chosen=[train[int(i)] for i in indices]
        pool=V11PairPrefetchPool(sim,run_seed=seed,workers=2,prefetch_batches=2,native_threads=1,max_cached_peaks=64)
        try:
            pool.submit(step,chosen,epoch=epoch,global_step=step,profile="train")
            a,b,y=pool.get(step)
        finally:
            pool.close()
        return a,b,y
    def step(model,opt,batch):
        guard()
        return paired_optimizer_step(model,opt,*(torch.from_numpy(x).to(device) for x in batch),
            lambda_js=4.0,microbatch_size=16,loss_fn=runner.loss_js,torch=torch,F=F,
            amp=torch.cuda.is_bf16_supported())
    def equal(x,y):
        if torch.is_tensor(x): return torch.equal(x.cpu(),y.cpu())
        if isinstance(x,dict): return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
        if isinstance(x,(list,tuple)): return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
        return x==y
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model,opt=create()
        rng=np.random.default_rng(seed)
        step(model,opt,render(rng,0))
        contract={"scope":"stage0_disposable_v11_resume_probe","batch":16}
        with tempfile.TemporaryDirectory() as td:
            checkpoint=Path(td)/"checkpoint.pt"
            runner.save_trial_checkpoint(checkpoint,model=model,optimizer=opt,step=1,best=0,best_step=0,
                numpy_rng_state=rng.bit_generator.state,history=[],contract=contract,device=device,torch=torch)
            expected_batch=render(rng,1)
            expected_loss=step(model,opt,expected_batch)
            resumed,resumed_opt=create()
            restored_rng=np.random.default_rng(0)
            restored=runner.restore_trial_checkpoint(checkpoint,model=resumed,optimizer=resumed_opt,rng=restored_rng,
                expected_contract=contract,device=device,torch=torch)
            if restored[0]!=1: raise RuntimeError("Stage 0 restored wrong optimizer step")
            actual_batch=render(restored_rng,1)
            if not all(np.array_equal(a,b) for a,b in zip(expected_batch,actual_batch)):
                raise RuntimeError("Stage 0 physical prefetch replay mismatch")
            actual_loss=step(resumed,resumed_opt,actual_batch)
            if expected_loss!=actual_loss or not equal(model.state_dict(),resumed.state_dict()) or not equal(opt.state_dict(),resumed_opt.state_dict()):
                raise RuntimeError("Stage 0 V11 resumed optimizer mismatch")
        return {"scope":"actual V11 ResNet, two physical Train batches, optimizer/checkpoint/RNG/prefetch replay",
                "exact_model_optimizer_and_loss_match":True,"parents_per_batch":16}
    finally:
        torch.use_deterministic_algorithms(old_deterministic)
        torch.backends.cudnn.benchmark=old_benchmark


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=128)
    p.add_argument("--max-minutes",type=float,required=True,help="Explicit bounded Stage 0 duration; not provider billing control")
    a=p.parse_args()
    if not math.isfinite(a.max_minutes) or not 0<a.max_minutes<=360: p.error("Stage 0 cap must be 0..360 minutes")
    deadline=time.monotonic()+60*a.max_minutes
    def guard():
        if time.monotonic()>=deadline: raise TimeoutError("Stage 0 time cap reached; billing not confirmed stopped")
    if not 32<=a.steps<=256: p.error("32..256 measured steps")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    np,torch,F,load_records,_,_,_,Model,Config,_,_=libs=runner.ctx_libraries()
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Actual single CUDA device required")
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    def record(name,value):
        path=out/(name+".json")
        runner.write_json(path,{"status":"PASS","check":name,**value})
        return path
    def command(name,args):
        log=out/(name+".log")
        run_checked([sys.executable,*map(str,args) ],log,deadline)
        return record(name,{"log_sha256":runner.digest(log)})
    plan=out/"plan.log"
    run_checked([sys.executable,str(ROOT/"server_migration/one_click_v11.py"),"--mode","plan"],plan,deadline)
    science=next(json.loads(x)["contract"] for x in plan.read_text(encoding="utf8").splitlines() if x.startswith("{") and json.loads(x).get("event")=="PLAN_ONLY")
    checks={}
    checks["peak_cache"]=command("peak_cache",[ROOT/"server_migration/verify_peak_cache.py","--root",ROOT])
    checks["cuda_train"]=command("cuda_train",[ROOT/"server_migration/windows_cuda_smoke.py","--batch-size","16"])
    parity=out/"resume_parity.log"
    run_checked([sys.executable,"-m","pytest","-q",str(ROOT/"server_migration/tests/test_v11_prefetch_pipeline.py"),"-k","cuda_interrupted_run_matches_uninterrupted_run","-rA"],parity,deadline)
    text=parity.read_text(encoding="utf8")
    if "1 passed" not in text or "1 skipped" in text: raise RuntimeError("CUDA resume test did not actually pass")
    bench=out/"train_throughput.json"
    run_checked([sys.executable,str(ROOT/"server_migration/benchmark_windows_v11.py"),"--cases","16:16","--warmup","16","--steps",str(a.steps),"--output",str(bench)],out/"train_throughput.log",deadline)
    result=json.loads(bench.read_text(encoding="utf8"))["results"][0]
    if result.get("status")!="PASS" or result["parents_measured"]!=a.steps*16: raise RuntimeError("Train benchmark incomplete")
    path=runner.XRD/"data/merged_154975_v11/training_records.v1.jsonl"
    train,valid,_=runner.full_parent_disjoint_records(path,load_records(path))
    sim=json.loads((runner.XRD/"configs/simulation.v11_tch_pseudo_voigt.json").read_text(encoding="utf8"))
    checks["resume_parity"]=record("resume_parity",{"log_sha256":runner.digest(parity),**real_v11_resume_probe(train,sim,libs,guard)})
    # This only reuses/builds frozen Validation, never Test or RRUFF.
    with runner.exclusive_file_lock(STUDY/".study.lock"):
        panels,index=runner.prepare_validation_panels(valid,{},sim,libs,STUDY,budget_check=guard)
        model=Model(Config(model_id="18")).to("cuda")
        torch.cuda.synchronize()
        started=time.monotonic()
        metrics=runner.validate(model,valid,{},None,torch.device("cuda"),libs,16,runner.VALIDATION_OOD_PROFILES,panels=panels,budget_check=guard)
        torch.cuda.synchronize()
        seconds=time.monotonic()-started
    if len(metrics)!=6 or any(v["evaluation_parents"]!=23245 or not all(math.isfinite(v[k]) for k in ("accuracy","macro_f1","ece")) for v in metrics.values()): raise RuntimeError("Full Validation acceptance incomplete")
    checks["full_validation"]=record("full_validation",{"parents":23245,"profiles":6,"panel_index_sha256":index,"disposable_model":True,"seconds":seconds})
    train_rate=float(result["parent_per_second"]); val_rate=23245*6/seconds
    if not all(math.isfinite(v) and v>0 for v in (train_rate,val_rate)): raise RuntimeError("Invalid throughput")
    checks["throughput"]=record("throughput",{"train_parents_per_second":train_rate,"validation_profile_parents_per_second":val_rate,"benchmark_sha256":runner.digest(bench)})
    receipt={"schema":"ai4science-target-stage0-v1","status":"PASS","hostname":socket.gethostname(),"gpu_name":torch.cuda.get_device_name(0),"batch_size_parents":16,"validation_parent_count":23245,"validation_profile_count":6,"runner_sha256":science["implementation_sha256"]["server_migration/one_click_v11.py"],"science_identity_sha256":runner.gradient_science_identity(science),"source_manifest_sha256":science["source_manifest_sha256"],"simulator_config_sha256":science["simulator_config_sha256"],"completed_at_utc":datetime.now(timezone.utc).isoformat(),"train_parents_per_second":train_rate,"validation_profile_parents_per_second":val_rate,"checks":{name:{"status":"PASS","path":path.name,"sha256":runner.digest(path)} for name,path in checks.items()}}
    guard()
    runner.write_json(out/"stage0.json",receipt)
    runner.verify_target_stage0_receipt(out/"stage0.json",science)
    print(json.dumps(receipt,indent=2))

if __name__=="__main__":
    from phase2_paired_plan import LEGACY_BLOCK
    raise SystemExit(LEGACY_BLOCK)
