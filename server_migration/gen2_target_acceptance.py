"""Real RTX 4060 Gen2 runner acceptance; disposable Train/Validation only.

This records engineering evidence, not an owner campaign approval or formal
Stage0 authorization. Existing formal gates remain active.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace
import hashlib
import subprocess
import threading

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import one_click_v11 as runner

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","pack","panel","checkpoint","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--max-minutes",type=float,default=100)
    p.add_argument("--epoch-architectures",nargs="+",choices=tuple(runner.V11_ARCHITECTURES),default=list(runner.V11_ARCHITECTURES))
    a=p.parse_args()
    if not 0<a.max_minutes<=360: p.error("Specify bounded local acceptance duration")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    deadline=time.monotonic()+60*a.max_minutes
    out=a.output.resolve()
    if out.is_relative_to(ROOT/"server_runs"):p.error("Disposable output only")
    out.mkdir(parents=True,exist_ok=False)
    result={"status":"RUNNING","scope":"engineering_acceptance_not_formal_stage0",
            "host":socket.gethostname(),"test_rruff_access":False,
            "start_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"checks":{}}
    def save():
        runner.write_json(out/"receipt.json",result)
    telemetry_stop=threading.Event()
    telemetry_error=[]
    def monitor():
        with (out/"telemetry.jsonl").open("w",encoding="utf8") as log:
            while not telemetry_stop.is_set():
                try:
                    keys=("temperature.gpu","memory.used","memory.total","utilization.gpu","power.draw")
                    raw=subprocess.check_output(["nvidia-smi","--query-gpu="+",".join(keys),"--format=csv,noheader,nounits"],text=True,timeout=10)
                    values=dict(zip(keys,[float(x.strip()) for x in raw.strip().split(",")]))
                    log.write(json.dumps({"time":time.time(),**values})+"\n");log.flush()
                    if values["temperature.gpu"]>=90:
                        telemetry_error.append("GPU temperature reached 90 C");return
                except Exception as e:
                    telemetry_error.append(repr(e));return
                telemetry_stop.wait(10)
    monitor_thread=threading.Thread(target=monitor,daemon=True)
    monitor_thread.start()
    def guard():
        if telemetry_error:raise RuntimeError("GPU telemetry stop: "+str(telemetry_error))
        if time.monotonic()>=deadline:raise TimeoutError("Local acceptance cap reached")
    def check(name,value):
        result["checks"][name]=value;save()
        print("ACCEPTANCE",name,json.dumps(value),flush=True)
    try:
        import numpy as np
        import torch
        from torch.nn import functional as F
        from xrd_robustness.packed_peak_store import PackedTrainStore
        from native_runner_adapter import NativePairedRunner,make_native_pool
        from benchmark_gpu_native_v11 import original_pair,_tree_equal
        from benchmark_gpu_learned_gradient import PIN,grads,geom
        from benchmark_gpu_pipeline import ordered_batches
        from xrd_robustness.peak_cache import load_peak_table
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Original BF16 CUDA execution required")
        torch.set_num_threads(1)
        libs=runner.ctx_libraries()
        np,torch,F,load_records,_,_,build_factory,Model,Config,Sampler,_=libs
        train,valid,_=runner.full_parent_disjoint_records(a.data,load_records(a.data))
        if len(train)!=108478 or len(valid)!=23245:raise RuntimeError("Frozen parent count mismatch")
        sim=json.loads((runner.XRD/"configs/simulation.v11_tch_pseudo_voigt.json").read_text(encoding="utf8"))
        args=SimpleNamespace(mode="stage0",train_backend="gpu-native-gen2",
            native_source_manifest=a.data,native_train_pack=a.pack,batch_size=16,microbatch_size=16,
            sampling_mode="epoch_shuffle",prefetch_workers=12,prefetch_batches=4,native_threads=1,
            worker_peak_cache=64,validation_bf16=False,hpo_steps=339000,confirm_steps=678000,
            final_steps=678000,eval_every=67800,trials=8,max_gpu_hours=12)
        science=runner.contract(args)
        result["gpu"]=torch.cuda.get_device_name(0)
        result["contract"]=science
        result["science_identity_sha256"]=runner.gradient_science_identity(science)
        save()
        store=PackedTrainStore(a.pack)
        if list(store.index)!=[r.material_id for r in train] or any(store.index[r.material_id]["label"]!=int(r.label) for r in train):
            raise RuntimeError("Pack canonical order/labels differ")
        check("train_pack",{"parents":len(train),"pack_manifest_sha256":runner.digest(a.pack/"pack_manifest.json"),
             "all_pack_array_hashes_verified":True,"source_manifest_sha256":runner.digest(a.data)})
        # Require a complete existing cache before invoking the original verifier.
        # It must not regenerate or mutate any frozen array.
        index=json.loads((a.panel/"panel_index.json").read_text(encoding="utf8"))
        if set(index["entries"])!=set(runner.VALIDATION_OOD_PROFILES):
            raise RuntimeError("Existing six-profile Validation cache required")
        if a.panel.name!="validation_panels_v11":raise ValueError("Unexpected Validation cache directory")
        panels,panel_sha=runner.prepare_validation_panels(valid,{},sim,libs,a.panel.parent,budget_check=guard)
        check("validation_cache",{"parents":len(valid),"profiles":len(panels),"canonical_index_sha256":panel_sha,
              "panel_file_sha256":runner.digest(a.panel/"panel_index.json")})
        if runner.digest(a.checkpoint)!=PIN:raise RuntimeError("Learned checkpoint identity mismatch")
        saved=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
        if saved["step"]!=25600:raise RuntimeError("Unexpected frozen learned state")
        model=Model(Config(model_id="18")).cuda().eval()
        model.load_state_dict(saved["model"],strict=True);del saved
        def fac(seed):return runner.factory(sim,seed,Sampler,build_factory)
        pool=make_native_pool(fac(20261110),a.pack,sim,train,science["native_train_backend"],
                              lane_factory=lambda:fac(20261110))
        rows=[]
        pool.resume()
        try:
            ref_fac=fac(20261110)
            for step,(records,epoch) in enumerate(ordered_batches(store,a.data,4)):
                guard()
                tables={r.material_id:load_peak_table(r.peak_table_path) for r in records}
                ref=original_pair(ref_fac,records,tables,epoch,step)
                pool.submit(step,records,epoch=epoch,global_step=step,profile="train")
                pair=tuple(x.numpy() if torch.is_tensor(x) else x for x in pool.get(step))
                if not all(np.array_equal(x,y) for x,y in zip(ref,pair)):
                    raise RuntimeError("Gen2 vs original physical spectrum mismatch")
                g0=grads(model,ref);g1=grads(model,ref);g2=grads(model,pair)
                rel=lambda x,y:float((x-y).norm()/x.norm())
                baseline=[rel(x,y) for x,y in zip(g0,g1)]
                actual=[rel(x,y) for x,y in zip(g0,g2)]
                z,w=geom(g0),geom(g2)
                rows.append({"step":step,"spectra_bitwise":True,"reference_repeat_rel_l2":baseline,
                             "gen2_rel_l2":actual,"ratio_abs_diff":abs(z[0]-w[0]),"cosine_abs_diff":abs(z[1]-w[1])})
        finally:
            pool.close()
        del model;gc.collect();torch.cuda.empty_cache()
        check("gradient_compatibility_probe",{"checkpoint_sha256":PIN,"batches":rows,
             "scope":"bounded sampled FP32 learned-state check; no new gradient gate"})
        # Instrument the original trial runner at real optimizer and Validation
        # boundaries. One deliberate budget pause must preserve pending Validation
        # and the exact last completed optimizer/RNG state.
        original_validate=runner.validate
        original_step=NativePairedRunner.step
        timings={"train_seconds":0.,"val_seconds":0.,"steps":0,"parents":0}
        class PauseAtValidation:
            armed=True
            reached=False
            def check(self,stage):return self.reached
            def request_stop(self,stage):pass
        pause=PauseAtValidation()
        active={"pause":False}
        def timely_validate(*av,**kw):
            if active["pause"] and pause.armed:
                pause.armed=False;pause.reached=True
                kw["budget_check"]()
            t=time.perf_counter()
            try:return original_validate(*av,**kw)
            finally:timings["val_seconds"]+=time.perf_counter()-t
        def counted_step(self,x,y,t):
            guard()
            ans=original_step(self,x,y,t)
            timings["steps"]+=1;timings["parents"]+=len(t)
            return ans
        runner.validate=timely_validate
        NativePairedRunner.step=counted_step
        def trial(arch,path,steps,*,interrupt=False):
            args.eval_every=steps
            args._cloud_budget=pause if interrupt else None
            active["pause"]=interrupt
            params=runner.v11_architecture_trial_params(arch,25.7305)
            return runner.trial_run("gpu_micro_smoke",params,20260711,steps,path,train,valid,{},sim,libs,args,
                        validation_panels=panels,validation_panel_index_sha256=panel_sha,session_deadline=deadline)
        try:
            steps=64
            reference=out/"resume_reference"; resumed=out/"resume_interrupted"
            trial("A0",reference,steps)
            try:
                trial("A0",resumed,steps,interrupt=True)
            except runner.V11BudgetPause:
                pass
            else:raise RuntimeError("Expected real pending-validation budget pause")
            loc=resumed/"trials/gpu_micro_smoke/last.pt"
            interrupted=torch.load(loc,map_location="cpu",weights_only=False)
            if interrupted["step"]!=steps or interrupted.get("pending_validation") is None:
                raise RuntimeError("Pending Validation was not checkpointed")
            del interrupted
            pause.reached=False
            before=timings["steps"]
            trial("A0",resumed,steps,interrupt=True)
            if timings["steps"]!=before:raise RuntimeError("Resume performed extra optimizer update")
            x=torch.load(reference/"trials/gpu_micro_smoke/last.pt",map_location="cpu",weights_only=False)
            y=torch.load(loc,map_location="cpu",weights_only=False)
            keys=("step","model","optimizer","history","pending_validation","numpy_rng_state")
            parity={key:_tree_equal(x[key],y[key]) for key in keys if key in x and key in y}
            if not all(parity.values()):raise RuntimeError("Real integrated resume parity mismatch: "+str(parity))
            if not all(k in parity for k in ("step","model","optimizer","history","pending_validation")):
                raise RuntimeError("Incomplete checkpoint parity evidence")
            del x,y
            check("integrated_resume",{"steps":steps,"no_extra_updates":True,"checkpoint_parity":parity})
            rates={}
            for arch in a.epoch_architectures:
                guard()
                t=time.perf_counter();val_before=timings["val_seconds"];step_before=timings["steps"];parent_before=timings["parents"]
                row=trial(arch,out/("full_epoch_"+arch),6780)
                elapsed=time.perf_counter()-t
                val_secs=timings["val_seconds"]-val_before
                if timings["steps"]-step_before!=6780 or timings["parents"]-parent_before!=108478:
                    raise RuntimeError("Full parent epoch incomplete")
                if row["completed_steps"]!=6780 or row["validation_unique_parents"]!=23245:
                    raise RuntimeError("Original trial runner did not complete")
                hist=json.loads((out/("full_epoch_"+arch)/"trials/gpu_micro_smoke/history.json").read_text(encoding="utf8"))
                if len(hist)!=1 or any(hist[0]["profiles"][p]["evaluation_parents"]!=23245 for p in runner.VALIDATION_OOD_PROFILES):
                    raise RuntimeError("Full Validation did not cover all parents and profiles")
                rates[arch]={"parents":108478,"steps":6780,"validation_profile_parents":139470,
                    "wall_seconds":elapsed,"validation_seconds":val_secs,
                    "train_rate_conservative":108478/(elapsed-val_secs),
                    "validation_rate":139470/val_secs,
                    "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30}
                check("full_epoch_"+arch,rates[arch])
                gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            if rates:
                t=[x["train_rate_conservative"] for x in rates.values()]
                v=[x["validation_rate"] for x in rates.values()]
                result["core_hours_with_30pct_reserve_range"]=[1.3*(97630200/max(t)+12552300/max(v))/3600,
                    1.3*(97630200/min(t)+12552300/min(v))/3600]
        finally:
            NativePairedRunner.step=original_step
            runner.validate=original_validate
        result["status"]="ENGINEERING_ACCEPTANCE_COMPLETE"
    except BaseException as e:
        result["status"]="FAILED_OR_PAUSED"
        result["error"]=repr(e)
        import traceback
        result["traceback"]=traceback.format_exc()
        raise
    finally:
        telemetry_stop.set()
        monitor_thread.join(timeout=12)
        result["ended_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
        save()
if __name__=="__main__":main()
