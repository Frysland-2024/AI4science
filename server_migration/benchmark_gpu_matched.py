"""Bounded, matched four-architecture CPU vs native adapter test, Train only."""
import argparse,copy,gc,json,math,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import numpy as np
import torch
from torch.nn import functional as F
from one_click_v11 import V11_ARCHITECTURES,V11_FIXED_OPTIMIZER,loss_js
from v11_prefetch import V11PairPrefetchPool,enqueue_train_lookahead
from train_microbatch import paired_optimizer_step
from native_runner_adapter import NativeRunnerPool,NativePairedRunner,sha
from gpu_native_train_pipeline import GpuNativeTrainPipeline
from xrd_robustness.packed_peak_store import PackedTrainStore
from xrd_robustness.training.runner import load_peak_records,build_online_view_factory
from xrd_robustness.physics import PhysicsParameterSampler
from xrd_robustness.models.ml4pxrd_resnet1d import ML4PXRDResNet1D,ML4PXRDResNet1DConfig
from one_click_v11 import full_parent_disjoint_records
from benchmark_gpu_native_v11 import _tree_equal

SEED=20260711
WEIGHT=25.7305
def probe(arch,backend,records,sim,store,steps,warmup):
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    strides,kernel=V11_ARCHITECTURES[arch]
    model=ML4PXRDResNet1D(ML4PXRDResNet1DConfig(model_id="18",
        stage_transition_strides=strides,residual_kernel_size=kernel)).cuda().train()
    opt=torch.optim.AdamW(model.parameters(),lr=V11_FIXED_OPTIMIZER["learning_rate"],
                            weight_decay=V11_FIXED_OPTIMIZER["weight_decay"])
    fac=build_online_view_factory(PhysicsParameterSampler.from_mapping({**sim,"run_seed":SEED}),sim)[0]
    if backend=="native":
        pool=NativeRunnerPool(GpuNativeTrainPipeline(fac,store,sim["line_profile"]))
        adapter=NativePairedRunner(model,opt,pool,lambda_js=WEIGHT,loss_fn=loss_js,F=F,amp=True)
    else:
        pool=V11PairPrefetchPool(sim,run_seed=SEED,workers=12,prefetch_batches=4,
                                 native_threads=1,max_cached_peaks=64)
    rng=np.random.default_rng(SEED);perms={};states={};next_submit=0
    history=[];times=[];wait=[];total=steps+warmup
    torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(total):
            t0=time.perf_counter()
            next_submit=enqueue_train_lookahead(pool,rng,records,batch_size=16,start_step=step,
                next_submit=next_submit,max_steps=total,committed_states=states,
                sampling_mode="epoch_shuffle",sampling_seed=SEED,permutation_cache=perms)
            pair=pool.get(step);states.pop(step)
            t1=time.perf_counter()
            x,y,t=(torch.from_numpy(a).pin_memory().to("cuda",non_blocking=True) for a in pair)
            for group in opt.param_groups:
                group["lr"]=2e-4*(.05+.95*.5*(1+math.cos(math.pi*step/(100*((108478+15)//16)))))
            if backend=="native":metrics=adapter.step(x,y,t)
            else:metrics=paired_optimizer_step(model,opt,x,y,t,lambda_js=WEIGHT,microbatch_size=16,
                       loss_fn=loss_js,torch=torch,F=F,amp=True)
            torch.cuda.synchronize()
            history.append(metrics)
            if step>=warmup:times.append(time.perf_counter()-t0);wait.append(t1-t0)
        # Full model and optimizer states compared, not just scalar loss.
        return ({"backend":backend,"parents_per_second":steps*16/sum(times),
                 "p95_step_ms":float(np.percentile(times,95)*1000),
                 "mean_input_wait_ms":float(np.mean(wait)*1000),
                 "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
                 "peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,
                 "measured_steps":steps,"warmup":warmup},history,
                 {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                 {k:({kk:{k2:(v2.detach().cpu().clone() if torch.is_tensor(v2) else v2)
                     for k2,v2 in vv.items()} for kk,vv in v.items()} if k=="state" else copy.deepcopy(v))
                  for k,v in opt.state_dict().items()})
    finally:
        pool.close()
        if backend=="native":del adapter
        del model,opt
        gc.collect();torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser()
    for key in ("data","pack","output"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--steps",type=int,default=128);p.add_argument("--warmup",type=int,default=8)
    a=p.parse_args()
    if not 32<=a.steps<=256 or not 4<=a.warmup<=16:raise ValueError("Bounded engineering only")
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_bf16_supported():raise RuntimeError("BF16 required")
    torch.set_num_threads(1)
    records,validation,_=full_parent_disjoint_records(a.data,load_peak_records(a.data))
    assert len(records)==108478 and len(validation)==23245
    store=PackedTrainStore(a.pack)
    assert list(store.index)==[r.material_id for r in records]
    assert store.receipt["source_manifest_sha256"]==sha(a.data)
    assert store.receipt["all_source_hashes_and_shapes_verified"]
    sim=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    report={"status":"ENGINEERING_ONLY_NOT_STAGE0","gpu":torch.cuda.get_device_name(),
            "train_only":True,"lambda":WEIGHT,"batch":16,"same_seed":SEED,
            "schedule":"original cosine horizon","results":[]}
    def save():
        t=a.output.with_suffix(".partial.json");t.write_text(json.dumps(report,indent=2),encoding="utf8");t.replace(a.output)
    for arch in V11_ARCHITECTURES:
        ref,h0,m0,o0=probe(arch,"cpu",records,sim,store,a.steps,a.warmup)
        new,h1,m1,o1=probe(arch,"native",records,sim,store,a.steps,a.warmup)
        result={"architecture":arch,"cpu":ref,"native":new,
                "speedup":new["parents_per_second"]/ref["parents_per_second"],
                "history_bitwise":bool(np.array_equal(h0,h1)),
                "model_bitwise":_tree_equal(m0,m1),"optimizer_bitwise":_tree_equal(o0,o1)}
        report["results"].append(result);save()
        print("MATCHED",json.dumps(result),flush=True)
    report["status"]="ENGINEERING_COMPLETE_NOT_STAGE0" if all(
        all(x[k] for k in ("history_bitwise","model_bitwise","optimizer_bitwise")) for x in report["results"]) else "PARITY_FAILED"
    save();print("COMPLETE",report["status"],flush=True)
if __name__=="__main__":main()
