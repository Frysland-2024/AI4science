"""Bounded Gen2 Train-only candidate screen and end-to-end audit.

No HPO, model selection, Validation or held-out scoring. All reports contain
only aggregate engineering metrics, not model weights or private spectra.
"""
import argparse,copy,gc,json,math,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import numpy as np
import torch
from torch.nn import functional as F
from one_click_v11 import V11_ARCHITECTURES,loss_js,full_parent_disjoint_records
from v11_prefetch import enqueue_train_lookahead
from native_runner_adapter import NativeRunnerPool,NativePairedRunner,sha
from gpu_native_train_pipeline import GpuNativeTrainPipeline
from graph_paired_step import CudaGraphPairedStep
from gen2_step import GuardedClipGraph
from xrd_robustness.packed_peak_store import PackedTrainStore
from xrd_robustness.training.runner import load_peak_records,build_online_view_factory
from xrd_robustness.physics import PhysicsParameterSampler
from xrd_robustness.models.ml4pxrd_resnet1d import ML4PXRDResNet1D,ML4PXRDResNet1DConfig
from benchmark_gpu_native_v11 import _tree_equal
from train_microbatch import paired_optimizer_step
SEED=20260711
WEIGHT=25.7305
EPOCH=6780
VARIANTS=("gen1","clip","clip_fused","clip_capturable","clip_priority","gen1_priority")

class CandidateAdapter(NativePairedRunner):
    def __init__(self,*args,kind,**kwargs):
        super().__init__(*args,**kwargs)
        self.kind=kind
    def step(self,x,y,t):
        if len(t)!=16:
            return super().step(x,y,t)
        if self.graph is None:
            self.pool.suspend()
            cls=GuardedClipGraph if self.kind.startswith("clip") else CudaGraphPairedStep
            self.graph=cls(self.model,self.optimizer,x,y,t,lambda_js=self.weight,
                           loss_fn=self.loss_fn,amp=True)
        self.pool.resume()
        return self.graph(x,y,t)

def setup(arch,kind):
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    strides,kernel=V11_ARCHITECTURES[arch]
    m=ML4PXRDResNet1D(ML4PXRDResNet1DConfig(model_id="18",
        stage_transition_strides=strides,residual_kernel_size=kernel)).cuda().train()
    kw={}
    if kind=="clip_fused":kw["fused"]=True
    if kind=="clip_capturable":kw["capturable"]=True
    return m,torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4,**kw)

def snapshot(m,opt):
    def cpu(x):
        if torch.is_tensor(x):return x.detach().cpu().clone()
        if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
        if isinstance(x,list):return [cpu(v) for v in x]
        if isinstance(x,tuple):return tuple(cpu(v) for v in x)
        return copy.deepcopy(x)
    return cpu(m.state_dict()),cpu(opt.state_dict())

def delta(a,b):
    n=d=0.;mx=0.
    for k in a:
        x=a[k].double();y=b[k].double()
        d+=float((x-y).square().sum());n+=float(x.square().sum())
        mx=max(mx,float((x-y).abs().max()))
    return {"model_relative_l2":math.sqrt(d/max(n,1e-30)),"max_parameter_abs":mx}

def run(arch,kind,records,sim,store,steps,warmup,*,isolated=False,local_sync=False):
    m,opt=setup(arch,kind)
    fac=build_online_view_factory(PhysicsParameterSampler.from_mapping({**sim,"run_seed":SEED}),sim)[0]
    pipe=GpuNativeTrainPipeline(fac,store,sim["line_profile"])
    if kind.endswith("priority"):
        pipe.stream=torch.cuda.Stream(priority=0)
        # Render at normal priority, use high-priority training stream.
    stream=torch.cuda.Stream(priority=-1) if kind.endswith("priority") else torch.cuda.current_stream()
    pool=NativeRunnerPool(pipe)
    adapter=CandidateAdapter(m,opt,pool,lambda_js=WEIGHT,loss_fn=loss_js,F=F,amp=True,kind=kind)
    rng=np.random.default_rng(SEED);perms={};states={};nxt=0
    total=steps+warmup;hist=[];times=[];wait=[];counts=[];transfers=[];model_ms=[]
    torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(total):
            start=time.perf_counter()
            nxt=enqueue_train_lookahead(pool,rng,records,batch_size=16,start_step=step,
                next_submit=nxt,max_steps=total,committed_states=states,
                sampling_mode="epoch_shuffle",sampling_seed=SEED,permutation_cache=perms)
            pair=pool.get(step);states.pop(step);t1=time.perf_counter()
            with torch.cuda.stream(stream):
                x,y,t=(torch.from_numpy(a).pin_memory().to("cuda",non_blocking=True) for a in pair)
                for g in opt.param_groups:
                    g["lr"]=2e-4*(.05+.95*.5*(1+math.cos(math.pi*step/(100*EPOCH))))
                t2=time.perf_counter()
                metrics=adapter.step(x,y,t)
                if local_sync:stream.synchronize()
                else:torch.cuda.synchronize()
            end=time.perf_counter()
            if not np.isfinite(metrics).all():raise RuntimeError("Nonfinite engineering metrics")
            hist.append(metrics)
            if step>=warmup:
                times.append(end-start);wait.append(t1-start);transfers.append(t2-t1);model_ms.append(end-t2);counts.append(len(t))
            if steps>=EPOCH and (step+1)%512==0:
                print("EPOCH_PROGRESS",arch,kind,step+1,total,flush=True)
        a,b=snapshot(m,opt)
        half=len(times)//2
        return {"architecture":arch,"variant":kind,"parents":sum(counts),
            "steps":steps,"warmup":warmup,"parents_per_second":sum(counts)/sum(times),
            "p95_ms":float(np.percentile(times,95)*1000),
            "input_wait_ms":float(np.mean(wait)*1000),
            "transfer_submit_ms":float(np.mean(transfers)*1000),
            "step_and_sync_ms":float(np.mean(model_ms)*1000),
            "first_half_rate":sum(counts[:half])/sum(times[:half]),
            "second_half_rate":sum(counts[half:])/sum(times[half:]),
            "fallback_batches":pipe.memory_bound_cpu_fallbacks,
            "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
            "peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,
            "local_sync":local_sync},hist,a,b
    finally:
        pool.close()
        del adapter,m,opt
        gc.collect();torch.cuda.empty_cache()

def profile_isolated(records,sim,store):
    fac=build_online_view_factory(PhysicsParameterSampler.from_mapping({**sim,"run_seed":SEED}),sim)[0]
    pipe=GpuNativeTrainPipeline(fac,store,sim["line_profile"])
    from v11_prefetch import sample_parent_indices
    from xrd_robustness.gpu_renderer_v11 import finish_view_fast
    from xrd_robustness.gpu_renderer_v11_cuda import render_cuda_batch
    from xrd_robustness.packed_peak_store import prepare_packed_view
    rng=np.random.default_rng(SEED);perms={}
    pairs=[];physical=[]
    for step in range(40):
        ids,epoch=sample_parent_indices(rng,len(records),16,step,sampling_mode="epoch_shuffle",
                                        sampling_seed=SEED,permutation_cache=perms)
        rows=[records[int(i)] for i in ids]
        t0=time.perf_counter()
        tables={r.material_id:store[r.material_id] for r in rows}
        views=[prepare_packed_view(fac,tables[r.material_id],r.material_id,epoch,step,v,sim["line_profile"])
               for v in (1,2) for r in rows]
        t1=time.perf_counter()
        raw=render_cuda_batch(views,sim["line_profile"]).cpu().numpy()
        t2=time.perf_counter()
        done=np.stack([finish_view_fast(a,v) for a,v in zip(raw,views,strict=True)])
        t3=time.perf_counter()
        pairs.append((torch.from_numpy(done[:16]).cuda(),torch.from_numpy(done[16:]).cuda(),
                      torch.tensor([r.label for r in rows],device="cuda")))
        if step>=8:physical.append([t1-t0,t2-t1,t3-t2])
    m,opt=setup("A3","gen1")
    g=CudaGraphPairedStep(m,opt,*pairs[0],lambda_js=WEIGHT,loss_fn=loss_js,amp=True)
    timings=[]
    for step in range(96):
        x,y,t=pairs[step%len(pairs)]
        start=time.perf_counter()
        g.first.copy_(x);g.second.copy_(y);g.labels.copy_(t)
        g.graph.replay();torch.cuda.current_stream().synchronize();a=time.perf_counter()
        assert bool(torch.isfinite(g.loss).item());b=time.perf_counter()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),10.,error_if_nonfinite=True)
        torch.cuda.current_stream().synchronize();c=time.perf_counter()
        opt.step();torch.cuda.current_stream().synchronize();d=time.perf_counter()
        torch.stack((g.loss.detach(),g.ce.detach(),g.js.detach(),norm.detach())).cpu().tolist()
        e=time.perf_counter()
        if step>=8:timings.append([a-start,b-a,c-b,d-c,e-d])
    return {"note":"isolated serialized timing, not additive concurrent critical path",
        "physical_mean_ms":dict(zip(("prepare","render_and_d2h","finish"),(np.mean(physical,0)*1000).tolist())),
        "model_mean_ms":dict(zip(("copies_forward_backward","loss_guard","clip_guard","adamw","metric_copy"),(np.mean(timings,0)*1000).tolist()))}

def main():
    p=argparse.ArgumentParser()
    for key in ("data","pack","output"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--mode",choices=("screen","matched","epoch"),default="screen")
    p.add_argument("--candidate",choices=VARIANTS,default="clip")
    p.add_argument("--steps",type=int,default=128)
    p.add_argument("--local-sync",action="store_true")
    a=p.parse_args()
    if not 32<=a.steps<=512:raise ValueError("Bounded screen")
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(1)
    records,val,_=full_parent_disjoint_records(a.data,load_peak_records(a.data))
    assert len(records)==108478 and len(val)==23245
    store=PackedTrainStore(a.pack)
    assert list(store.index)==[r.material_id for r in records]
    assert store.receipt["source_manifest_sha256"]==sha(a.data)
    assert store.receipt["all_source_hashes_and_shapes_verified"]
    sim=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    report={"status":"ENGINEERING_ONLY_NOT_STAGE0","train_only":True,"mode":a.mode,
        "seed":SEED,"lambda":WEIGHT,"batch":16,"results":[],"gpu":torch.cuda.get_device_name()}
    def save():
        t=a.output.with_suffix(".partial.json");t.write_text(json.dumps(report,indent=2),encoding="utf8");t.replace(a.output)
    if a.mode=="screen":
        report["isolated"]=profile_isolated(records,sim,store);save()
        print("ISOLATED",json.dumps(report["isolated"]),flush=True)
    for arch in (["A3"] if a.mode!="matched" else list(V11_ARCHITECTURES)):
        steps=EPOCH if a.mode=="epoch" else a.steps
        warmup=0 if a.mode=="epoch" else 8
        base,h,m,o=run(arch,"gen1",records,sim,store,steps,warmup,local_sync=a.local_sync)
        print("GEN1",json.dumps(base),flush=True)
        report["results"].append({"baseline":base});save()
        variants=VARIANTS[1:] if a.mode=="screen" else (a.candidate,)
        for kind in variants:
            try:
                r,h2,m2,o2=run(arch,kind,records,sim,store,steps,warmup,local_sync=a.local_sync)
                result={"baseline":base,"candidate":r,"speedup":r["parents_per_second"]/base["parents_per_second"],
                        "history_bitwise":bool(np.array_equal(h,h2)),"model_bitwise":_tree_equal(m,m2),
                        "optimizer_bitwise":_tree_equal(o,o2),**delta(m,m2)}
            except Exception as e:
                import traceback
                result={"baseline":base,"variant":kind,"error":str(e),"traceback":traceback.format_exc()}
            report["results"].append(result);save()
            print("CANDIDATE",json.dumps(result),flush=True)
    report["status"]="ENGINEERING_SCREEN_COMPLETE_NOT_STAGE0";save()
if __name__=="__main__":main()
