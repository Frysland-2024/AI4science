"""Equal-exposure engineering screen; larger effective batches are scientific variants."""
import argparse,copy,gc,json,math,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import numpy as np
import torch
from benchmark_gen2 import setup,snapshot,delta,SEED,WEIGHT,EPOCH
from benchmark_gpu_native_v11 import _tree_equal
from gen2_pipeline import ExposurePipeline,PinnedPipeline,LargeBatchGraph
from graph_paired_step import CudaGraphPairedStep
from gen2_step import GuardedClipGraph
from gen2_physical import ParallelPhysicalPipeline
from gen2_multilane import MultiLanePool
from gen2_workspace_pipeline import WorkspacePipeline
from gen2_lut_pipeline import LutPipeline
from gen2_resident_pipeline import ResidentPipeline
from gpu_native_train_pipeline import GpuNativeTrainPipeline
from native_runner_adapter import NativeRunnerPool,sha
from v11_prefetch import sample_parent_indices
from one_click_v11 import loss_js,full_parent_disjoint_records
from train_microbatch import paired_optimizer_step
from xrd_robustness.packed_peak_store import PackedTrainStore
from xrd_robustness.training.runner import load_peak_records,build_online_view_factory
from xrd_robustness.physics import PhysicsParameterSampler
from torch.nn import functional as F

def run(arch,name,batch,micro,chunk,records,sim,store,exposures,*,lr_scale=1.,full_epoch=False):
    m,opt=setup(arch,"gen1")
    fac=build_online_view_factory(PhysicsParameterSampler.from_mapping({**sim,"run_seed":SEED}),sim)[0]
    if name=="gen1" or name=="local":
        pipe=GpuNativeTrainPipeline(fac,store,sim["line_profile"])
    elif name.startswith(("lanes","workspace","lut","resident")):
        pipe=None
    elif name.startswith(("tail","parallel")):
        workers=int(name[-1])
        pipe=ParallelPhysicalPipeline(fac,store,sim["line_profile"],workers=workers,tail=name.startswith("tail"))
    elif name in ("pinned","pinned_clip"):
        pipe=PinnedPipeline(fac,store,sim["line_profile"])
    else:
        pipe=ExposurePipeline(fac,store,sim["line_profile"],render_chunk=chunk)
    if name.startswith(("lanes","workspace","lut","resident")):
        count=int(name[-1])
        pipes=[];extra={}
        if name.startswith("resident"):
            t_resident=time.perf_counter()
            # Copy the read-only mmap, not a mutable tensor alias.
            extra["resident"]=torch.tensor(np.asarray(store.arrays["positions"]),dtype=torch.float64,device="cuda")
            print("RESIDENT_INIT",extra["resident"].numel()*8,time.perf_counter()-t_resident,flush=True)
        for _ in range(count):
            factory=build_online_view_factory(PhysicsParameterSampler.from_mapping({**sim,"run_seed":SEED}),sim)[0]
            cls=ResidentPipeline if name.startswith("resident") else WorkspacePipeline if name.startswith("workspace") else LutPipeline if name.startswith("lut") else ParallelPhysicalPipeline
            pipes.append(cls(factory,store,sim["line_profile"],workers=1,tail="tail" in name,**extra))
        pool=NativeRunnerPool(pipes[0]) if count==1 else MultiLanePool(pipes)
        pipe=pipes[0]
    else:pool=NativeRunnerPool(pipe)
    nper=(len(records)+batch-1)//batch
    steps=nper if full_epoch else exposures//batch
    warm=0 if full_epoch else max(4,128//batch)
    rng=np.random.default_rng(SEED);perms={};nxt=0;graph=None
    times=[];counts=[];hist=[];wait=[];period=[];start_all=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    def enqueue(step):
        nonlocal nxt
        while nxt<steps and len(pool.pending)<pool.prefetch_batches:
            ids,epoch=sample_parent_indices(rng,len(records),batch,nxt,
                sampling_mode="epoch_shuffle",sampling_seed=SEED,permutation_cache=perms)
            refstep=epoch*EPOCH+(nxt%nper)*(batch//16)
            rows=[records[int(i)] for i in ids]
            # NativeRunnerPool insists key==step; use a direct queue key here
            # and retain the reference RNG context in render arguments.
            pool.pending[nxt]=[(tuple(rows),epoch,refstep),None,None]
            if not pool.paused:pool._launch(nxt)
            nxt+=1
    try:
        for step in range(steps):
            start=time.perf_counter();enqueue(step);pair=pool.get(step);mid=time.perf_counter()
            x,y,t=tuple((a if torch.is_tensor(a) else torch.from_numpy(a).pin_memory()).to("cuda",non_blocking=True) for a in pair)
            for g in opt.param_groups:
                # Same exposure-indexed schedule; different effective batch is
                # explicitly a changed optimization protocol.
                g["lr"]=2e-4*lr_scale*(.05+.95*.5*(1+math.cos(math.pi*(step*batch/16)/(100*EPOCH))))
            if len(t)!=batch:
                pool.suspend();graph=None
                metrics=paired_optimizer_step(m,opt,x,y,t,lambda_js=WEIGHT,microbatch_size=micro,
                    loss_fn=loss_js,torch=torch,F=F,amp=True)
            else:
                if graph is None:
                    pool.suspend()
                    if batch==16:
                        cls=GuardedClipGraph if name=="pinned_clip" else CudaGraphPairedStep
                        graph=cls(m,opt,x,y,t,lambda_js=WEIGHT,loss_fn=loss_js,amp=True)
                    else:
                        graph=LargeBatchGraph(m,opt,x,y,t,loss_fn=loss_js,weight=WEIGHT,micro=micro)
                pool.resume()
                metrics=graph(x,y,t)
            if name=="gen1":torch.cuda.synchronize()
            else:torch.cuda.current_stream().synchronize()
            if not np.isfinite(metrics).all():raise RuntimeError("nonfinite metrics")
            end=time.perf_counter()
            hist.append(metrics)
            if step>=warm:
                times.append(end-start);counts.append(len(t));wait.append(mid-start)
            if full_epoch and (step+1)%512==0:
                print("EPOCH_PROGRESS",arch,name,step+1,steps,round(time.monotonic()-start_all,1),flush=True)
            if time.monotonic()-start_all>1500:raise TimeoutError("bounded trial")
        a,b=snapshot(m,opt)
        # Loss by equal parent exposure; no held-out metric or model selection.
        block=max(1,512//batch)
        loss_blocks=[np.mean(np.asarray(hist[i:i+block]),axis=0).tolist()
            for i in range(0,len(hist),block)]
        return {"architecture":arch,"variant":name,"batch":batch,"micro":micro,"physical_chunk":chunk,
            "lr_scale":lr_scale,"effective_batch_protocol_change":batch!=16 or lr_scale!=1,
            "steps":steps,"measured_parents":sum(counts),"parents_per_second":sum(counts)/sum(times),
            "mean_wait_ms":float(np.mean(wait)*1000),"p95_ms":float(np.percentile(times,95)*1000),
            "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
            "peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,
            "fallback_batches":pool.fallbacks if isinstance(pool,MultiLanePool) else pipe.memory_bound_cpu_fallbacks,"loss_blocks_512_parents":loss_blocks,
            "wall_seconds":time.monotonic()-start_all},hist,a,b
    finally:
        pool.close()
        if not isinstance(pool,MultiLanePool) and hasattr(pipe,'close'):pipe.close()
        del graph,m,opt;gc.collect();torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser()
    for k in ("data","pack","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--mode",choices=("screen","physics","lanes","memory","matched","epoch"),default="screen")
    p.add_argument("--candidate",choices=("local","pinned","pinned_clip","tail1","tail2","tail4","parallel2","parallel4","lanes2","lanes3","lanestail2","workspace1","workspace2","workspace3","lut2","resident2"),default="pinned")
    p.add_argument("--exposures",type=int,default=4096)
    a=p.parse_args()
    if not 2048<=a.exposures<=16384 or a.exposures%128:raise ValueError("bounded equal exposure count")
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(1)
    records,val,_=full_parent_disjoint_records(a.data,load_peak_records(a.data))
    assert len(records)==108478 and len(val)==23245
    store=PackedTrainStore(a.pack)
    assert list(store.index)==[r.material_id for r in records]
    assert store.receipt["source_manifest_sha256"]==sha(a.data) and store.receipt["all_source_hashes_and_shapes_verified"]
    sim=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    report={"status":"ENGINEERING_ONLY_NOT_STAGE0","mode":a.mode,"train_only":True,"no_test_rruff":True,
            "same_parent_order_and_reference_batch16_contexts":True,"results":[]}
    def save():
        t=a.output.with_suffix(".partial.json");t.write_text(json.dumps(report,indent=2),encoding="utf8");t.replace(a.output)
    for arch in (list(("A0","A1","A2","A3")) if a.mode=="matched" else ["A3"]):
        base,h,m,o=run(arch,"gen1",16,16,16,records,sim,store,a.exposures,full_epoch=a.mode=="epoch")
        report["results"].append({"baseline":base});save();print("GEN1",json.dumps(base),flush=True)
        variants=[("local",16,16,16,1.),("pinned",16,16,16,1.),("pinned_clip",16,16,16,1.),
                  ("batch32",32,32,32,1.),("batch64",64,64,64,1.),("batch128",128,128,128,1.),
                  ("batch64_accum16",64,16,64,1.),("batch64_sqrtlr",64,64,64,2.)] if a.mode=="screen" else [(a.candidate,16,16,16,1.)]
        if a.mode=="physics":
            variants=[(name,16,16,16,1.) for name in ("tail1","tail2","tail4","parallel2","parallel4")]
        if a.mode=="lanes":
            variants=[(name,16,16,16,1.) for name in ("lanes2","lanes3","lanestail2")]
        if a.mode=="memory":
            variants=[(name,16,16,16,1.) for name in ("lanestail2","workspace1","workspace2","workspace3","lut2","resident2")]
        for name,b,micro,chunk,lr in variants:
            try:
                r,h2,m2,o2=run(arch,name,b,micro,chunk,records,sim,store,a.exposures,lr_scale=lr,full_epoch=a.mode=="epoch")
                item={"baseline":base,"candidate":r,"speedup":r["parents_per_second"]/base["parents_per_second"]}
                if b==16:
                    item.update(history_bitwise=bool(np.array_equal(h,h2)),model_bitwise=_tree_equal(m,m2),
                                optimizer_bitwise=_tree_equal(o,o2),**delta(m,m2))
            except Exception as e:
                import traceback
                item={"variant":name,"error":str(e),"traceback":traceback.format_exc()}
            report["results"].append(item);save();print("CANDIDATE",json.dumps(item),flush=True)
    report["status"]="ENGINEERING_COMPLETE_NOT_STAGE0";save()
if __name__=="__main__":main()
