"""Bounded real-Train pipeline benchmark with checkpoint/resume parity."""
import argparse,copy,hashlib,json,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import numpy as np
import torch
from torch.nn import functional as F
from xrd_robustness.packed_peak_store import PackedTrainStore
from xrd_robustness.training.runner import PeakRecord,build_online_view_factory
from xrd_robustness.physics import PhysicsParameterSampler
from xrd_robustness.peak_cache import load_peak_table
from graph_paired_step import CudaGraphPairedStep
from gpu_native_train_pipeline import GpuNativeTrainPipeline,OrderedNativePrefetch
from benchmark_gpu_native_v11 import setup,original_pair,cuda_tensors,_tree_equal
from one_click_v11 import loss_js,save_trial_checkpoint,restore_trial_checkpoint
from train_microbatch import paired_optimizer_step
from v11_prefetch import sample_parent_indices

SEED=20260711
BATCH=16

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def ordered_batches(store,data,total):
    ids=list(store.index)
    if len(ids)==108478:
        assert ids==sorted(ids)
        rng=np.random.default_rng(SEED);perms={}
        order=[]
        for step in range(total):
            idx,epoch=sample_parent_indices(rng,len(ids),16,step,sampling_mode="epoch_shuffle",
                       sampling_seed=SEED,permutation_cache=perms)
            order.append(([ids[int(i)] for i in idx],epoch))
    else:
        if total*16>len(ids):raise ValueError("Subset pack lacks benchmark records")
        order=[(ids[16*i:16*(i+1)],0) for i in range(total)]
    needed={mid for group,_ in order for mid in group}
    found={}
    for raw in data.open(encoding="utf8"):
        row=json.loads(raw)
        mid=row["material_id"]
        if mid in needed:
            assert row["split"]=="train" and row["label"]==store.index[mid]["label"]
            path=(data.parent/row["peak_table_path"]).resolve()
            assert path.is_relative_to((data.parent/"train").resolve())
            found[mid]=PeakRecord(mid,int(row["label"]),"train",path)
    assert set(found)==needed
    return [([found[mid] for mid in group],epoch) for group,epoch in order]

def build_graph(model,opt,pair):
    return CudaGraphPairedStep(model,opt,*cuda_tensors(pair),lambda_js=25.7305,
                    loss_fn=loss_js,amp=torch.cuda.is_bf16_supported())

def run_candidate(pipeline,batches,*,overlap,warmup,measure=True):
    model,opt=setup()
    current=pipeline.render(*batches[0],0)
    graph=build_graph(model,opt,current)
    stages=[];history=[]
    torch.cuda.reset_peak_memory_stats()
    with OrderedNativePrefetch(pipeline) as queue:
        for step,(rows,epoch) in enumerate(batches):
            t0=time.perf_counter()
            if overlap and step+1<len(batches):
                queue.submit(*batches[step+1],step+1)
            x,y,t=cuda_tensors(current)
            history.append(graph(x,y,t))
            t1=time.perf_counter()
            if step+1<len(batches):
                current=queue.get(step+1) if overlap else pipeline.render(*batches[step+1],step+1)
            t2=time.perf_counter()
            if step>=warmup:stages.append((t1-t0,t2-t1,t2-t0))
    a=np.asarray(stages)
    return {"overlap":overlap,"parents":len(stages)*16,
            "parents_per_second":len(stages)*16/a[:,2].sum(),
            "train_and_transfer_ms":float(a[:,0].mean()*1000),
            "next_batch_wait_ms":float(a[:,1].mean()*1000),
            "p95_step_ms":float(np.percentile(a[:,2],95)*1000),
            "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
            "peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30},history,model,opt

def checkpoint_parity(pipeline,factory,batches,store,outdir):
    pairs=[];bitwise=0
    for step,(rows,epoch) in enumerate(batches[:8]):
        for r in rows:
            assert sha(r.peak_table_path)==store.index[r.material_id]["source_sha256"]
        tables={r.material_id:load_peak_table(r.peak_table_path) for r in rows}
        ref=original_pair(factory,rows,tables,epoch,step)
        new=pipeline.render(rows,epoch,step)
        assert all(np.array_equal(x,y) for x,y in zip(ref,new))
        bitwise+=len(rows)*2
        pairs.append(cuda_tensors(ref))
    ref,opt=setup()
    refhistory=[paired_optimizer_step(ref,opt,*p,lambda_js=25.7305,microbatch_size=16,
                  loss_fn=loss_js,torch=torch,F=F,amp=torch.cuda.is_bf16_supported()) for p in pairs]
    refstate={k:v.detach().cpu().clone() for k,v in ref.state_dict().items()}
    refopt=copy.deepcopy(opt.state_dict())
    del ref,opt
    model,opt=setup()
    history=[];rng=np.random.default_rng(SEED)
    contract={"engineering_only":True,"backend":"native-fp64-packed-graph-candidate"}
    save_s=restore_s=0.;checkpoint_bytes=0
    with tempfile.TemporaryDirectory(prefix="gpu_native_checkpoint_",dir=outdir) as temp:
        checkpoint=Path(temp)/"resume.pt"
        for start,stop in ((0,4),(4,8)):
            if start:
                del graph,model,opt
                model,opt=setup();t0=time.perf_counter()
                step,best,best_step,restored=restore_trial_checkpoint(checkpoint,model=model,
                    optimizer=opt,rng=rng,expected_contract=contract,device="cuda",torch=torch)
                restore_s=time.perf_counter()-t0
                assert step==start and restored==history
            current=pipeline.render(*batches[start],start)
            before_rng=torch.cuda.get_rng_state_all()
            graph=build_graph(model,opt,current)
            assert all(torch.equal(a,b) for a,b in zip(before_rng,torch.cuda.get_rng_state_all()))
            with OrderedNativePrefetch(pipeline) as queue:
                for step in range(start,stop):
                    if step+1<stop:queue.submit(*batches[step+1],step+1)
                    history.append(graph(*cuda_tensors(current)))
                    if step+1<stop:current=queue.get(step+1)
            if stop==4:
                t0=time.perf_counter()
                save_trial_checkpoint(checkpoint,model=model,optimizer=opt,step=stop,best=0.,
                      best_step=0,numpy_rng_state=rng.bit_generator.state,history=history,
                      contract=contract,device="cuda",torch=torch)
                save_s=time.perf_counter()-t0;checkpoint_bytes=checkpoint.stat().st_size
    return {"train_spectra_bitwise":bitwise,"steps":len(history),
            "history_bitwise":bool(np.array_equal(np.asarray(refhistory),np.asarray(history))),
            "model_bitwise":_tree_equal(refstate,model.state_dict()),
            "optimizer_bitwise":_tree_equal(refopt,opt.state_dict()),
            "checkpoint_save_seconds":save_s,"checkpoint_restore_seconds":restore_s,
            "checkpoint_bytes":checkpoint_bytes,"uses_original_checkpoint_helpers":True}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True);p.add_argument("--pack",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--steps",type=int,default=128)
    p.add_argument("--warmup",type=int,default=8);p.add_argument("--skip-checkpoint",action="store_true")
    a=p.parse_args()
    if not 8<=a.steps<=256 or not 1<=a.warmup<=16:raise ValueError("Bounded engineering probe")
    torch.set_num_threads(1)
    t0=time.perf_counter();store=PackedTrainStore(a.pack)
    assert sha(a.data)==store.receipt["source_manifest_sha256"]
    batches=ordered_batches(store,a.data,a.steps+a.warmup)
    cfg=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    fac=build_online_view_factory(PhysicsParameterSampler.from_mapping({**cfg,"run_seed":SEED}),cfg)[0]
    pipeline=GpuNativeTrainPipeline(fac,store,cfg["line_profile"])
    report={"status":"ENGINEERING_ONLY_NOT_STAGE0","gpu":torch.cuda.get_device_name(),
            "pack_parents":len(store.index),"pack_and_membership_seconds":time.perf_counter()-t0,
            "train_batch":16,"lambda":25.7305,"no_test_rruff":True,
            "measured_steps":a.steps,"warmup":a.warmup,"results":[]}
    def save():a.output.write_text(json.dumps(report,indent=2),encoding="utf8")
    if not a.skip_checkpoint:
        report["checkpoint_parity"]=checkpoint_parity(pipeline,fac,batches,store,a.output.parent)
        print("CHECKPOINT",json.dumps(report["checkpoint_parity"]),flush=True);save()
    result0,h0,m0,o0=run_candidate(pipeline,batches,overlap=False,warmup=a.warmup)
    report["results"].append(result0);print("PIPELINE",json.dumps(result0),flush=True);save()
    result1,h1,m1,o1=run_candidate(pipeline,batches,overlap=True,warmup=a.warmup)
    report["results"].append(result1);print("PIPELINE",json.dumps(result1),flush=True);save()
    report["overlap_history_exact"]=bool(np.array_equal(np.asarray(h0),np.asarray(h1)))
    report["overlap_model_exact"]=_tree_equal(m0.state_dict(),m1.state_dict())
    report["overlap_optimizer_exact"]=_tree_equal(o0.state_dict(),o1.state_dict())
    report["status"]="ENGINEERING_PROBE_COMPLETE_NOT_STAGE0"
    save();print("COMPLETE",json.dumps(report),flush=True)

if __name__=="__main__":main()
