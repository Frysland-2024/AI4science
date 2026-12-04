"""Bounded Train-only experimental GPU backend profiling, never formal HPO."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import copy
import statistics

# Use the independent worktree's code, but the original immutable local data.
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"xrd_robustness/src"))
sys.path.insert(0,str(ROOT/"server_migration"))
import numpy as np
import torch
from torch.nn import functional as F
from xrd_robustness.gpu_renderer_v11 import (
    prepare_view, render_raw_batch, finish_view, finish_view_fast, render_pairs, orientation_fast)
from xrd_robustness.simulator_v11 import render_tch_pseudo_voigt_peaks
from xrd_robustness.gpu_renderer_v11_cuda import render_cuda_batch
from xrd_robustness.simulator import SimulationGrid
from xrd_robustness.peak_cache import load_peak_table
from xrd_robustness.training.runner import load_peak_records, build_online_view_factory
from xrd_robustness.physics import PhysicsParameterSampler
from xrd_robustness.models.ml4pxrd_resnet1d import ML4PXRDResNet1D, ML4PXRDResNet1DConfig
from one_click_v11 import full_parent_disjoint_records, loss_js
from v11_prefetch import sample_parent_indices
from train_microbatch import paired_optimizer_step
from graph_paired_step import CudaGraphPairedStep
from xrd_robustness.packed_peak_store import pack_train, PackedTrainStore, prepare_packed_view

SEED=20260711
BATCH=16

def joint_step(model,opt,first,second,labels,*,weight=60.,amp=True):
    """Candidate joint forward; unchanged effective parents, CE/JS, clip and step."""
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
        a,b=model(torch.cat((first,second),dim=0))["logits"].split(len(labels))
        loss,ce,js=loss_js(a,b,labels,weight,torch,F)
    if not bool(torch.isfinite(loss).item()):raise RuntimeError("Nonfinite objective")
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
    opt.step()
    return torch.stack((loss.detach(),ce.detach(),js.detach(),norm.detach())).cpu().tolist()

def setup(seed=SEED):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model=ML4PXRDResNet1D(ML4PXRDResNet1DConfig(model_id="18")).to("cuda").train()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    return model,opt

def original_pair(factory,rows,tables,epoch,step):
    pairs=[factory.make_pair_from_peaks(tables[r.material_id],material_id=r.material_id,
        split="train",epoch=epoch,global_step=step,profile="train") for r in rows]
    return np.stack([x.first.xrd for x in pairs]),np.stack([x.second.xrd for x in pairs]),np.asarray([r.label for r in rows],dtype=np.int64)

def raw_cpu(v,config):
    return render_tch_pseudo_voigt_peaks(v.positions,v.intensities,SimulationGrid().values,
        v.params.fwhm_deg,line_profile=config,crystallite_size_nm=v.size_nm,
        microstrain=v.strain,normalize=False)

def cuda_tensors(pair):
    return tuple(torch.as_tensor(x,device="cuda") for x in pair)

def error(a,b):
    diff=np.abs(a.astype(np.float64)-b.astype(np.float64))
    return {"max_abs":float(diff.max(initial=0.)),"mean_abs":float(diff.mean()),
            "relative_l2":float(np.linalg.norm(diff)/max(np.linalg.norm(a.astype(np.float64)),1e-30)),
            "bitwise":bool(np.array_equal(a,b))}

def check_grad(pair):
    """Same frozen inputs, independent seeded models; no data selection."""
    x,y,t=cuda_tensors(pair)
    model,opt=setup()
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    rows=[]
    for amp in (False,True):
        grads=[]
        vals=[]
        for joint in (False,True):
            model.load_state_dict(state)
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
                if joint:a,b=model(torch.cat((x,y)))["logits"].split(len(t))
                else:a,b=model(x)["logits"],model(y)["logits"]
                loss,ce,js=loss_js(a,b,t,25.7305,torch,F)
            loss.backward()
            grads.append(torch.cat([p.grad.detach().reshape(-1).float().cpu() for p in model.parameters() if p.grad is not None]))
            vals.append([float(v.detach().cpu()) for v in (loss,ce,js)])
        delta=grads[0]-grads[1]
        rows.append({"amp":amp,"loss_reference":vals[0],"loss_joint":vals[1],
            "grad_rel_l2":float(delta.norm()/grads[0].norm().clamp_min(1e-30)),
            "grad_cosine":float(torch.dot(grads[0].double(),grads[1].double())/(grads[0].double().norm()*grads[1].double().norm())),
            "grad_max_abs":float(delta.abs().max())})
    return rows

def parity(factory,batches,tables,config):
    stats={}
    for engine,precision,fast in [("torch","float64",False),("torch","float64",True),("cuda","float64",True),("cuda","float32",True)]:
        renderer=render_cuda_batch if engine=="cuda" else render_raw_batch
        key=f"{engine}_{precision}_orientation_{fast}"
        report={"pairs":0,"raw_max_relative_l2":0.,"raw_max_abs":0.,"raw_equal":0,
                "spectra_equal":0,"spectra_max_abs":0.,"spectra_max_relative_l2":0.,
                "repeat_equal":True}
        for step,(rows,epoch) in enumerate(batches[:8]):
            views=[prepare_view(factory,tables[r.material_id],r.material_id,epoch,step,v,config,
                                fast_orientation=fast) for v in (1,2) for r in rows]
            ref=original_pair(factory,rows,tables,epoch,step)
            raw=renderer(views,config,precision=precision).cpu().numpy()
            again=renderer(views,config,precision=precision).cpu().numpy()
            report["repeat_equal"] &= bool(np.array_equal(raw,again))
            rendered=np.stack([finish_view(a,v) for a,v in zip(raw,views,strict=True)])
            ref_concat=np.concatenate(ref[:2])
            for i,v in enumerate(views):
                # For vectorized orientation, compare against original CPU preparation too.
                k=i%len(rows); view_id=1+i//len(rows)
                original=prepare_view(factory,tables[rows[k].material_id],rows[k].material_id,
                                      epoch,step,view_id,config,fast_orientation=False)
                e=error(raw_cpu(original,config),raw[i])
                f=error(ref_concat[i],rendered[i])
                report["raw_max_relative_l2"]=max(report["raw_max_relative_l2"],e["relative_l2"])
                report["raw_max_abs"]=max(report["raw_max_abs"],e["max_abs"])
                report["raw_equal"]+=int(e["bitwise"])
                report["spectra_equal"]+=int(f["bitwise"])
                report["spectra_max_abs"]=max(report["spectra_max_abs"],f["max_abs"])
                report["spectra_max_relative_l2"]=max(report["spectra_max_relative_l2"],f["relative_l2"])
            report["pairs"]+=len(rows)
        stats[key]=report
        print("PARITY",key,json.dumps(report),flush=True)
    return stats

def profile_variant(factory,batches,tables,config,variant,warmup,packed=None):
    model,opt=setup()
    torch.cuda.reset_peak_memory_stats()
    samples=[]
    stages=[]
    losses=[]
    graph=None
    for step,(rows,epoch) in enumerate(batches):
        t0=time.perf_counter()
        if variant=="cpu_serial":
            pair=original_pair(factory,rows,tables,epoch,step)
            prepare=render=0.
            finish=time.perf_counter()-t0
        elif variant.startswith(("hybrid","cuda")):
            renderer=render_cuda_batch if variant.startswith("cuda") else render_raw_batch
            prec="float32" if "32" in variant else "float64"
            if "packed" in variant:
                batch_tables={r.material_id:packed[r.material_id] for r in rows}
                views=[prepare_packed_view(factory,batch_tables[r.material_id],r.material_id,
                    epoch,step,v,config) for v in (1,2) for r in rows]
            else:
                views=[prepare_view(factory,tables[r.material_id],r.material_id,epoch,step,v,config,
                    fast_orientation=True) for v in (1,2) for r in rows]
            t1=time.perf_counter()
            raw=renderer(views,config,precision=prec).cpu().numpy()
            t2=time.perf_counter()
            finish_fn=finish_view_fast if ("fast" in variant or "packed" in variant or "graph" in variant) else finish_view
            done=np.stack([finish_fn(a,v) for a,v in zip(raw,views,strict=True)])
            n=len(rows)
            pair=done[:n],done[n:],np.asarray([r.label for r in rows],dtype=np.int64)
            t3=time.perf_counter()
            prepare=t1-t0;render=t2-t1;finish=t3-t2
        else:raise ValueError(variant)
        t3=time.perf_counter()
        x,y,t=cuda_tensors(pair)
        if "graph" in variant:
            if graph is None:
                graph=CudaGraphPairedStep(model,opt,x,y,t,lambda_js=60.,loss_fn=loss_js,
                    amp=torch.cuda.is_bf16_supported())
            result=graph(x,y,t)
        elif variant.endswith("joint"):
            result=joint_step(model,opt,x,y,t,amp=torch.cuda.is_bf16_supported())
        else:
            result=paired_optimizer_step(model,opt,x,y,t,lambda_js=60.,microbatch_size=16,
                loss_fn=loss_js,torch=torch,F=F,amp=torch.cuda.is_bf16_supported())
        torch.cuda.synchronize()
        end=time.perf_counter()
        if step>=warmup:
            samples.append(end-t0); stages.append([prepare,render,finish,end-t3]);losses.append(result[0])
    a=np.asarray(stages)
    row={"variant":variant,"measured_steps":len(samples),"parents":len(samples)*BATCH,
         "parents_per_second":len(samples)*BATCH/sum(samples),
         "p95_step_s":float(np.percentile(samples,95)),
         "stage_mean_ms":dict(zip(("prepare","gpu_render","cpu_finish","model_and_transfer"),(a.mean(0)*1000).tolist())),
         "gpu_peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
         "gpu_peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,"last_loss":losses[-1]}
    print("BENCHMARK",json.dumps(row),flush=True)
    return row


def packed_parity(factory,batches,tables,packed,config):
    out={"pairs":0,"seed_and_params_equal":True,"raw_equal":0,"finished_equal":0,
         "raw_max_abs":0.,"finished_max_abs":0.,"fast_finish_equal":0,
         "orientation_max_rel_l2":0.,"repeat_equal":True}
    for step,(rows,epoch) in enumerate(batches[:16]):
        ref=original_pair(factory,rows,tables,epoch,step)
        reference_views=[prepare_view(factory,tables[r.material_id],r.material_id,epoch,step,v,config,
                                      fast_orientation=False) for v in (1,2) for r in rows]
        candidate=[prepare_packed_view(factory,packed[r.material_id],r.material_id,epoch,step,v,config)
                   for v in (1,2) for r in rows]
        raw=render_cuda_batch(candidate,config).cpu().numpy()
        out["repeat_equal"] &= np.array_equal(raw,render_cuda_batch(candidate,config).cpu().numpy())
        for i,(v,rv) in enumerate(zip(candidate,reference_views,strict=True)):
            out["seed_and_params_equal"] &= bool(v.seed==rv.seed and v.params==rv.params
                  and v.size_nm==rv.size_nm and v.strain==rv.strain)
            out["orientation_max_rel_l2"]=max(out["orientation_max_rel_l2"],
                    error(rv.intensities,v.intensities)["relative_l2"])
            rr=raw_cpu(rv,config)
            e=error(rr,raw[i])
            out["raw_equal"]+=int(e["bitwise"]);out["raw_max_abs"]=max(out["raw_max_abs"],e["max_abs"])
            done=finish_view_fast(raw[i],v)
            f=error(np.concatenate(ref[:2])[i],done)
            out["finished_equal"]+=int(f["bitwise"]);out["finished_max_abs"]=max(out["finished_max_abs"],f["max_abs"])
            out["fast_finish_equal"]+=int(np.array_equal(finish_view(raw[i],v),done))
        out["pairs"]+=len(rows)
    return out


def _tree_equal(a,b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(_tree_equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):
        return type(a)==type(b) and len(a)==len(b) and all(_tree_equal(x,y) for x,y in zip(a,b))
    return a==b


def graph_resume_parity(factory,batches,tables,config):
    import io
    amp=torch.cuda.is_bf16_supported()
    # Six disposable real Train steps; compare full parameter/optimizer states.
    pairs=[cuda_tensors(original_pair(factory,rows,tables,epoch,i))
           for i,(rows,epoch) in enumerate(batches[:6])]
    ref_model,ref_opt=setup()
    reference=[]
    for x,y,t in pairs:
        reference.append(paired_optimizer_step(ref_model,ref_opt,x,y,t,lambda_js=25.7305,
            microbatch_size=16,loss_fn=loss_js,torch=torch,F=F,amp=amp))
    ref_state={k:v.detach().cpu().clone() for k,v in ref_model.state_dict().items()}
    ref_optimizer=copy.deepcopy(ref_opt.state_dict())
    del ref_model,ref_opt
    results={}
    for resume in (False,True):
        try:
            model,opt=setup()
            graph=CudaGraphPairedStep(model,opt,*pairs[0],lambda_js=25.7305,loss_fn=loss_js,amp=amp)
            history=[]
            for i,(x,y,t) in enumerate(pairs):
                if i==3 and resume:
                    f=io.BytesIO()
                    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"step":i,
                        "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all()},f)
                    del graph,model,opt
                    f.seek(0)
                    state=torch.load(f,weights_only=True)
                    model,opt=setup()
                    model.load_state_dict(state["model"])
                    opt.load_state_dict(state["optimizer"])
                    torch.set_rng_state(state["cpu_rng"]);torch.cuda.set_rng_state_all(state["cuda_rng"])
                    assert state["step"]==i
                    graph=CudaGraphPairedStep(model,opt,x,y,t,lambda_js=25.7305,
                        loss_fn=loss_js,amp=amp)
                history.append(graph(x,y,t))
            results[str(resume)]={"model_bitwise":_tree_equal(ref_state,model.state_dict()),
                "optimizer_bitwise":_tree_equal(ref_optimizer,opt.state_dict()),
                "history_exact":bool(np.array_equal(np.asarray(reference),np.asarray(history))),
                "history_max_abs":float(np.max(np.abs(np.asarray(reference)-np.asarray(history)))),
                "max_parameter_abs":max(float((v.cpu()-ref_state[k]).abs().max())
                       for k,v in model.state_dict().items()),
                "steps":len(history)}
            del graph,model,opt
        except Exception as exc:
            import traceback
            results[str(resume)]={"error":str(exc),"traceback":traceback.format_exc()}
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=64)
    p.add_argument("--warmup",type=int,default=8)
    p.add_argument("--variants",default="cuda64,cuda32")
    p.add_argument("--skip-parity",action="store_true")
    p.add_argument("--packed-cache",type=Path)
    p.add_argument("--check-packed",action="store_true")
    a=p.parse_args()
    if not 8<=a.steps<=256 or not 1<=a.warmup<=16:raise ValueError("Bounded probe only")
    torch.set_num_threads(1)
    cfg=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    factory=build_online_view_factory(PhysicsParameterSampler.from_mapping({**cfg,"run_seed":SEED}),cfg)[0]
    config=cfg["line_profile"]
    start=time.perf_counter()
    # Membership check only; no Validation spectra and no held-out Test or RRUFF access.
    records=load_peak_records(a.data)
    train,valid,_=full_parent_disjoint_records(a.data,records)
    assert len(train)==108478 and len(valid)==23245
    rng=np.random.default_rng(SEED);perm={}
    batches=[]
    for i in range(a.steps+a.warmup):
        idx,epoch=sample_parent_indices(rng,len(train),BATCH,i,sampling_mode="epoch_shuffle",
            sampling_seed=SEED,permutation_cache=perm)
        batches.append(([train[int(k)] for k in idx],epoch))
    t1=time.perf_counter()
    chosen={r.material_id:r for rows,_ in batches for r in rows}
    tables={k:load_peak_table(r.peak_table_path) for k,r in chosen.items()}
    report={"status":"ENGINEERING_ONLY_NOT_STAGE0","gpu":torch.cuda.get_device_name(),
            "train_parents_available":len(train),"validation_scored":False,"test_rruff_access":False,
            "warmup":a.warmup,"measured_steps":a.steps,"effective_batch":BATCH,
            "lambda_benchmark_only":60.,"manifest_seconds":t1-start,
            "preload_seconds":time.perf_counter()-t1,"preloaded_parents":len(tables),
            "peak_count_max":max(len(t.positions) for t in tables.values()),"results":[]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def save():a.output.write_text(json.dumps(report,indent=2),encoding="utf8")
    print("INPUTS",json.dumps(report),flush=True);save()
    packed=None
    if a.packed_cache:
        if not a.packed_cache.exists():
            report["pack_build"]=pack_train(chosen.values(),a.packed_cache,a.data,max_seconds=600)
        packed=PackedTrainStore(a.packed_cache)
        if not set(chosen).issubset(packed.index):
            raise ValueError("Packed data does not contain benchmark parents")
        report["pack_parents"]=len(packed.index)
        save()
    if a.check_packed:
        if packed is None:raise ValueError("Packed cache required")
        report["packed_parity"]=packed_parity(factory,batches,tables,packed,config)
        print("PACKED_PARITY",json.dumps(report["packed_parity"]),flush=True);save()
        report["graph_resume_parity"]=graph_resume_parity(factory,batches,tables,config)
        print("GRAPH_RESUME",json.dumps(report["graph_resume_parity"]),flush=True);save()
    if not a.skip_parity:
        report["parity"]=parity(factory,batches,tables,config);save()
        report["joint_gradient_parity"]=check_grad(original_pair(factory,*[batches[0][0],tables,batches[0][1],0]))
        print("GRADIENT",json.dumps(report["joint_gradient_parity"]),flush=True);save()
    for variant in a.variants.split(","):
        try:
            report["results"].append(profile_variant(factory,batches,tables,config,variant,a.warmup,packed))
        except Exception as exc:
            import traceback
            row={"variant":variant,"status":"FAILED","error":str(exc),"traceback":traceback.format_exc()}
            report["results"].append(row)
            print("VARIANT_FAILED",json.dumps(row),flush=True)
        save()
    report["status"]="ENGINEERING_PROBE_COMPLETE_NOT_STAGE0";save()
    print("COMPLETE",str(a.output),flush=True)

if __name__=="__main__":
    main()
