"""Bounded full-Train engineering benchmark; never starts HPO or held-out evaluation."""
import argparse, gc, json, time, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import numpy as np
import torch
from benchmark_gpu_pipeline import ordered_batches,sha,build_graph
from benchmark_gpu_native_v11 import original_pair,cuda_tensors
from one_click_v11 import V11_ARCHITECTURES
from xrd_robustness.packed_peak_store import PackedTrainStore
from xrd_robustness.training.runner import build_online_view_factory
from xrd_robustness.physics import PhysicsParameterSampler
from xrd_robustness.peak_cache import load_peak_table
from gpu_native_train_pipeline import GpuNativeTrainPipeline,OrderedNativePrefetch
from xrd_robustness.models.ml4pxrd_resnet1d import ML4PXRDResNet1D,ML4PXRDResNet1DConfig

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--pack",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=512)
    p.add_argument("--parity-batches",type=int,default=32)
    a=p.parse_args()
    if not 32<=a.steps<=1024 or not 1<=a.parity_batches<=64:
        raise ValueError("Bounded engineering probe only")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 required for this parity-tested candidate")
    torch.set_num_threads(1)
    store=PackedTrainStore(a.pack)
    assert len(store.index)==108478 and store.receipt["all_source_hashes_and_shapes_verified"]
    assert sha(a.data)==store.receipt["source_manifest_sha256"]
    batches=ordered_batches(store,a.data,a.steps+16)
    cfg=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    factory=build_online_view_factory(PhysicsParameterSampler.from_mapping({**cfg,"run_seed":20260711}),cfg)[0]
    pipeline=GpuNativeTrainPipeline(factory,store,cfg["line_profile"])
    report={"status":"ENGINEERING_ONLY_NOT_STAGE0","no_test_rruff":True,
            "gpu":torch.cuda.get_device_name(),"parents":len(store.index),
            "parity_spectra":0,"results":[]}
    def save():a.output.write_text(json.dumps(report,indent=2),encoding="utf8")
    for step,(rows,epoch) in enumerate(batches[:a.parity_batches]):
        tables={r.material_id:load_peak_table(r.peak_table_path) for r in rows}
        assert all(sha(r.peak_table_path)==store.index[r.material_id]["source_sha256"] for r in rows)
        # Different deterministic perturbation contexts, still Train only.
        e=epoch+step%7;s=step+17717
        ref=original_pair(factory,rows,tables,e,s)
        candidate=pipeline.render(rows,e,s)
        assert all(np.array_equal(x,y) for x,y in zip(ref,candidate)),f"Parity failure at batch {step}"
        report["parity_spectra"]+=len(rows)*2
    save()
    print("FULL_PACK_PARITY",report["parity_spectra"],flush=True)
    for arch,(stride,kernel) in V11_ARCHITECTURES.items():
        torch.manual_seed(20260711)
        torch.cuda.manual_seed_all(20260711)
        model=ML4PXRDResNet1D(ML4PXRDResNet1DConfig(model_id="18",
             stage_transition_strides=stride,residual_kernel_size=kernel)).cuda().train()
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
        current=pipeline.render(*batches[0],0)
        graph=build_graph(model,opt,current)
        times=[];waits=[]
        torch.cuda.reset_peak_memory_stats()
        with OrderedNativePrefetch(pipeline) as queue:
            for step in range(len(batches)):
                start=time.perf_counter()
                if step+1<len(batches):queue.submit(*batches[step+1],step+1)
                metrics=graph(*cuda_tensors(current))
                if not np.isfinite(metrics).all():raise RuntimeError("Nonfinite metrics")
                middle=time.perf_counter()
                if step+1<len(batches):current=queue.get(step+1)
                end=time.perf_counter()
                if step>=16:
                    times.append(end-start);waits.append(end-middle)
        result={"architecture":arch,"steps":len(times),"parents":len(times)*16,
                "parents_per_second":len(times)*16/sum(times),
                "next_batch_wait_ms":float(np.mean(waits)*1000),
                "p95_step_ms":float(np.percentile(times,95)*1000),
                "first_half_parents_per_s":16*(len(times)//2)/sum(times[:len(times)//2]),
                "second_half_parents_per_s":16*(len(times)-len(times)//2)/sum(times[len(times)//2:]),
                "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
                "peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30}
        report["results"].append(result);save()
        print("SUSTAINED",json.dumps(result),flush=True)
        del graph,opt,model,current
        gc.collect();torch.cuda.empty_cache()
    report["status"]="ENGINEERING_COMPLETE_NOT_STAGE0";save()
    print("COMPLETE",json.dumps(report),flush=True)

if __name__=="__main__":main()
