"""Bounded compatibility probe at pinned learned A0 state; no new lambda gate."""
import argparse, json, math, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import numpy as np
import torch
from torch.nn import functional as F
from benchmark_gpu_pipeline import ordered_batches,sha
from benchmark_gpu_native_v11 import original_pair,cuda_tensors
from one_click_v11 import loss_js
from xrd_robustness.packed_peak_store import PackedTrainStore
from xrd_robustness.training.runner import build_online_view_factory
from xrd_robustness.physics import PhysicsParameterSampler
from xrd_robustness.peak_cache import load_peak_table
from xrd_robustness.models.ml4pxrd_resnet1d import ML4PXRDResNet1D,ML4PXRDResNet1DConfig
from gpu_native_train_pipeline import GpuNativeTrainPipeline

PIN="d7ebd5c742c4bec63171f019aad1516e49ce5407bb9b22377a8b4c663ae85f4a"

def grads(model,pair):
    a,b,y=cuda_tensors(pair)
    params=tuple(p for n,p in model.named_parameters() if p.requires_grad and not n.startswith(("embedding.","head.")))
    ce_acc=[torch.zeros_like(p,dtype=torch.float32) for p in params]
    js_acc=[torch.zeros_like(p,dtype=torch.float32) for p in params]
    for pos in range(0,len(y),4):
        stop=min(pos+4,len(y))
        _,ce,js=loss_js(model(a[pos:stop])["logits"].float(),
                       model(b[pos:stop])["logits"].float(),y[pos:stop],0.,torch,F)
        gce=torch.autograd.grad(ce,params,retain_graph=True,allow_unused=True)
        gjs=torch.autograd.grad(js,params,allow_unused=True)
        with torch.no_grad():
            for i,(x,z) in enumerate(zip(gce,gjs)):
                if x is not None:ce_acc[i].add_(x.float(),alpha=(stop-pos)/len(y))
                if z is not None:js_acc[i].add_(z.float(),alpha=(stop-pos)/len(y))
    return [torch.cat([x.detach().flatten() for x in group]).cpu().double() for group in (ce_acc,js_acc)]

def geom(g):
    ce,js=g
    return float(js.norm()/ce.norm()),float(torch.dot(ce,js)/(ce.norm()*js.norm()))

def main():
    p=argparse.ArgumentParser()
    for key in ("data","pack","checkpoint","output"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    if sha(a.checkpoint)!=PIN:raise RuntimeError("Untrusted checkpoint digest")
    # The existing frozen project checkpoint is explicitly pinned before unpickling.
    saved=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    if saved["step"]!=25600:raise RuntimeError("Wrong pinned state")
    model=ML4PXRDResNet1D(ML4PXRDResNet1DConfig(model_id="18")).cuda()
    model.load_state_dict(saved["model"],strict=True);model.eval()
    del saved
    store=PackedTrainStore(a.pack);assert sha(a.data)==store.receipt["source_manifest_sha256"]
    cfg=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    fac=build_online_view_factory(PhysicsParameterSampler.from_mapping({**cfg,"run_seed":20261110}),cfg)[0]
    pipeline=GpuNativeTrainPipeline(fac,store,cfg["line_profile"])
    rows=[]
    for step,(records,epoch) in enumerate(ordered_batches(store,a.data,4)):
        tables={r.material_id:load_peak_table(r.peak_table_path) for r in records}
        ref=original_pair(fac,records,tables,epoch,step)
        fast=pipeline.render(records,epoch,step)
        assert all(np.array_equal(x,y) for x,y in zip(ref,fast))
        x=grads(model,ref);repeat=grads(model,ref);z=grads(model,fast)
        delta=lambda a,b:float((a-b).norm()/a.norm())
        baseline=[delta(a,b) for a,b in zip(x,repeat)]
        candidate=[delta(a,b) for a,b in zip(x,z)]
        rg,cg=geom(x),geom(z)
        result={"step":step,"complete_spectra_bitwise":32,"reference_repeat_relative_l2":baseline,
                "candidate_relative_l2":candidate,"ratio_abs_diff":abs(rg[0]-cg[0]),
                "cosine_abs_diff":abs(rg[1]-cg[1])}
        rows.append(result);print("GRADIENT_COMPAT",json.dumps(result),flush=True)
    report={"status":"ENGINEERING_COMPATIBILITY_ONLY","pinned_checkpoint_sha256":PIN,
            "no_test_rruff":True,"no_new_lambda_or_formal_gate":True,"batches":rows}
    a.output.write_text(json.dumps(report,indent=2),encoding="utf8")
if __name__=="__main__":main()
