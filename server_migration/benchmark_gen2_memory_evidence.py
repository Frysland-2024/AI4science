"""Train-only renderer parity/approximation audit; no formal evaluation."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import numpy as np
import torch
from native_runner_adapter import sha
from one_click_v11 import full_parent_disjoint_records
from xrd_robustness.training.runner import load_peak_records,build_online_view_factory
from xrd_robustness.physics import PhysicsParameterSampler
from xrd_robustness.packed_peak_store import PackedTrainStore,prepare_packed_view
from xrd_robustness.gpu_renderer_v11 import finish_view_fast
from xrd_robustness.gpu_renderer_v11_cuda import render_cuda_batch as ref,VirtualGridLimitExceeded
from xrd_robustness import gen2_workspace_cuda as ws,gen2_resident_cuda as res,gen2_lut_cuda as lut
from gpu_native_train_pipeline import GpuNativeTrainPipeline
from gen2_workspace_pipeline import WorkspacePipeline
from gen2_resident_pipeline import ResidentPipeline
from gen2_lut_pipeline import LutPipeline

def err(x,y):
    d=x.astype(np.float64)-y.astype(np.float64)
    return float(np.linalg.norm(d)/max(np.linalg.norm(x.astype(np.float64)),1e-30)),float(np.max(np.abs(d)))
def main():
    p=argparse.ArgumentParser()
    for k in ("data","pack","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(1)
    train,val,_=full_parent_disjoint_records(a.data,load_peak_records(a.data))
    assert len(train)==108478 and len(val)==23245
    store=PackedTrainStore(a.pack)
    assert store.receipt["source_manifest_sha256"]==sha(a.data)
    assert store.receipt["all_source_hashes_and_shapes_verified"]
    assert list(store.index)==[r.material_id for r in train]
    sim=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    cfg=sim["line_profile"];seed=20260711
    fac=build_online_view_factory(PhysicsParameterSampler.from_mapping({**sim,"run_seed":seed}),sim)[0]
    resident=torch.tensor(np.asarray(store.arrays["positions"]),dtype=torch.float64,device="cuda")
    spaces={"workspace":ws.RendererWorkspace(),"resident":res.RendererWorkspace(),"lut":lut.RendererWorkspace()}
    stats={k:{"raw_equal":0,"finished_equal":0,"raw_max_rel_l2":0.,"finished_max_abs":0.,"total":0,"seconds":0.} for k in spaces}
    rng=np.random.default_rng(seed);indices=rng.choice(len(train),512,replace=False)
    for i in range(32):
        rows=[train[int(j)] for j in indices[i*16:(i+1)*16]]
        views=[prepare_packed_view(fac,store[r.material_id],r.material_id,3,991+i,v,cfg) for v in (1,2) for r in rows]
        starts=[store.index[r.material_id]["bounds"]["positions"][0] for _ in (1,2) for r in rows]
        try:x=ref(views,cfg).cpu().numpy()
        except VirtualGridLimitExceeded:continue
        orig=[finish_view_fast(z,v) for z,v in zip(x,views,strict=True)]
        for k,mod in (("workspace",ws),("resident",res),("lut",lut)):
            t=time.perf_counter()
            try:y=mod.render_cuda_batch(views,cfg,workspace=spaces[k],**({"resident":resident,"starts":starts} if k=="resident" else {}))
            except Exception as e:
                stats[k]["error"]=str(e);continue
            s=stats[k];s["seconds"]+=time.perf_counter()-t
            for xx,yy,v,zz in zip(x,y,views,orig,strict=True):
                f=finish_view_fast(yy,v);s["total"]+=1
                s["raw_equal"]+=int(np.array_equal(xx,yy));s["finished_equal"]+=int(np.array_equal(zz,f))
                s["raw_max_rel_l2"]=max(s["raw_max_rel_l2"],err(xx,yy)[0])
                s["finished_max_abs"]=max(s["finished_max_abs"],err(zz,f)[1])
    # Largest four Train structures, plus forced tiny-workspace fallback.
    extreme=sorted(train,key=lambda r:store.index[r.material_id]["bounds"]["positions"][1],reverse=True)[:4]
    g=GpuNativeTrainPipeline(fac,store,cfg);out={}
    for k,cls in (("workspace",WorkspacePipeline),("resident",ResidentPipeline)):
        q=cls(fac,store,cfg,workers=1,**({"resident":resident} if k=="resident" else {}))
        tiny=cls(fac,store,cfg,workers=1,max_elements=4096,**({"resident":resident} if k=="resident" else {}))
        try:
            equal=True
            for step in (83,114,217):
                a0=g.render(extreme,3,step);b0=q.render(extreme,3,step)
                equal &= all(np.array_equal(x,y.numpy()) for x,y in zip(a0,b0,strict=True))
            a0=g.render(extreme[:1],3,17);b0=tiny.render(extreme[:1],3,17)
            out[k]={"extreme_equal":equal,"forced_fallback_equal":all(np.array_equal(x,y.numpy()) for x,y in zip(a0,b0,strict=True)),
                "forced_fallback_count":tiny.memory_bound_cpu_fallbacks}
        except Exception as e:out[k]={"error":str(e)}
        finally:q.close();tiny.close()
    report={"status":"ENGINEERING_ONLY_NOT_STAGE0","train_only":True,"no_test_rruff":True,"resident_bytes":resident.numel()*8,
            "raw_and_finished":stats,"extreme":out,"approximate_lut_not_for_formal_use":True,
            "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30}
    a.output.write_text(json.dumps(report,indent=2),encoding="utf8");print(json.dumps(report),flush=True)
if __name__=="__main__":main()
