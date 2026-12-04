"""Bounded largest-peak Train and forced memory-cap fallback checks."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import numpy as np
import torch
from benchmark_gpu_native_v11 import original_pair
from native_runner_adapter import sha
from xrd_robustness.packed_peak_store import PackedTrainStore
from xrd_robustness.training.runner import PeakRecord,build_online_view_factory
from xrd_robustness.physics import PhysicsParameterSampler
from xrd_robustness.peak_cache import load_peak_table
from gpu_native_train_pipeline import GpuNativeTrainPipeline
def main():
    p=argparse.ArgumentParser()
    for key in ("data","pack","output"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(1)
    store=PackedTrainStore(a.pack)
    assert len(store.index)==108478 and sha(a.data)==store.receipt["source_manifest_sha256"]
    ids=sorted(store.index,key=lambda k:store.index[k]["bounds"]["positions"][1],reverse=True)[:4]
    found={}
    for line in a.data.open(encoding="utf8"):
        row=json.loads(line)
        if row["material_id"] in ids:
            assert row["split"]=="train"
            path=(a.data.parent/row["peak_table_path"]).resolve()
            assert path.is_relative_to((a.data.parent/"train").resolve())
            assert sha(path)==store.index[row["material_id"]]["source_sha256"]
            found[row["material_id"]]=PeakRecord(row["material_id"],int(row["label"]),"train",path)
    rows=[found[x] for x in ids]
    tables={r.material_id:load_peak_table(r.peak_table_path) for r in rows}
    sim=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    fac=build_online_view_factory(PhysicsParameterSampler.from_mapping({**sim,"run_seed":20260711}),sim)[0]
    normal=GpuNativeTrainPipeline(fac,store,sim["line_profile"])
    forced=GpuNativeTrainPipeline(fac,store,sim["line_profile"],max_elements=4096)
    report={"status":"ENGINEERING_ONLY_NOT_STAGE0","train_only":True,
            "peak_counts":[len(tables[k].positions) for k in ids],"results":[]}
    def save():a.output.write_text(json.dumps(report,indent=2),encoding="utf8")
    for epoch,step in ((0,7),(13,177),(49,839)):
        start=time.perf_counter()
        ref=original_pair(fac,rows,tables,epoch,step)
        actual=normal.render(rows,epoch,step)
        row={"epoch":epoch,"step":step,"spectra":len(rows)*2,
             "bitwise":all(np.array_equal(x,y) for x,y in zip(ref,actual)),
             "cumulative_memory_bound_fallbacks":normal.memory_bound_cpu_fallbacks,
             "wall_seconds":time.perf_counter()-start}
        report["results"].append(row);save()
        print("EXTREME",json.dumps(row),flush=True)
        if not row["bitwise"]:raise RuntimeError("Extreme peak parity failed")
    ref=original_pair(fac,rows[:1],tables,0,7)
    actual=forced.render(rows[:1],0,7)
    report["forced_fallback_bitwise"]=all(np.array_equal(x,y) for x,y in zip(ref,actual))
    report["forced_fallback_count"]=forced.memory_bound_cpu_fallbacks
    assert report["forced_fallback_bitwise"] and report["forced_fallback_count"]==1
    report["status"]="ENGINEERING_COMPLETE_NOT_STAGE0";save()
    print("COMPLETE",json.dumps(report),flush=True)
if __name__=="__main__":main()
