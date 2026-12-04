"""Full frozen Validation throughput probe; no scores or predictions retained."""
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import numpy as np
import torch
from validation_cached_fast import cached_probabilities
from benchmark_gpu_native_v11 import setup
from xrd_robustness.training.runner import load_peak_records
from xrd_robustness.evaluation.metrics import classification_metrics
from one_click_v11 import full_parent_disjoint_records,VALIDATION_OOD_PROFILES

def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--limit",type=int,default=23245)
    a=p.parse_args()
    if not 16<=a.limit<=23245:raise ValueError("Invalid Validation count")
    torch.set_num_threads(1)
    index=json.loads((a.panel/"panel_index.json").read_text(encoding="utf8"))
    identity=index["identity"]
    train,valid,_=full_parent_disjoint_records(a.data,load_peak_records(a.data))
    assert len(train)==108478 and len(valid)==23245
    assert identity["parent_count"]==len(valid)
    assert identity["source_manifest_sha256"]==sha(a.data)
    assert identity["parent_ids_sha256"]==hashlib.sha256("\n".join(r.material_id for r in valid).encode()).hexdigest()
    assert identity["profiles"]==list(VALIDATION_OOD_PROFILES)
    assert identity["simulation_config_sha256"]==sha(a.data.parents[2]/"configs/simulation.v11_tch_pseudo_voigt.json")
    labels=[r.label for r in valid[:a.limit]]
    model,opt=setup(809)
    report={"status":"ENGINEERING_ONLY_NOT_STAGE0","gpu":torch.cuda.get_device_name(),
            "validation_parent_count":a.limit,"profile_count":6,"scores_retained":False,
            "test_rruff_access":False,"batch_size":16,"bf16":False,
            "panel_index_sha256":sha(a.panel/"panel_index.json"),"profiles":[]}
    start=time.perf_counter()
    def save():a.output.write_text(json.dumps(report,indent=2),encoding="utf8")
    for k,profile in enumerate(VALIDATION_OOD_PROFILES):
        entry=index["entries"][profile]
        paths=[a.panel/(profile+"."+v+".npy") for v in ("first","second")]
        assert [sha(path) for path in paths]==entry["sha256"]
        arrays=[np.load(path,mmap_mode="r",allow_pickle=False) for path in paths]
        assert all(x.shape==(23245,3501) and x.dtype==np.float32 for x in arrays)
        arrays=[x[:a.limit] for x in arrays]
        results={};timings={}
        for optimized in ([False,True] if k%2==0 else [True,False]):
            cached_probabilities(model,*[x[:16] for x in arrays],optimized=optimized)
            torch.cuda.synchronize();t0=time.perf_counter()
            probs=cached_probabilities(model,*arrays,optimized=optimized)
            torch.cuda.synchronize()
            timings[str(optimized)]=time.perf_counter()-t0
            results[str(optimized)]=probs
        ref=results["False"];new=results["True"]
        mr=classification_metrics(labels,ref.argmax(axis=1).tolist(),probabilities=ref,num_classes=7)
        mn=classification_metrics(labels,new.argmax(axis=1).tolist(),probabilities=new,num_classes=7)
        row={"profile":profile,"parents":len(ref),"all_array_hashes_match":True,
             "probability_bitwise":bool(np.array_equal(ref,new)),
             "max_probability_difference":float(np.abs(ref-new).max()),
             "selection_metrics_exact":all(mr[key]==mn[key] for key in ("macro_f1","accuracy","ece")),
             "reference_seconds":timings["False"],"optimized_seconds":timings["True"]}
        report["profiles"].append(row);save()
        print("VALIDATION",json.dumps(row),flush=True)
        del results,ref,new,mr,mn,probs,arrays
    report["reference_seconds"]=sum(r["reference_seconds"] for r in report["profiles"])
    report["optimized_seconds"]=sum(r["optimized_seconds"] for r in report["profiles"])
    report["reference_profile_parents_per_s"]=6*a.limit/report["reference_seconds"]
    report["optimized_profile_parents_per_s"]=6*a.limit/report["optimized_seconds"]
    report["elapsed_seconds"]=time.perf_counter()-start
    report["status"]="PASS_ENGINEERING_ONLY" if all(r["probability_bitwise"] and r["selection_metrics_exact"] for r in report["profiles"]) else "PARITY_FAILED"
    save();print("VALIDATION_COMPLETE",json.dumps({k:v for k,v in report.items() if k!="profiles"}),flush=True)

if __name__=="__main__":main()
