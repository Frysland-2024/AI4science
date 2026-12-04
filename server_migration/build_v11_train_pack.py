"""Create a bounded, private full canonical Train pack for the V11 GPU candidate."""
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
from one_click_v11 import full_parent_disjoint_records
from xrd_robustness.training.runner import load_peak_records
from xrd_robustness.packed_peak_store import pack_train,PackedTrainStore

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--max-seconds",type=int,default=1800)
    a=p.parse_args()
    if a.destination.exists():raise FileExistsError("Refuse to overwrite existing pack")
    train,valid,_=full_parent_disjoint_records(a.data,load_peak_records(a.data))
    if len(train)!=108478 or len(valid)!=23245:raise RuntimeError("Frozen canonical split mismatch")
    source=a.data.parent/"train/manifests/peak_cache_manifest.v7.reflection.csv"
    with source.open(encoding="utf8",newline="") as f:
        expected={row["material_id"]:(row["sha256"],int(row["peak_count"]),
                    int(row["reflection_family_count"])) for row in csv.DictReader(f)}
    if len(expected)!=108483 or not {r.material_id for r in train}.issubset(expected):
        raise RuntimeError("Frozen Train cache manifest membership mismatch")
    receipt=pack_train(train,a.destination,a.data,max_seconds=a.max_seconds,
        expected_sources=expected,source_peak_manifest=source)
    store=PackedTrainStore(a.destination)
    assert len(store.index)==108478 and list(store.index)==[r.material_id for r in train]
    print("FULL_TRAIN_PACK_PASS",json.dumps({"parents":len(store.index),
        "bytes":sum(x["bytes"] for x in receipt["files"].values()),
        "seconds":receipt["seconds"],"max_peaks":max(x["bounds"]["positions"][1] for x in store.index.values()),
        "source_hashes_verified":True,"no_validation_or_test_spectra":True}),flush=True)
if __name__=="__main__":main()
