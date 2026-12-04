"""Conservative Train-only scratch support bound from frozen parameter ranges."""
import argparse,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"xrd_robustness/src"))
import numpy as np
from xrd_robustness.packed_peak_store import PackedTrainStore
from xrd_robustness.simulator import SimulationGrid
def main():
    p=argparse.ArgumentParser();p.add_argument("--pack",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    store=PackedTrainStore(a.pack)
    assert len(store.index)==108478 and store.receipt["all_source_hashes_and_shapes_verified"]
    cfg=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    c=cfg["line_profile"];t=cfg["profiles"]["train"];axis=SimulationGrid().values;step=float(axis[1]-axis[0])
    assert c["caglioti_u_deg2"]>=0 and c["caglioti_v_deg2"]>=0
    b=t["fwhm_deg"]["max_value"];shift=t["delta_2theta_deg"]["max_value"]
    size=c["crystallite_size_nm"]["min_value"];strain=c["microstrain"]["max_value"]
    def bound(p):
        theta=(p+shift)*math.pi/360
        if np.any(theta>=math.pi/2) or np.any(theta<=0):raise ValueError("Geometry bound outside physical angle")
        tan=np.tan(theta)
        hg=np.sqrt(c["caglioti_u_deg2"]*tan**2+c["caglioti_v_deg2"]*tan+b*b)
        hl=(c["scherrer_shape_factor"]*c["wavelength_angstrom"]/(size*10*np.cos(theta))+4*strain*tan)*180/math.pi
        h=(hg**5+2.69269*hg**4*hl+2.42843*hg**3*hl**2+4.47163*hg**2*hl**3+0.07842*hg*hl**4+hl**5)**.2
        return np.ceil(2*c["truncate_fwhm"]*h/step).astype(np.int64)+3
    counts={str(x):0 for x in (12000000,24000000,32000000)}
    peak_max=0;top=[]
    items=list(store.index.values())
    for at in range(0,len(items),512):
        batch=items[at:at+512]
        offsets=np.array([r["bounds"]["positions"][0] for r in batch],dtype=np.int64)
        start=int(offsets[0]);end=sum(batch[-1]["bounds"]["positions"])
        vals=bound(store.arrays["positions"][start:end])
        sums=np.add.reduceat(vals,offsets-start)
        peak_max=max(peak_max,int(sums.max()))
        top=sorted(top+[int(x) for x in sums],reverse=True)[:10]
        for key in counts:counts[key]+=int((sums>int(key)).sum())
    report={"status":"ENGINEERING_CONSERVATIVE_BOUND_NOT_ACTUAL_FALLBACK_FREQUENCY",
        "parents":len(items),"peak_bins_upper_bound_max":peak_max,"parents_potentially_above_each_limit":counts,
        "top10_upper_bounds":top,"no_test_rruff":True}
    a.output.write_text(json.dumps(report,indent=2),encoding="utf8");print(json.dumps(report),flush=True)
if __name__=="__main__":main()
