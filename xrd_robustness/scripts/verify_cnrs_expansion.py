"""Verify a frozen CNRS source audit and exercise the V11 input grid without scoring."""
import argparse,csv,gzip,json
from pathlib import Path
from collections import Counter
import sys

import numpy as np

from cnrs_expansion_references import sha,csv_rows
from audit_opxrd_cnrs_expansion import CLASSES, mapped_window, valid_core_source
from audit_opxrd_cnrs_7cs import numeric_sequence, parse_json_like

def reshape_fixture(theta,intensity,wavelength):
    g=mapped_window(theta,intensity,wavelength)
    if not g.get("strict_v11_geometry"):
        raise ValueError("outside strict measured V11 input conditions")
    x=np.asarray(theta,dtype=float)
    y=np.asarray(intensity,dtype=float)
    if float(wavelength)!=1.5406:
        z=np.sin(np.deg2rad(x/2))*1.5406/float(wavelength)
        keep=(z>=0)&(z<=1)
        x=2*np.rad2deg(np.arcsin(z[keep]));y=y[keep]
    grid=np.linspace(10,80,3501)
    if x[0]>10+1e-9 or x[-1]<80-1e-9:
        raise ValueError("array would require extrapolation")
    # Clip only numerical roundoff; no fabricated angular interval.
    x[0]=min(x[0],10);x[-1]=max(x[-1],80)
    res=np.interp(grid,x,y)
    if res.max()<=0 or not np.isfinite(res).all():
        raise ValueError("invalid normalization")
    final=(res/res.max()).astype(np.float32)
    if final.shape!=(3501,) or not np.isfinite(final).all():
        raise ValueError("invalid input grid")
    return final

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--legacy-members",type=Path,required=True)
    a=p.parse_args()
    frozen=json.loads((a.audit/"freeze.json").read_bytes())
    if frozen["status"]!="FROZEN_SOURCE_ONLY" or frozen["raw_predictions_run"] is not False:
        raise ValueError("source freeze absent or invalid")
    for name,digest in frozen["artifacts"].items():
        if Path(name).name!=name or sha(a.audit/name)!=digest:
            raise ValueError("frozen audit artifact changed")
    summary=json.loads((a.audit/"summary.json").read_bytes())
    scans=list(csv_rows(a.audit/"scan_manifest.csv"))
    parents=list(csv_rows(a.audit/"parent_manifest.csv"))
    historical={r["representative_scan_id"] for r in csv_rows(a.legacy_members)}
    if len(scans)!=1052 or len({r["scan_id"] for r in scans})!=1052:
        raise ValueError("source membership incomplete")
    if len(historical)!=318 or {r["scan_id"] for r in scans if r["historical_frozen_member"]=="True"}!=historical:
        raise ValueError("history overlay incomplete")
    if set(r["crystal_system"] for r in scans if r["crystal_system"])!=set(CLASSES):
        raise ValueError("seven-class support missing from source audit")
    groups={r["parent_id"]:r for r in parents}
    verify=Counter()
    for r in scans:
        path=a.raw/(r["scan_id"]+".json")
        if sha(path)!=r["file_sha256"]:
            raise ValueError("raw artifact hash changed")
        if r["tier"] not in ("A","B"):
            continue
        parent=groups[r["parent_id"]]
        if parent["confirmed_overlap"]!="False" or parent["unresolved_overlap"]!="False":
            raise ValueError("overlap was admitted as independent")
        if r["tier"]=="A":
            v=json.loads(path.read_bytes())
            wave=r["primary_wavelength"]
            reshape_fixture(numeric_sequence(v["two_theta_values"]),numeric_sequence(v["intensities"]),float(wave))
            verify[r["crystal_system"]]+=1
    check={"status":"PASS","stage":"readback_source_only","tier_A_arrays_without_extrapolation":dict(verify),
           "independent_A_B_parents":sum(r["tier"] in ("A","B") for r in parents),
           "historical_CNRs_318_rows_verified":len(historical),"input_bins":3501,"input_dtype":"float32",
           "score_or_model_executed":False,"children_manifest_sha256":sha(a.audit/"freeze.json")}
    path=a.audit/"readback.json"
    val=json.dumps(check,indent=2,sort_keys=True)+"\n"
    with path.open("x",encoding="utf8") as f:f.write(val)
    final=dict(status="FROZEN_SOURCE_ONLY",name=f"CNRS-{check['independent_A_B_parents']}-layered-v1",
       parent_count_definition="Tier A or Tier B reference-screened parent groups; unassigned research role",
       source_freeze_sha256=sha(a.audit/"freeze.json"),readback_sha256=sha(path),verifier_sha256=sha(Path(__file__)))
    with (a.audit/"release.json").open("x",encoding="utf8") as f:json.dump(final,f,indent=2,sort_keys=True)
    print(json.dumps(final|{"release_sha256":sha(a.audit/"release.json"),"input_grid_readback":dict(verify)}))

if __name__=="__main__":main()
