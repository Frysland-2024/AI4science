"""Bridge historical RRUFF cohort membership to raw source-only archives."""
import argparse,csv,hashlib,json,re,zipfile
from pathlib import Path
from cnrs_expansion_references import csv_rows,sha

def main():
    p=argparse.ArgumentParser()
    for n in ("real-root","rruff-folder","cu1011","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cu=list(csv_rows(a.cu1011));hashes={r["raw_sha256"].lower() for r in cu}
    ids={r["base_rruff_id"] for r in cu}
    refs={};coverage={};missing=[];inputs={"cu1011":sha(a.cu1011)}
    for c in ("rruff350","rruff371","rruff301","rruff70"):
        name="rruff371" if c=="rruff301" else c
        f=a.real_root/name/"manifests"/("real_test_manifest.csv" if c=="rruff70" else name+"_master_manifest.csv")
        inputs[c]=sha(f);rows=list(csv_rows(f))
        if c=="rruff301":
            t=a.real_root/name/"splits/rruff301_adaptation_test_split.csv";inputs["rruff301_split"]=sha(t)
            members={r["rruff_id"] for r in csv_rows(t)};rows=[r for r in rows if r["rruff_id"] in members]
            if len(rows)!=301:raise ValueError("incomplete RRUFF301")
        exact=sum(r.get("raw_member_sha256","").lower() in hashes for r in rows)
        coverage[c]={"membership":len(rows),"same_raw_in_Cu1011":exact,"same_base_id_in_Cu1011":sum(r["rruff_id"] in ids for r in rows)}
        for r in rows:
            h=r.get("raw_member_sha256","").lower()
            if h not in hashes:
                if h:refs.setdefault(h,r)
                else:missing.append(dict(cohort=c,rruff_id=r["rruff_id"],reason="missing_source_hash"))
    extra=[]
    with zipfile.ZipFile(a.rruff_folder/"XY_RAW.zip") as raw,zipfile.ZipFile(a.rruff_folder/"DIF.zip") as dif:
        def variant(n):return (m[1] if (m:=re.search(r"__(R\d+(?:-\d+)?)__",n)) else "")
        by={}
        wanted={r.get("dif_member_sha256","").lower() for r in refs.values()}-{""}
        for n in dif.namelist():
            if n.endswith("/"):continue
            h=hashlib.sha256(dif.read(n)).hexdigest()
            if h in wanted:by[h]=n
        for h,r in sorted(refs.items()):
            old=r["raw_archive_member"];dh=r["dif_member_sha256"].lower()
            if old not in raw.namelist() or dh not in by:
                missing.append(dict(rruff_id=r["rruff_id"],reason="exact_original_reference_member_missing"));continue
            if hashlib.sha256(raw.read(old)).hexdigest()!=h:
                raise ValueError("historical raw byte mismatch")
            extra.append(dict(sample_variant_id=variant(old) or r["rruff_id"],raw_member=old,
                raw_sha256=h,dif_member=by[dh],dif_sha256=dh,mineral_name=r["mineral_name"],
                final_candidate_system=r["crystal_system"]))
    if len({x["sample_variant_id"] for x in extra})!=len(extra):raise ValueError("duplicate variant IDs")
    with (a.out/"historical_ids_extra.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,list(extra[0]));w.writeheader();w.writerows(extra)
    brief=dict(coverage=coverage,extra_unique_raw=len(refs),extra_with_linked_DIF=len(extra),unresolved=missing,input_hashes=inputs)
    (a.out/"historical_source_scope.json").write_text(json.dumps(brief,indent=2,sort_keys=True),encoding="utf8")
    print(json.dumps(brief))
if __name__=="__main__":main()
