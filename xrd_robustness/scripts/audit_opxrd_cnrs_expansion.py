"""Rebuild and freeze an opXRD/CNRS source-only database. Never loads models."""
import argparse,csv,gzip,hashlib,itertools,json,math,re,sys,warnings
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import spglib
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import audit_opxrd_cnrs_7cs as legacy
import cnrs_expansion_references as ref

TOLS=(.001,.01,.05,.1)
WINDOWS=(80,75,70,65,60)
CLASSES=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
SCHEMA="ai4science-cnrs-layered-v1"
SOURCE_SHA="38b62bcddf976debb3e41d2597d3f14ac6c1f1c8a33565a84a98ef38ba3b6044"
EXACT_COMP=2e-5

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")

def write_table(path, rows):
    keys=sorted(set().union(*(r.keys() for r in rows))) if rows else ["empty"]
    with path.open("w",newline="",encoding="utf8") as f:
        out=csv.DictWriter(f,keys,lineterminator="\n");out.writeheader()
        for r in rows:
            out.writerow({k:json.dumps(v,sort_keys=True,ensure_ascii=True) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})

def mapped_window(x,y,wave):
    result={}
    if not wave or not (0<wave<8) or not (len(x)==len(y)>2):
        return result
    a=np.asarray(x,dtype=float);b=np.asarray(y,dtype=float)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.all(np.diff(a)>0)
            and 0<=a[0]<a[-1]<=180 and b.max()>b.min() and b.max()>0):
        return result
    z=np.sin(np.deg2rad(a/2.0))*1.5406/wave
    z=z[(z>=0)&(z<=1.0)]
    a=a if wave==1.5406 else 2*np.rad2deg(np.arcsin(z))
    if len(a)<3:return result
    gaps=np.diff(a)
    med=float(np.median(gaps))
    on=(a[1:]>10)&(a[:-1]<80)
    internal=float(max(gaps[on],default=0))
    result=dict(mapped_points=len(a),mapped_min=float(a[0]),mapped_max=float(a[-1]),
        mapped_span=float(a[-1]-a[0]),median_step=med,max_gap_10_80=internal,
        gaps_10_80=int(np.sum(on&(gaps>max(.10,6*med)))),
        coverage_10_80_tol_002=bool(a[0]<=10.02+1e-9 and a[-1]>=79.98-1e-9),
        source_missing_low_10_80=float(max(0,a[0]-10)),
        source_missing_high_10_80=float(max(0,80-a[-1])))
    for end in WINDOWS:
        result[f"covers_10_{end}"]=bool(a[0]<=10+1e-9 and a[-1]>=end-1e-9)
    # The model grid is not built here. No padding, score or inference.
    result["strict_v11_geometry"]=bool(result["covers_10_80"] and internal<=.100001)
    return result

def strict_labels(s):
    spgs,systems,errors=legacy.recompute_symmetry(s,TOLS,5)
    lookup={}
    nums=[lookup.setdefault(tuple(sorted((str(k),round(q,8)) for k,q in p.species.items())),len(lookup)+1) for p in s]
    raw=[]
    for tol in TOLS:
        sp=spglib.get_symmetry_dataset((s.lattice.matrix,s.frac_coords,nums),symprec=tol,angle_tolerance=5)
        raw.append(int(sp.number) if sp else 0)
    raw_systems=[legacy.crystal_system_from_space_group(i) if i else "" for i in raw]
    ok=len(spgs)==len(TOLS) and not any(errors) and len(set(systems+raw_systems))==1 and bool(raw_systems[0])
    return (systems[0] if ok else ""),spgs,raw,errors

def fixed_atomic_fingerprint(s):
    return legacy.exact_structure_fingerprint(s)

def scan_one(path, bridge=None):
    obj=json.loads(path.read_bytes())
    label=json.loads(obj["label"]) if isinstance(obj.get("label"),str) else obj.get("label",{})
    meta=json.loads(obj["metadata"]) if isinstance(obj.get("metadata"),str) else obj.get("metadata",{})
    phase=label.get("phases") or []
    xx,yy=legacy.numeric_sequence(obj.get("two_theta_values")),legacy.numeric_sequence(obj.get("intensities"))
    waveinfo=legacy.parse_json_like(label.get("xray_info")) or {}
    wave=waveinfo.get("primary_wavelength")
    wave=float(wave) if wave else None
    bridge=bridge or {}
    original_wave=wave
    if wave is None and bridge.get("status")=="verified_reference_link" and bridge.get("single_match") and bridge.get("wavelength_A"):
        wave=bridge["wavelength_A"]
    row=dict(scan_id=path.stem,source_member="CNRS/"+path.name,archive_record=15298026,file_sha256=ref.sha(path),
        source_kind="experimental_opXRD_v11_CNRS" if label.get("is_simulated") is False else "unresolved_or_simulated",
        source_original_file=meta.get("filename") or "",source_cod_id=bridge.get("cod_id",""),
        external_cif_sha256=bridge.get("cif_sha256",""),external_cif_match_state=bridge.get("status","none"),
        external_phase_metadata=bridge.get("source_phase_character",""),cod_bridge_qualification=bridge.get("qualification",""),
        original_primary_wavelength=original_wave,source_format=meta.get("original_file_format",""),
        measurement_date=meta.get("measurement_date",""),primary_wavelength=wave,
        wavelength_source="opXRD_deposited_primary" if original_wave else "COD_explicit_numeric_same_measured_curve" if wave else "missing",secondary_wavelength=waveinfo.get("secondary_wavelength"),
        count=len(xx),spectrum_sha256=ref.spectrum(xx,yy),spectrum_normalized_sha256=ref.spectrum(xx,yy,True),
        phase_count=len(phase),crystal_system="",structure_error="",formula="",structure_sha256="")
    if row["spectrum_sha256"]:
        a=np.asarray(xx);b=np.asarray(yy)
        row.update(raw_min=float(a.min()),raw_max=float(a.max()),
            raw_negative_intensities=int(np.sum(b<0)), valid_raw=bool(len(a)>2 and np.all(np.diff(a)>0)
                 and a.min()>=0 and a.max()<=180 and b.max()>max(0,b.min())))
    else:row["valid_raw"]=False
    row.update(mapped_window(xx,yy,wave))
    s=None
    if len(phase)==1:
        try:
            s,_=legacy.build_structure(legacy.parse_phase(phase[0]))
            label,pm,direct,errors=strict_labels(s)
            row.update(crystal_system=label,label_source="deposited_atomic_basis_pymatgen_spglib" if label else "symmetry_unstable",
                pymatgen_spacegroups=pm,spglib_spacegroups=direct,spacegroup_errors=errors,
                formula=s.composition.reduced_formula,structure_sha256=fixed_atomic_fingerprint(s))
        except (ValueError,TypeError,IndexError,KeyError,RuntimeError,AttributeError) as exc:
            row["structure_error"]=str(exc)[:180]
    if len(phase)==1 and bridge.get("structure") and (s is None or not row["crystal_system"]):
        candidate=Structure.from_dict(bridge["structure"])
        c,pm,direct,errors=strict_labels(candidate)
        row["reference_only_crystal_system"]=c
        if c and bridge.get("admit_recovered_label"):
            row.update(crystal_system=c,label_source="COD_source_CIF_same_measured_curve_verified_single_phase",
                pymatgen_spacegroups=pm,spglib_spacegroups=direct,spacegroup_errors=errors,
                formula=candidate.composition.reduced_formula,structure_sha256=fixed_atomic_fingerprint(candidate),
                original_structure_error=row["structure_error"],structure_error="")
            s=candidate
        elif c:
            row["reference_recovery_exclusion"]="phase_not_explicit_single_or_trace_link_not_unique"
    return row,s

class Components:
    def __init__(self,n):self.p=list(range(n))
    def find(self,x):
        if x!=self.p[x]:self.p[x]=self.find(self.p[x])
        return self.p[x]
    def join(self,a,b):
        x,y=self.find(a),self.find(b)
        if x!=y:self.p[max(x,y)]=min(x,y)

def valid_core_source(row):
    return (row["source_kind"]=="experimental_opXRD_v11_CNRS" and row["valid_raw"]
            and row["phase_count"]==1 and row["crystal_system"] in CLASSES and not row["structure_error"])

def choose_tier(row,confirmed,unresolved):
    reasons=[]
    if not valid_core_source(row):reasons.append("invalid_measurement_or_unresolved_label")
    if not row.get("duplicate_representative"):reasons.append("duplicate_spectrum_file")
    if row.get("duplicate_conflict"):reasons.append("duplicate_label_conflict")
    if confirmed:reasons.append("confirmed_reference_overlap")
    if unresolved:reasons.append("possible_reference_overlap_or_structure_match_error")
    if not row.get("mapped_points"):reasons.append("wavelength_or_physical_axis_unresolved")
    if reasons:return "C",";".join(reasons)
    if not row.get("strict_v11_geometry"):return "B","partial_coverage_or_interior_gap"
    return "A",""

@lru_cache(maxsize=8192)
def load_structure(payload):
    return Structure.from_dict(json.loads(payload))

def same_match(m,s,t):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        return m.fit(s,t,symmetric=True)

def classify_match(m,s,sc,tc,t,error=""):
    if ref.distance(sc,tc)>EXACT_COMP:
        return "potential_close_composition"
    if t is None:
        return "potential_structure_unavailable"
    try:
        return "confirmed_structure" if same_match(m,s,t) else "composition_only_structure_distinct"
    except (ValueError,TypeError,AttributeError,RuntimeError,IndexError) as exc:
        return "potential_match_error"

def overlap(rx, sx, cnkey, v9, v11, rcomps, rexact, runknown, cod_refs, m):
    matches=[]
    pset=ref.elems(cnkey)
    def mark(ref_domain,key,kind,split):
        matches.append(dict(domain=ref_domain,id=key,kind=kind,split=split))
    for name,blocks in (("V9-formal-14060",v9),("V11-full",v11)):
        for ck,rid,split,rs in blocks.get(pset,[]):
            if ref.distance(cnkey,ck)>.025:continue
            t=None
            if rs is not None:
                try:t=load_structure(json.dumps(rs,separators=(",",":")))
                except (ValueError,TypeError,IndexError,KeyError,AttributeError):pass
            mark(name,rid,classify_match(m,sx,cnkey,ck,t),split)
    for kind,h in (("confirmed_raw_file",rx["file_sha256"]),("confirmed_identical_spectrum",rx["spectrum_sha256"]),
                   ("confirmed_scaled_spectrum",rx["spectrum_normalized_sha256"])):
        if h:
            for v in rexact.get(h,[]):mark(v["domain"],v["id"],kind,v["split"])
    for v in rcomps.get(pset,[]):
        keys=[k for k in v["comps"] if ref.elems(k)==pset]
        if not keys:continue
        near=min(keys,key=lambda k:ref.distance(cnkey,k))
        if ref.distance(near,cnkey)>.025:continue
        if v["structure"] is not None and ref.distance(ref.key(v["structure"].composition),cnkey)>EXACT_COMP:
            mark(v["domain"],v["id"],"potential_ideal_measured_disagreement",v["split"])
        else:
            mark(v["domain"],v["id"],classify_match(m,sx,cnkey,near,v["structure"],v["error"]),v["split"])
    if rx.get("source_cod_id"):
        for v in cod_refs.get(rx["source_cod_id"],()):
            mark(v["domain"],v["id"],"potential_shared_COD_reference",v["split"])
    if runknown:
        cell=ref.cell_key(sx.lattice.parameters)
        for v in runknown:
            if ref.close_cell(cell,v["cell"]):
                mark(v["domain"],v["id"],"potential_cell_similarity_without_composition",v["split"])
    return sorted(matches,key=lambda x:(x["domain"],x["id"],x["kind"]))

def rr_summary(rr):
    return dict(scans=len(rr),raw_numeric=sum(bool(v["spectrum"]) for v in rr),
        formula_available=sum(bool(v["comps"]) for v in rr),reference_full_basis=sum(v["structure"] is not None for v in rr),
        amcsd_citation_cell_unique=sum(bool(v["cif_reference"]) for v in rr),
        missing_formula_with_cell=sum(not v["comps"] and bool(v["cell"]) for v in rr),
        missing_formula_and_cell=sum(not v["comps"] and not v["cell"] for v in rr))

def external_source_metadata(args):
    z=json.loads(args.zenodo_latest.read_bytes())
    f=z["files"][0]
    if z["id"]!=15298026 or f["checksum"]!="md5:e8e9800a8ecd2b7f01a764fdf77d5c53":
        raise ValueError("official release differs; review independently before freezing")
    return {"source":"opXRD CNRS/COD experimental pdCIF release","version":"v11","doi":"10.5281/zenodo.15298026",
            "license":"CC-BY-4.0 opXRD; COD source CC0 according to paper","archive_sha256":SOURCE_SHA,
            "original_cod_ids_present":False,"authoritative_basis_recovery_admitted":0,
            "missing_cod_crosswalk":"filename/tags/DOI/COD ID unavailable in published CNRS records; unit cell alone not enough",
            "zenodo_metadata_revision":z.get("revision_id")}

def main():
    p=argparse.ArgumentParser()
    for flag in ("raw","archive","legacy-readback","legacy-members","legacy-full","v9","v11","rruff-folder","rruff-manifest","rruff-historical","rruff-historical-scope","zenodo-latest","cod-bridge","version-comparison","version-array-readback","out"):
        p.add_argument("--"+flag,type=Path,required=True)
    a=p.parse_args()
    raw=sorted(a.raw.glob("pattern_*.json"),key=lambda q:int(q.stem.split("_")[1]))
    if ref.sha(a.archive)!=SOURCE_SHA or len(raw)!=1052 or set(s.stem for s in raw)!={f"pattern_{i}" for i in range(1052)}:
        raise ValueError("source archive or membership differs")
    official=external_source_metadata(a)
    bridge=json.loads(a.cod_bridge.read_bytes())
    official.update(opxrd_v10_to_v11_member_diff=json.loads(a.version_comparison.read_bytes()),
                    opxrd_v10_numeric_readback=json.loads(a.version_array_readback.read_bytes()),
                    cod_recovery_bridge_doi=bridge["source"],cod_bridge_matches=len(bridge["cnrs"]),
                    cod_qualified_basis_candidate=sum(bool(x.get("admit_recovered_label")) for x in bridge["cnrs"].values()))
    hist_rows=list(ref.csv_rows(a.legacy_members))
    hist={x["representative_scan_id"]:x["parent_id"] for x in hist_rows}
    old_full={x["scan_id"]:x for x in ref.csv_rows(a.legacy_full)}
    again={x["scan_id"]:x for x in ref.csv_rows(a.legacy_readback)}
    assert len(hist)==318 and len(old_full)==len(again)==1052
    assert set(again)==set(old_full) and all(again[k]["file_sha256"]==old_full[k]["file_sha256"] for k in again)
    a.out.mkdir(exist_ok=False,parents=True)
    rows,ss=[],{}
    for i,f in enumerate(raw):
        try:
            x,s=scan_one(f,bridge["cnrs"].get(f.stem))
        except (ValueError,TypeError,IndexError,KeyError,RuntimeError) as exc:
            raise RuntimeError(f"unexpected source parse failure: {f.name}") from exc
        x["historical_frozen_member"]=x["scan_id"] in hist
        x["legacy_318_id"]=hist.get(x["scan_id"],"")
        rows.append(x)
        if s is not None and x["crystal_system"]:
            ss[i]=s
        if (i+1)%100==0:print("SCAN",i+1,flush=True)
    write_table(a.out/"source_scan_inventory.csv",rows)
    comps={i:ref.key(s.composition) for i,s in ss.items()}
    if {x["crystal_system"] for x in rows if x["crystal_system"]}!=set(CLASSES):raise ValueError("seven-class label audit did not complete")
    print("LABELS_DONE",len(comps),flush=True)
    block=defaultdict(list);spec=defaultdict(list)
    for i,t in enumerate(rows):
        if i in ss and valid_core_source(t):
            block[ref.elems(comps[i])].append(i)
        if t["spectrum_normalized_sha256"]:
            spec[t["spectrum_normalized_sha256"]].append(i)
        t["duplicate_representative"]=True
        t["duplicate_conflict"]=False
    for h,idxs in spec.items():
        reps=sorted(idxs,key=lambda j:(not rows[j]["historical_frozen_member"],not valid_core_source(rows[j]),j))
        labels={rows[j]["crystal_system"] for j in idxs if rows[j]["crystal_system"]}
        for j in idxs:
            rows[j].update(spectrum_duplicate_of=rows[reps[0]]["scan_id"] if j!=reps[0] else "",
                           duplicate_representative=j==reps[0], duplicate_conflict=len(labels)>1)
    union=Components(len(rows));m=legacy.make_structure_matcher();parent_edges=[]
    group_errors=set()
    for idxs in block.values():
        for i,j in itertools.combinations(idxs,2):
            if ref.distance(comps[i],comps[j])>EXACT_COMP:continue
            try:
                matched=rows[i]["structure_sha256"]==rows[j]["structure_sha256"] or same_match(m,ss[i],ss[j])
            except (ValueError,TypeError,RuntimeError,IndexError,AttributeError):
                group_errors.update((i,j));continue
            if matched:
                if rows[i]["crystal_system"]!=rows[j]["crystal_system"]:
                    group_errors.update((i,j))
                union.join(i,j);parent_edges.append(dict(scan_a=rows[i]["scan_id"],scan_b=rows[j]["scan_id"]))
    groups=defaultdict(list)
    for idxs in block.values():
        for i in idxs:groups[union.find(i)].append(i)
    print("PARENT_GROUPS",len(groups),flush=True)
    v9,v9count=ref.libraries([a.v9],set(block))
    paths=[a.v11/(k+"_structures.jsonl.gz") for k in ("train","validation","test")]
    v11,v11count=ref.libraries(paths,set(block))
    if sum(v9count.get(k,0) for k in ("train","validation","test"))!=14060 or sum(v11count.get(k,0) for k in ("train","validation","test"))!=154975:
        raise ValueError(f"reference membership incomplete: {v9count} / {v11count}")
    cu=ref.rruff_refs(a.rruff_folder,a.rruff_manifest)
    hscope=json.loads(a.rruff_historical_scope.read_bytes())
    if hscope["unresolved"] or hscope["extra_unique_raw"]!=hscope["extra_with_linked_DIF"]:
        raise ValueError("retired RRUFF archive linkage incomplete")
    extra=ref.rruff_refs(a.rruff_folder,a.rruff_historical,hscope["extra_with_linked_DIF"],"RRUFF-historical-extra")
    if {x["raw_sha"] for x in extra}&{x["raw_sha"] for x in cu}:
        raise ValueError("historical scope counted Cu1011 twice")
    rr=cu+extra
    rd=defaultdict(list);re=defaultdict(list);cod_refs=defaultdict(list)
    for v in rr:
        for cod in bridge["rruff_cod_ids"].get(v["id"],()):cod_refs[cod].append(v)
        for e in {ref.elems(k) for k in v["comps"]}:rd[e].append(v)
        for h in {v["raw_sha"],v["spectrum"],v["normalized"]}-{""}:re[h].append(v)
    print("REFERENCES_READY",v9count,v11count,len(rr),flush=True)
    write_table(a.out/"rruff_source_screen.csv",[dict(sample=x["id"],domain=x["domain"],citation_cif=x["cif_reference"],
        has_atomic_basis=x["structure"] is not None,formula_signatures=sorted(x["comps"]),unresolved=x["error"] if x["structure"] is None else "") for x in rr])
    parents=[];ov=[];obs={}
    for at,idxs in enumerate(sorted(groups.values(),key=min)):
        parent="cnrs_v11p_"+hashlib.sha256("|".join(rows[i]["scan_id"] for i in sorted(idxs)).encode()).hexdigest()[:14]
        expose=sorted({rows[i]["legacy_318_id"] for i in idxs}-{""})
        suspects=False;hits=False
        for i in idxs:
            x=rows[i]
            if i not in obs:obs[i]=overlap(x,ss[i],comps[i],v9,v11,rd,re,[v for v in rr if not v["comps"] and v["cell"]],cod_refs,m)
            suspects |= any(q["kind"].startswith("potential") for q in obs[i]) or i in group_errors
            hits |= any(q["kind"].startswith("confirmed") for q in obs[i])
            ov.extend(dict(q,scan_id=x["scan_id"],parent_id=parent) for q in obs[i])
        tiers=[]
        for i in idxs:
            x=rows[i];tier,why=choose_tier(x,hits,suspects)
            x.update(parent_id=parent,tier=tier,exclusion_reason=why,historical_parent_exposed=bool(expose),
                     parent_overlaps_confirmed=hits,parent_overlap_unresolved=suspects)
            tiers.append(tier)
        p_tier=min(tiers)
        parents.append(dict(parent_id=parent,tier=p_tier,crystal_system=rows[idxs[0]]["crystal_system"],
                            formula=rows[idxs[0]]["formula"],scan_ids=[rows[i]["scan_id"] for i in idxs],
                            measurements_total=len(idxs),eligible_measurements=sum(t in ("A","B") for t in tiers),
                            historically_evaluated_parent=bool(expose),legacy_318_ids=expose,
                            confirmed_overlap=hits,unresolved_overlap=suspects))
        if (at+1)%100==0:print("MATCHED_PARENTS",at+1,flush=True)
    for x in rows:
        if "tier" not in x:
            x.update(tier="C",parent_id="",exclusion_reason="invalid_measurement_or_unresolved_label",
                     historical_parent_exposed=x["historical_frozen_member"])
    raw_hashes=[dict(source_member=x["source_member"],source_sha256=x["file_sha256"],source_kind=x["source_kind"]) for x in rows]
    write_table(a.out/"raw_manifest.csv",raw_hashes)
    write_table(a.out/"scan_manifest.csv",rows)
    write_table(a.out/"parent_manifest.csv",parents)
    write_table(a.out/"parent_match_edges.csv",parent_edges)
    write_table(a.out/"reference_overlap.csv",ov)
    write_table(a.out/"legacy_318_crosswalk.csv",[x for x in rows if x["historical_frozen_member"]])
    for tier in "ABC":write_table(a.out/f"tier_{tier}_scan_ids.csv",
        [{k:x.get(k,"") for k in ("scan_id","parent_id","crystal_system","historical_frozen_member","historical_parent_exposed","exclusion_reason")} for x in rows if x["tier"]==tier])
    counts={"raw":len(raw),"valid_arrays":sum(x["valid_raw"] for x in rows),
        "stable_basis_label":len(ss),"missing_atomic_basis":sum("basis is empty" in x["structure_error"] for x in rows),
        "v11_geometry_strict":[x["scan_id"] for x in rows if x.get("strict_v11_geometry")],
        "wavelength_missing":sum(not x["primary_wavelength"] for x in rows),
        "all_valid_label_parents":len(parents),"legacy_preserved":len(hist)}
    counts["v11_geometry_strict"]=len(counts["v11_geometry_strict"])
    counts["cod_ids_resolved"]=sum(bool(x["source_cod_id"]) for x in rows)
    counts["cod_basis_recovered_and_label_admitted"]=sum(x.get("label_source")=="COD_source_CIF_same_measured_curve_verified_single_phase" for x in rows)
    counts["conditional_cif_candidates_not_used_for_labels"]=sum(bool(x.get("reference_recovery_exclusion")) for x in rows)
    counts["wavelengths_recovered_from_exact_curves"]=sum(x["wavelength_source"]=="COD_explicit_numeric_same_measured_curve" for x in rows)
    official["authoritative_basis_recovery_admitted"]=counts["cod_basis_recovered_and_label_admitted"]
    official["missing_cod_crosswalk"]="opXRD does not give a direct crosswalk; public CrystalDB B4 measured curves and reference CIFs provide verified links for part of the cohort."
    coverage={k:{"all":sum(bool(x.get("coverage_10_80_tol_002" if k=="covers_10_80_tol_002" else k)) for x in rows),
                 "labeled_valid":sum(bool(x.get("coverage_10_80_tol_002" if k=="covers_10_80_tol_002" else k)) and valid_core_source(x) for x in rows),
                 "labeled_classes":{sy:sum(bool(x.get("coverage_10_80_tol_002" if k=="covers_10_80_tol_002" else k)) and valid_core_source(x) and x["crystal_system"]==sy for x in rows) for sy in CLASSES}}
              for k in ["covers_10_80_tol_002",*(f"covers_10_{n}" for n in WINDOWS)]}
    summary={"schema":SCHEMA,"research_role":"unassigned_frozen_data_only","formal_model_scoring":False,
        "source":official,"counts":counts,"coverage":coverage,
        "scan_tiers":{t:{c:sum(x["tier"]==t and (x["crystal_system"] or "unresolved")==c for x in rows) for c in (*CLASSES,"unresolved")} for t in "ABC"},
        "parent_tiers":{t:{c:sum(x["tier"]==t and x["crystal_system"]==c for x in parents) for c in CLASSES} for t in "ABC"},
        "new_parent_tiers_excluding_historical_parents":{t:sum(x["tier"]==t and not x["historically_evaluated_parent"] for x in parents) for t in "ABC"},
        "new_scans_excluding_original_318_rows":{t:sum(x["tier"]==t and not x["historical_frozen_member"] for x in rows) for t in "ABC"},
        "unexposed_parent_scan_tiers":{t:sum(x["tier"]==t and not x["historical_parent_exposed"] for x in rows) for t in "ABC"},
        "historical_318_overlay_tiers":dict(Counter(x["tier"] for x in rows if x["historical_frozen_member"])),
        "repeated_measurements_per_parent_distribution":dict(sorted(Counter(x["measurements_total"] for x in parents).items())),
        "overlap_count_by_domain_kind":{d:dict(Counter(x["kind"] for x in ov if x["domain"]==d)) for d in ("V9-formal-14060","V11-full","RRUFF-Cu1011","RRUFF-historical-extra")},
        "reference_records":{"V9":v9count,"V11":v11count,"RRUFF-Cu1011":rr_summary(cu),"RRUFF-historical-extra":rr_summary(extra),"historical_scope":hscope},
        "legacy_funnel_readback":{"raw":len(again),"array_valid":sum(r["array_valid"]=="True" for r in again.values()),
            "structure":sum(not r["structure_error"] for r in again.values()),"stable_label":sum(r["crystal_system_stable"]=="True" for r in again.values()),
            "strict_cu_cover_all":sum(r["cu_ka_mapped_covers_10_80"]=="True" for r in again.values()),"strict_labeled_cu_cover":sum(r["mapped_cu_ka_10_80_broad_eligible"]=="True" for r in again.values()),"spectrum_unique":sum(r["mapped_cu_ka_10_80_broad_unique_eligible"]=="True" for r in again.values()),
            "within_cnrs_structural_parents":sum(r["mapped_cu_ka_10_80_broad_parent_eligible"]=="True" for r in again.values()),
            "legacy_independent":sum(r["mapped_cu_ka_10_80_broad_parent_independent_eligible"]=="True" for r in again.values())},
        "limits":["No manual phase-purity check; an unlinked COD cell or unconfirmed single-phase reference never supplies a label.","RRUFF DIF references can be incomplete or proxies; no demonstrated match is not proof of specimen-level independence.",
                  "Reference matching uses normalized elemental composition blocks and tolerant atomic-structure matching; composition-only similarity is not an exclusion when tested and distinct.",
                  "New source-only database has no HPO, checkpoint, early-stopping, validation or test designation. Parent overlap is not a model outcome."]}
    dump(a.out/"summary.json",summary)
    index={x.name:ref.sha(x) for x in sorted(a.out.iterdir()) if x.is_file()}
    manifest={k:ref.sha(p) for k,p in {"raw_archive":a.archive,"old_318":a.legacy_members,"old_full":a.legacy_full,"legacy_readback":a.legacy_readback,
         "v9":a.v9,"rruff_manifest":a.rruff_manifest,"rruff_historical_extra":a.rruff_historical,"rruff_historical_scope":a.rruff_historical_scope,"zenodo_latest":a.zenodo_latest,"cod_reference_bridge":a.cod_bridge,"v10_v11_comparison":a.version_comparison,"v10_v11_numeric_readback":a.version_array_readback,"script":Path(__file__),"reference_script":Path(ref.__file__),"legacy_script":Path(legacy.__file__),
         "rruff_raw_zip":a.rruff_folder/"XY_RAW.zip","rruff_dif_zip":a.rruff_folder/"DIF.zip","rruff_cif_zip":a.rruff_folder/"cif.zip",
         **{p.name:p for p in paths}}.items()}
    dump(a.out/"freeze.json",dict(schema=SCHEMA,status="FROZEN_SOURCE_ONLY",inputs=manifest,artifacts=index,
        raw_predictions_run=False,formal_results_opened=False,legacy_preserved_count=318))
    print(json.dumps({"counts":counts,"parents":summary["parent_tiers"],"added":summary["new_parent_tiers_excluding_historical_parents"],"sha256":ref.sha(a.out/"freeze.json")},sort_keys=True),flush=True)

if __name__=="__main__":
    main()
