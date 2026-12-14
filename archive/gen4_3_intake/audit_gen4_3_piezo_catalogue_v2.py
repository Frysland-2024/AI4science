#!/usr/bin/env python3
"""Incremental GEN4.3 v2 policy admission; preserve v1 raw receipts. No splitting or training."""
import argparse,collections as C,csv,gzip,hashlib,io,json,os,shutil
from pathlib import Path
P=Path(__file__).resolve().parents[1]
D=P/"_local/PIEZO-Synthetic"; R=D/"gen4_3_audit"; V=R/"revision_v2"
BASE=R/"independent_geometry_groups.csv"; SNAP=V/"manifest_before_v2.csv"
RULE=P/"docs/state/gen4_3_data_protocol.json"
SYSTEMS=["triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic"]
RIGHTS={"COD_CC0","IUCr_RESEARCH_ONLY_ATTRIBUTE","DRYAD_CC0_SOURCE_DOCUMENTED_ADAPTATION_LOCAL"}
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def load(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def put(p,b):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+".v2tmp");t.write_bytes(b);os.replace(t,p)
def jout(p,x):put(p,(json.dumps(x,ensure_ascii=False,indent=2)+"\n").encode())
def wr(p,rows):
    rows=list(rows)
    if not rows:put(p,b"");return
    st=io.StringIO(newline="");w=csv.DictWriter(st,list(dict.fromkeys(k for x in rows for k in x)))
    w.writeheader();w.writerows(rows);put(p,st.getvalue().encode("utf-8-sig"))
def yes(x):return str(x).lower()=="true"

def matminer_recheck():
    """Read existing exact archive only; no database intake or CIF creation."""
    import numpy as np
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    rows=[x for x in read(BASE) if x["domain_relevance"] in ("Core","Related") and x["source"]=="Matminer" and x["gen4_3_admission"]=="HOLD_SOURCE_TERMS"]
    source=Path(rows[0]["source_path"]); assert all(Path(r["source_path"])==source for r in rows)
    l=json.load(gzip.open(source,"rt"));out=[]
    for r in rows:
        x=dict(zip(l["columns"],l["data"][int(r["structure_id"].split(":")[-1])-1]))
        s=Structure.from_dict(x["structure"])
        h=hashlib.sha256(json.dumps(s.as_dict(),ensure_ascii=True,sort_keys=True,separators=(",",":"),default=str).encode()).hexdigest()
        sg=[SpacegroupAnalyzer(s,symprec=v).get_space_group_number() for v in (.001,.01,.1)]
        ck="|".join(f"{k}:{v:.7f}" for k,v in sorted(s.composition.element_composition.fractional_composition.get_el_amt_dict().items()))
        dist=s.distance_matrix.copy();np.fill_diagonal(dist,np.inf)
        q=dict(structure_id=r["structure_id"],source_id=x["material_id"],payload_sha256=h,payload_match=h==r["payload_sha256"],composition_match=ck==r["composition_key"],reported_sg=int(x["space_group"]),sg_0001_001_01=sg,ordered=s.is_ordered,min_dist_A=float(dist.min()))
        q["pass"]=bool(q["payload_match"] and q["composition_match"] and q["source_id"]==r["source_id"] and s.is_ordered and np.isfinite(s.frac_coords).all() and s.volume>0 and dist.min()>=1.3 and sg[1]==sg[2]==int(r["space_group"])==q["reported_sg"] and sg[0]==sg[1])
        out.append(q)
    jout(V/"matminer_payload_qa.json",dict(archive_sha256=sha(source),baseline_sha256=sha(BASE),results=out))

def decide(r,occ,mat,license_evidence,representative):
    v1=r["gen4_3_admission"]; ident=r["structure_id"]
    for k in ("gen4_3_admission","admission_reason","split_eligibility","quality_status","license_status"):
        r[k+"_v1"]=r[k]
    r["gen4_3_protocol_version"]="v2"
    r["gen4_3_training_candidate_type"]="NONE"
    r["occupancy_renderer_qa"]="NOT_REQUIRED_OR_NOT_CHECKED"
    r["computed_payload_qa"]="NOT_CHECKED"
    r["source_rights_evidence"]="v1_receipt"
    r["direct_real_test_risk"]="UNREVIEWED_OR_NOT_ADMITTED"
    # Only the actual audited representative is newly released, not all near-duplicate aliases.
    if representative and r["domain_relevance"] in ("Core","Related") and v1=="HOLD_OCCUPANCY_RENDERER_QA":
        q=occ[ident]
        assert q["source_sha256"]==r["source_sha256"] and q["payload_sha256"]==r["payload_sha256"]
        assert sha(Path(r["source_path"]))==q["source_sha256"]
        r["occupancy_renderer_qa"]=q["renderer_status"]
        if q["geometry_and_occupancy_ready"] and not yes(r["protected_eval_exact_composition"]) and not yes(r["phase_source_conflict"]) and not yes(r["source_model_is_pressure_only"]):
            r["quality_status"]="PASS_AVERAGE_STRUCTURE_NOMINAL_QA"
            if r["license_status"] in RIGHTS:
                r["gen4_3_admission"]="TRAIN_CANDIDATE_LOCAL"
                r["admission_reason"]="v2 original occupancies and geometry preserved; native GSAS-II reflection calculation and BO6 connectivity passed; average Bragg model only, not local disorder, diffuse scattering or measured-domain calibration"
            else:
                r["gen4_3_admission"]="HOLD_SOURCE_TERMS"
                r["admission_reason"]="v2 nominal average-model compatibility passed; publisher data terms unverified"
        elif q.get("close_pair_count",0)>0:
            r["gen4_3_admission"]="HOLD_SPLIT_SITE_GEOMETRY_REVIEW"
            r["admission_reason"]="native occupancy import/reflections passed; unresolved close split-site alternatives, no site deletion or ordering allowed"
    if representative and r["domain_relevance"] in ("Core","Related") and v1=="HOLD_SOURCE_TERMS" and r["source"]=="Matminer":
        q=mat[ident]
        assert q["payload_sha256"]==r["payload_sha256"] and q["source_id"]==r["source_id"]
        r["computed_payload_qa"]="PASS" if q["pass"] else "REVIEW"
        r["license_status"]="DRYAD_CC0_SOURCE_DOCUMENTED_ADAPTATION_LOCAL"
        r["source_rights_evidence"]="Exact official Matminer archive checksum and explicit adaptation of CC0 Dryad data; cite both; downstream Figshare license unspecified; local research candidate only, no redistribution."
        # Preserve conservative geometry/label gate; no release solely from source terms.
        if q["pass"] and not yes(r["protected_eval_exact_composition"]) and not yes(r["phase_source_conflict"]) and not yes(r["source_model_is_pressure_only"]) and yes(r["verified_BO6_topology"]) and r["quality_status"].startswith("PASS"):
            r["gen4_3_admission"]="TRAIN_CANDIDATE_LOCAL"
            r["admission_reason"]="v2 ordered DFPT payload source ID/composition/hash, reported symmetry at three tolerances and geometry verified; documented CC0 data lineage for local research; not experimentally measured structure"
        else:
            r["gen4_3_admission"]="HOLD_GEOMETRY_SYMMETRY_OR_TOPOLOGY"
            r["admission_reason"]="v2 documented source data lineage; stricter independent geometry/symmetry review not passed"
    if r["gen4_3_admission"]=="TRAIN_CANDIDATE_LOCAL":
        assert not yes(r["protected_eval_exact_composition"]) and not yes(r["phase_source_conflict"]) and not yes(r["source_model_is_pressure_only"])
        assert r["license_status"] in RIGHTS
        r["gen4_3_training_candidate_type"]=("COMPUTED_LOCAL_WITH_ATTRIBUTION" if r["source_type"]=="computed" else "EXPERIMENTAL_AVERAGE_OCCUPANCY" if int(r["disordered_sites"]) else "EXPERIMENTAL_ORDERED")
        r["direct_real_test_risk"]="NO_DIRECT_TEST_DERIVATION_DETECTED_IN_SOURCE_AUDIT__RECHECK_BEFORE_FREEZE"
        r["known_structure_validation_eligibility"]="CONDITIONAL_ELIGIBLE_FRESH_INDEPENDENT_PERTURBATIONS_NO_SHARED_VIEWS"
        r["split_eligibility"]="TRAIN_OR_KNOWN_STRUCTURE_DEV_CANDIDATE__NO_FORMAL_ASSIGNMENT"
    else:
        r["known_structure_validation_eligibility"]="NOT_ELIGIBLE_PENDING_ADMISSION"
    pre=r["pretraining_group_assessment"]
    r["unseen_structure_validation_eligibility"]=("INELIGIBLE_PRETRAINING_EXPOSURE_OR_NEAR" if pre in ("seen_or_equivalent","near_pretraining") else "UNVERIFIED_UNSEEN__NOT_ELIGIBLE")
    r["unseen_family_validation_eligibility"]="NOT_CERTIFIED__OPTIONAL"
    r["standalone_eval_excluded"]="YES" # legacy column refers only to independent unseen-structure evaluation
    r["gen4_3_v2_reassessment"]="NEWLY_ADMITTED" if v1!="TRAIN_CANDIDATE_LOCAL" and r["gen4_3_admission"]=="TRAIN_CANDIDATE_LOCAL" else ("UNCHANGED" if r["gen4_3_admission"]==v1 else "RECLASSIFIED_HOLD")
    return r

def main(apply):
    rule=load(RULE);assert rule["schema"]=="ai4science.gen4_3_data_protocol.v2"
    assert all(x is False for x in rule["execution"].values())
    hist=load(R/"independent_readback_verification.json")
    snapshot=SNAP if SNAP.exists() else D/"manifest.csv"
    assert sha(snapshot)==hist["manifest_sha256"],"v1 manifest hash changed"
    v1rows=read(snapshot); reps=read(BASE)
    assert len(v1rows)==len({r["structure_id"] for r in v1rows})==1891 and len(reps)==1609
    lookup={r["structure_id"]:r for r in v1rows}; assert all(lookup[r["structure_id"]]==r for r in reps)
    old_target=[r for r in reps if r["domain_relevance"] in ("Core","Related")]
    assert len(old_target)==89
    assert sum(r["gen4_3_admission"]=="TRAIN_CANDIDATE_LOCAL" for r in old_target)==13
    assert sum(r["source_type"].startswith("experimental_") for r in old_target)==36
    integ=load(R/"integrity_receipt.json")
    guard={**integ["frozen_A4"],**integ["gen4_frozen_structure_sources"]}
    assert all(sha(f)==h for f,h in guard.items()),"frozen input drift"
    o=load(V/"occupancy_qa.json");m=load(V/"matminer_payload_qa.json");lic=load(V/"source_license_reassessment.json")
    assert o["baseline_sha256"]==m["baseline_sha256"]==sha(BASE) and o["worker_exit"]==0
    assert lic["matminer"]["file"]["id"]==13220621 and lic["dryad"]["license"]=="CC0-1.0"
    assert "10.5061/dryad.n63m4" in lic["matminer"]["adaptation_description"]
    assert "Data adapted from JSON files" in lic["matminer"]["adaptation_description"]
    mm=next(r for r in old_target if r["source"]=="Matminer" and r["gen4_3_admission"]=="HOLD_SOURCE_TERMS")
    src=Path(mm["source_path"])
    assert sha(src)==m["archive_sha256"]==lic["matminer"]["archive_sha256"]
    assert hashlib.md5(src.read_bytes()).hexdigest()==lic["matminer"]["file"]["computed_md5"]
    occ={r["structure_id"]:r for r in o["results"]}; mat={r["structure_id"]:r for r in m["results"]}
    assert set(occ)=={r["structure_id"] for r in old_target if r["gen4_3_admission"]=="HOLD_OCCUPANCY_RENDERER_QA"}
    assert set(mat)=={r["structure_id"] for r in old_target if r["gen4_3_admission"]=="HOLD_SOURCE_TERMS" and r["source"]=="Matminer"}
    repids={r["structure_id"] for r in reps}
    rows=[decide(dict(r),occ,mat,lic,r["structure_id"] in repids) for r in v1rows]
    idx={r["structure_id"]:r for r in rows};groups=[idx[r["structure_id"]] for r in reps]
    target=[r for r in groups if r["domain_relevance"] in ("Core","Related")]
    train=[r for r in target if r["gen4_3_admission"]=="TRAIN_CANDIDATE_LOCAL"]
    added=[r for r in train if r["gen4_3_v2_reassessment"]=="NEWLY_ADMITTED"]
    exp=[r for r in target if r["source_type"].startswith("experimental_")]
    assert len(target)==89 and len(exp)==36 and len({r["duplicate_group"] for r in groups})==1609
    assert not any(r["unseen_structure_validation_eligibility"].startswith("ELIGIBLE") for r in rows)
    assert all(r["known_structure_validation_eligibility"].startswith("CONDITIONAL") for r in train)
    assert all(sha(f)==h for f,h in guard.items())
    dc=lambda q,k:dict(C.Counter(r[k] for r in q))
    summary=dict(protocol="v2",source_rows=len(rows),catalogue_groups=len(groups),target_groups=len(target),target_experimental_groups=len(exp),target_computed_groups=len(target)-len(exp),v1_train_groups=13,train_candidate_groups=len(train),newly_admitted_groups=len(added),train_candidate_types=dc(train,"gen4_3_training_candidate_type"),new_admissions_by_type=dc(added,"gen4_3_training_candidate_type"),target_groups_by_admission=dc(target,"gen4_3_admission"),train_candidate_family=dc(train,"material_family"),train_candidate_systems=dc(train,"crystal_system"),train_candidate_pretraining=dc(train,"pretraining_group_assessment"),train_candidate_lineage_blocks=len({r["lineage_group"] for r in train}),known_structure_dev_candidate_groups=len(train),certified_unseen_structure_eval_groups=0,occupancy_QA_groups=len(occ),occupancy_native_pass=sum(q["renderer_status"]=="PASS" for q in occ.values()),occupancy_geometry_pass=sum(q["geometry_and_occupancy_ready"] for q in occ.values()),matminer_QA_groups=len(mat),matminer_geometry_pass=sum(q["pass"] for q in mat.values()),frozen_A4_verified=len(integ["frozen_A4"]),frozen_general_verified=len(integ["gen4_frozen_structure_sources"]),formal_assignments=0,training=False,scoring=False,large_scale_render=False)
    print(json.dumps(summary,indent=2),flush=True)
    if not apply:return
    V.mkdir(exist_ok=True,parents=True)
    if not SNAP.exists():put(SNAP,(D/"manifest.csv").read_bytes())
    else:
        current=sha(D/"manifest.csv")
        prior=load(V/"integrity_receipt.json").get("authority_sha256") if (V/"integrity_receipt.json").exists() else None
        assert current in (sha(SNAP),prior),"authority changed concurrently; refuse overwrite"
    assert sha(SNAP)==hist["manifest_sha256"]
    # Update root authority and legacy family-folder views; all v1 audit files retained intact.
    wr(D/"manifest.csv",rows)
    for fam in sorted({r["family"] for r in rows}):
        assert fam and "/" not in fam and "\\" not in fam
        wr(D/"families"/fam/"manifest.csv",[r for r in rows if r["family"]==fam])
    wr(V/"independent_geometry_groups.csv",groups);wr(V/"target_group_decisions.csv",target);wr(V/"train_candidate_groups.csv",train)
    wr(V/"admission_changes.csv",[r for r in target if r["gen4_3_v2_reassessment"]!="UNCHANGED"])
    wr(V/"legacy_hold_reassessment.csv",[r for r in rows if "HOLD" in r["legacy_hold_reason"]])
    families=sorted(set(r["material_family"] for r in target)|{"PNN-PZT","PLZT","BNT-BT"})
    for fname,key in (("coverage_family_crystal_system","crystal_system"),("coverage_family_space_group","space_group"),("coverage_family_source","source_type")):
        pairs=[(f,s) for f in families for s in SYSTEMS] if key=="crystal_system" else sorted({(r["material_family"],r[key]) for r in target})
        wr(V/(fname+".csv"),[dict(family=f,value=s,geometry_groups=sum(r["material_family"]==f and r[key]==s for r in target),experimental_groups=sum(r["material_family"]==f and r[key]==s for r in exp),candidate_groups=sum(r["material_family"]==f and r[key]==s for r in train)) for f,s in pairs])
    wr(V/"family_summary.csv",[dict(family=f,total=sum(r["material_family"]==f for r in target),experimental=sum(r["material_family"]==f for r in exp),computed=sum(r["material_family"]==f and r["source_type"]=="computed" for r in target),train_exp=sum(r["material_family"]==f and r["source_type"].startswith("experimental_") for r in train),train_computed=sum(r["material_family"]==f and r["source_type"]=="computed" for r in train)) for f in families])
    for name,keys in (("v1_v2_admission_matrix",["gen4_3_admission_v1","gen4_3_admission"]),("pretraining_usage_matrix",["pretraining_group_assessment","known_structure_validation_eligibility","unseen_structure_validation_eligibility"]),("source_admission_matrix",["source_type","gen4_3_admission"])):
        wr(V/(name+".csv"),[dict(zip(keys,k),count=n) for k,n in sorted(C.Counter(tuple(r[x] for x in keys) for r in target).items())])
    priorities={"PZT":"Independent room-temperature PZT phase and composition coverage; keep exact frozen A4 lineage protected; distinguish high-T cubic references from room-temperature applicability.", "PNN-PZT":"Independent deposited experimental structure and occupancy evidence.", "PLZT":"Independent deposited phase-specific composition, vacancy and occupancy evidence.", "KNN":"Resolve short split-site geometry and R3m/R3c source conflict without forced ordering.", "BNT":"Use admitted average-Bragg models; no assertion of resolved local disorder.", "BNT-BT":"Independent phase-specific R/T occupancy evidence.", "Other ABO3":"Related computed context only, do not count as direct target chemistry.", "BiFeO3":"Obtain independent experimental phase anchors if required.", "PZN":"Publisher data rights review before any release.", "PZN-PT":"Publisher data rights review before any release."}
    wr(V/"targeted_gaps.csv",[dict(family=f,train_groups=sum(r["material_family"]==f for r in train),experimental_train_groups=sum(r["material_family"]==f and r["source_type"].startswith("experimental_") for r in train),systems=";".join(sorted({r["crystal_system"] for r in train if r["material_family"]==f})),priority=priorities.get(f,"Preserve existing anchors; expand only according to measured target-domain evidence.")) for f in families])
    wr(V/"legacy_hold_outcome_matrix.csv",[dict(legacy_hold_reason=k[0],v1=k[1],v2=k[2],count=n) for k,n in sorted(C.Counter((r["legacy_hold_reason"],r["gen4_3_admission_v1"],r["gen4_3_admission"]) for r in rows).items())])
    jout(V/"summary.json",summary)
    put(D/"README.md",b"# PIEZO-Synthetic catalogue authority\nRoot manifest.csv and derived family manifests now use GEN4.3 protocol v2. Historical v1 audit files in gen4_3_audit are retained; gen4_3_audit/revision_v2 is the current audit and coverage authority, including the verbatim v1 manifest snapshot. No formal splits, training or scoring. See docs/GEN4_3_DATA_PROTOCOL.md.\n")
    assert len(read(D/"manifest.csv"))==len(rows)
    assert all(sha(f)==h for f,h in guard.items())
    jout(V/"integrity_receipt.json",dict(authority_sha256=sha(D/"manifest.csv"),before_v2_sha256=sha(SNAP),baseline_group_sha256=sha(BASE),protocol_sha256=sha(RULE),occupancy_receipt_sha256=sha(V/"occupancy_qa.json"),computed_receipt_sha256=sha(V/"matminer_payload_qa.json"),licence_receipt_sha256=sha(V/"source_license_reassessment.json"),frozen_files_verified=len(guard),formal_split_assignments=0,training=False,scoring=False,large_scale_render=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--apply",action="store_true")
    p.add_argument("--recheck-computed",action="store_true")
    a=p.parse_args()
    if a.recheck_computed:matminer_recheck()
    main(a.apply)
