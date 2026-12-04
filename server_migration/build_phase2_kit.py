"""Build an independent, private, provider-neutral kit without altering older archives."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from phase2_delivery import sha256
from verify_source_snapshot import read_and_validate_manifest
from one_click_v11 import VALIDATION_OOD_PROFILES
from xrd_robustness.evaluation.rruff_cu1011 import MANIFEST_SHA256, INPUTS_SHA256


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def copy_verified(src,dst,expected):
    if sha256(src)!=expected:
        raise RuntimeError("Input hash mismatch: "+str(src))
    shutil.copy2(src,dst)
    if sha256(dst)!=expected:
        raise RuntimeError("Copied file hash mismatch: "+str(dst))


def build(a):
    destination=a.destination.resolve()
    destination.mkdir(parents=True,exist_ok=False)
    source=read_and_validate_manifest(a.source_snapshot)
    old={}
    for line in (a.legacy_kit/"SHA256SUMS.txt").read_text().splitlines():
        h,name=line.split(None,1);old[name.strip()]=h
    for name in ("structure_shards.zip","peak_cache_bundle.zip","a0_reference_checkpoint.zip"):
        copy_verified(a.legacy_kit/name,destination/name,old[name])
    copy_verified(a.source_snapshot,destination/"source_snapshot.zip",sha256(a.source_snapshot))
    index=a.validation_panel_dir/"panel_index.json"
    panel=read(index); identity=panel["identity"]
    # Only this previously audited, immutable panel set, not arbitrary old files.
    if sha256(index)!="2daad084b19d4a1219c6ad5f0f5a90ac3a004942d1936038f2c2dfdc0cd6e482":
        raise RuntimeError("Validation index differs from locally verified .7 panel")
    if set(panel["entries"])!=set(VALIDATION_OOD_PROFILES) or identity["data_shape"]!=[23245,3501]:
        raise RuntimeError("Invalid full Validation panel identity")
    with zipfile.ZipFile(a.source_snapshot) as z:
        for name,expected in identity["render_source_sha256"].items():
            raw=z.read("AI4science/"+name)
            lf=raw.replace(bytes([13,10]),bytes([10]))
            if expected not in (hash_bytes(raw),hash_bytes(lf),hash_bytes(lf.replace(bytes([10]),bytes([13,10])))):
                raise RuntimeError("Renderer differs beyond newline normalization: "+name)
        if hash_bytes(z.read("AI4science/xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json"))!=identity["simulation_config_sha256"]:
            raise RuntimeError("Simulator configuration differs from panel")
        for name in ("start_server.sh","verify_source_snapshot.py","payload_contract.py"):
            data=z.read("AI4science/server_migration/"+name)
            (destination/name).write_bytes(data)
    with zipfile.ZipFile(destination/"peak_cache_bundle.zip") as z:
        name="AI4science/xrd_robustness/data/merged_154975_v11/training_records.v1.jsonl"
        if hash_bytes(z.read(name))!=identity["source_manifest_sha256"]:
            raise RuntimeError("Training manifest differs from panel")
        name="AI4science/xrd_robustness/data/merged_154975_v11/validation/manifests/peak_cache_manifest.v7.reflection.csv"
        if hash_bytes(z.read(name))!=identity["validation_peak_cache_source"]["manifest_sha256"]:
            raise RuntimeError("Validation cache index differs from panel")
    prefix="AI4science/server_runs/v11_a0_js_optuna/validation_panels_v11/"
    archive=destination/"validation_panel_bundle.zip"
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        z.write(index,prefix+index.name)
        for profile,entry in panel["entries"].items():
            for view,expected in zip(("first","second"),entry["sha256"]):
                p=a.validation_panel_dir/(profile+"."+view+".npy")
                if sha256(p)!=expected: raise RuntimeError("Validation panel changed: "+p.name)
                z.write(p,prefix+p.name)
    with zipfile.ZipFile(archive) as z:
        for profile,entry in panel["entries"].items():
            for view,expected in zip(("first","second"),entry["sha256"]):
                h=hashlib.sha256()
                with z.open(prefix+profile+"."+view+".npy") as f:
                    for block in iter(lambda:f.read(4*1024*1024),b""): h.update(block)
                if h.hexdigest()!=expected: raise RuntimeError("Archived Validation panel hash mismatch")
    private=destination/"rruff_private"
    private.mkdir()
    freeze=read(a.rruff_evidence/"RRUFF_CU1011_PRIMARY_SELECTION_FREEZE_20261104.json")
    copy_verified(a.rruff_evidence/freeze["source_and_model_input_manifest"]["name"],private/"manifest.csv",MANIFEST_SHA256)
    copy_verified(a.rruff_evidence/freeze["model_input_file"]["name"],private/"inputs.npz",INPUTS_SHA256)
    review=read(a.source_review)
    aliases=review.get("independent_alias_dictionary_check",{})
    if review.get("status")!="SOURCE_REPLAY_PASS" or review.get("n")!=1011 or review.get("spectral_mismatches")!=[] or review.get("model_inference") is not False or aliases.get("n_rows")!=134:
        raise RuntimeError("Source replay report is incomplete")
    review_sha=sha256(a.source_review)
    copy_verified(a.source_review,private/"source_review.json",review_sha)
    for name,gate,disposition in (
        ("provenance","measurement_provenance","All 1011 RAW/DIF sources reproduce the frozen spectra exactly; Cu wavelength is inferred from DIF and prior physical alignment, not directly recorded in RAW. Retain the fixed cohort and disclose inference."),
        ("labels","label_exceptions","All 134 nonstandard SG symbols resolve to original crystal systems in Gemmi/spglib; 34 RAW-DIF cell differences and four mixture/impurity flags retained, two explicit mixture ratios unknown. Reference-based labels, not independent structural refinement.")):
        row={"gate":gate,"status":"REVIEWED_WITH_LIMITATIONS","date":"2026-12-04","reviewer":"local source replay and dictionary audit",
             "disposition":disposition,"source_review_sha256":review_sha,"manifest_sha256":MANIFEST_SHA256,"inputs_sha256":INPUTS_SHA256}
        (private/(name+".json")).write_text(json.dumps(row,indent=2),encoding="utf8")
    # The private input files stay local; no approval or provider credentials supplied.
    all_files=sorted(p for p in destination.rglob("*") if p.is_file())
    (destination/"SHA256SUMS.txt").write_bytes("".join(sha256(p)+"  "+p.relative_to(destination).as_posix()+chr(10) for p in all_files).encode("ascii"))
    receipt={"status":"LOCAL_KIT_VERIFIED","source_git_commit":source["source_git_commit"],
             "files":len(all_files),"bytes":sum(p.stat().st_size for p in all_files),
             "provider":"UNDECIDED","target_stage0":"NOT_RUN","formal_training":"NOT_RUN","owner_authorization":"NOT_ISSUED"}
    (destination/"kit_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(json.dumps(receipt,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source-snapshot","legacy-kit","validation-panel-dir","rruff-evidence","source-review","destination"):
        p.add_argument("--"+name,type=Path,required=True)
    build(p.parse_args())

if __name__=="__main__": main()
