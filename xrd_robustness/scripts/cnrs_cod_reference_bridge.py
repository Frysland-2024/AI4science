"""Trace archived CNRS observations to public COD reference CIFs through CrystalDB B4.

This bridge never imports a spectrum from another database into CNRS.
"""
import argparse,csv,hashlib,io,json,math,re,warnings,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from pymatgen.io.cif import CifParser
from cnrs_expansion_references import NUM,close_cell,cell_key,spectrum
import audit_opxrd_cnrs_7cs as legacy

B4_MD5="7f8d6c1c397a869377836e3650d7b568"
TOP="B4_PXRD_CIF_Pairs/"

def table(z,name):
    return list(csv.DictReader(io.StringIO(z.read(TOP+name).decode("utf-8-sig"))))

def source_code(reference):
    m=re.fullmatch(r"STR_COD_(\d{7})",reference)
    return m[1] if m else ""

def build(archive, raw):
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest()!=B4_MD5:raise ValueError("wrong CrystalDB B4 release")
    records={};bylen=defaultdict(list);hashes=defaultdict(set)
    for f in sorted(raw.glob("pattern_*.json")):
        obj=json.loads(f.read_bytes());label=legacy.parse_json_like(obj["label"])
        phase=legacy.parse_phase(label["phases"][0]) if len(label["phases"])==1 else {}
        x,y=(legacy.numeric_sequence(obj.get(k)) for k in ("two_theta_values","intensities"))
        sx=spectrum(x,y)
        if not sx:continue
        records[f.stem]=(x,y,phase)
        bylen[len(x)].append(f.stem)
        for h in (sx,spectrum(x,y,True)):
            if h:hashes[h].add(f.stem)
    matches=defaultdict(list);rruff_refs=defaultdict(set)
    with zipfile.ZipFile(archive) as z:
        rows=table(z,"dataset.csv")
        meta={v["pattern_id"]:v for v in table(z,"metadata.csv")}
        for r in rows:
            d=meta[r["pattern_id"]];cod=source_code(d["structure_id"])
            if not cod or d["reference_CIF_block"]!=cod:continue
            if r["source"]=="RRUFF":
                rruff_refs[d["source_record_id"]].add(cod)
            if r["source"] not in ("COD","OPXRD"):continue
            if d["intensity_kind"] not in ("measured_observed","measured_counts","source_processed_observed"):continue
            text=z.read(TOP+r["curve_path"]).decode("utf8",errors="replace")
            pts=[]
            for ln in text.splitlines():
                a=re.split(r"[\s,]+",ln.strip())
                if len(a)==2 and all(NUM.fullmatch(x) for x in a):pts.append(tuple(map(float,a)))
            if not pts:continue
            x,y=zip(*pts)
            cand=hashes[spectrum(x,y)]|hashes[spectrum(x,y,True)]
            for k in bylen[len(x)]:
                if k in cand:continue
                cx,cy,_=records[k]
                if np.allclose(x,cx,rtol=0,atol=1e-5) and np.allclose(y,cy,rtol=4e-7,atol=1e-5):
                    cand.add(k)
            for j in sorted(cand):
                cif=z.read(TOP+r["cif_path"])
                cif_sha=hashlib.sha256(cif).hexdigest()
                if Path(r["cif_path"]).stem!=cif_sha or not re.search(rb"(?m)^data_"+cod.encode()+rb"\s*$",cif):
                    raise ValueError("COD CIF block/source identity changed")
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore",UserWarning)
                        ss=CifParser.from_str(cif.decode("utf8",errors="replace")).parse_structures(primitive=False,check_occu=True)
                    s=ss[0] if len(ss)==1 else None
                except (ValueError,TypeError,IndexError,KeyError,AttributeError,RuntimeError):
                    s=None
                phase=records[j][2];cell=legacy.parse_lattice(phase["lattice"]) if phase.get("lattice") else ()
                same_cell=bool(s and cell and close_cell(cell_key(cell),cell_key(s.lattice.parameters)))
                direct=d.get("wavelength_status")=="explicit_numeric" and d.get("wavelength_A")
                matches[j].append(dict(cod_id=cod,source=r["source"],crystaldb_id=r["pattern_id"],
                    source_phase_character=d.get("source_phase_character"),intensity_kind=d["intensity_kind"],association=r["association_level"],
                    qualification=r["release_qualification"],cif_path=r["cif_path"],cif_sha256=cif_sha,
                    single_match=len(cand)==1,physical_cif_cell_match=same_cell,wavelength_A=float(d["wavelength_A"]) if direct else None,
                    structure=s.as_dict() if s is not None and not phase.get("basis") and same_cell else None,
                    original_basis_available=bool(phase.get("basis"))))
    out={}
    for scan,rows in matches.items():
        ids={r["cod_id"] for r in rows}
        if len(ids)!=1:
            out[scan]=dict(status="ambiguous_multiple_COD",candidate_ids=sorted(ids))
            continue
        # Even if two opXRD products are duplicate traces, individual label admission
        # requires a uniquely linked observation. A conditional CIF remains evidence only.
        row=sorted(rows,key=lambda v:(not v["single_match"],not v["physical_cif_cell_match"],v["qualification"]!="strict",v["crystaldb_id"]))[0]
        row["status"]="verified_reference_link"
        row["admit_recovered_label"]=bool(row["single_match"] and row["physical_cif_cell_match"]
            and row["qualification"]=="strict" and row["source_phase_character"]=="single_phase"
            and row["intensity_kind"] in ("measured_observed","measured_counts")
            and row["association"]=="source_reported_reference" and row["structure"])
        out[scan]=row
    return dict(source="CrystalDB B4 DOI 10.5281/zenodo.24652819; COD CIF references only",
                archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                matching="same ordered numerical PXRD (exact/normalized hash or tightly equal axis and intensity); no added spectra",
                cnrs=out,rruff_cod_ids={k:sorted(v) for k,v in rruff_refs.items()})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,required=True);p.add_argument("--raw",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();result=build(a.archive,a.raw)
    with a.out.open("x",encoding="utf8") as f:json.dump(result,f,sort_keys=True,separators=(",",":"),allow_nan=False)
    rows=list(result["cnrs"].values())
    print(json.dumps(dict(matched=len(rows),admit_recovered_labels=sum(bool(x.get("admit_recovered_label")) for x in rows),
        missing_basis_reference_candidates=sum(bool(x.get("structure")) for x in rows),
        rruff_source_cod_links=len(result["rruff_cod_ids"]))))
if __name__=="__main__":main()
