"""Reference-structure and raw-metadata access for the CNRS audit; no inference."""
import csv,gzip,hashlib,json,re,zipfile,warnings
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from pymatgen.core import Composition, Element, Lattice, Structure

NUM=re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?")

def read_rows(path):
    with (gzip.open(path,"rt",encoding="utf8") if path.suffix==".gz" else path.open(encoding="utf-8-sig")) as f:
        yield from (json.loads(x) for x in f if x.strip())

def csv_rows(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def key(comp):
    c=comp.element_composition
    return tuple((str(e),round(float(q/c.num_atoms),6)) for e,q in sorted(c.items(),key=lambda t:str(t[0])))

@lru_cache(maxsize=170000)
def formula(text):
    if not text or "?" in text:return ()
    try:
        text=re.sub(r"\^[^^]*\^","",text).replace("_","").replace("[","(").replace("]",")").strip().split(";",1)[0]
        acc=Composition()
        for part in re.split("[\u00b7\u2022]",text):
            m=re.match(r"^\s*(\d+(?:\.\d+)?)\s*(?=[A-Z(])",part)
            acc+=Composition(part[m.end():] if m else part)*(float(m[1]) if m else 1)
        return key(acc) if acc.num_atoms and min(acc.values())>0 else ()
    except (ValueError,TypeError,AttributeError):return ()

def elems(comp):return tuple(k for k,_ in comp)
def distance(a,b):
    a,b=dict(a),dict(b)
    return sum(abs(a.get(k,0)-b.get(k,0)) for k in a.keys()|b.keys())

def spectrum(x,y,normalized=False):
    x=np.asarray(x,dtype="<f8");y=np.asarray(y,dtype="<f8")
    if x.ndim!=1 or y.shape!=x.shape or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all():return ""
    if normalized:
        ymax=np.max(np.abs(y))
        if ymax<=0:return ""
        x=np.round(x,5);y=np.round(y/ymax,6)
    return hashlib.sha256(str(len(x)).encode()+b":"+x.tobytes()+y.tobytes()).hexdigest()

def dif_structure(text):
    cell=re.search(r"CELL PARAMETERS\s*:\s*([^\r\n]+)",text,re.I)
    sg=re.search(r"SPACE GROUP\s*:\s*([^\r\n]+)",text,re.I)
    header=re.search(r"^[ \t]*ATOM[ \t]+X[ \t]+Y[ \t]+Z[ \t]+OCCUPANCY[^\r\n]*",text,re.M|re.I)
    if not (cell and sg and header):raise ValueError("DIF incomplete")
    lattice=tuple(map(float,NUM.findall(cell[1])[:6]))
    group=sg[1].strip().replace(" ","")
    if group in ("Fm3m","Fd3m","Pa3","Pm3m","Im3m","Ia3d"):
        group=group.replace("3","-3")
    basis={}
    for line in text[header.end():].splitlines():
        v=line.split()
        if not v:
            if basis:break
            continue
        if len(v)<5 or not all(NUM.fullmatch(x) for x in v[1:5]):break
        m=re.match(r"^([A-Z][a-z]?)",v[0])
        if not m or not Element.is_valid_symbol(m[1]):raise ValueError("DIF species unresolved")
        x,y,z,q=map(float,v[1:5])
        if not 0<q<=1.001:raise ValueError("DIF occupancy unresolved")
        pos=tuple(round(t%1,6)%1 for t in (x,y,z))
        site=basis.setdefault(pos,{})
        site[m[1]]=site.get(m[1],0)+q
    if not basis or any(sum(v.values())>1.01 for v in basis.values()):raise ValueError("DIF basis unresolved")
    return Structure.from_spacegroup(group,Lattice.from_parameters(*lattice),list(basis.values()),list(basis))


def mineral_key(n):
    return re.sub(r"[^a-z0-9]","",n.casefold().split("__")[0])

def cell_key(v):
    try:
        # Niggli reduction is used only as a candidate filter, never as a structure label.
        lat=Lattice.from_parameters(*v).get_niggli_reduced_lattice()
        return tuple(sorted(lat.abc)),tuple(sorted(lat.angles))
    except (ValueError,TypeError,RuntimeError,IndexError):
        return ()

def close_cell(a,b):
    if not a or not b:return False
    return max(abs(x-y)/max(x,y) for x,y in zip(a[0],b[0]))<=.025 and max(abs(x-y) for x,y in zip(a[1],b[1]))<=2.5

def cif_citation(raw):
    def field(k):
        m=re.search(r"(?mi)^_"+k+r"\s+([^\r\n]+)",raw)
        return m.group(1).strip("' \t\"") if m else ""
    return (field("journal_year"),field("journal_volume"),field("journal_page_first"))

def citation_cif(cifzip,cif_index,mineral,dif_text):
    from pymatgen.io.cif import CifParser
    citation=re.search(r"\b(\d+)\s+\((\d{4})\)\s+(\d+)\s*[-\u2013]",dif_text)
    cm=re.search(r"CELL PARAMETERS\s*:\s*([^\r\n]+)",dif_text,re.I)
    if not (citation and cm):return None,""
    volume,year,page=citation.groups()
    basis=[]
    cell=cell_key(tuple(map(float,NUM.findall(cm[1])[:6])))
    if not cell:return None,""
    for n in cif_index.get(mineral_key(mineral),[]):
        text=cifzip.read(n).decode("latin1")
        if cif_citation(text)!=(year,volume,page):continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                structs=CifParser.from_str(text).parse_structures(primitive=False,check_occu=True)
            if len(structs)==1 and close_cell(cell,cell_key(structs[0].lattice.parameters)):
                basis.append((structs[0],n))
        except (ValueError,TypeError,IndexError,KeyError,RuntimeError,AttributeError):
            continue
    return basis[0] if len(basis)==1 else (None,"")

def rruff_refs(folder,manifest,expected=1011,domain="RRUFF-Cu1011"):
    results=[]
    with zipfile.ZipFile(folder/"XY_RAW.zip") as raw,zipfile.ZipFile(folder/"DIF.zip") as dif,zipfile.ZipFile(folder/"cif.zip") as cif:
        cif_index=defaultdict(list)
        for n in cif.namelist():
            if n.lower().endswith(".cif"):cif_index[mineral_key(Path(n).name)].append(n)
        for r in csv_rows(manifest):
            rb,db=raw.read(r["raw_member"]),dif.read(r["dif_member"])
            rh,dh=(hashlib.sha256(t).hexdigest() for t in (rb,db))
            if (rh,dh)!=(r["raw_sha256"].lower(),r["dif_sha256"].lower()):raise ValueError("RRUFF frozen source changed")
            t=rb.decode("latin1")
            headers=dict(re.findall(r"^##([^=\r\n]+)=([^\r\n]*)",t,re.M))
            data=[]
            for ln in t.splitlines():
                ln=ln.strip()
                if not re.match(r"^[-+0-9.]",ln):continue
                a=re.split(r"\s*,\s*|\s+",ln)
                if len(a)==2 and all(NUM.fullmatch(v) for v in a):data.append(tuple(map(float,a)))
            x,y=zip(*data) if data else ([],[])
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    s=dif_structure(db.decode("latin1"))
                err=""
            except (ValueError,TypeError,IndexError,KeyError,RuntimeError) as e:
                s=None;err=type(e).__name__+":"+str(e)[:100]
            cif_ref=""
            if s is None:
                s,cif_ref=citation_cif(cif,cif_index,r["mineral_name"],db.decode("latin1"))
            raw_cell=re.search(r"CELL PARAMETERS\s*:\s*([^\r\n]+)",db.decode("latin1"),re.I)
            ck=cell_key(tuple(map(float,NUM.findall(raw_cell[1])[:6]))) if raw_cell else ()
            comp={v for v in (formula(headers.get("IDEAL CHEMISTRY","")),formula(headers.get("MEASURED CHEMISTRY","")),key(s.composition) if s else ()) if v}
            results.append(dict(id=r["sample_variant_id"],split=domain,domain=domain,raw_sha=rh,spectrum=spectrum(x,y),
                normalized=spectrum(x,y,True),comps=comp,structure=s,error=err,cell=ck,cif_reference=cif_ref))
    if len(results)!=expected or len({x["id"] for x in results})!=expected:raise ValueError("RRUFF archive linkage incomplete")
    return results

def libraries(paths,needed):
    blocks=defaultdict(list);counts=Counter()
    for p in paths:
        for v in read_rows(p):
            split=v.get("split","")
            counts[split]+=1
            c=formula(v.get("formula",""))
            if not c:counts["formula_unparsed"]+=1;continue
            if elems(c) not in needed:continue
            s=v.get("structure") or v.get("standardized_structure") or v.get("original_structure")
            blocks[elems(c)].append((c,v["material_id"],split,s))
    return blocks,dict(counts)
