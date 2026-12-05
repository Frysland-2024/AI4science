"""Local-only, Train-only contiguous cache of ideal peak invariants.

No rendered spectra, no held-out data and no pickle. The original NPZ files
remain authoritative. A pack is immutable and atomically published only after
all arrays and the index have been hashed. Experimental engineering utility.
"""
from dataclasses import dataclass, replace
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import time
import uuid
import numpy as np

from .simulation_interfaces import PeakTable
from .preferred_orientation import canonical_hkl, march_dollase_factor
from .perturbation_strategy import PerturbationContext
from .simulator_v11 import sample_line_profile_parameters
from .gpu_renderer_v11 import PreparedView

# Explicit little-endian format, portable across supported hosts.
FIELDS={
    "positions":("<f8",1),"intensities":("<f8",1),"units":("<f8",3),
    "weights":("<f8",1),"reflection_indices":("<i4",1),
    "candidate_indices":("<i4",1),"candidate_hkls":("<i8",3),
}


def _digest(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def _load_source(path):
    blob=Path(path).read_bytes()
    with np.load(io.BytesIO(blob),allow_pickle=False) as data:
        keys=("positions","intensities","hkls","multiplicities","reciprocal_vectors","reflection_peak_indices")
        if not set(keys).issubset(data.files):raise ValueError("Incomplete reflection data")
        table=PeakTable(**{k:data[k] for k in keys})
    return table,hashlib.sha256(blob).hexdigest()


def pack_train(records, destination, source_manifest, *, max_seconds=1800,
               max_bytes=8*1024**3,expected_sources=None,source_peak_manifest=None):
    """Pack canonical Train records in caller's order; never overwrite a pack."""
    records=list(records)
    destination=Path(destination).resolve()
    source_manifest=Path(source_manifest).resolve()
    train_root=(source_manifest.parent/"train").resolve()
    if not 1<=len(records)<=108478 or not 1<=max_seconds<=3600:
        raise ValueError("Invalid bounded Train pack")
    if len({r.material_id for r in records})!=len(records):
        raise ValueError("Duplicate material ID")
    if destination.exists():raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temp=destination.with_name(destination.name+".partial-"+uuid.uuid4().hex[:10])
    temp.mkdir()
    counts={k:0 for k in FIELDS}
    started=time.monotonic()
    with ExitStack() as stack:
        streams={k:stack.enter_context((temp/(k+".bin")).open("wb")) for k in FIELDS}
        index=stack.enter_context((temp/"index.jsonl").open("w",encoding="utf8",newline="\n"))
        for number,record in enumerate(records,1):
            if record.split!="train":raise ValueError("Non-Train record refused")
            path=Path(record.peak_table_path).resolve()
            if not path.is_relative_to(train_root) or path.suffix!=".npz":
                raise ValueError("Non-Train peak path refused")
            if time.monotonic()-started>max_seconds:raise TimeoutError("Train pack time bound")
            table,source_sha=_load_source(path)
            if expected_sources is not None:
                expected=expected_sources.get(record.material_id)
                if expected!=(source_sha,len(table.positions),len(table.hkls)):
                    raise ValueError("Frozen Train source hash/shape mismatch")
            vectors=table.reciprocal_vectors
            candidates=np.asarray(table._candidate_reflection_indices,dtype=np.int32)
            arrays={
                "positions":table.positions,"intensities":table.intensities,
                "units":vectors/np.linalg.norm(vectors,axis=1,keepdims=True),
                "weights":table.multiplicities,
                "reflection_indices":table.reflection_peak_indices,
                "candidate_indices":candidates,
                "candidate_hkls":np.asarray([table._canonical_hkls[i] for i in candidates],dtype=np.int64)
            }
            bounds={}
            for field,(dtype,width) in FIELDS.items():
                a=np.asarray(arrays[field],dtype=dtype).reshape(-1,width)
                bounds[field]=[counts[field],len(a)]
                streams[field].write(a.tobytes(order="C"))
                counts[field]+=len(a)
            index.write(json.dumps({"material_id":record.material_id,"label":int(record.label),
                "source_sha256":source_sha,"bounds":bounds},separators=(",",":"))+"\n")
            if sum(counts[k]*np.dtype(d).itemsize*w for k,(d,w) in FIELDS.items())>max_bytes:
                raise RuntimeError("Train pack byte bound")
            if number%10000==0:
                print("TRAIN_PACK",number,len(records),round(time.monotonic()-started,1),flush=True)
    files={k+".bin":{"bytes":(temp/(k+".bin")).stat().st_size,
                    "sha256":_digest(temp/(k+".bin"))} for k in FIELDS}
    files["index.jsonl"]={"bytes":(temp/"index.jsonl").stat().st_size,"sha256":_digest(temp/"index.jsonl")}
    receipt={"format":"v11-train-packed-invariants-v1","split":"train","parents":len(records),
             "source_manifest_sha256":_digest(source_manifest),"array_rows":counts,"files":files,
             "seconds":time.monotonic()-started,"no_rendered_spectra":True}
    if source_peak_manifest is not None:
        receipt["source_peak_manifest_sha256"]=_digest(source_peak_manifest)
        receipt["all_source_hashes_and_shapes_verified"]=expected_sources is not None
    (temp/"pack_manifest.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    temp.rename(destination)
    return receipt


@dataclass
class PackedPeakView:
    positions: np.ndarray
    intensities: np.ndarray
    units: np.ndarray
    weights: np.ndarray
    reflection_indices: np.ndarray
    candidate_indices: np.ndarray
    candidate_hkls: np.ndarray


class PackedTrainStore:
    def __init__(self,path,*,verify=True):
        path=Path(path)
        receipt=json.loads((path/"pack_manifest.json").read_text(encoding="utf8"))
        if receipt["format"]!="v11-train-packed-invariants-v1" or receipt["split"]!="train":
            raise ValueError("Incompatible Train pack")
        if set(receipt["files"])!={k+".bin" for k in FIELDS}|{"index.jsonl"} or set(receipt["array_rows"])!=set(FIELDS):
            raise ValueError("Incomplete packed manifest")
        self.receipt=receipt
        for name,info in receipt["files"].items():
            if name not in {k+".bin" for k in FIELDS}|{"index.jsonl"}:raise ValueError("Unexpected file")
            p=path/name
            if p.stat().st_size!=info["bytes"] or verify and _digest(p)!=info["sha256"]:
                raise ValueError("Corrupt Train pack: "+name)
        self.arrays={}
        for field,(dtype,width) in FIELDS.items():
            n=receipt["array_rows"][field]
            a=np.memmap(path/(field+".bin"),dtype=dtype,mode="r",shape=(n,width))
            self.arrays[field]=a[:,0] if width==1 else a
        self.index={}
        offsets={k:0 for k in FIELDS}
        with (path/"index.jsonl").open(encoding="utf8") as f:
            for line in f:
                r=json.loads(line)
                if r["material_id"] in self.index:raise ValueError("Duplicate packed parent")
                if set(r["bounds"])!=set(FIELDS) or not 0<=int(r["label"])<=6:
                    raise ValueError("Invalid packed index row")
                for field,(start,length) in r["bounds"].items():
                    if start!=offsets[field] or length<0 or start+length>len(self.arrays[field]):
                        raise ValueError("Noncontiguous packed index")
                    offsets[field]+=length
                self.index[r["material_id"]]=r
        if len(self.index)!=receipt["parents"] or offsets!=receipt["array_rows"]:
            raise ValueError("Incomplete Train pack")
    def __getitem__(self,material_id):
        r=self.index[material_id]
        return PackedPeakView(**{k:self.arrays[k][start:start+length]
                                for k,(start,length) in r["bounds"].items()})


def packed_orientation(table,params):
    if not params.preferred_orientation_active:return table.intensities,params
    n=min(int(params.candidate_low_index_count),len(table.candidate_indices))
    if n<=0:raise ValueError("No preferred orientation candidate")
    if params.preferred_hkl is None:
        pick=int(np.random.default_rng(params.orientation_seed).integers(0,n))
    else:
        hkl=canonical_hkl(params.preferred_hkl)
        found=np.flatnonzero(np.all(table.candidate_hkls==hkl,axis=1))
        if not len(found):raise ValueError("Preferred hkl not present")
        pick=int(found[0])
    hkl=tuple(int(x) for x in table.candidate_hkls[pick])
    resolved=replace(params,preferred_hkl=hkl)
    resolved.validate()
    axis=table.units[int(table.candidate_indices[pick])]
    factor=march_dollase_factor(table.units@axis,resolved.march_parameter)
    indices=table.reflection_indices
    denom=np.bincount(indices,weights=table.weights,minlength=len(table.positions))
    if np.any(denom<=0):raise ValueError("Missing reflection family")
    numer=np.bincount(indices,weights=factor*table.weights,minlength=len(table.positions))
    areas=table.intensities*(numer/denom)
    if not np.isfinite(areas).all() or np.any(areas<=0):raise ValueError("Invalid oriented areas")
    return areas,resolved


def prepare_packed_view(factory,table,material_id,epoch,step,view_id,config):
    context=PerturbationContext(material_id=material_id,split="train",epoch=epoch,
                                global_step=step,view_id=view_id,profile="train")
    draw=factory.strategy.sample_parameters(factory.strategy.sample_state(context),context)
    areas,params=packed_orientation(table,draw.parameters)
    sampled=sample_line_profile_parameters(config,rng_seed=draw.rng_seed)
    return PreparedView(table.positions+params.delta_2theta_deg,areas,params,
                        draw.rng_seed,sampled["crystallite_size_nm"],sampled["microstrain"])
