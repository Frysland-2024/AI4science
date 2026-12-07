"""Read the frozen RRUFF-1036 primary inputs without model inference."""
from collections import Counter
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np

from ..structure_data import CRYSTAL_SYSTEMS
from .rruff_cu1011 import _verified_bytes

MANIFEST_SHA256 = "aaf5c8c05c74fcab050db5c2203ea2f4940cec9a492e40e0099c2b14d1d71804"
INPUTS_SHA256 = "b4082689af39baf5a74fa6b7590a8c67ddb09ecac1ae2d19b2a7747f93f0edd3"
SHAPE = (1036, 3501)
CLASS_COUNTS = (97, 340, 217, 47, 132, 82, 121)
GROUPS = ("FROZEN_CU1011_UNCHANGED", "MO_RADIATION_SEPARATE_PROTOCOL", "CU_PARTIAL_10_80_DENSE", "CU_FULL_SAME_SYSTEM_MIXTURE")
MISSING_COUNTS = (0,)*1011 + (219,43,103,0,152,106,137,422,43,0,317,262,81,152,83,0,353,75,405,500,999,1001,0,0,0)

def load_frozen_inputs(manifest_path: Path, inputs_path: Path):
    """Verify ordered membership, spectrum geometry, masks, labels and SHA-256."""
    rows = list(csv.DictReader(io.StringIO(_verified_bytes(manifest_path, MANIFEST_SHA256).decode("utf8"), newline="")))
    ids = tuple(r["sample_variant_id"] for r in rows)
    systems = tuple(r["final_candidate_system"] for r in rows)
    indices = np.array([int(r["v11_label_index"]) for r in rows], dtype=np.int64)
    groups = tuple(r["source_group"] for r in rows)
    missing = tuple(int(r["observation_missing_bins"]) for r in rows)
    if len(ids) != SHAPE[0] or "" in ids or len(set(ids)) != len(ids):
        raise ValueError("expected 1036 unique primary sample IDs")
    if groups != (GROUPS[0],)*1011 + (GROUPS[1],)*19 + (GROUPS[2],)*3 + (GROUPS[3],)*3 or missing != MISSING_COUNTS:
        raise ValueError("frozen source groups or missing-bin counts differ")
    if Counter(systems) != dict(zip(CRYSTAL_SYSTEMS, CLASS_COUNTS, strict=True)):
        raise ValueError("primary class counts differ")
    if tuple(indices) != tuple(CRYSTAL_SYSTEMS.index(s) for s in systems):
        raise ValueError("manifest indices differ from model class order")
    with np.load(io.BytesIO(_verified_bytes(inputs_path, INPUTS_SHA256)), allow_pickle=False) as data:
        if not np.array_equal(data["sample_ids"], ids) or not np.array_equal(data["crystal_system_labels"], systems):
            raise ValueError("input sample IDs or labels differ from ordered primary manifest")
        spectra, observed = data["xrd_input"], data["observation_mask"]
    if spectra.shape != SHAPE or spectra.dtype != np.float32:
        raise ValueError("expected 1036 by 3501 float32 spectra")
    if observed.shape != SHAPE or observed.dtype != np.bool_:
        raise ValueError("invalid observation mask")
    if not np.isfinite(spectra).all() or spectra.min() < 0:
        raise ValueError("spectra must be finite and nonnegative")
    if not np.allclose(spectra.max(axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("input spectra must be max-normalized")
    for i, (group,n) in enumerate(zip(groups,missing,strict=True)):
        expected = np.ones(SHAPE[1], dtype=bool)
        if n:
            if group == GROUPS[1]:
                expected[:n] = False
                edge = spectra[i,:n]
            elif group == GROUPS[2]:
                expected[-n:] = False
                edge = spectra[i,-n:]
            else:
                raise ValueError("historical fully observed group has missing bins")
            if not np.all(edge == edge[0]):
                raise ValueError("nonconstant missing boundary")
        if not np.array_equal(observed[i],expected):
            raise ValueError("observation mask differs from frozen source coverage")
    return ids, spectra, indices

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--inputs",type=Path,required=True)
    a=p.parse_args()
    _,x,y=load_frozen_inputs(a.manifest,a.inputs)
    print(json.dumps(dict(status="FROZEN_INPUT_CONTRACT_PASSED",shape=list(x.shape),class_counts=dict(zip(CRYSTAL_SYSTEMS,np.bincount(y).tolist())))))

if __name__=="__main__":
    main()
