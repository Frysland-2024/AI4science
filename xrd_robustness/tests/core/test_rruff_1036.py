"""Source-only fixture tests; no real test spectra or model predictions."""
import csv
import hashlib
from unittest.mock import patch
import numpy as np
import pytest
from xrd_robustness.evaluation import rruff_1036 as rr

@pytest.fixture
def fixture(tmp_path):
    ids=np.array([f"fixture-{i}" for i in range(1036)])
    indices=np.repeat(np.arange(7),rr.CLASS_COUNTS)
    systems=np.array(rr.CRYSTAL_SYSTEMS)[indices]
    groups=(rr.GROUPS[0],)*1011+(rr.GROUPS[1],)*19+(rr.GROUPS[2],)*3+(rr.GROUPS[3],)*3
    x=np.ones(rr.SHAPE,dtype=np.float32)
    mask=np.ones(rr.SHAPE,dtype=bool)
    for i,(g,n) in enumerate(zip(groups,rr.MISSING_COUNTS)):
        if n:
            if g==rr.GROUPS[1]:mask[i,:n]=False
            else:mask[i,-n:]=False
    m=tmp_path/"manifest.csv";p=tmp_path/"inputs.npz"
    with m.open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(("sample_variant_id","final_candidate_system","v11_label_index","source_group","observation_missing_bins"))
        w.writerows(zip(ids,systems,indices,groups,rr.MISSING_COUNTS))
    def load():
        np.savez_compressed(p,sample_ids=ids,crystal_system_labels=systems,xrd_input=x,observation_mask=mask)
        with patch.multiple(rr,MANIFEST_SHA256=hashlib.sha256(m.read_bytes()).hexdigest(),INPUTS_SHA256=hashlib.sha256(p.read_bytes()).hexdigest()):
            return rr.load_frozen_inputs(m,p)
    return load,x,mask

def test_valid_1036(fixture):
    load,x,mask=fixture
    ids,spectra,labels=load()
    assert len(ids)==1036
    assert spectra.shape==rr.SHAPE
    assert np.bincount(labels).tolist()==list(rr.CLASS_COUNTS)
    assert (~mask.all(axis=1)).sum()==19

def test_mask_tampering(fixture):
    load,x,mask=fixture
    mask[0,0]=False
    with pytest.raises(ValueError,match="observation mask differs"):
        load()

def test_nonconstant_padding(fixture):
    load,x,mask=fixture
    x[1011,0]=.3
    with pytest.raises(ValueError,match="nonconstant missing boundary"):
        load()

def test_wrong_digest(tmp_path):
    p=tmp_path/"fake";p.write_bytes(b"fake")
    with pytest.raises(ValueError,match="SHA-256 mismatch"):
        rr.load_frozen_inputs(p,p)

def test_added_mixture_group_is_fully_observed(fixture):
    load,x,mask=fixture
    mask[-1,0]=False
    with pytest.raises(ValueError,match="observation mask differs"):
        load()
