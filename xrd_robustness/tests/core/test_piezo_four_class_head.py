import hashlib
import numpy as np
import pytest
from xrd_robustness.gen4.piezo_four_class_head import PiezoLinearHead4, CLASSES

def test_four_class_head_loads_and_scores(tmp_path):
    p=tmp_path/"head.npz"
    np.savez_compressed(p,weight=np.zeros((3584,4)),bias=np.array([0.,1.,2.,3.]),
        shift=np.zeros(3584),div=np.ones(3584),sample_l2=True,classes=np.array(CLASSES))
    h=PiezoLinearHead4(p,hashlib.sha256(p.read_bytes()).hexdigest())
    q=h.scores(np.ones((2,3584)))
    assert h.classes==("orthorhombic","tetragonal","trigonal","cubic")
    assert q.shape==(2,4)
    assert np.allclose(q.sum(axis=1),1.)

def test_four_class_head_rejects_wrong_hash(tmp_path):
    p=tmp_path/"head.npz"
    np.savez_compressed(p,weight=np.zeros((3584,4)),bias=np.zeros(4),
        shift=np.zeros(3584),div=np.ones(3584),sample_l2=True,classes=np.array(CLASSES))
    with pytest.raises(ValueError,match="SHA-256"):
        PiezoLinearHead4(p,"0"*64)

def test_four_class_head_rejects_three_class_schema(tmp_path):
    p=tmp_path/"head.npz"
    np.savez_compressed(p,weight=np.zeros((3584,3)),bias=np.zeros(3),
        shift=np.zeros(3584),div=np.ones(3584),sample_l2=True,
        classes=np.array(("orthorhombic","tetragonal","trigonal")))
    with pytest.raises(ValueError,match="schema"):
        PiezoLinearHead4(p,hashlib.sha256(p.read_bytes()).hexdigest())
