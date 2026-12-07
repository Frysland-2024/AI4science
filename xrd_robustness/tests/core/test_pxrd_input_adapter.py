import numpy as np
import pytest
from xrd_robustness.evaluation.pxrd_input_adapter import CU,MO,GRID,convert_angles,adapt

def test_bragg_coordinates_and_full_grid():
    x=np.linspace(5,90,42501)
    mo,keep=convert_angles(x,CU,MO)
    back,valid=convert_angles(mo,MO,CU)
    assert keep.all() and valid.all()
    np.testing.assert_allclose(back,x,atol=1e-12)
    y=.02+np.exp(-.5*((x-35)/.2)**2)
    z,mask,_=adapt(mo,y,MO)
    truth=.02+np.exp(-.5*((GRID-35)/.2)**2)
    np.testing.assert_allclose(z,truth/truth.max(),atol=1e-6)
    assert mask.all()

def test_partial_padding_and_mask():
    x=np.linspace(15.01,64.99,10001)
    y=.02+np.exp(-.5*((x-35)/.2)**2)
    z,mask,details=adapt(x,y,CU)
    assert not mask[0] and not mask[-1]
    assert np.all(z[:details["left_fill_bins"]]==z[0])
    assert np.all(z[-details["right_fill_bins"]:]==z[-1])
    assert int((~mask).sum())==details["left_fill_bins"]+details["right_fill_bins"]

def test_sparse_rejected():
    with pytest.raises(ValueError,match="dense"):
        adapt(np.linspace(10,80,232),np.ones(232),CU)
