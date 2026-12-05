"""Source QA fixtures only: no scoring or trained model."""
import pathlib
import sys

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from cnrs_expansion_references import distance, formula, dif_structure, spectrum
from audit_opxrd_cnrs_expansion import mapped_window, strict_labels, choose_tier
from pymatgen.core import Lattice, Structure
import numpy as np

def test_formula_is_element_order_and_cell_scale_invariant():
    assert formula("Ca_3_Fe^3+^_2_(SiO_4_)_3_")==formula("Ca3Fe2Si3O12")
    assert formula("Fe4O6")==formula("O3Fe2")
    assert distance(formula("Fe3O4"),formula("Fe2O3"))>0
    assert formula("Ba(Si_3_Al_2_)O_10_\u00b74H_2_O")==formula("BaSi3Al2O14H8")

def test_frozen_input_windows_require_measured_endpoints_and_small_gaps():
    x=np.round(np.arange(10,80.001,.02),8)
    y=np.sin(x)**2
    assert mapped_window(x,y,1.5406)["strict_v11_geometry"]
    m=mapped_window(x[1:],y[1:],1.5406)
    assert not m["strict_v11_geometry"] and m["coverage_10_80_tol_002"]
    keep=(x<47)|(x>49)
    m=mapped_window(x[keep],y[keep],1.5406)
    assert m["covers_10_80"] and not m["strict_v11_geometry"]
    assert m["gaps_10_80"]==1
    assert mapped_window(x,y,None)=={}
    assert mapped_window(x[::-1],y,1.5406)=={}

def test_known_geometry_label_crosscheck_is_atomic_basis_not_only_cell():
    s=Structure(Lattice.cubic(4),["Fe"],[[0,0,0]])
    c,pm,sp,errors=strict_labels(s)
    assert c=="cubic" and pm==sp==[221]*4 and not any(errors)

def test_dif_reference_basis_and_source_spectrum_hashes():
    raw='CELL PARAMETERS: 4 4 4 90 90 90\nSPACE GROUP: Pm-3m\n\n  ATOM X Y Z OCCUPANCY ISO(B)\n  Fe 0 0 0 1.0 0\n\n'
    assert dif_structure(raw).composition.reduced_formula=="Fe"
    assert spectrum([1.,2.,3.],[0.,1.,2.])!=spectrum([1.,2.,3.],[0.,2.,4.])
    assert spectrum([1.,2.,3.],[0.,1.,2.],True)==spectrum([1.,2.,3.],[0.,2.,4.],True)

def test_tiers_keep_composition_only_separate_from_unresolved_and_overlap():
    x=dict(source_kind="experimental_opXRD_v11_CNRS",valid_raw=True,phase_count=1,
           crystal_system="cubic",structure_error="",duplicate_representative=True,mapped_points=3501,strict_v11_geometry=True)
    assert choose_tier(x,False,False)==("A","")
    assert choose_tier(x|{"strict_v11_geometry":False},False,False)[0]=="B"
    assert choose_tier(x,False,True)[0]=="C"
    assert choose_tier(x,True,False)[0]=="C"
    assert choose_tier(x|{"duplicate_representative":False},False,False)[0]=="C"


def test_actual_input_grid_has_no_padding_and_audits_wave_conversion():
    from verify_cnrs_expansion import reshape_fixture
    import pytest
    x=np.round(np.arange(10,80.001,.02),8)
    y=np.cos(np.deg2rad(x))**2
    v=reshape_fixture(x,y,1.5406)
    assert v.dtype==np.float32 and v.shape==(3501,) and v.max()==1
    with pytest.raises(ValueError,match="outside"):
        reshape_fixture(x[:-1],y[:-1],1.5406)
    with pytest.raises(ValueError,match="outside"):
        reshape_fixture(x,y,None)

def test_cod_link_requires_an_authoritative_number_not_a_near_cell():
    from cnrs_cod_reference_bridge import source_code
    from cnrs_expansion_references import close_cell, cell_key
    assert source_code("STR_COD_7236530")=="7236530"
    assert source_code("STR_RRUFF_R012345")==""
    assert close_cell(cell_key((4,5,6,90,90,90)),cell_key((6,5,4,90,90,90)))
    assert not close_cell(cell_key((4,5,6,90,90,90)),cell_key((5,5,6,90,90,90)))
