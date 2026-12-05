"""Source-only candidate rules; no model or raw dataset needed."""
import pytest
import numpy as np
from build_cnrs_experimental_zeroshot import source_reasons, geometry_reasons
from verify_cnrs_expansion import reshape_fixture

def row(**overrides):
    return dict(dict(source_kind="experimental_opXRD_v11_CNRS", valid_raw="True",
        phase_count="1", crystal_system="cubic", structure_error="",
        duplicate_representative="True", duplicate_conflict="False",
        scan_id="pattern_1", mapped_points="3501", primary_wavelength="1.5406",
        parent_overlaps_confirmed="True", parent_overlap_unresolved="True"), **overrides)

def test_structure_overlap_is_not_a_gate():
    assert source_reasons(row(), set()) == []
    assert source_reasons(row(parent_overlaps_confirmed="False", parent_overlap_unresolved="False"), set()) == []

@pytest.mark.parametrize("changes,reason", [
    ({"phase_count":"2"}, "untrusted_single_phase_label"),
    ({"valid_raw":"False"}, "invalid_experimental_measurement"),
    ({"crystal_system":""}, "untrusted_single_phase_label"),
    ({"structure_error":"bad"}, "untrusted_single_phase_label"),
    ({"duplicate_representative":"False"}, "duplicate_spectrum_file"),
    ({"duplicate_conflict":"True"}, "duplicate_label_conflict"),
    ({"primary_wavelength":""}, "wavelength_or_physical_axis_unresolved"),
])
def test_quality_gates(changes,reason):
    assert reason in source_reasons(row(**changes), set())

def test_real_measurement_duplicate_blocks():
    assert "duplicate_external_measured_spectrum" in source_reasons(row(), {"pattern_1"})

def test_no_extrapolation_and_gap_rejection():
    x=np.linspace(10,80,3501)
    y=np.linspace(1,2,3501)
    assert reshape_fixture(x,y,1.5406).shape==(3501,)
    assert reshape_fixture(x,y,1.5406).dtype==np.float32
    with pytest.raises(ValueError):
        reshape_fixture(x[1:],y[1:],1.5406)
    with pytest.raises(ValueError):
        reshape_fixture(np.delete(x,slice(500,520)),np.delete(y,slice(500,520)),1.5406)
    assert geometry_reasons(dict(mapped_min=11,mapped_max=79,max_gap_10_80=.2)) == [
        "missing_low_angle","missing_high_angle","interior_gap_or_coarse_grid"]
