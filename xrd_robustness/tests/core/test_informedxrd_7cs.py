"""Synthetic fixtures only. No official measurement files opened."""
import json

import numpy as np
import pytest

from xrd_robustness.evaluation.informedxrd_7cs import (
    CRYSTAL_SYSTEMS, bragg_resample, eg_target_systems, probabilities_to_system,
    require_future_real_run, sg_to_system, synthetic_fixture_metrics, validate_case_order, evaluate_synthetic_submission,
)

def test_sg_boundaries_and_marginals():
    assert sg_to_system([1,2,3,15,16,74,75,142,143,167,168,194,195,230]).tolist()==[0,0,1,1,2,2,3,3,4,4,5,5,6,6]
    p=np.zeros((1,230)); p[0,[0,1,2]]=[.3,.3,.4]
    assert np.allclose(probabilities_to_system(p,space_groups=list(range(1,231))), [[.6,.4,0,0,0,0,0]])

def test_direct_order_and_bad_labels():
    result=probabilities_to_system(np.eye(7),systems=CRYSTAL_SYSTEMS[::-1])
    assert result.argmax(1).tolist()==list(range(6,-1,-1))
    with pytest.raises(ValueError):
        sg_to_system([0,230])
    with pytest.raises(ValueError):
        probabilities_to_system(np.eye(7),systems=("cubic",)*7)

def test_mixed_eg_and_true_label_require_independent_evidence():
    groups=[[2,3]]+[[i] for i in range(4,101)]+[[1,*range(101,231)]]
    with pytest.raises(ValueError,match="Ambiguous"):
        probabilities_to_system(np.eye(99),extinction_groups=groups)
    assert eg_target_systems([1,1,2],groups,exact_sg=[None,3,None]).tolist()==[-1,1,1]
    with pytest.raises(ValueError,match="conflicts"):
        eg_target_systems([1],groups,exact_sg=[16])

def test_interpolation_and_coverage():
    angles=np.linspace(12,50,39)
    assert np.allclose(bragg_resample(angles,angles,source_wavelength=1.54,target_wavelength=1.54,target_grid=[12,30.5,50]),[12,30.5,50])
    with pytest.raises(ValueError,match="no extrapolation"):
        bragg_resample(angles,angles,source_wavelength=1.54,target_wavelength=1.54,target_grid=[11,20])

def test_synthetic_metrics_are_exact():
    vals=synthetic_fixture_metrics(np.arange(7),np.eye(7))
    assert vals["accuracy"]==vals["macro_f1"]==1 and vals["ece"]==0

def test_preparation_never_accepts_real_run(tmp_path):
    contract=tmp_path/"contract.json"
    contract.write_text(json.dumps({"scoring_authorized":False}))
    with pytest.raises(PermissionError,match="locked"):
        require_future_real_run(contract)
    contract.write_text(json.dumps({"scoring_authorized":True}))
    with pytest.raises(RuntimeError,match="cannot score"):
        require_future_real_run(contract,tmp_path/"unknown-approval.json")


def test_no_silent_subset_or_label_guess():
    assert validate_case_order(["a","b"],["a","b"],[1,2]).tolist()==[1,2]
    with pytest.raises(ValueError,match="every official case"):
        validate_case_order(["a","b"],["a"],[1])
    with pytest.raises(ValueError,match="unresolved"):
        validate_case_order(["a","b"],["a","b"],[1,-1])


def test_official_queue_stays_whole_with_one_unresolved_truth():
    p=np.eye(7)[[2, 0, 1]]
    got=evaluate_synthetic_submission(["a","b","c"], ["a","b","c"], [2,-1,1], p,
                                      frozen_truth_mask=[True,False,True])
    assert got["official_n"]==3 and got["seven_system_n"]==2 and got["accuracy"]==1
    with pytest.raises(ValueError,match="exactly the unresolved"):
        evaluate_synthetic_submission(["a","b","c"], ["a","b","c"], [2,-1,1], p,
                                      frozen_truth_mask=[True,False,False])
