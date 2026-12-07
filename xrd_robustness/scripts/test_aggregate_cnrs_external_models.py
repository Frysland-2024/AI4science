"""Small synthetic checks: no real measurement files in CI."""
import numpy as np

from aggregate_cnrs_external_models import boot, ece, row_metrics


def test_confusion_and_calibration():
    true = np.array([0, 0, 1, 6])
    predicted = np.eye(7)[[0, 1, 1, 6]]
    row = row_metrics(true, predicted)
    assert row["correct"] == 3
    assert row["accuracy"] == 0.75
    assert row["confusion_matrix"][0][1] == 1
    assert ece(predicted, true) == 0.25


def test_identical_paired_models_have_zero_difference_under_grouping():
    true = np.array([0, 0, 1, 1, 6])
    group = np.array(["a", "a", "b", "b", "c"])
    pred = np.eye(7)[[0, 0, 2, 2, 6]]
    results, n = boot(true, group, {"V11 ERM": pred, "clone": pred}, 20261207, 48)
    assert n == 3
    assert results["clone"]["delta_vs_erm_accuracy"] == [0.0, 0.0]
    assert results["clone"]["delta_vs_erm_macro_f1"] == [0.0, 0.0]
