from math import gcd

import numpy as np
import pytest

from xrd_robustness.gen4.texture_axes import lattice_texture_axis_candidates


def test_candidates_are_deterministic_sign_canonical_and_nonzero():
    a, n = lattice_texture_axis_candidates(max_index=2, limit=16)
    b, m = lattice_texture_axis_candidates(max_index=2, limit=16)
    assert a.shape == (16, 3)
    assert n == m == 16
    assert np.array_equal(a, b)
    assert np.all(np.any(a != 0, axis=1))
    assert np.all(np.max(np.abs(a), axis=1) <= 2)
    assert all(next(v for v in row if v != 0) > 0 for row in a)
    assert len({tuple(v) for v in a}) == 16
    assert all(gcd(gcd(abs(int(h)), abs(int(k))), abs(int(l))) == 1 for h, k, l in a)


def test_candidates_do_not_depend_on_observed_reflection_list():
    # The API deliberately has no reflection-list argument: extinct or out-of-range
    # reflections cannot remove a valid crystallographic orientation axis.
    a, _ = lattice_texture_axis_candidates(max_index=2, limit=16)
    assert (0, 0, 1) in {tuple(v) for v in a}
    assert (1, 0, 0) in {tuple(v) for v in a}
    assert (1, 1, 0) in {tuple(v) for v in a}


@pytest.mark.parametrize("max_index", [0, -1, 1.5])
def test_invalid_index_bound_rejected(max_index):
    with pytest.raises(ValueError):
        lattice_texture_axis_candidates(max_index=max_index)
