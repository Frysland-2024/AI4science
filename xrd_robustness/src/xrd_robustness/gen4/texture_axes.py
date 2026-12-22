"""Versioned preferred-orientation axis candidates independent of observed reflections.

A March–Dollase texture axis is a crystallographic lattice direction. It need not
coincide with an allowed reflection inside the measured 2theta interval. This
module therefore enumerates low-index reciprocal-lattice plane normals directly,
without filtering by structure factor, systematic absences, or detector coverage.
The returned integer triplets are Miller-index coordinates used with the
reciprocal metric in the Gen3/Gen4 PXC geometry.
"""
from __future__ import annotations

from itertools import product
from math import gcd
import numpy as np


def lattice_texture_axis_candidates(max_index: int = 2, limit: int = 16) -> tuple[np.ndarray, int]:
    """Return deterministic, sign-canonical low-index (hkl) axis candidates.

    Candidates are ordered by L1 norm, maximum absolute index, then lexicographic
    order. Opposite directions are equivalent for March–Dollase and are emitted
    only once. Unlike the legacy visible-reflection sampler, candidates are
    independent of a structure's allowed/visible reflections.
    """
    if type(max_index) is not int or max_index < 1:
        raise ValueError("max_index must be a positive integer")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    axes: list[tuple[int, int, int]] = []
    for h, k, l in product(range(-max_index, max_index + 1), repeat=3):
        if (h, k, l) == (0, 0, 0):
            continue
        # Scalar multiples describe the same reciprocal-space direction.
        if gcd(gcd(abs(h), abs(k)), abs(l)) != 1:
            continue
        v = (h, k, l)
        first = next(q for q in v if q != 0)
        if first < 0:
            v = tuple(-q for q in v)
        if v not in axes:
            axes.append(v)
    axes.sort(key=lambda v: (sum(abs(q) for q in v), max(abs(q) for q in v), v))
    selected = np.asarray(axes[:limit], dtype=np.int32)
    if len(selected) < limit:
        selected = np.concatenate((selected, np.repeat(selected[:1], limit - len(selected), axis=0)))
    return selected, min(len(axes), limit)
