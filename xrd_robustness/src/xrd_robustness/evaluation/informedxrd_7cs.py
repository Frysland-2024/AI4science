"""Seven-crystal-system adapter primitives; no real-input or scoring CLI.

The benchmark manifest and gate remain disabled during preparation. Do not
put model loaders, downloads, data access or command dispatch at import time.
Resampling must use the measured wavelength and never silently pad.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .metrics import classification_metrics

CRYSTAL_SYSTEMS = ("triclinic", "monoclinic", "orthorhombic", "tetragonal",
                   "trigonal", "hexagonal", "cubic")
SG_LIMITS = np.array([2, 15, 74, 142, 167, 194, 230], dtype=np.int64)

def sg_to_system(space_groups):
    """Map conventional, one-based International Tables numbers to 0..6."""
    a = np.asarray(space_groups)
    if a.dtype.kind not in {"i", "u"} or np.any(a < 1) or np.any(a > 230):
        raise ValueError("Space groups must be explicit integers 1 through 230")
    return np.searchsorted(SG_LIMITS, a, side="left")

def validated_eg_members(groups):
    groups = tuple(tuple(members) for members in groups)
    flat = [sg for members in groups for sg in members]
    if (len(groups) != 99 or any(not members for members in groups)
            or any(type(sg) is not int for sg in flat)
            or len(flat) != 230 or set(flat) != set(range(1, 231))):
        raise ValueError("Extinction mapping must partition all 230 SGs into 99 nonempty groups")
    return groups

def eg_target_systems(eg_ids, members, *, exact_sg=None):
    """Map 1-based EG truth; -1 denotes ambiguity without independent SG evidence.

    exact_sg may contain the explicitly verified per-case conventional number,
    or None where no such evidence exists. Reject an SG that conflicts with EG.
    """
    groups = validated_eg_members(members)
    ids = np.asarray(eg_ids)
    if ids.ndim != 1 or ids.dtype.kind not in {"i", "u"} or np.any(ids < 1) or np.any(ids > 99):
        raise ValueError("Use one-based EG labels 1 through 99")
    sg_for_rows = [None] * len(ids) if exact_sg is None else list(exact_sg)
    if len(sg_for_rows) != len(ids):
        raise ValueError("Per-case SG evidence does not match case order")
    result = np.full(len(ids), -1, dtype=np.int64)
    for i, (eg, sg) in enumerate(zip(ids, sg_for_rows)):
        candidates = groups[int(eg)-1]
        if sg is not None:
            if type(sg) is not int or sg not in candidates:
                raise ValueError("Independently assigned SG conflicts with official EG")
            result[i] = int(sg_to_system(sg))
        else:
            possible = np.unique(sg_to_system(candidates))
            if possible.size == 1:
                result[i] = possible[0]
    return result

def probabilities_to_system(probabilities, *, systems=None, space_groups=None, extinction_groups=None):
    """Exactly one output vocabulary; aggregate probabilities, never logits."""
    if sum(x is not None for x in (systems, space_groups, extinction_groups)) != 1:
        raise ValueError("Declare exactly one output vocabulary")
    p = np.asarray(probabilities, dtype=np.float64)
    if (p.ndim != 2 or not p.shape[0] or not np.isfinite(p).all()
            or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)):
        raise ValueError("Expected finite normalized row probabilities")
    if systems is not None:
        names = tuple(systems)
        if len(names) != 7 or set(names) != set(CRYSTAL_SYSTEMS):
            raise ValueError("Direct head must declare each system exactly once")
        cols = [CRYSTAL_SYSTEMS.index(k) for k in names]
    elif space_groups is not None:
        ids = np.asarray(space_groups)
        if ids.shape != (230,) or set(ids.tolist()) != set(range(1, 231)):
            raise ValueError("SG head must declare a permutation of the 230 one-based IDs")
        cols = sg_to_system(ids)
    else:
        # A true 99-EG head must supply the exact publisher-pinned SG members
        # in its output-column order. Refuse to assign mixed groups by fiat.
        groups = validated_eg_members(extinction_groups)
        cols = []
        for members in groups:
            found = set(sg_to_system(members).tolist())
            if len(found) != 1:
                raise ValueError("Ambiguous extinction-group head; cannot produce seven-system probabilities")
            cols.append(found.pop())
    if p.shape[1] != len(cols):
        raise ValueError("Probability rows do not match declared output columns")
    out = np.zeros((p.shape[0], 7), dtype=np.float64)
    for j, k in enumerate(cols):
        out[:, k] += p[:, j]
    return out

def bragg_resample(angles, intensities, *, source_wavelength, target_wavelength, target_grid):
    """Interpolate only when the entire declared target grid is measured."""
    x = np.asarray(angles, dtype=np.float64)
    y = np.asarray(intensities, dtype=np.float64)
    grid = np.asarray(target_grid, dtype=np.float64)
    if (x.ndim != 1 or x.shape != y.shape or len(x) < 2 or grid.ndim != 1 or len(grid) < 2
            or any(not np.isfinite(z).all() for z in (x, y, grid))
            or (np.diff(x) <= 0).any() or (np.diff(grid) <= 0).any()
            or not 0 < x[0] < x[-1] < 180 or not 0 < grid[0] < grid[-1] < 180
            or not np.isfinite([source_wavelength, target_wavelength]).all()
            or min(source_wavelength, target_wavelength) <= 0):
        raise ValueError("Invalid angle, wavelength or measured intensity data")
    sin_arg = (source_wavelength / target_wavelength) * np.sin(np.deg2rad(grid / 2))
    if (sin_arg > 1).any():
        raise ValueError("Target grid inaccessible at source wavelength")
    at = 2 * np.rad2deg(np.arcsin(sin_arg))
    if at[0] < x[0] - 1e-9 or at[-1] > x[-1] + 1e-9:
        raise ValueError("Model-native target not fully measured; no extrapolation")
    return np.interp(at, x, y).astype(np.float32)

def validate_case_order(published_ids, model_ids, labels, *, label_eligibility=None):
    """Require complete official order and resolved seven-system labels.

    Deliberately disallow dropping or reshuffling cases. An explicit frozen
    truth mask can exclude unresolved labels from metrics, never from inputs.
    """
    expected = tuple(published_ids)
    submitted = tuple(model_ids)
    if (not expected or any(not isinstance(k, str) or not k for k in expected)
            or len(set(expected)) != len(expected) or submitted != expected):
        raise ValueError("Predictions must include every official case exactly once in original order")
    truth = np.asarray(labels)
    if (truth.shape != (len(expected),) or truth.dtype.kind not in {"i", "u"}
            or np.any(truth < -1) or np.any(truth >= 7)):
        raise ValueError("Official truth must be 0..6, or -1 if unresolved")
    expected_mask = (truth >= 0)
    if label_eligibility is None:
        if not expected_mask.all():
            raise ValueError("7CS score blocked: official queue contains unresolved truth without a frozen mask")
    else:
        supplied = np.asarray(label_eligibility)
        if supplied.dtype != np.dtype(bool) or supplied.shape != truth.shape or not np.array_equal(supplied,expected_mask):
            raise ValueError("Frozen truth mask must exclude exactly the unresolved labels")
    if not expected_mask.any():
        raise ValueError("No resolved seven-system truth")
    return truth

def evaluate_synthetic_submission(published_ids, submitted_ids, labels, probabilities, *, frozen_truth_mask=None):
    """Exercise a full-queue/metric-mask protocol with a synthetic fixture."""
    truth = validate_case_order(published_ids, submitted_ids, labels, label_eligibility=frozen_truth_mask)
    p = probabilities_to_system(probabilities, systems=CRYSTAL_SYSTEMS)
    if len(p) != len(truth):
        raise ValueError("Model output coverage must match the complete queue")
    mask = truth >= 0
    scored = classification_metrics(truth[mask], p[mask].argmax(1), probabilities=p[mask], num_classes=7)
    return dict(scored, official_n=len(truth), seven_system_n=int(mask.sum()))

def synthetic_fixture_metrics(expected, probabilities):
    """Smoke-test a synthetic fixture; uses the repository's 15-bin ECE."""
    labels = np.asarray(expected)
    p = probabilities_to_system(probabilities, systems=CRYSTAL_SYSTEMS)
    if (labels.shape != (len(p),) or labels.dtype.kind not in {"i", "u"}
            or (labels < 0).any() or (labels >= 7).any()):
        raise ValueError("Invalid synthetic seven-system labels")
    return classification_metrics(labels, p.argmax(1), probabilities=p, num_classes=7)

def require_future_real_run(contract_path, approval_path=None):
    """Fail closed before loading any official benchmark input.

    Preparation builds adapters and synthetic fixture tests only. A later,
    reviewed launch path must implement exact-contract authorization, including
    checkpoint/pinned cohort/gate checks; this module cannot dispatch it.
    """
    state = json.loads(Path(contract_path).read_bytes())
    if state.get("scoring_authorized") is not False:
        raise RuntimeError("Unexpected authorization state; this preparation module cannot score real inputs")
    raise PermissionError("Formal InformedXRD scoring remains locked; separate owner authorization required")

def file_sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
