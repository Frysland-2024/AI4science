"""Read-only three-system linear head inference; local artifacts are supplied by the operator."""
from pathlib import Path
import hashlib
import numpy as np

CLASSES = ("orthorhombic", "tetragonal", "trigonal")

def verify_sha256(path, expected):
    with Path(path).open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected.lower():
        raise ValueError("Artifact SHA-256 mismatch")

class PiezoLinearHead:
    def __init__(self, path, sha256):
        verify_sha256(path, sha256)
        with np.load(path, allow_pickle=False) as a:
            self.weight = a["weight"].astype(np.float64)
            self.bias = a["bias"].astype(np.float64)
            self.shift = a["shift"].astype(np.float64)
            self.div = a["div"].astype(np.float64)
            self.sample_l2 = bool(a["sample_l2"])
            self.classes = tuple(a["classes"].tolist())
        if self.classes != CLASSES or self.weight.shape != (3584, 3) or self.bias.shape != (3,) or self.shift.shape != (3584,) or self.div.shape != (3584,):
            raise ValueError("Unexpected head schema")
        if not all(np.isfinite(v).all() for v in (self.weight,self.bias,self.shift,self.div)) or np.any(self.div <= 0):
            raise ValueError("Invalid head parameters")

    def logits(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 3584 or not np.isfinite(x).all():
            raise ValueError("Expected finite N x 3584 frozen features")
        if self.sample_l2:
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return ((x-self.shift)/self.div) @ self.weight + self.bias

    def scores(self, features):
        z = self.logits(features)
        e = np.exp(z-z.max(axis=1,keepdims=True))
        return e/e.sum(axis=1,keepdims=True)
