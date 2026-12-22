import hashlib
import tempfile
from pathlib import Path
import unittest
import numpy as np
from xrd_robustness.gen4.piezo_linear_head import PiezoLinearHead, CLASSES

class TestPiezoLinearHead(unittest.TestCase):
    def test_exact_logits_and_hash(self):
        rng=np.random.default_rng(17)
        w=rng.normal(size=(3584,3)); b=np.array([.1,.2,.3]); x=rng.normal(size=(4,3584))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"fixture.npz"
            np.savez(p,weight=w,bias=b,shift=np.zeros(3584),div=np.ones(3584),sample_l2=True,classes=np.array(CLASSES),temperature=.01)
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            h=PiezoLinearHead(p,digest)
            expected=x/np.linalg.norm(x,axis=1,keepdims=True)@w+b
            np.testing.assert_allclose(h.logits(x),expected)
            np.testing.assert_allclose(h.scores(x).sum(1),np.ones(4))
            np.testing.assert_array_equal(h.scores(x).argmax(1),expected.argmax(1))
            with self.assertRaises(ValueError):PiezoLinearHead(p,"0"*64)
            with self.assertRaises(ValueError):h.logits(x[:,:3])
            x[0,0]=np.nan
            with self.assertRaises(ValueError):h.scores(x)
