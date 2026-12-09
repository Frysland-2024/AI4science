"""No held-out files: mock exact journal interruption/restart, and physical normalization."""
import math, tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
import gen3_validation as V
from gen3_real_scorer import to_gen3_aligned
from run_pilot1000 import P

V.N=14
V.BLOCK=7
class Cache:
    def __init__(self):
        self.rows={'validation':[dict(material_id=f'dummy-{i}',parent_id=f'P{i}',label=i%7,split='validation') for i in range(14)]}
        self.receipt={'index_hash':'f'*64}
    def get(self,scope,idx):
        assert scope=='validation'
        return [self.rows[scope][i] for i in idx]
class Panel:
    def __init__(self):self.calls=0
    def validation(self,rows,profile):
        self.calls+=1
        y=torch.as_tensor([r['label'] for r in rows])
        return y,y
class Model:
    def probabilities(self,views):
        return torch.nn.functional.one_hot(views,7)*.93+.01

c=Cache();m=Model()
with tempfile.TemporaryDirectory(dir=P,prefix='gen3-val-only-journal-smoke') as tmp:
    p=Panel()
    j=V.ValidationJournal(tmp,'fake-science-scope',c,'b'*64,10)
    v=j.run(m,p,lambda: p.calls<2,mini=4)
    assert v is None and len(list(Path(tmp).glob('*.npz')))==1
    complete=V.ValidationJournal(tmp,'fake-science-scope',c,'b'*64,10).run(m,p,lambda:True,mini=4)
    assert p.calls==24 and complete['mean_macro_f1']==1. and complete['render_and_inference_s']>0.
    got=V.ValidationJournal(tmp,'fake-science-scope',c,'b'*64,10).run(m,p,lambda:False,mini=4)
    assert p.calls==24 and got['aggregate']['accuracy']==1.
    try:V.ValidationJournal(tmp,'wrong',c,'b'*64,10)
    except ValueError:pass
    else:raise AssertionError('foreign journal was accepted')
x=np.tile(np.linspace(-1,1,3501),(2,1));obs=np.ones_like(x,dtype=bool);obs[0,:15]=False;obs[1,1700:1710]=False
b,m=to_gen3_aligned(x,obs)
assert m.shape==b.shape==(2,3500) and (~m).sum()==25 and (b[~m]==0).all()
assert np.array_equal(np.max(b,axis=1),np.asarray([100.,100.]))
print('GEN3_VALIDATION_RESTART_AND_FROZEN_ADAPTER_STUBS_PASS')
