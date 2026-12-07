"""Blind scope-bound regression only; these inputs cannot start training."""
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime,date
from gen3_formal_driver import bind_run,locked_stage0,free_windows
from gen3_time_gate import BEIJING
from gen3_frozen_scoring import require_frozen_best,bragg_observed_only,score_metrics
from run_pilot1000 import P,put
import numpy as np

night=date(2026,12,9)
assert free_windows(night,datetime(2026,12,9,1,tzinfo=BEIJING))==2*(11*3600-120)
assert free_windows(night,datetime(2026,12,10,11,58,tzinfo=BEIJING))==0
with TemporaryDirectory(prefix='gen3_scope_stub_',dir=P) as d:
    q=Path(d)
    s=q/'stage0.json'
    put(s,dict(schema='ai4science.gen3.stage0.v1',plan_commit='fe03fd0',status='NOT_PASS'))
    try:locked_stage0(s,q)
    except ValueError:pass
    else:raise AssertionError('No CPU-only template may pass formal Stage0')
    put(q/'FROZEN_BEST.json',dict(scope='synthetic_validation_only',run_id=q.name,reason='budget_exhausted'))
    try:require_frozen_best(q,q.name)
    except ValueError:pass
    else:raise AssertionError('Final scoring accepted an early aborted model')
    o,m=bragg_observed_only(np.arange(20.,40.,.01),np.linspace(-1,1,2000),1.54184)
    assert m.sum() in (1000,1001) and o[~m].max()==0 and o[m].max()==100
    t=np.arange(6,dtype=int)
    prob=np.eye(7)[t]
    assert score_metrics(prob,t,1.,macro_supported_only=True)['macro_f1']==1.
    assert score_metrics(prob,t,1.,macro_supported_only=False)['macro_f1']==6/7
print('GEN3_SCOPE_DRIVER_NEGATIVE_GATES_PASS')
