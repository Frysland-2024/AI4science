"""Train-only, disposable GPU warm+probe resume proof, no formal run or model selection."""
from pathlib import Path
import tempfile
import torch
from gen3_a0_step import A0Step,state_hash
from adaptive_js import WeightState,WARMUP_STEPS
from gen3_panel_candidate import Panel,CachedRows
from run_pilot1000 import P,put,ensure
s=CachedRows(P/'cache_pack_mmap_smoke',production=False)
xs=s.get('train',range(14))
p=Panel()
a=A0Step('cuda:0')
b=A0Step('cuda:0')
assert a.init_hash==b.init_hash
ensure()
v,y=p.train(xs,0,0)
a.engineering_step(v,y)
a.weight=WeightState(next_step=WARMUP_STEPS)
with tempfile.TemporaryDirectory(prefix='stage0_resume14_',dir=P) as t:
    path=Path(t)/'boundary.pt'
    a.save(path,'train14-engineering-only','d'*64,extra={'scope':'train_only_engineering'})
    v,y=p.train(xs,2,a.weight.next_step)
    aa=a.engineering_step(v,y)
    before=state_hash(a.model)
    _,e=b.restore(path,'train14-engineering-only','d'*64)
    v,y=p.train(xs,2,b.weight.next_step)
    bb=b.engineering_step(v,y)
    after=state_hash(b.model)
    delta=float(max((t-w).abs().max().item() for t,w in zip(a.model.parameters(),b.model.parameters(),strict=True)))
    assert before==after and aa==bb and aa['probe']['step']==WARMUP_STEPS and delta==0
    print('A0_GPU_RESUME_EXACT',before,aa['coefficient'],flush=True)
    put(P/'receipts/A0_CUDA_RESUME_CANDIDATE.json',dict(scope='Train fixtures only, temporary checkpoint; not a formal training run',
        exact=True,parameter_max_difference=delta,checkpoint_seed=20261106,replay=aa,result_weights_sha256=after))
