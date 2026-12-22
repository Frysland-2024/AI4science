"""No private datasets: bounded unit regressions for Gen3 step and RNG machinery."""
import sys
from datetime import datetime,date
import numpy as np
import pytest
import torch
from xrd_robustness.gen3.a0_step import ParentOrder,lr_at,A0Step,state_hash
from xrd_robustness.gen3.adaptive import STEPS_PER_EPOCH
from xrd_robustness.gen3.fcj_nvrtc import lib
from xrd_robustness.gen3.keyed_noise import KeyedCudaNoise,view_seed_keys
from xrd_robustness.gen3.time_gate import decide_clock,budget_proof,BEIJING
from xrd_robustness.gen3.cu_candidate_profiles import draw


def test_scope_bound_checkpoint_replays_on_cpu(tmp_path):
    old=torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        x=torch.linspace(0,100,3500).reshape(1,1,-1)
        xyz=torch.cat((x,x.flip(-1),x*.71),0)
        lab=torch.tensor([4])
        a=A0Step('cpu')
        a.engineering_step(xyz,lab)
        p=tmp_path/'a0.pt'
        a.save(p,'engineering-only','a'*64)
        m=a.engineering_step(xyz,lab)
        b=A0Step('cpu')
        with pytest.raises(ValueError):b.restore(p,'foreign','a'*64)
        assert b.restore(p,'engineering-only','a'*64)==(False,None)
        assert b.engineering_step(xyz,lab)==m
        assert state_hash(a.model)==state_hash(b.model)
    finally:
        torch.set_num_threads(old)


def test_sampler_tail_and_budget_are_fixed():
    d=date(2026,12,9)
    assert decide_clock(datetime(2026,12,10,11,58,tzinfo=BEIJING),d,0,0,model_frozen=False).action=='save_and_exit'
    assert decide_clock(datetime(2026,12,11,1,tzinfo=BEIJING),d,0,0,model_frozen=False).action=='no_third_window'
    assert budget_proof(350,1100)['passed'] and not budget_proof(100,1100)['passed']
    np.testing.assert_array_equal(ParentOrder().get(56)[0],ParentOrder().get(56)[0])
    assert len(ParentOrder().get(STEPS_PER_EPOCH-1)[0])==14
    assert lr_at(STEPS_PER_EPOCH*100)==pytest.approx(1e-5)


def test_physical_range_not_anchored_to_any_result():
    u=torch.stack((torch.zeros(16),torch.ones(16)))
    axis=torch.ones((2,16,3))
    count=torch.ones(2,dtype=torch.long)
    a=draw(u,axis,count,'train')
    torch.testing.assert_close(a.sample.size,torch.tensor([.1,1.],dtype=torch.float64))
    torch.testing.assert_close(a.poisson,torch.tensor([1.,100.]))
    b=draw(u,axis,count,'ood_shift_negative')
    torch.testing.assert_close(b.sample.zero,torch.tensor([-.2,-.5],dtype=torch.float64))
    with pytest.raises(ValueError):draw(u,axis,count,'test')


@pytest.mark.skipif(sys.platform!='win32' or not torch.cuda.is_available()
    or not (lib/'nvrtc64_120_0.dll').is_file(),reason='requires local CUDA compiler')
def test_keyed_noise_unchanged_by_partition():
    g=KeyedCudaNoise()
    rids=[f'synthetic_{i}' for i in range(8)]
    x=torch.linspace(0,1,257,device=g.dev).repeat(8,1)
    key=view_seed_keys(3,4,5,rids,1,device=g.dev)
    other=view_seed_keys(3,4,5,rids,2,device=g.dev)
    assert torch.equal(g.uniform(key,16),torch.cat((g.uniform(key[:3],16),g.uniform(key[3:],16))))
    l=torch.full((8,),17.,device=g.dev)
    full=g.draws(key,x,l)
    pieces=[g.draws(key[s],x[s],l[s]) for s in (slice(0,3),slice(3,None))]
    for i in (0,1):
        assert torch.equal(full[i],torch.cat([v[i] for v in pieces]))
        assert not torch.equal(full[i],g.draws(other,x,l)[i])
