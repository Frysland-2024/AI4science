import torch
import torch.nn.functional as F

from xrd_robustness.gen3.adaptive import WARMUP_STEPS, EarlyStop, WeightState, compute, losses
from xrd_robustness.gen3.alpha_noise import alpha_dynamic_noise, standardize_0_100


def test_equal_ce_and_nondetached_symmetric_js():
    g = torch.Generator().manual_seed(7106)
    z = torch.randn(3, 14, 7, generator=g).requires_grad_()
    y = torch.randint(7, (14,), generator=g)
    ce, js = losses(z, y)
    ref_ce = torch.stack([F.cross_entropy(v, y) for v in z]).mean()
    p = z.softmax(-1)
    ref_js = (p * (p.log() - p.mean(0).log())).sum(-1).mean()
    torch.testing.assert_close(ce, ref_ce)
    torch.testing.assert_close(js, ref_js)
    torch.testing.assert_close(torch.autograd.grad(js, z, retain_graph=True)[0],
                               torch.autograd.grad(ref_js, z)[0])


def test_probe_rng_unmodified_and_optimizer_cursor():
    torch.manual_seed(20261106)
    model = torch.nn.Linear(9, 7)
    x = torch.randn(3, 14, 9)
    y = torch.randint(7, (14,))
    loss, state, ce, _, raw = compute(model(x), y, model.parameters(), WeightState(), 0)
    assert loss is ce and raw is None and state.coefficient == 0.
    old_rng = torch.random.get_rng_state()
    loss, advanced, ce, js, raw = compute(model(x), y, model.parameters(),
                                           WeightState(next_step=WARMUP_STEPS), WARMUP_STEPS)
    assert all(w.grad is None for w in model.parameters())
    assert torch.equal(old_rng, torch.random.get_rng_state())
    assert abs(raw['effective_ratio']-.3)<1e-5
    grads = torch.autograd.grad(ce+advanced.coefficient*js, model.parameters(), retain_graph=True)
    loss.backward()
    for a,b in zip(grads,model.parameters()): torch.testing.assert_close(a,b.grad,atol=0,rtol=0)
    assert WeightState.restore(advanced.payload(), WARMUP_STEPS+1)==advanced


def test_early_stop_separates_strict_best_from_meaningful_gain():
    state=EarlyStop()
    for e in range(5,51,5): state=state.update(e,.6)
    for e,val in zip(range(55,71,5),(.601,.6012,.6014,.6014)):
        state=state.update(e,val)
    assert state.done and state.last_epoch==70 and state.strict_epoch==65 and state.no_improve==4


def test_upstream_noise_equation_with_explicit_draws():
    x=torch.tensor([[0.,1.,2.,4.],[0.,0.,0.,0.]])
    lam=torch.tensor([8.,20.])
    sig=torch.tensor([.02,.03])
    count=torch.tensor([[0.,2.,6.,7.],[0.,0.,0.,0.]])
    eps=torch.tensor([[1.,-2.,3.,6.],[0.,0.,0.,0.]])
    got=alpha_dynamic_noise(x,lam,sig,draw_counts=count,draw_gaussian=eps)
    pois=count[0]*4/8
    z=(pois-pois.min())/(pois.max()-pois.min())+eps[0]*sig[0]
    want=(z-z.min())/(z.max()-z.min())*(pois.max()-pois.min())+pois.min()
    torch.testing.assert_close(got[0],want,atol=0,rtol=0)
    assert torch.equal(got[1],x[1])
    assert float(standardize_0_100(got)[0].max())==100.
