"""Frozen fe03fd0 Gen3 three-view loss; no launcher or data access."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import math
import torch
import torch.nn.functional as F

STEPS_PER_EPOCH=6780
WARMUP_STEPS=2*STEPS_PER_EPOCH
PROBE_EVERY=32
BETA=.9
TARGET=.3
CAP=12.
EPS=1.e-8

@dataclass(frozen=True)
class WeightState:
    next_step: int=0
    ema_ce: float|None=None
    ema_js: float|None=None
    coefficient: float=0.
    last_probe: int|None=None

    def payload(self):
        return {'schema':'gen3_adaptive_js.v1', **asdict(self)}

    @classmethod
    def restore(cls,payload,expected_next):
        data=dict(payload)
        if data.pop('schema')!='gen3_adaptive_js.v1': raise ValueError('Wrong loss/state schema')
        s=cls(**data)
        if s.next_step!=expected_next or not (0<=s.coefficient<=CAP): raise ValueError('Invalid state or cursor')
        if (s.ema_ce is None)!=(s.ema_js is None): raise ValueError('Partial EMA state')
        if s.ema_ce is not None and not all(math.isfinite(g) and g>=0 for g in (s.ema_ce,s.ema_js)): raise ValueError('Invalid EMA state')
        if expected_next<=WARMUP_STEPS:
            if s.last_probe is not None or s.ema_ce is not None or s.coefficient!=0.: raise ValueError('Unexpected warm-up state')
        else:
            want=WARMUP_STEPS+(expected_next-1-WARMUP_STEPS)//PROBE_EVERY*PROBE_EVERY
            if s.last_probe!=want or s.ema_ce is None: raise ValueError('Invalid probe cursor')
        return s

def losses(logits:torch.Tensor, labels:torch.Tensor):
    if logits.ndim!=3 or logits.shape[0]!=3 or logits.shape[1]==0: raise ValueError('3 views by nonempty batch by classes required')
    if labels.shape!=(logits.shape[1],) or labels.dtype!=torch.long: raise ValueError('Expected one int64 label per parent')
    with torch.autocast(device_type=logits.device.type,enabled=False):
        z=logits.float()
        ce=F.cross_entropy(z.flatten(0,1),labels.repeat(3),reduction='mean')
        lp=z.log_softmax(dim=-1)
        lm=torch.logsumexp(lp,dim=0)-math.log(3.)
        js=(lp.exp()*(lp-lm.unsqueeze(0))).sum(dim=-1).mean()
    return ce,js

def compute(logits,labels,last_shared_block,state,global_step):
    """Return proposed state; caller commits only after checked backward and optimizer.step."""
    if global_step!=state.next_step: raise ValueError('Optimizer/update cursor mismatch')
    ce,js=losses(logits,labels)
    if not bool(torch.isfinite(torch.stack([ce,js])).all()): raise FloatingPointError('Nonfinite loss')
    new=replace(state,next_step=global_step+1)
    report=None
    if global_step>=WARMUP_STEPS and (global_step-WARMUP_STEPS)%PROBE_EVERY==0:
        weights=tuple(last_shared_block)
        if not weights or not all(w.requires_grad for w in weights): raise ValueError('Probe requires trainable last shared block')
        ga=torch.autograd.grad(ce,weights,retain_graph=True)
        gb=torch.autograd.grad(js,weights,retain_graph=True)
        with torch.no_grad(),torch.autocast(device_type=logits.device.type,enabled=False):
            ax=torch.cat([g.detach().float().reshape(-1) for g in ga])
            bx=torch.cat([g.detach().float().reshape(-1) for g in gb])
            vals=torch.stack((torch.linalg.vector_norm(ax),torch.linalg.vector_norm(bx),torch.dot(ax,bx))).cpu().tolist()
        a,b,dot=vals
        if not all(math.isfinite(x) for x in vals): raise FloatingPointError('Nonfinite gradient probe')
        ea=a if state.ema_ce is None else BETA*state.ema_ce+(1-BETA)*a
        eb=b if state.ema_js is None else BETA*state.ema_js+(1-BETA)*b
        lam=0. if max(a,b)<=EPS else min(CAP,TARGET*ea/(eb+EPS))
        if not math.isfinite(lam): raise FloatingPointError('Nonfinite JS coefficient')
        new=replace(new,ema_ce=ea,ema_js=eb,last_probe=global_step,coefficient=lam)
        report=dict(step=global_step,g_ce=a,g_js=b,ema_ce=ea,ema_js=eb,coefficient=lam,
                    gradient_cosine=(max(-1.,min(1.,dot/(a*b))) if min(a,b)>EPS else None),
                    effective_ratio=lam*b/(a+EPS))
    total=ce if new.coefficient==0. else ce+new.coefficient*js
    if not bool(torch.isfinite(total)): raise FloatingPointError('Nonfinite combined loss')
    return total,new,ce,js,report

@dataclass(frozen=True)
class EarlyStop:
    last_epoch:int=0
    strict_epoch:int|None=None
    strict_best:float|None=None
    improvement_reference:float|None=None
    no_improve:int=0

    def update(self,epoch,score):
        if epoch!=self.last_epoch+5 or epoch>100 or not math.isfinite(score) or not 0<=score<=1:
            raise ValueError('Invalid or duplicated complete validation reading')
        if self.no_improve>=4: raise ValueError('Cannot add validation after early stop')
        s=replace(self,last_epoch=epoch)
        if epoch<50: return s
        if epoch==50: return EarlyStop(epoch,epoch,score,score,0)
        if self.strict_best is None or self.improvement_reference is None: raise ValueError('Missing eligible baseline')
        if score>self.strict_best: s=replace(s,strict_best=score,strict_epoch=epoch)
        if score>=self.improvement_reference+.002:
            return replace(s,improvement_reference=score,no_improve=0)
        return replace(s,no_improve=self.no_improve+1)

    @property
    def done(self): return self.no_improve>=4 or self.last_epoch==100
