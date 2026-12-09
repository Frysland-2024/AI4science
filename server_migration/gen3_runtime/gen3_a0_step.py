"""Isolated Gen3 A0 optimizer step, with reversible checkpoints. No train launcher."""
from __future__ import annotations
from dataclasses import asdict
import hashlib, math, os, random, re
from pathlib import Path
import numpy as np
import torch
from adaptive_js import WeightState, EarlyStop, STEPS_PER_EPOCH, compute
from xrd_robustness.models.ml4pxrd_resnet1d import ML4PXRDResNet1D, ML4PXRDResNet1DConfig

SEED=20261106
STEPS=100*STEPS_PER_EPOCH
TRAIN_N=108478
BATCH=16
LR=2e-4
WD=1e-4
CLIP=10.
SCHEMA='ai4science.gen3.adaptive.a0_checkpoint.v1'
HASH64=re.compile(r'^[a-f0-9]{64}$')

def lr_at(step):
    if type(step)!=int or not 0<=step<=STEPS:raise ValueError('invalid scheduler cursor')
    return LR*(.05+.95*.5*(1+math.cos(math.pi*step/STEPS)))

class ParentOrder:
    """Equivalent to V11 v11_prefetch.sample_parent_indices(epoch_shuffle)."""
    def __init__(self):
        self.epoch=-1
        self.order=None
    def get(self,step):
        if type(step)!=int or not 0<=step<STEPS:raise ValueError('invalid sampler cursor')
        epoch,slot=divmod(step,STEPS_PER_EPOCH)
        if self.epoch!=epoch:
            self.order=np.random.default_rng(np.random.SeedSequence([SEED,epoch])).permutation(TRAIN_N)
            self.epoch=epoch
        return self.order[slot*BATCH:min((slot+1)*BATCH,TRAIN_N)].copy(),epoch

def state_hash(model):
    h=hashlib.sha256()
    for name,t in model.state_dict().items():
        t=t.detach().cpu().contiguous()
        h.update((name+'|'+str(t.dtype)+'|'+repr(tuple(t.shape))+'\n').encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()

class A0Step:
    def __init__(self,device):
        self.device=torch.device(device)
        random.seed(SEED)
        torch.manual_seed(SEED)
        if self.device.type=='cuda':
            torch.cuda.manual_seed_all(SEED)
        cfg=ML4PXRDResNet1DConfig(model_id='18',input_length=3500,
                   stage_transition_strides=(4,4,4),residual_kernel_size=9)
        self.model=ML4PXRDResNet1D(cfg).to(self.device)
        self.init_hash=state_hash(self.model)
        # Keep old formal recipe's defaults (betas,.eps,foreach/fused device auto).
        self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=LR,weight_decay=WD)
        self.amp=self.device.type=='cuda' and torch.cuda.is_bf16_supported()
        self.weight=WeightState()
        self.early=EarlyStop()
        self.probe=tuple(self.model.stages[-1][-1].parameters())
        self.probe_names=tuple((k,tuple(p.shape)) for k,p in self.model.named_parameters()
                               if any(p is q for q in self.probe))
        if not self.probe_names or any(not k.startswith('stages.3.1.') for k,_ in self.probe_names):
            raise ValueError('A0 shared block layout drifted')

    def engineering_step(self,views,labels,*,full_batch_required=False,prevalidated=False):
        k=self.weight.next_step
        expect=14 if k%STEPS_PER_EPOCH==STEPS_PER_EPOCH-1 else 16
        if (views.ndim!=3 or views.shape!=(3,len(labels),3500)
            or labels.ndim!=1 or not 0<len(labels)<=16 or (full_batch_required and len(labels)!=expect)
            or views.device!=self.device or labels.device!=self.device
            or views.dtype!=torch.float32 or labels.dtype!=torch.int64):
            raise ValueError('three 3500-bin spectra and one label per expected parent')
        if not prevalidated:
            good=(torch.isfinite(views).all() & ((views.amax(dim=-1)-views.amin(dim=-1))>0).all()
                  & (labels>=0).all() & (labels<7).all())
            if not bool(good):
                raise FloatingPointError('invalid or empty Gen3 model input')
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        for group in self.optimizer.param_groups:
            group['lr']=lr_at(k)
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.amp):
            z=self.model(views.flatten(0,1))['logits'].reshape(3,len(labels),7)
        total,proposal,ce,js,probe=compute(z,labels,self.probe,self.weight,k)
        total.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),CLIP,error_if_nonfinite=True)
        self.optimizer.step()
        self.weight=proposal
        vals=torch.stack([total.detach(),ce.detach(),js.detach(),norm.detach()]).cpu().tolist()
        return dict(step=k,parent_count=len(labels),loss=vals[0],ce=vals[1],js=vals[2],grad_norm=vals[3],
                    lr=lr_at(k),coefficient=proposal.coefficient,probe=probe)

    @torch.inference_mode()
    def probabilities(self,views):
        if not (views.ndim==3 and views.shape[0] in (1,2) and views.shape[-1]==3500
                and views.dtype==torch.float32 and views.device==self.device):
            raise ValueError('expected one nominal or two comparable fixed views')
        if not bool(torch.isfinite(views).all()):
            raise FloatingPointError('nonfinite inference input')
        self.model.eval()
        with torch.autocast(self.device.type,enabled=False):
            y=self.model(views.flatten(0,1))['logits'].reshape(views.shape[0],views.shape[1],7)
            a=y.float().softmax(dim=2).mean(dim=0)
        if not bool(torch.isfinite(a).all()):raise FloatingPointError('nonfinite inference probabilities')
        return a

    def save(self,path,run_id,contract_hash,*,pending_val=False,extra=None):
        if not run_id or not HASH64.fullmatch(contract_hash):raise ValueError('unbound checkpoint')
        path=Path(path)
        part=path.with_suffix('.partial')
        payload=dict(schema=SCHEMA,run_id=run_id,contract_sha256=contract_hash,seed=SEED,next_step=self.weight.next_step,
             initial_model_sha256=self.init_hash,model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
             model_shape=3500,use_bf16=self.amp,loss=self.weight.payload(),early_stop=asdict(self.early),
             pending_validation=pending_val,probe_names=self.probe_names,python_rng=random.getstate(),
             torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type=='cuda' else None,
             scientific_rng_policy='v11_seedsequence_per_epoch_and_stable_view_seeds',
             scheduler_cursor=self.weight.next_step,extra=extra)
        with part.open('wb') as f:
            torch.save(payload,f)
            f.flush();os.fsync(f.fileno())
        os.replace(part,path)

    def restore(self,path,run_id,contract_hash):
        p=torch.load(path,map_location='cpu',weights_only=True)
        ii=p.get('next_step')
        if (p.get('schema')!=SCHEMA or p.get('run_id')!=run_id or not HASH64.fullmatch(contract_hash)
            or p.get('contract_sha256')!=contract_hash or p.get('seed')!=SEED or p.get('model_shape')!=3500
            or p.get('initial_model_sha256')!=self.init_hash or p.get('probe_names')!=self.probe_names
            or p.get('use_bf16')!=self.amp or type(ii)!=int or not 0<=ii<=STEPS or p.get('scheduler_cursor')!=ii):
            raise ValueError('foreign or invalid checkpoint')
        ws=WeightState.restore(p['loss'],ii)
        es=EarlyStop(**p['early_stop'])
        if (es.last_epoch%5 or not 0<=es.last_epoch<=ii//STEPS_PER_EPOCH
          or p['pending_validation'] not in (True,False)
          or (p['pending_validation'] and (ii%(5*STEPS_PER_EPOCH) or es.last_epoch!=ii//STEPS_PER_EPOCH-5))):
            raise ValueError('inconsistent Validation cursor')
        self.model.load_state_dict(p['model'],strict=True)
        self.optimizer.load_state_dict(p['optimizer'])
        random.setstate(p['python_rng'])
        torch.set_rng_state(p['torch_rng'])
        if self.device.type=='cuda':torch.cuda.set_rng_state(p['cuda_rng'],self.device)
        self.weight=ws;self.early=es
        return p['pending_validation'],p['extra']
