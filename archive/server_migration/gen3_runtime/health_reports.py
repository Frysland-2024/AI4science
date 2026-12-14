"""Gen3 owner supplemental health/reporting helpers. Does not load evaluation assets."""
from __future__ import annotations
from dataclasses import dataclass
import math
import re
import numpy as np

SHA = re.compile(r'^[0-9a-f]{64}$')
CLASSES=('triclinic','monoclinic','orthorhombic','tetragonal','trigonal','hexagonal','cubic')
VAL_PROFILES=('ood_shift_negative','ood_shift_positive','ood_broadening','ood_noise','ood_background','ood_texture')
TRAIN_STEPS=6780
PACE=32
HOUR=3600
EXPECTED_VAL_ROWS=6*23245

def metric_rates(y,p):
    p,y=_validate(p,y)
    pred=p.argmax(1)
    conf=np.bincount(7*y+pred,minlength=49).reshape(7,7)
    n=conf.sum(1)
    return dict(confusion=conf.tolist(),support=n.tolist(),
        recall=[float(conf[i,i]/c) if c else None for i,c in enumerate(n)],
        low_symmetry_pred_fraction=float((pred<2).mean()),
        low_symmetry_true_fraction=float((y<2).mean()))

def _validate(p,y):
    p=np.asarray(p,dtype=np.float64); y=np.asarray(y)
    if p.ndim!=2 or p.shape[1]!=7 or not len(p) or y.shape!=(len(p),) or y.dtype.kind not in 'iu':
        raise ValueError('expected non-empty N×7 probabilities and N integer labels')
    if not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1.,atol=2e-6,rtol=0.) or np.any((y<0)|(y>=7)):
        raise ValueError('invalid labels/probability inputs')
    return p,y

def ece15(p,y):
    p,y=_validate(p,y)
    c=p.max(1);pred=p.argmax(1)
    edges=np.linspace(0.,1.,16)
    z=0.
    for L,R in zip(edges[:-1],edges[1:],strict=True):
        sel=(c>L)&(c<=R)
        if sel.any():z+=sel.mean()*abs(c[sel].mean()-(pred[sel]==y[sel]).mean())
    return float(z)

def _scale(p,alpha):
    logp=np.log(np.clip(p,1.e-300,1.))*alpha
    logp-=logp.max(axis=1,keepdims=True)
    pp=np.exp(logp)
    return pp/pp.sum(axis=1,keepdims=True)

def evaluate_with_frozen_temperature(p,y,T):
    p,y=_validate(p,y)
    if not math.isfinite(T) or not .05<=T<=20:raise ValueError('invalid frozen temperature')
    vals=metric_rates(y,p)
    z=_scale(p,1/T)
    top2=np.argsort(-p,axis=1,kind='stable')[:,:2]
    vals.update(top1_acc=float((p.argmax(1)==y).mean()),top2_acc=float((top2==y[:,None]).any(1).mean()),
        ece_raw=ece15(p,y),ece_calibrated=ece15(z,y),temperature=float(T))
    return vals

@dataclass(frozen=True)
class ValidationProvenance:
    scope:str
    run_id:str
    checkpoint_sha256:str
    validation_manifest_sha256:str
    predictions_sha256:str
    profiles:tuple[str,...]
    frozen_best:bool

def fit_temperature_only_on_frozen_synthetic_validation(p,y,receipt:ValidationProvenance):
    if (receipt.scope!='synthetic_validation' or not receipt.frozen_best or not receipt.run_id
        or receipt.profiles!=VAL_PROFILES or not all(SHA.fullmatch(x) for x in
           [receipt.checkpoint_sha256,receipt.validation_manifest_sha256,receipt.predictions_sha256])):
        raise ValueError('Temperature fit requires verified frozen-best synthetic Validation provenance')
    p,y=_validate(p,y)
    if len(y)!=EXPECTED_VAL_ROWS or any(len(np.unique(yy))!=7 for yy in y.reshape(6,23245)):
        raise ValueError('expected full frozen six-profile Validation; no class or row filtering')
    a=np.log(np.clip(p,1.e-300,1.)); truth=a[np.arange(len(y)),y]
    lo=.05;hi=20.
    for _ in range(45):
        mid=(lo+hi)/2
        d=float((np.sum(_scale(p,mid)*a,axis=1)-truth).mean())
        if d>0:hi=mid
        else:lo=mid
    alpha=(lo+hi)/2
    T=1/alpha
    scaled=_scale(p,alpha)
    raw_nll=-float(truth.mean())
    fitted_nll=-float(np.log(np.clip(scaled[np.arange(len(y)),y],1.e-300,1.)).mean())
    return dict(temperature=T,nll_before=raw_nll,nll_after=fitted_nll,fit_scope=receipt.scope,
                fit_rows=len(y),checkpoint_sha256=receipt.checkpoint_sha256,
                validation_manifest_sha256=receipt.validation_manifest_sha256,predictions_sha256=receipt.predictions_sha256,
                scaling='softmax(log(two-view mean probability)/T); epsilon floor only to protect log(0)')

def epoch15_gate(*,run_id,checkpoint_sha256,scope,epoch,train_finite,
                 lambda_probes,epoch10_f1,epoch15_f1,val_y,val_p,
                 train_reference_y,train_reference_native,train_reference_gpu,
                 train_parent_rate,val_profile_rate,used_gpu_seconds,remaining_window_seconds):
    """Operational guard. Caller binds files to run-ID and sets the atomic stop marker on fail."""
    if scope!='train_and_synthetic_validation_only' or epoch!=15 or not run_id or not SHA.fullmatch(checkpoint_sha256):
        raise ValueError('incorrect gate scope/cursor/checkpoint')
    failures=[]
    want=[s for s in range(10*TRAIN_STEPS,15*TRAIN_STEPS)
          if (s-2*TRAIN_STEPS)%PACE==0]
    if not train_finite:failures.append('nonfinite_or_invalid_train_run')
    if not isinstance(lambda_probes,dict) or sorted(lambda_probes)!=want or any(not math.isfinite(x) or not 0<=x<=12 for x in lambda_probes.values()):
        failures.append('missing_or_invalid_lambda_telemetry')
    elif all(a<=1.e-8 for a in lambda_probes.values()):
        failures.append('lambda_stuck_at_zero_epochs_11_to_15')
    if not all(math.isfinite(x) and 0<=x<=1 for x in (epoch10_f1,epoch15_f1)):failures.append('invalid_macro_f1')
    elif epoch15_f1<=epoch10_f1-.10:failures.append('macro_f1_cliff_10pp')
    p,y=_validate(val_p,val_y)
    if len(y)!=EXPECTED_VAL_ROWS:raise ValueError('epoch 15 requires full synthetic Validation')
    val=metric_rates(y,p)
    if any(r is None or r<=0. for r in val['recall']):failures.append('missing_or_zero_recall')
    if val['low_symmetry_pred_fraction']>=.95:failures.append('low_symmetry_collapse')
    pp,t=_validate(train_reference_native,train_reference_y)
    qp,qt=_validate(train_reference_gpu,train_reference_y)
    if len(t)!=14 or np.bincount(t,minlength=7).tolist()!=[2]*7:raise ValueError('must be the fixed balanced 14 verified Train fixtures')
    npred,gpred=pp.argmax(1),qp.argmax(1)
    m1,m2,agree=int(np.sum(npred==t)),int(np.sum(gpred==t)),int(np.sum(npred==gpred))
    if m1<7 or m2-m1>2 or agree<12:failures.append('native_train_fixture_cross_path_failed')
    if (not all(math.isfinite(v) and v>0 for v in (train_parent_rate,val_profile_rate))
        or not all(math.isfinite(v) and v>=0 for v in (used_gpu_seconds,remaining_window_seconds))):
        raise ValueError('invalid actual timing')
    future=1.3*((100-15)*108478/train_parent_rate+(20-3)*EXPECTED_VAL_ROWS/val_profile_rate)
    if used_gpu_seconds+future>21*HOUR or future>remaining_window_seconds:
        failures.append('cannot_fit_remaining_authorized_gpu_or_window_budget')
    return dict(status='HALT' if failures else 'CONTINUE',failed=failures,completed_epoch=15,run_id=run_id,
        checkpoint_sha256=checkpoint_sha256,epoch10_macro_f1=epoch10_f1,epoch15_macro_f1=epoch15_f1,
        lambda_probe_samples=len(lambda_probes),validation=val,native_train_correct=m1,gpu_train_correct=m2,
        paired_top1_agreement=agree,estimated_remaining_seconds_with_reserve=future,used_gpu_seconds=used_gpu_seconds)
