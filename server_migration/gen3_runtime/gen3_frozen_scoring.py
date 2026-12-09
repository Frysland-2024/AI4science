"""Final score and calibration primitives. Scoring cannot be unlocked by a Val-only model."""
from __future__ import annotations
from dataclasses import asdict
import json
import math
from pathlib import Path
import numpy as np
from health_reports import fit_temperature_only_on_frozen_synthetic_validation as fit_temperature
from health_reports import ValidationProvenance,VAL_PROFILES,evaluate_with_frozen_temperature,CLASSES
from run_pilot1000 import sha,put
from gen3_time_gate import MAX_SCORE

EXPECTED={
 'synthetic_test':(23245,7),'informed_rruff_473':(473,7),
 'informed_rruff_325':(325,7),'informed_opxrd_98':(98,7),
 'alphadiffract_rruff_734':(734,6),'rruff_1036':(1036,7),'cnrs_461':(461,7),
}
CU=1.54184
GRID=10.+.02*np.arange(3500)

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def require_frozen_best(directory,run_id):
    d=Path(directory)
    if d.name!=run_id or (d/'HALT_ADAPTIVE_JS').exists():
        raise ValueError('blocked or foreign run')
    path=d/'FROZEN_BEST.json'
    row=read(path)
    if (row['scope']!='synthetic_validation_only' or row['run_id']!=run_id
        or row['reason'] not in ('early_stop','max_epochs') or not 50<=row['epoch']<=row['stop_epoch']<=100
        or row['epoch']%5 or row['stop_epoch']%5 or (row['reason']=='max_epochs' and row['stop_epoch']!=100)
        or (row['reason']=='early_stop' and row['stop_epoch']<70) or Path(row['checkpoint']).name!=row['checkpoint']
        or Path(row['validation']).name!=row['validation']):
        raise ValueError('no eligible final frozen model')
    file=d/row['checkpoint']; val=d/row['validation']
    r=read(val/'VAL_COMPLETE.json')
    if (sha(file)!=row['checkpoint_sha256'] or r['checkpoint_sha256']!=row['checkpoint_sha256']
        or r['run_id']!=run_id or r['epoch']!=row['epoch'] or r['scope']!='synthetic_validation'
        or tuple(r['profiles'])!=VAL_PROFILES or r['mean_macro_f1']!=row['score']):
        raise ValueError('frozen model, Val or protocol hash differs')
    return row,file,val,r

def fit_frozen_only(working,run_id):
    """No input objects from Test can reach the temperature fitter."""
    row,_,val,r=require_frozen_best(working,run_id)
    arr=val/'fixed_validation.npz'
    if sha(arr)!=r['predictions_sha256']:raise ValueError('frozen validation array integrity')
    p=ValidationProvenance(scope=r['scope'],run_id=run_id,checkpoint_sha256=r['checkpoint_sha256'],
       validation_manifest_sha256=r['validation_manifest_sha256'],predictions_sha256=r['predictions_sha256'],
       profiles=tuple(r['profiles']),frozen_best=True)
    with np.load(arr,allow_pickle=False) as data:
        metrics=fit_temperature(data['probabilities'],data['labels'],p)
    dst=Path(working)/'TEMPERATURE_FROZEN.json'
    result=dict(run_id=run_id,epoch=row['epoch'],payload=metrics,provenance=asdict(p))
    # JSON round-trip canonical typing for idempotence.
    result=json.loads(json.dumps(result))
    if dst.exists() and read(dst)!=result:raise ValueError('existing temperature diverges from frozen validation')
    if not dst.exists():put(dst,result)
    return result

def tie_authorization(working,run_id,approval_path,domain):
    """Call before listing, hashing or reading any held-out paths."""
    if domain not in EXPECTED:raise ValueError('unapproved or unknown dataset')
    row,cp,_,r=require_frozen_best(working,run_id)
    a=read(approval_path)
    if (a.get('scope')!='gen3_final_scoring_after_freeze' or a.get('run_id')!=run_id
        or a.get('checkpoint_sha256')!=row['checkpoint_sha256'] or a.get('plan_commit')!='fe03fd0'
        or a.get('gpu_budget_seconds')!=MAX_SCORE or set(a.get('domains',[]))!=set(EXPECTED)):
        raise ValueError('no matching authority to access held-out assets')
    if domain!='synthetic_test':
        synthetic=read(Path(working)/'synthetic_test'/'SCORE_COMPLETE.json')
        if (synthetic.get('domain')!='synthetic_test' or synthetic.get('checkpoint_sha256')!=row['checkpoint_sha256']
          or synthetic.get('n')!=EXPECTED['synthetic_test'][0] or synthetic.get('status')!='complete'):
            raise ValueError('Synthetic Test must be completed separately first')
    t=read(Path(working)/'TEMPERATURE_FROZEN.json')
    if (t.get('run_id')!=run_id or t.get('epoch')!=row['epoch'] or t['payload'].get('fit_scope')!='synthetic_validation'
      or t['payload'].get('checkpoint_sha256')!=row['checkpoint_sha256'] or
        t['payload'].get('predictions_sha256')!=r['predictions_sha256']):
        raise ValueError('missing unchanged Validation-only temperature')
    return row,cp,float(t['payload']['temperature'])

def bragg_observed_only(x,y,wave):
    """Convert observed 2theta coordinates to effective Cu, without filling peaks.

    Outside wave-accessible or measured bins the mask is false. Endpoint and
    missing-bin counts are recorded, and the zero placeholder is never used
    to fit the normalization. Noncontiguous masks must be supplied as separate
    segments by the frozen cohort adapter; do not interpolate across gaps.
    """
    x=np.asarray(x,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    if (x.ndim!=1 or x.shape!=y.shape or len(x)<2 or not np.isfinite(x).all()
        or not np.isfinite(y).all() or x[0]<0. or x[-1]>180.
        or np.any(np.diff(x)<=0.) or not math.isfinite(wave) or wave<=0.):
        raise ValueError('invalid physical spectrum/wavelength')
    s=np.sin(np.deg2rad(x*.5))*(CU/wave)
    ok=(s>=0.)&(s<=1.)
    if np.count_nonzero(ok)<2:raise ValueError('insufficient Bragg-convertible points')
    xx=np.rad2deg(2*np.arcsin(s[ok]))
    m=(GRID>=xx[0]-1.e-9)&(GRID<=xx[-1]+1.e-9)
    if not m.any():raise ValueError('no physically measured target grid')
    vals=np.interp(GRID[m],xx,y[ok])
    lo,hi=vals.min(),vals.max()
    if not hi>lo:raise ValueError('empty or flat observed real intensity')
    o=np.zeros_like(GRID,dtype=np.float32)
    o[m]=100.*(vals-lo)/(hi-lo)
    return o,m

def score_metrics(prob,truth,T,*,macro_supported_only=False):
    out=evaluate_with_frozen_temperature(prob,truth,T)
    cm=np.asarray(out['confusion'])
    true_n=cm.sum(1);pred_n=cm.sum(0);sel=true_n>0 if macro_supported_only else np.ones(7,dtype=bool)
    f=2*np.diag(cm)/np.maximum(true_n+pred_n,1)
    r=np.diag(cm)/np.maximum(true_n,1)
    out.update(macro_f1=float(f[sel].mean()),balanced_accuracy=float(r[sel].mean()),
        macro_class_support=[k for k,x in zip(CLASSES,sel,strict=True) if x],
        correct=int(cm.trace()),n=int(cm.sum()),predicted_counts=pred_n.tolist(),
        macro_supported_only=macro_supported_only)
    return out
