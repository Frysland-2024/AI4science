"""Frozen real cohorts, same ordered rows/labels, explicit Gen3 input adaptation."""
from __future__ import annotations
from pathlib import Path
import argparse,csv,json,math,time
from datetime import date
import numpy as np
import torch
from gen3_frozen_scoring import EXPECTED,GRID,score_metrics,tie_authorization
from gen3_synthetic_scorer import ScoreClock,store_array
from gen3_a0_step import A0Step
from gen3_formal_driver import run_lock
from health_reports import CLASSES
from run_pilot1000 import P,sha,put
from xrd_robustness.evaluation.rruff_1036 import load_frozen_inputs,INPUTS_SHA256,MANIFEST_SHA256

LOCAL=P.parent
PROJECT=LOCAL.parent
INFORMED={'informed_rruff_473':'RRUFF-473','informed_rruff_325':'RRUFF-325','informed_opxrd_98':'opXRD-98'}
REAL=tuple(k for k in EXPECTED if k!='synthetic_test')
ALPHA_INPUT_SHA='a246315405d7f38c0a60b4078964bd43aa76c5ecb74d400697464905650cb88c'
ALPHA_MEMBERSHIP_SHA='e41355d20dcd84ab711ce61dcd3ff386678bf64f7a9afa338292acfbf5f9037b'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csvread(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def verified(p,pin):
    if sha(p)!=pin:raise ValueError(f'Frozen artifact hash mismatch: {p.name}')
    return p

def to_gen3_aligned(x,mask):
    x=np.asarray(x);mask=np.asarray(mask)
    if x.ndim!=2 or x.shape[1]!=3501 or mask.shape!=x.shape or mask.dtype!=np.bool_ or not np.isfinite(x).all():
        raise ValueError('Corrupt protected 3501 native input')
    y=x[:,:3500].astype(np.float64); m=mask[:,:3500].copy()
    if not m.any(axis=1).all():raise ValueError('No usable observations on an entire case')
    lo=np.min(np.where(m,y,np.inf),axis=1,keepdims=True)
    hi=np.max(np.where(m,y,-np.inf),axis=1,keepdims=True)
    if not np.all(hi>lo):raise ValueError('Flat observed signal')
    result=np.where(m,100.*(y-lo)/(hi-lo),0.).astype(np.float32)
    return result,m

def load_informed(domain):
    import h5py
    cohort=INFORMED[domain]
    base=LOCAL/'informedxrd_primary_20261207'
    prep=read(PROJECT/'xrd_robustness/manifests/informedxrd_7cs_preparation_20261207.json')
    meta=prep['published_arrays'][cohort]
    f=verified(base/'official/release/benchmark_payloads'/meta['publisher_url'].split('benchmark_payloads/',1)[1],meta['sha256'])
    ledger=verified(base/'official/benchmark_label_map_recommended.csv',prep['verified_label_ledger_sha256'])
    rows=[r for r in csvread(ledger) if r['cohort']==cohort]
    if cohort.startswith('RRUFF'):
        with h5py.File(f,'r') as h: ids=h['case_ids'].asstr()[:]; raw=h['X_test'][:]; grid=h['two_theta'][:]
    else:
        with np.load(f,allow_pickle=False) as h:ids,raw,grid=(h[k] for k in ('record','intensity','two_theta'))
    n=EXPECTED[domain][0]
    if len(rows)!=n or list(ids)!=[r['case_id'] for r in rows]:raise ValueError('official case IDs/order differ')
    if grid.ndim==1:grid=np.broadcast_to(grid,raw.shape)
    if (grid.shape!=raw.shape or not np.isfinite(raw).all() or not (np.diff(grid,axis=1)>0).all()
       or (grid[:,0]>10.+1e-6).any() or (grid[:,-1]<79.98-1e-6).any()):
        raise ValueError('official released arrays do not cover requested model grid')
    score_grid=np.append(GRID,80.)
    values=np.stack([np.interp(score_grid,g,r) for r,g in zip(raw,grid,strict=True)])
    x,m=to_gen3_aligned(values,np.ones(values.shape,dtype=bool))
    return ids,x,m,np.asarray([CLASSES.index(r['qualified_system_for_7way']) for r in rows]),dict(
       spectrum_sha256=meta['sha256'],label_ledger_sha256=prep['verified_label_ledger_sha256'],
       input_protocol='Official released numeric grid as historically frozen: Cu-like RRUFF coordinate, exact per-row experimental wavelengths unverified. No new extrapolation; existing publisher grid coverage is not independently measured support.',
       mixed_calculated_and_measured=cohort.startswith('RRUFF'),nested_view=cohort=='RRUFF-325')

def load_other(domain):
    if domain=='rruff_1036':
        base=LOCAL/'phase2_rruff_private_1036_20261207'
        f=base/'inputs.npz'; tab=base/'manifest.csv'
        ids,x,y=load_frozen_inputs(tab,f)
        with np.load(verified(f,INPUTS_SHA256),allow_pickle=False) as q:m=q['observation_mask']
        info=dict(source_manifest_sha256=MANIFEST_SHA256,spectrum_sha256=INPUTS_SHA256,
          input_protocol='Frozen Cu-equivalent 3501 grid includes documented Bragg conversion for Mo cases and archived observation mask. Remove 80.00 endpoint only; normalize observed area to 0-100. Unobserved grid points are explicit zero placeholders and retain their original mask.')
    elif domain=='cnrs_461':
        base=LOCAL/'cnrs_expansion_20261205/frozen_cnrs_experimental_zs_v1'
        release=read(PROJECT/'xrd_robustness/manifests/cnrs_experimental_zeroshot_v1_release.json')
        if read(base/'release.json')!=release or release['direct_count']!=461 or release['input_bins']!=3501:
            raise ValueError('Frozen CNRS identity changed')
        h=release['artifact_sha256']
        table=csvread(verified(base/'direct_manifest.csv',h['direct_manifest.csv']))
        x=np.load(verified(base/'direct_inputs.npy',h['direct_inputs.npy']),allow_pickle=False)
        if (len(table)!=461 or any(r['status']!='direct' or int(r['array_index'])!=i for i,r in enumerate(table))
            or x.dtype!=np.float32 or not np.isfinite(x).all() or not np.allclose(x.max(1),1,atol=1e-6,rtol=0)):
            raise ValueError('CNRS direct arrays invalid')
        ids=[r['scan_id'].strip() for r in table];y=np.asarray([CLASSES.index(r['crystal_system']) for r in table])
        m=np.ones(x.shape,dtype=bool)
        info=dict(spectrum_sha256=h['direct_inputs.npy'],source_manifest_sha256=h['direct_manifest.csv'],
            input_protocol='Frozen, no-extrapolation CNRS-461 direct Cu-equivalent grid. Omit final 80.00 bin, Gen3 0-100 observed normalization.')
    elif domain=='alphadiffract_rruff_734':
        base=LOCAL/'informedxrd_primary_20261207/alpha734/issue4_recovered'
        f=verified(base/'reconstructed_inputs.npz',ALPHA_INPUT_SHA)
        tab=csvread(verified(base/'cohort.csv',ALPHA_MEMBERSHIP_SHA))
        with np.load(f,allow_pickle=False) as q:
            ids,x,m,labels=(q[k] for k in ('ids','v11_x','v11_observed','labels'))
            y=np.asarray([CLASSES.index(s) for s in labels])
            if not np.allclose(q['v11_grid'][:3500],GRID,rtol=0.,atol=1e-8):raise ValueError('Alpha prepared angles differ')
        if list(ids)!=[r['variant'] for r in tab] or list(labels)!=[r['processed_rruff_system'] for r in tab]:
            raise ValueError('Alpha author membership or prepared labels changed')
        info=dict(spectrum_sha256=ALPHA_INPUT_SHA,source_manifest_sha256=ALPHA_MEMBERSHIP_SHA,
           input_protocol='Exact author-listed RRUFF-734 cohort using the prior V11 physical input and recorded masks; Gen3 endpoint/normalization only. Author original 20 keV input arrays not claimed identical. Macro scores cover six supported classes.')
    else:raise ValueError('unknown real cohort')
    x,m=to_gen3_aligned(x,m)
    return ids,x,m,y,info

def run_real(run,score_auth,train_auth):
    runid=run.name
    ota=read(train_auth)
    if ota.get('run_id')!=runid or ota.get('plan_commit')!='fe03fd0':raise ValueError('wrong training contract')
    results={}
    with run_lock(run):
        clock=ScoreClock(run,date.fromisoformat(ota['first_window_beijing']))
        clock.check()
        model=None
        try:
            for domain in REAL:
                best,ck,T=tie_authorization(run,runid,score_auth,domain)
                clock.check()
                save=run/domain
                save.mkdir(exist_ok=True)
                receipt=save/'SCORE_COMPLETE.json'
                pred=save/'predictions.npz'
                if receipt.exists():
                    q=read(receipt)
                    if (q['domain']!=domain or q['checkpoint_sha256']!=best['checkpoint_sha256']
                        or q['n']!=EXPECTED[domain][0] or q['temperature']!=T or q['prediction_file_sha256']!=sha(pred)):
                        raise ValueError('conflicting completed real-domain receipt')
                    results[domain]=q
                    continue
                if model is None:
                    model=A0Step('cuda:0')
                    model.restore(ck,runid,sha(train_auth))
                ids,x,m,y,info=(load_informed(domain) if domain in INFORMED else load_other(domain))
                ids=np.asarray(ids)
                n,support=EXPECTED[domain]
                if (x.shape!=(n,3500) or m.shape!=x.shape or y.shape!=(n,) or ids.shape!=(n,)
                    or len(np.unique(ids))!=n or len(np.unique(y))!=support):
                    raise ValueError('wrong unchanged real cohort size/support')
                p=[]
                for at in range(0,n,64):
                    clock.check()
                    v=torch.as_tensor(x[at:at+64],device=model.device).unsqueeze(0)
                    p.append(model.probabilities(v).cpu().numpy())
                p=np.concatenate(p)
                q0=score_metrics(p,y,T,macro_supported_only=domain=='alphadiffract_rruff_734')
                h=store_array(pred,probabilities=p,labels=y,ids=ids,observation_mask=m)
                q=dict(status='complete',domain=domain,run_id=runid,checkpoint_sha256=best['checkpoint_sha256'],
                   temperature=T,observation_missing_bins=int((~m).sum()),prediction_file_sha256=h,
                   source_protocol=info,**{k:v for k,v in q0.items() if k!='temperature'})
                put(receipt,q)
                results[domain]=q
        finally:clock.done()
    return results

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for n in ('run','scoring-auth','training-auth'):a.add_argument('--'+n,type=Path,required=True)
    q=a.parse_args()
    rr=run_real(q.run,q.scoring_auth,q.training_auth)
    print({k:(v['n'],v['top1_acc'],v['macro_f1']) for k,v in rr.items()})
