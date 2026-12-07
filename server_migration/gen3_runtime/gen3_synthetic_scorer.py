"""Post-freeze Synthetic Test inference; impossible to reach Test through Stage 0."""
from __future__ import annotations
from datetime import date,datetime
from pathlib import Path
import argparse,json,math,os,time
import numpy as np
import torch
from gen3_frozen_scoring import tie_authorization,score_metrics
from gen3_cu_candidate_profiles import PROFILES
from gen3_panel_candidate import Panel,Row
from gen3_a0_step import A0Step
from gen3_time_gate import decide_clock,BEIJING,MAX_SCORE
from gen3_formal_driver import run_lock
from gen3_test_reflection_cache import TEST_PIN,TEST_N,ORACLE_SHA
from run_pilot1000 import P,sha,ensure,put
from pack_gen3_reflection_store import REFLECTION,CLASS

def read(q):
    return json.loads(Path(q).read_text(encoding='utf-8'))

def store_array(path,**content):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**content)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    return sha(path)

class ScoreClock:
    """Persist the shared one-hour scoring ledger, not a fresh budget per cohort."""
    def __init__(self,run,first_day):
        self.path=Path(run)/'GPU_SCORE_TIME.json'
        self.first=first_day
        before=read(self.path) if self.path.exists() else dict(accumulated_s=0.,reserved_s=0.)
        self.prior=float(before['accumulated_s'])+float(before['reserved_s'])
        if not math.isfinite(self.prior) or not 0<=self.prior<MAX_SCORE:
            raise RuntimeError('scoring allocation exhausted')
        self.began=time.monotonic()
        self.last=-1e9
        self.run=Path(run)

    def check(self):
        ensure()
        if (self.run/'HALT_FINAL_SCORING').exists():raise RuntimeError('scoring has been halted')
        t=time.monotonic()
        used=self.prior+t-self.began
        d=decide_clock(datetime.now(BEIJING),self.first,0.,used+15,model_frozen=True)
        if d.action!='score':raise TimeoutError(f'No scoring work permitted: {d.action}')
        if t-self.last>8:
            put(self.path,dict(accumulated_s=used,reserved_s=15.))
            self.last=t

    def done(self):
        put(self.path,dict(accumulated_s=self.prior+time.monotonic()-self.began,reserved_s=0.))

def score(run,score_auth,train_auth):
    with run_lock(run):
        runid=run.name
        best,cp,T=tie_authorization(run,runid,score_auth,'synthetic_test')
        if best.get('scope')!='synthetic_validation_only':raise ValueError('foreign selection')
        cfg=read(train_auth)
        if cfg.get('run_id')!=runid or cfg.get('plan_commit')!='fe03fd0':
            raise ValueError('wrong formal train authorization')
        d=run/'synthetic_test'
        target=d/'SCORE_COMPLETE.json'
        if target.exists():
            row=read(target)
            if (row['status']!='complete' or row['checkpoint_sha256']!=best['checkpoint_sha256']
                 or row['domain']!='synthetic_test' or row['n']!=TEST_N
                 or sha(d/'synthetic_test_predictions.npz')!=row['prediction_file_sha256']):
                raise ValueError('inconsistent completed Synthetic Test record')
            return row
        stage=d/'cpu_native_cache'
        native=read(stage/'TEST_CPU_COMPLETE.json')
        manifest=stage/'TEST_REFLECTION_MANIFEST.jsonl'
        if (not native.get('complete') or native.get('scope')!='synthetic_test_after_freeze' or native['n']!=TEST_N
          or native['run_id']!=runid or native['checkpoint_sha256']!=best['checkpoint_sha256']
          or native['test_archive_sha256']!=TEST_PIN or native['oracle_math_sha256']!=ORACLE_SHA
          or sha(manifest)!=native['manifest_sha256']):
            raise ValueError('Synthetic Test cache not bound to frozen cohort/model')
        entries=[json.loads(line) for line in manifest.read_text().splitlines()]
        if len(entries)!=TEST_N or len({v['parent_id'] for v in entries})!=TEST_N or any(v['status']!='ok' for v in entries):
            raise ValueError('missing, duplicated or failed Test parents')
        # CPU checks/load precede allocation of a GPU scoring slot.
        rows=[]
        for z in entries:
            f=stage/'outputs'/z['material_id']/'reflections.npz'
            if sha(f)!=z['npz_sha256']:raise ValueError('Test reflection integrity')
            with np.load(f,allow_pickle=False) as a:
                r=np.empty(z['reflections'],dtype=REFLECTION)
                for k,source in [('hkl','hkl'),('mult','multiplicity'),('fsq','fsq'),('d','d')]:r[k]=a[source]
                rows.append(Row(z['material_id'],z['parent_id'],CLASS.index(z['system']),'test',r,a['reciprocal_metric']))
        labels=np.asarray([r.label for r in rows],np.int64)
        ids=np.asarray([r.material_id for r in rows])
        if np.unique(labels).size!=7 or np.unique(ids).size!=TEST_N:raise ValueError('Test label support or duplicate')
        meter=ScoreClock(run,date.fromisoformat(cfg['first_window_beijing']))
        meter.check()
        try:
            model=A0Step('cuda:0')
            model.restore(cp,runid,sha(train_auth))
            panel=Panel()
            results={}; ps=[]
            for profile in PROFILES:
                meter.check()
                f=d/f'{profile}.npz'; receipt=d/f'{profile}.json'
                anchor=dict(profile=profile,n=TEST_N,checkpoint_sha256=best['checkpoint_sha256'],
                            test_manifest_sha256=native['manifest_sha256'],temperature=T)
                if receipt.exists():
                    q=read(receipt)
                    if any(q.get(k)!=v for k,v in anchor.items()) or sha(f)!=q['prediction_sha256']:
                        raise ValueError('profile history from different Test contract')
                    with np.load(f,allow_pickle=False) as a:
                        if not np.array_equal(labels,a['labels']) or not np.array_equal(ids,a['material_ids']):
                            raise ValueError('Test row drift')
                        prob=a['probabilities']
                else:
                    prob=[]
                    for lo in range(0,TEST_N,64):
                        meter.check()
                        sub=rows[lo:lo+64]
                        if any(r.split!='test' for r in sub):raise ValueError('synthetic final scorer split mixup')
                        vv,yy=panel._panel(sub,[(1,profile),(2,profile)],0,0,seed=20260721)
                        if not np.array_equal(yy.cpu().numpy(),labels[lo:lo+len(sub)]):raise ValueError('Test label mismatch')
                        prob.append(model.probabilities(vv).cpu().numpy())
                    prob=np.concatenate(prob)
                    put(receipt,dict(**anchor,prediction_sha256=store_array(f,probabilities=prob,labels=labels,material_ids=ids)))
                results[profile]=score_metrics(prob,labels,T)
                ps.append(prob)
            pool=np.concatenate(ps); y=np.tile(labels,len(PROFILES))
            dst=d/'synthetic_test_predictions.npz'
            h=store_array(dst,probabilities=np.stack(ps),labels=labels,material_ids=ids,profiles=np.asarray(PROFILES))
            sc=dict(status='complete',domain='synthetic_test',run_id=runid,n=TEST_N,
                     checkpoint_sha256=best['checkpoint_sha256'],manifest_sha256=native['manifest_sha256'],
                     temperature_fitted_on='synthetic_validation_only',temperature=T,profiles=results,
                     pooled=score_metrics(pool,y,T),mean_macro_f1=float(np.mean([q['macro_f1'] for q in results.values()])),
                     worst_macro_f1=min(q['macro_f1'] for q in results.values()),prediction_file_sha256=h)
            put(target,sc)
            return sc
        finally:meter.done()

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for n in ('run','scoring-auth','training-auth'):a.add_argument('--'+n,type=Path,required=True)
    q=a.parse_args()
    print({k:v for k,v in score(q.run,q.scoring_auth,q.training_auth).items() if k not in ('profiles','pooled')})
