"""Exact-scope Validation journal and epoch-15 checkpoint-bound gate; no access to Test."""
from __future__ import annotations
import json,hashlib,math,os,time
from pathlib import Path
import numpy as np
import torch
from gen3_cu_candidate_profiles import PROFILES
from gen3_panel_candidate import CachedRows
from gen3_a0_step import A0Step,STEPS_PER_EPOCH
from alpha_dynamic_noise import standardize_0_100
from health_reports import epoch15_gate, ece15, metric_rates,CLASSES
from run_pilot1000 import P,sha,put
from verify_reflection_only import OWNER14_SHA

N=23245
BLOCK=1024

def describe(y,p):
    vals=metric_rates(y,p)
    c=np.asarray(vals['confusion']); n=c.sum(axis=1)
    rec=np.diag(c)/np.maximum(n,1)
    f1=2*np.diag(c)/np.maximum(n+c.sum(axis=0),1)
    vals.update(accuracy=float(c.trace()/c.sum()),macro_f1=float(f1.mean()),
                balanced_accuracy=float(rec.mean()),ece=ece15(p,y))
    return vals

class HeldOutAccessError(ValueError):
    pass

class ValidationJournal:
    def __init__(self,dest,run_id,cache:CachedRows,snapshot_sha,snapshot_epoch,*,fixed_views=None):
        self.dir=Path(dest);self.cache=cache;self.fixed_views=fixed_views
        rows=cache.rows.get('validation',[])
        if len(rows)!=N or any(r['split']!='validation' for r in rows):
            raise HeldOutAccessError('frozen complete Validation only')
        self.materials=[r['material_id'] for r in rows]
        self.labels=np.array([r['label'] for r in rows],dtype=np.int64)
        if len(set(self.materials))!=N or len(np.unique(self.labels))!=7:
            raise ValueError('incomplete or duplicate Validation manifest')
        h=hashlib.sha256()
        for r in rows:h.update(f"{r['material_id']}|{r['parent_id']}|{r['label']}\n".encode())
        if not run_id or snapshot_epoch%5 or not 5<=snapshot_epoch<=100 or len(snapshot_sha)!=64:
            raise ValueError('invalid Validation snapshot contract')
        self.epoch=snapshot_epoch
        self.recipe=dict(run_id=run_id,scope='synthetic_validation',epoch=snapshot_epoch,checkpoint_sha256=snapshot_sha,
           count=N,validation_manifest_sha256=h.hexdigest(),cache_index_sha256=cache.receipt['index_hash'],
           profiles=list(PROFILES),inference='unchanged view IDs 1/2, probability mean in FP32 and fixed seed/epoch/step')
        self.dir.mkdir(parents=True,exist_ok=True)
        self.contract=self.dir/'VAL_SCOPE.json'
        if self.contract.exists():
            if json.loads(self.contract.read_text())!=self.recipe:
                raise ValueError('Validation resume belongs to a different model/manifest')
        else:put(self.contract,self.recipe)

    def _restore_or_make(self,profile,start,stop,model,panel,may_continue,mini):
        stem=f'{profile}_{start:05d}_{stop:05d}'
        p=self.dir/(stem+'.npz');journal=self.dir/(stem+'.json')
        link=dict(recipe_sha256=sha(self.contract),profile=profile,start=start,stop=stop)
        if journal.exists():
            item=json.loads(journal.read_text())
            if (not p.exists() or any(item.get(k)!=v for k,v in {**link,'sha256':sha(p)}.items())
                or not math.isfinite(item.get('render_and_inference_s',-1.)) or item['render_and_inference_s']<=0):
                raise ValueError('damaged or foreign Validation block')
            with np.load(p,allow_pickle=False) as z:
                if not np.array_equal(z['labels'],self.labels[start:stop]):
                    raise ValueError('Validation block labels changed')
                prob=z['probabilities']
            describe(self.labels[start:stop],prob)
            return prob,item["render_and_inference_s"]
        started=time.perf_counter()
        pack=[]
        for b in range(start,stop,mini):
            if not may_continue():
                return None
            e=min(b+mini,stop)
            if self.fixed_views is None:
                batch=self.cache.get('validation',range(b,e))
                views,labels=panel.validation(batch,profile)
                if not np.array_equal(labels.cpu().numpy(),self.labels[b:e]):
                    raise ValueError('cache/label order drift')
            else:
                views=self.fixed_views.get(profile,b,e,model.device)
            pack.append(model.probabilities(views).cpu().numpy())
        pred=np.concatenate(pack)
        describe(self.labels[start:stop],pred)
        tmp=p.with_suffix('.partial')
        with tmp.open('wb') as f:
            np.savez(f,probabilities=pred,labels=self.labels[start:stop])
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
        elapsed=time.perf_counter()-started
        put(journal,{**link,'sha256':sha(p),'render_and_inference_s':elapsed})
        return pred,elapsed

    def run(self,model,panel,may_continue,mini=128):
        total=[]; stats={}; render_and_inference_s=0.
        if not 1<=mini<=BATCH_VALIDATION_MAX:raise ValueError('unsafe validation batch')
        for profile in PROFILES:
            blocks=[]
            for start in range(0,N,BLOCK):
                prob=self._restore_or_make(profile,start,min(start+BLOCK,N),model,panel,may_continue,mini)
                if prob is None:return None
                blocks.append(prob[0]); render_and_inference_s+=prob[1]
            probs=np.concatenate(blocks)
            stats[profile]=describe(self.labels,probs)
            total.append(probs)
        v=np.concatenate(total);y=np.tile(self.labels,len(PROFILES))
        info=dict(**self.recipe,profile_metrics=stats,aggregate=describe(y,v),render_and_inference_s=render_and_inference_s,
                  mean_macro_f1=float(np.mean([m['macro_f1'] for m in stats.values()])),
                  worst_macro_f1=min(m['macro_f1'] for m in stats.values()))
        if not np.isfinite(info['mean_macro_f1']):raise FloatingPointError('bad Validation summary')
        result=self.dir/'fixed_validation.npz'
        temp=result.with_suffix('.partial')
        with temp.open('wb') as f:
            np.savez_compressed(f,probabilities=v,labels=y)
            f.flush();os.fsync(f.fileno())
        os.replace(temp,result)
        info['predictions_sha256']=sha(result)
        put(self.dir/'VAL_COMPLETE.json',info)
        return info

BATCH_VALIDATION_MAX=128

def run_epoch15_verified(*,run_dir,checkpoint,contract_hash,model:A0Step,panel,train_cache,
        epoch10_report,epoch15_report,lambda_probes,train_finite,remaining_window_seconds,
        train_parent_rate,val_profile_rate,used_gpu_seconds):
    """Called only after the ordinary epoch-15 Validation. Receipts are idempotent."""
    home=Path(run_dir);rid=home.name
    fixed_sha=sha(Path(checkpoint))
    summary=home/'EPOCH15_HEALTH_GATE.json'
    halt=home/'HALT_ADAPTIVE_JS'
    if summary.exists():
        prev=json.loads(summary.read_text())
        if prev.get('checkpoint_sha256')!=fixed_sha or prev.get('run_id')!=rid:
            raise ValueError('epoch-15 gate receipt from a different checkpoint')
        if prev.get('status')=='HALT' and not halt.exists():
            put(halt,dict(status='HALT',checkpoint_sha256=fixed_sha,run_id=rid))
        return prev
    def stop(e):
        receipt=dict(status='HALT',run_id=rid,checkpoint_sha256=fixed_sha,failed=[e])
        put(halt,receipt)
        put(summary,receipt)
        return receipt
    try:
        k=model.weight.next_step
        if k!=15*STEPS_PER_EPOCH:
            raise ValueError('caller has not loaded the exact epoch-15 step')
        device=model.device
        model.restore(checkpoint,rid,contract_hash)
        if model.weight.next_step!=k:raise ValueError('wrong gate checkpoint cursor')
        va=Path(epoch10_report);vb=Path(epoch15_report)
        a=json.loads(va.read_text());b=json.loads(vb.read_text())
        expected=dict(scope='synthetic_validation',run_id=rid,validation_manifest_sha256=b['validation_manifest_sha256'])
        if (a['epoch']!=10 or b['epoch']!=15 or b['checkpoint_sha256']!=fixed_sha
                or any(v.get(j)!=value for v in (a,b) for j,value in expected.items())):
            raise ValueError('fresh scope-verified 10/15 Validation reports required')
        vv=vb.with_name('fixed_validation.npz')
        if sha(vv)!=b['predictions_sha256']:raise ValueError('epoch-15 probability hash failed')
        manifest=P/'receipts/HEALTH_GATE_14_TRAIN_PARENT_MANIFEST.json'
        if sha(manifest)!=OWNER14_SHA:raise ValueError('owner-prespecified Train-14 manifest changed')
        refdir=P/'stage0_train14_native'
        rmeta=json.loads((refdir/'NATIVE_REFERENCE_RECEIPT.json').read_text())
        if rmeta['scope']!='train' or rmeta['manifest_sha256']!=OWNER14_SHA:
            raise ValueError('invalid native reference scope/manifest')
        exact={z['material_id']:z for z in rmeta['cases'] if z['guard_upper_deg']==130}
        inds={r['material_id']:i for i,r in enumerate(train_cache.rows['train'])}
        joined=json.loads(manifest.read_text())['parents']
        rows=train_cache.get('train',[inds[r['material_id']] for r in joined])
        native=[]
        for r,j in zip(rows,joined,strict=True):
            ref=exact[r.material_id]
            if r.parent_id!=j['parent_id'] or ref['parent_record_sha256']!=j['record_sha256']:
                raise ValueError('native fixture does not match its Train parent')
            file=refdir/ref['reference']
            if sha(file)!=ref['reference_sha256']:raise ValueError('native fixture integrity failure')
            with np.load(file,allow_pickle=False) as f:native.append(f['ycalc'])
        native_gpu=standardize_0_100(torch.as_tensor(np.stack(native),device=device)).unsqueeze(0)
        nominal,labels=panel._panel(rows,[(0,'nominal')],0,0,seed=20261106)
        pn=model.probabilities(native_gpu).cpu().numpy()
        pg=model.probabilities(nominal).cpu().numpy()
        with np.load(vv,allow_pickle=False) as arr:
            y,p=arr['labels'],arr['probabilities']
        # Caller supplies remaining raw window wall clock (before scoring reserve).
        if not math.isfinite(remaining_window_seconds) or remaining_window_seconds<3600:
            raise ValueError('remaining windows cannot reserve final scoring hour')
        receipt=epoch15_gate(run_id=rid,checkpoint_sha256=fixed_sha,scope='train_and_synthetic_validation_only',epoch=15,
             train_finite=train_finite,lambda_probes=lambda_probes,epoch10_f1=a['mean_macro_f1'],epoch15_f1=b['mean_macro_f1'],
             val_y=y,val_p=p,train_reference_y=labels.cpu().numpy(),train_reference_native=pn,train_reference_gpu=pg,
             train_parent_rate=train_parent_rate,val_profile_rate=val_profile_rate,used_gpu_seconds=used_gpu_seconds,
             remaining_window_seconds=remaining_window_seconds-3600.)
        receipt['owner14_manifest_sha256']=OWNER14_SHA
        native_report=home/'epoch15_native_train_comparison.npz'
        with native_report.with_suffix('.partial').open('wb') as f:
            np.savez_compressed(f,native=pn,gpu=pg,true=labels.cpu().numpy(),material_ids=np.asarray([r.material_id for r in rows]))
            f.flush();os.fsync(f.fileno())
        os.replace(native_report.with_suffix('.partial'),native_report)
        receipt['comparison_sha256']=sha(native_report)
        if receipt['status']=='HALT':
            put(halt,receipt)
        put(summary,receipt)
        return receipt
    except Exception as e:
        return stop(f'gate_provenance_or_runtime_failure: {type(e).__name__}: {e}')
