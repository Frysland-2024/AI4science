"""Fail-closed formal training driver for the isolated Gen3 run.

This module has no automatic launch hook. A verified Stage 0 production receipt
and two prebound windows are prerequisites. It never opens Test or real domains.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,re,time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date,datetime,timedelta
from pathlib import Path
import numpy as np
import torch
from gen3_time_gate import BEIJING,decide_clock,MAX_TRAIN,MAX_SCORE
from gen3_a0_step import A0Step,ParentOrder,STEPS_PER_EPOCH,STEPS
from gen3_panel_candidate import Panel,CachedRows
from gen3_validation import ValidationJournal,run_epoch15_verified
from run_pilot1000 import P,sha,put
from gen3_resume_release import verify as engineering_resume_release, SHA_LAST, E15_STEP

GATE_TAG='ai4science.gen3.stage0.v1'
SOURCE_PLAN='fe03fd0'
PRODUCTION_CACHE_COUNTS=dict(train=108478,validation=23245)
REQUIRED_GATES=('native_physics','owner14_nominal_and_three_views','packed_cache',
                'cuda_resume','full_synthetic_validation','physical_limits_and_thermal','budget_two_windows')
HEX=re.compile(r'^[0-9a-f]{64}$')

# One allowlist shared by engineering measurements and the formal bind.
LAUNCH_SOURCES=frozenset((
'gen3_stage0_accept.py','gen3_formal_driver.py','gen3_validation.py','gen3_panel_candidate.py',
'gen3_cu_candidate_profiles.py','gen3_a0_step.py','gen3_time_gate.py','health_reports.py','adaptive_js.py',
'alpha_dynamic_noise.py','gen3_keyed_noise.py','batch_cw_geometry.py','cuda_batched.py','fcj_cuda.cu',
'fcj_nvrtc.py','fcj_torch.py','pack_gen3_reflection_store.py','run_pilot1000.py','verify_reflection_only.py',
'gen3_night_supervisor.py','gen3_frozen_scoring.py','gen3_test_reflection_cache.py','gen3_synthetic_scorer.py','gen3_real_scorer.py','register_gen3_two_windows.ps1','gen3_resume_release.py','gen3_fixed_validation_cache.py','gen3_train_prefetch.py','gen3_graph_journal.py','gen3_val_graph_candidate.py'))

@contextmanager
def run_lock(directory):
    """Windows kernel lock releases on crash; mutex file is non-authoritative."""
    import msvcrt
    path=directory/'.gen3.exclusive.lock'
    f=path.open('a+b')
    try:
        f.seek(0,os.SEEK_END)
        if f.tell()==0:f.write(b'\0');f.flush()
        f.seek(0)
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e:raise RuntimeError('Gen3 run is already locked') from e
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
    finally:f.close()

def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def locked_stage0(stage0_path,cache_dir):
    root=Path(stage0_path)
    r=read_json(root)
    if (r.get('schema')!=GATE_TAG or r.get('status')!='PASS' or r.get('plan_commit')!=SOURCE_PLAN
        or not math.isfinite(r.get('engineering_gpu_s',math.inf)) or r.get('engineering_gpu_s',-1)<0
        or r.get('cache_counts')!=PRODUCTION_CACHE_COUNTS or r.get('engineering_gpu_s',1e20)>3600
        or not all(r.get('gates',{}).get(k) is True for k in REQUIRED_GATES)
        or not r.get('budget',{}).get('passed')
        or r.get('budget',{}).get('gpu_total_at_cap_s',1e20)>21*3600
        or r.get('cache_receipt_sha256')!=sha(cache_dir/'PACKED_RECEIPT.json')
        or r.get('scope')!='train_and_synthetic_validation_only'):
        raise ValueError('no valid Stage 0 acceptance; launch blocked')
    if not LAUNCH_SOURCES.issubset(r.get('source_hashes',{})):
        raise ValueError('reviewed production source list incomplete')
    for source,digest in r['source_hashes'].items():
        if Path(source).name!=source or not HEX.fullmatch(digest) or sha(P/source)!=digest:
            raise ValueError('Gen3 reviewed source hash changed')
    if Path(__file__).name not in r['source_hashes']:
        raise ValueError('production driver not reviewed by Stage 0')
    return r

def bind_run(run_dir,auth_path,stage0_path,cache_dir):
    stage=locked_stage0(stage0_path,cache_dir)
    auth=read_json(auth_path)
    first=date.fromisoformat(auth['first_window_beijing'])
    if auth['stage0_sha256']!=sha(stage0_path) and engineering_resume_release(run_dir,auth_path,stage0_path,stage) is None:
        raise ValueError('different Stage0 without a verified engineering-only release')
    if (auth['plan_commit']!=SOURCE_PLAN or run_dir.name!=auth['run_id'] or not re.fullmatch(r'gen3-[A-Za-z0-9_-]{6,50}',run_dir.name)
        or auth['training_seed']!=20261106
        or auth['max_train_gpu_seconds']!=MAX_TRAIN or auth['max_scoring_gpu_seconds']!=MAX_SCORE
        or auth['max_epochs']!=100 or auth.get('window_count')!=2
        or auth['second_window_beijing']!=(first+timedelta(days=1)).isoformat()
        or auth.get('scope')!='one_gen3_adaptive_js_no_legacy'):
        raise ValueError('invalid one-run schedule binding')
    if 'pause_first_window_at_epoch15' in auth:
        if (auth['pause_first_window_at_epoch15'] is not True
            or 'Sentinel_754826fa1e3c81919fee9f2156e72a11' not in auth.get('owner_message_ids',[])):
            raise ValueError('early first-window gate requires scoped owner authorization')
    return stage,auth,first

def clock_actual():
    return datetime.now(BEIJING)

def free_windows(first,now):
    out=0.
    for day in (first,first+timedelta(days=1)):
        begin=datetime.combine(day,datetime.min.time(),BEIJING)+timedelta(hours=1)
        end=begin+timedelta(hours=10,minutes=58)
        out+=max(0.,(end-max(begin,now)).total_seconds())
    return out

class Accounting:
    """Crash-safe conservative debit; on normal exit release unused reservation."""
    def __init__(self,run_dir,window):
        self.file=run_dir/'GPU_TRAIN_TIME.json'
        self.ts=time.monotonic()
        self.window=window
        initial=read_json(self.file) if self.file.exists() else dict(accumulated_s=0.,reserved_s=0.)
        self.prev=float(initial['accumulated_s'])+float(initial['reserved_s'])
        if self.prev<0 or not math.isfinite(self.prev):raise ValueError('invalid prior GPU charge')
        self.last=0.
        self.tick(force=True)
    def used(self):
        return self.prev+max(0.,time.monotonic()-self.ts)
    def tick(self,force=False):
        now=time.monotonic()
        if force or now-self.last>10:
            used=self.used()
            put(self.file,dict(accumulated_s=used,reserved_s=15.,window=self.window))
            self.last=now
    def done(self):
        put(self.file,dict(accumulated_s=self.used(),reserved_s=0.,window=self.window))

def write_resume(model,last,rid,h,epoch_data,pending):
    model.save(last,rid,h,pending_val=pending,extra=epoch_data)

def record_once(path,obj):
    if path.exists():
        if read_json(path)!=obj:raise ValueError('conflicting scientific report on resume')
    else:put(path,obj)

def train(run_dir,auth_path,stage0_path,cache_dir):
    if (P/'STOP_BY_OWNER').exists():raise SystemExit('owner stopped Gen3')
    stage,auth,first=bind_run(run_dir,auth_path,stage0_path,cache_dir)
    if not run_dir.is_dir():raise FileNotFoundError('run directory not prebound')
    run_id=run_dir.name
    release=engineering_resume_release(run_dir,auth_path,stage0_path,stage) if auth['stage0_sha256']!=sha(stage0_path) else None
    h=sha(auth_path)
    with run_lock(run_dir):
        if (run_dir/'HALT_ADAPTIVE_JS').exists() or (run_dir/'FROZEN_BEST.json').exists():return
        log=run_dir/'GPU_TRAIN_TIME.json'
        prior=read_json(log) if log.exists() else dict(accumulated_s=0.,reserved_s=0.)
        prev=prior['accumulated_s']+prior['reserved_s']
        window=decide_clock(clock_actual(),first,prev,0.,model_frozen=False,owner_stop=(P/'STOP_BY_OWNER').exists())
        if window.action!='train':return
        meter=Accounting(run_dir,window.window)
        def active():
            meter.tick()
            return (not (run_dir/'HALT_ADAPTIVE_JS').exists() and not (P/'STOP_BY_OWNER').exists()
                and decide_clock(clock_actual(),first,meter.used()+10,0.,model_frozen=False).action=='train')
        last=run_dir/'last.pt'
        def durable(reason,last_model,next_step):
            rec=dict(status='HALT',run_id=run_id,next_step=next_step,reason=str(reason),
                latest_resume_checkpoint=last_model.name if last_model.exists() else None)
            put(run_dir/'HALT_ADAPTIVE_JS',rec)
            if not (run_dir/'晨起汇报.md').exists():
                (run_dir/'晨起汇报.md').write_text(
                    f'# Gen3 运行暂停\n\n同一 run-ID：{run_id}\n\n中断原因：{reason}\n\n可恢复检查点：{rec["latest_resume_checkpoint"]}\n',
                    encoding='utf-8')
        prefetched=None
        try:
            # Read only pinned Train/Validation metadata.
            inv=read_json(P/'receipts/PARENT_INVENTORY.json')['sources']
            cache=CachedRows(cache_dir,production=True,verified_inventory=inv)
            if not cache.prepare(active):return
            fixed_views=nominal_views=None
            if release and release.get('fixed_validation_dir'):
                from gen3_fixed_validation_cache import FixedValidationViews,TrainNominalViews
                fixed_views=FixedValidationViews(run_dir/release['fixed_validation_dir'],sha(cache_dir/'PACKED_RECEIPT.json'),release['fixed_validation_sha256'])
                nominal_views=TrainNominalViews(run_dir/release['fixed_nominal_dir'],cache,sha(cache_dir/'PACKED_RECEIPT.json'),release['fixed_nominal_sha256'])
            model=A0Step('cuda:0')
            panel=Panel()
            ValExecutor=ValidationJournal
            if release and nominal_views is not None:
                from gen3_train_prefetch import PreparedPanel,TrajectoryPrefetch
                from gen3_graph_journal import GraphJournal
                panel=PreparedPanel()
                prefetched=TrajectoryPrefetch(cache,nominal_views)
                ValExecutor=GraphJournal
            sampler=ParentOrder()
            rec=dict(epochs={},current=[],seconds=0.,val_seconds=0.,val_n=0)
            if not active():return
            pending=False
            if last.exists():
                pending,rec=model.restore(last,run_id,h)
                if release and window.window==2 and pending and model.weight.next_step==E15_STEP:
                    if sha(last)!=SHA_LAST:raise ValueError('official e15 resume state changed')
                    vv=read_json(run_dir/'validation_015/VAL_COMPLETE.json')
                    g=read_json(run_dir/'EPOCH15_HEALTH_GATE.json')
                    if (vv['scope']!='synthetic_validation' or vv['epoch']!=15 or vv['run_id']!=run_id
                      or vv['checkpoint_sha256']!=g['checkpoint_sha256']
                      or vv['mean_macro_f1']!=g['epoch15_macro_f1']
                      or sha(run_dir/'validation_015/fixed_validation.npz')!=vv['predictions_sha256']
                      or rec['val_n']!=3*6*23245):
                        raise ValueError('cannot finalize original epoch 15 validation')
                    model.early=model.early.update(15,vv['mean_macro_f1'])
                    pending=False
                    record_once(run_dir/'RESUMED_FROM_OWNER_EPOCH15.json',dict(
                           completed_steps=E15_STEP,prior_checkpoint_sha256=SHA_LAST,run_id=run_id))
                    write_resume(model,last,run_id,h,rec,False)
            else:
                record_once(run_dir/'INITIALIZATION.json',dict(model_sha256=model.init_hash,seed=20261106,
                           checkpoint_schema='gen3-only',optimizer='AdamW inherited defaults; fixed source cosine',
                           probe_parameter_names=[list((k,list(s))) for k,s in model.probe_names]))
                write_resume(model,last,run_id,h,rec,False)
            hold_at_e15=auth.get('pause_first_window_at_epoch15',False) and window.window==1
            while not model.early.done:
                i=model.weight.next_step
                if hold_at_e15 and i>=15*STEPS_PER_EPOCH and not pending:
                    if i!=15*STEPS_PER_EPOCH or model.early.last_epoch!=15:
                        raise ValueError('first-window epoch-15 invariant broken')
                    gate=read_json(run_dir/'EPOCH15_HEALTH_GATE.json')
                    if gate.get('status')!='CONTINUE':
                        raise ValueError('cannot pause as healthy without the epoch-15 receipt')
                    if not (run_dir/'PAUSED_AT_EPOCH15_FOR_OWNER_SCHEDULE.json').exists():
                        record_once(run_dir/'PAUSED_AT_EPOCH15_FOR_OWNER_SCHEDULE.json',dict(
                            status='paused_after_healthy_epoch15',epoch=15,run_id=run_id,
                            next_window_beijing=(first+timedelta(days=1)).isoformat(),
                            checkpoint=last.name,checkpoint_sha256=sha(last)))
                    return
                if not active():
                    write_resume(model,last,run_id,h,rec,pending)
                    if meter.used()+10>=MAX_TRAIN or window.window==2:
                        durable('approved train budget or second window ended without an eligible finished run',last,i)
                    return
                if pending:
                    ep=i//STEPS_PER_EPOCH
                    val=run_dir/f'validation_{ep:03d}'
                    snap=run_dir/f'epoch_{ep:03d}_prevalidation.pt'
                    if not snap.exists():write_resume(model,snap,run_id,h,rec,True)
                    v=ValExecutor(val,run_id,cache,sha(snap),ep,fixed_views=fixed_views)
                    t=time.monotonic()
                    result=v.run(model,panel,active,mini=64)
                    dt=time.monotonic()-t
                    if result is None:
                        write_resume(model,last,run_id,h,rec,True)
                        if meter.used()+10>=MAX_TRAIN or window.window==2:
                            durable('approved train time ended during incomplete Validation',last,i)
                        return
                    rec['val_seconds']+=max(dt,result['render_and_inference_s'])
                    rec['val_n']+=6*23245
                    # Store the exact five-epoch interval alongside this checkpoint and its Val.
                    ep_stats=[read_json(run_dir/rec['epochs'][str(e)]['telemetry_path']) for e in range(ep-4,ep+1)]
                    if any(sha(run_dir/rec['epochs'][str(e)]['telemetry_path'])!=rec['epochs'][str(e)]['sha256'] for e in range(ep-4,ep+1)):
                        raise ValueError('checkpoint telemetry integrity conflict')
                    interval_steps=[bb for e in ep_stats for bb in e['steps']]
                    nn=sum(z['parent_count'] for z in interval_steps)
                    ce_interval=sum(z['ce']*z['parent_count'] for z in interval_steps)/nn
                    js_interval=sum(z['js']*z['parent_count'] for z in interval_steps)/nn
                    coef=np.asarray([z['coefficient'] for z in interval_steps])
                    report=dict(epoch=ep,checkpoint_sha256=sha(snap),coefficient_last=float(coef[-1]),
                        coefficient_min=float(coef.min()),coefficient_median=float(np.median(coef)),
                        coefficient_max=float(coef.max()),near_zero_fraction=float(np.mean(coef<=1e-8)),
                        mean_ce=ce_interval,mean_js=js_interval,raw_js_ce=js_interval/max(ce_interval,1e-12),
                        weighted_js_ce=sum(z['coefficient']*z['js']*z['parent_count'] for z in interval_steps)/nn/max(ce_interval,1e-12),
                        profile_metrics=result['profile_metrics'],validation_aggregate=result['aggregate'])
                    record_once(val/'VALIDATION_HEALTH.json',report)
                    if ep==15:
                        train_n=sum(z['parent_count'] for z in rec['epochs'].values())
                        lamb={int(k):value for e,z in rec['epochs'].items() if 11<=int(e)<=15 for k,value in z['probes'].items()}
                        g=run_epoch15_verified(run_dir=run_dir,checkpoint=snap,contract_hash=h,model=model,panel=panel,train_cache=cache,
                             epoch10_report=run_dir/'validation_010/VAL_COMPLETE.json',epoch15_report=val/'VAL_COMPLETE.json',
                             lambda_probes=lamb,train_finite=True,used_gpu_seconds=meter.used(),
                             train_parent_rate=train_n/rec['seconds'],val_profile_rate=rec['val_n']/rec['val_seconds'],
                             remaining_window_seconds=(11*3600-120 if hold_at_e15 else free_windows(first,clock_actual())))
                        if g['status']!='CONTINUE':
                            write_resume(model,last,run_id,h,rec,True)
                            durable(', '.join(g['failed']),last,i)
                            return
                    model.early=model.early.update(ep,result['mean_macro_f1'])
                    pending=False
                    # Eligible best refers to this immutable input checkpoint, not later weights.
                    if model.early.strict_epoch==ep:
                        put(run_dir/'BEST_ELIGIBLE.json',dict(epoch=ep,score=model.early.strict_best,
                            checkpoint=snap.name,checkpoint_sha256=sha(snap),validation=val.name))
                    write_resume(model,last,run_id,h,rec,False)
                    continue
                if i>=STEPS:raise RuntimeError('missing final complete Validation at 100')
                ids,epoch=sampler.get(i)
                t=time.monotonic()
                if prefetched is None:
                    rows=cache.get('train',ids)
                    views,y=(panel.train(rows,epoch,i) if nominal_views is None else nominal_views.make(panel,rows,epoch,i))
                else:
                    rows,pack,nominal=prefetched.feed(i,ids)
                    if (i+1)%STEPS_PER_EPOCH:prefetched.offer(i+1,sampler.get(i+1)[0])
                    views,y=panel.train_prepared(rows,pack,nominal,epoch,i)
                q=model.engineering_step(views,y,full_batch_required=True,prevalidated=prefetched is not None)
                rec['current'].append(q)
                rec['seconds']+=time.monotonic()-t
                if model.weight.next_step%STEPS_PER_EPOCH==0:
                    e=model.weight.next_step//STEPS_PER_EPOCH
                    batch=rec['current']
                    if len(batch)!=STEPS_PER_EPOCH:raise ValueError('incomplete exposure ledger')
                    # The full trace is durable per epoch; only current epoch lives in last.pt.
                    m=run_dir/f'telemetry_{e:03d}.json'
                    n=sum(z['parent_count'] for z in batch)
                    avg=lambda tag:sum(z[tag]*z['parent_count'] for z in batch)/n
                    ce,js=avg('ce'),avg('js')
                    ratio=sum(z['coefficient']*z['js']*z['parent_count'] for z in batch)/n/max(ce,1e-12)
                    co=[q['coefficient'] for q in batch]
                    tele=dict(epoch=e,steps=batch,mean_ce=ce,mean_js=js,raw_js_ce=js/max(ce,1e-12),
                               weighted_js_ce=ratio,actual_lambda_last=co[-1],actual_lambda_median=float(np.median(co)),
                               lambda_range=[min(co),max(co)],lambda_near_zero_fraction=float(np.mean(np.asarray(co)<1e-8)))
                    record_once(m,tele)
                    rec['epochs'][str(e)]=dict(telemetry_path=m.name,sha256=sha(m),parent_count=n,
                       probes={str(q['step']):q['coefficient'] for q in batch if q['probe'] is not None})
                    rec['current']=[]
                    pending=e%5==0
                    write_resume(model,last,run_id,h,rec,pending)
            best=read_json(run_dir/'BEST_ELIGIBLE.json')
            if sha(run_dir/best['checkpoint'])!=best['checkpoint_sha256']:
                raise ValueError('eligible-best checkpoint corrupt or changed')
            put(run_dir/'FROZEN_BEST.json',dict(**best,run_id=run_id,stop_epoch=model.early.last_epoch,
                  reason=('early_stop' if model.early.no_improve>=4 else 'max_epochs'),scope='synthetic_validation_only'))
        except Exception as e:
            # Do not serialize potentially half-mutated in-memory optimizer state on error.
            # The last atomically committed checkpoint remains available for audit/recovery.
            durable(f'{type(e).__name__}: {e}',last,None)
            raise
        finally:
            if prefetched is not None:prefetched.close()
            meter.done()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('run-dir','auth','stage0','cache'):p.add_argument('--'+name,type=Path,required=True)
    x=p.parse_args()
    train(x.run_dir,x.auth,x.stage0,x.cache)
