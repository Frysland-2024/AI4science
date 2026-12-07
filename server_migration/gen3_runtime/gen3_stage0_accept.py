"""Bounded Stage 0 on the sealed Train+Validation cache. Cannot launch formal training."""
from __future__ import annotations
from pathlib import Path
import argparse,contextlib,hashlib,json,math,os,shutil,subprocess,time
from datetime import datetime
import numpy as np
import torch
from gen3_formal_driver import locked_stage0,GATE_TAG,REQUIRED_GATES
from gen3_panel_candidate import Panel,CachedRows
from gen3_a0_step import A0Step,ParentOrder,state_hash,STEPS_PER_EPOCH
from gen3_time_gate import budget_proof,ENGINEERING_GPU_CAP,BEIJING
from gen3_validation import ValidationJournal
from adaptive_js import WARMUP_STEPS,WeightState
from run_pilot1000 import P,sha,put,ensure
from verify_reflection_only import OWNER14_SHA
from alpha_dynamic_noise import standardize_0_100

PRODUCTION_FILES=(
'gen3_stage0_accept.py','gen3_formal_driver.py','gen3_validation.py','gen3_panel_candidate.py',
'gen3_cu_candidate_profiles.py','gen3_a0_step.py','gen3_time_gate.py','health_reports.py','adaptive_js.py',
'alpha_dynamic_noise.py','gen3_keyed_noise.py','batch_cw_geometry.py','cuda_batched.py','fcj_cuda.cu',
'fcj_nvrtc.py','fcj_torch.py','pack_gen3_reflection_store.py','run_pilot1000.py','verify_reflection_only.py',
'gen3_night_supervisor.py','gen3_frozen_scoring.py','gen3_test_reflection_cache.py','gen3_synthetic_scorer.py','gen3_real_scorer.py')

def get_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def verify_cpu_receipts():
    rec=P/'receipts'
    p=rec/'FCJ_CUDA_FUSED_FIXED_PARITY.json'
    q=rec/'PXC_DYNAMIC_GEOMETRY_ARCHIVE_PARITY.json'
    for f in (p,q):
        if not f.is_file():raise FileNotFoundError(f)
    ctrl=get_json(rec/'CU_CONTROLLED_CUDA_EQUIVALENCE.json')
    aligned=get_json(P/'stage0_train14_native/CANDIDATE_CUDA_REPORT.json')
    stress=get_json(rec/'PILOT1000_THREE_VIEW_STRESS.json')
    densely=get_json(P/'dense_native_train/DENSE_GUARD_RECEIPT.json')
    if (len(ctrl['cases'])!=63 or any(c['native_relative_l1']>.01 or c['cosine']<.999 or c['delta_peak_deg']>.01 for c in ctrl['cases'])
      or aligned['manifest_sha256']!=OWNER14_SHA or len(aligned['cases'])!=14 or aligned['peak_max_abs_delta_deg']>.01
      or aligned['worst_native_gpu_relative_l1']>.01 or aligned['worst_baseline_max_abs']>1.e-12
      or not aligned['all_nominal_grid_and_normalization'] or aligned['width_median_abs_delta_deg']>.01
      or stress['attempted_spectra']!=9000 or stress['failed_batches']!=0
      or len(densely['relative_guard_error'])!=7 or densely['worst_relative_l1']>.01):
        raise ValueError('native physics/geometry or guard/width checks failed; no training')
    return {str(z.relative_to(P)):sha(z) for z in (p,q,rec/'CU_CONTROLLED_CUDA_EQUIVALENCE.json',
            P/'stage0_train14_native/CANDIDATE_CUDA_REPORT.json',P/'dense_native_train/DENSE_GUARD_RECEIPT.json',
            rec/'PILOT1000_THREE_VIEW_STRESS.json')}
def thermal_info():
    q=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,memory.total,pstate',
                      '--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5,check=True,text=True)
    temp,used,total,state=map(str.strip,q.stdout.strip().split(','))
    values=tuple(float(v) for v in (temp,used,total))
    if (not all(math.isfinite(v) for v in values) or not 0 <= values[0] <= 110
      or not 0 <= values[1] <= values[2] or values[2] <= 0):
        raise ValueError('invalid nvidia-smi thermal or memory telemetry')
    return dict(temp_c=values[0],used_mib=values[1],total_mib=values[2],pstate=state)

def stage0(cache_dir,scratch,metadata,ledger):
    if scratch.exists():raise FileExistsError('choose new Stage0 scratch; never overwrite acceptance attempts')
    scratch.mkdir(parents=True)
    # Scope gates run before touching the GPU; failed source/caches leave no fake acceptance.
    first_evidence=verify_cpu_receipts()
    cache=CachedRows(cache_dir,production=True,verified_inventory=get_json(P/'receipts/PARENT_INVENTORY.json')['sources'])
    if ledger.exists():
        prior=float(get_json(ledger)['gpu_wall_seconds_total'])
    else:prior=0.
    if not math.isfinite(prior) or not 0<=prior<ENGINEERING_GPU_CAP:
        raise RuntimeError('engineering GPU budget unavailable')
    started=time.monotonic(); gpu_debit=0.
    samples=[]
    gates={k:False for k in REQUIRED_GATES}
    gates.update(native_physics=True,packed_cache=True)
    stage=dict(schema=GATE_TAG,status='NOT_PASS',scope='train_and_synthetic_validation_only',plan_commit='fe03fd0',
      cache_counts=cache.receipt['counts'],cache_receipt_sha256=sha(cache_dir/'PACKED_RECEIPT.json'),
      independent_test_or_real_data_read=False,torch_version=str(torch.__version__),torch_cuda=torch.version.cuda,gates=gates,measured_from=datetime.now(BEIJING).isoformat(),
      source_hashes={f:sha(P/f) for f in PRODUCTION_FILES},physics_evidence=first_evidence,protocol_md_sha256=sha(P/'CU_GEN3_CANDIDATE_PROTOCOL.md'),previous_engineering_gpu_s=prior)
    def active():
        ensure()
        if time.monotonic()-started+prior>=ENGINEERING_GPU_CAP-20:return False
        if not samples or time.monotonic()-samples[-1]['since_start_s']-started>25.:
            s=thermal_info();s['since_start_s']=time.monotonic()-started;samples.append(s)
            if s['temp_c']>85 or s['used_mib']>.92*s['total_mib']:
                raise RuntimeError('insufficient GPU VRAM reserve or laptop GPU above 85 C')
        return True
    try:
        if not active():raise RuntimeError('engineering budget nearly exhausted')
        model=A0Step('cuda:0'); panel=Panel()
        mf=P/'receipts/HEALTH_GATE_14_TRAIN_PARENT_MANIFEST.json'
        if sha(mf)!=OWNER14_SHA:raise ValueError('owner Train-14 changed')
        expected=get_json(mf)['parents']
        ids={r['material_id']:i for i,r in enumerate(cache.rows['train'])}
        selected=cache.get('train',[ids[r['material_id']] for r in expected])
        v,lab=panel.train(selected,0,0)
        refdir=P/'stage0_train14_native'
        rmeta=get_json(refdir/'NATIVE_REFERENCE_RECEIPT.json')
        rs={a['material_id']:a for a in rmeta['cases'] if a['guard_upper_deg']==130}
        natives=[]
        for r0,m in zip(selected,expected,strict=True):
            u=rs[r0.material_id]
            f=refdir/u['reference']
            if r0.parent_id!=m['parent_id'] or m['record_sha256']!=u['parent_record_sha256'] or sha(f)!=u['reference_sha256']:
                raise ValueError('seed Train14 mismatch')
            with np.load(f,allow_pickle=False) as h:natives.append(h['ycalc'])
        cpu=standardize_0_100(torch.as_tensor(np.stack(natives))).numpy()
        gpu=v[0].cpu().numpy()
        l1=(np.abs(gpu-cpu).sum(1)/np.abs(cpu).sum(1))
        cos=(gpu*cpu).sum(1)/(np.linalg.norm(gpu,axis=1)*np.linalg.norm(cpu,axis=1))
        if (len(lab)!=14 or np.bincount(lab.cpu().numpy(),minlength=7).tolist()!=[2]*7 or np.any(l1>.01) or np.any(cos<.999)
            or torch.equal(v[1],v[2]) or not bool(torch.isfinite(v).all())):raise ValueError('combined candidate failed Train14 parity')
        stage['owner14']=dict(parent_manifest_sha256=OWNER14_SHA,max_relative_l1=float(l1.max()),worst_cos=float(cos.min()))
        fig=refdir/'gen3_stage0_sim_overlay_candidate.png'
        file_digest=get_json(refdir/'CANDIDATE_CUDA_REPORT.json')['figure_sha256']
        if sha(fig)!=file_digest:raise ValueError('Train14 overlay corruption')
        shutil.copyfile(fig,scratch/'gen3_stage0_sim_overlay.png')
        gates['owner14_nominal_and_three_views']=True
        model.engineering_step(v,lab)
        model.weight=WeightState(next_step=WARMUP_STEPS)
        # Probe/cursor replay using same GPU and exact saved model/optimizer state.
        clone=scratch/'engineering_resume.pt'
        tmp_hash='a'*64
        model.save(clone,'stage0-engineering',tmp_hash)
        y,labels=panel.train(selected,2,WARMUP_STEPS)
        a=model.engineering_step(y,labels); h=state_hash(model.model)
        model.restore(clone,'stage0-engineering',tmp_hash)
        y,labels=panel.train(selected,2,WARMUP_STEPS)
        b=model.engineering_step(y,labels)
        if a!=b or h!=state_hash(model.model):raise ValueError('CUDA resume changed trajectory')
        gates['cuda_resume']=True
        sampler=ParentOrder()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        passes=128
        # Production-sealed mmap + exact parent order/sampler and actual forward/backward.
        for _ in range(passes):
            if not active():raise RuntimeError('Stage0 budget ended during train measurement')
            t=time.monotonic()
            k=model.weight.next_step
            ids0,epoch=sampler.get(k)
            rows=cache.get('train',ids0)
            vv,yy=panel.train(rows,epoch,k)
            model.engineering_step(vv,yy,full_batch_required=True)
            torch.cuda.synchronize()
            times.append(time.monotonic()-t)
        r_train=passes*16/sum(times)
        # Worst-case density checked without updating this model or changing the train sample.
        dense=sorted(enumerate(cache.rows['train']),key=lambda q:q[1]['stop']-q[1]['begin'],reverse=True)[:16]
        dense_rows=cache.get('train',[i for i,_ in dense])
        vd,ld=panel.train(dense_rows,2,WARMUP_STEPS)
        if vd.shape!=(3,16,3500):raise ValueError('dense capacity missing views')
        torch.cuda.synchronize()
        snap=scratch/'engineering_validation_model.pt'
        model.save(snap,'stage0-engineering',tmp_hash)
        v=ValidationJournal(scratch/'engineering_full_validation','stage0-engineering',cache,sha(snap),5)
        val_started=time.monotonic()
        val=v.run(model,panel,active)
        if val is None:raise RuntimeError('engineering GPU time cap reached before full Validation')
        r_val=6*23245/(time.monotonic()-val_started)
        gates['full_synthetic_validation']=True
        for s in samples:
            if s['temp_c']>85 or s['used_mib']>.92*s['total_mib']:raise ValueError('unsafe Stage 0 thermal/VRAM')
        stage['thermal']=samples
        stage['peak_reserved_mib']=torch.cuda.max_memory_reserved()/1024**2
        gates['physical_limits_and_thermal']=True
        stage['train_parent_rate']=r_train
        stage['val_profile_rate']=r_val
        stage['budget']=budget_proof(r_train,r_val)
        gates['budget_two_windows']=bool(stage['budget']['passed'])
        if not gates['budget_two_windows']:raise RuntimeError('measured end-to-end Stage0 budget does not fit')
        if not all(gates[g] for g in REQUIRED_GATES):raise RuntimeError('required acceptance flags missing')
        stage['status']='PASS'
    except BaseException as e:
        stage['reason']=f'{type(e).__name__}: {e}'
        raise
    finally:
        gpu_debit=prior+time.monotonic()-started
        stage['engineering_gpu_s']=gpu_debit
        if gpu_debit>ENGINEERING_GPU_CAP:stage['status']='NOT_PASS'
        put(ledger,dict(gpu_wall_seconds_total=gpu_debit,last_attempt=scratch.name))
        stage['ended']=datetime.now(BEIJING).isoformat()
        put(scratch/'STAGE0_RECEIPT.json',stage)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('cache',type=Path)
    a.add_argument('scratch',type=Path)
    a.add_argument('--engineering-ledger',type=Path,required=True)
    q=a.parse_args()
    stage0(q.cache,q.scratch,None,q.engineering_ledger)
