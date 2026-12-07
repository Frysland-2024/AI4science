"""One owner-approved Gen3 run, two bounded windows. Not a Stage0 starter."""
from __future__ import annotations
from datetime import date,datetime, timedelta
from pathlib import Path
import argparse, json, os, subprocess, sys, time
from gen3_formal_driver import bind_run
from gen3_frozen_scoring import EXPECTED,fit_frozen_only,require_frozen_best
from gen3_time_gate import BEIJING,decide_clock,MAX_SCORE
from run_pilot1000 import P,put,sha

PY=Path(sys.executable)
MAMBA=P/'vendor/micromamba.exe'
CPU_ENV=Path('E:/g3e')
GSAS_ROOT=Path('E:/g3r')
LOCAL=P.parent
HOME=LOCAL.parent
SEALED_SOURCE=HOME/'structure_library/merged_154975_parent_split_20261103/test_structures.jsonl.gz'
OWNER_AUTH_IDS=['Sentinel_5683a4e5a83881918bc26b6c37295132','Sentinel_d8a38715f6b0819182f5391632d8dade']

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def action_now(day,run):
    return decide_clock(datetime.now(BEIJING),day,0.,0.,model_frozen=(run/'FROZEN_BEST.json').exists(),
      owner_stop=(P/'STOP_BY_OWNER').exists() or (run/'HALT_ADAPTIVE_JS').exists() or (run/'HALT_FINAL_SCORING').exists())

def safe_read(path):
    return read(path) if path.exists() else {}

def kill_own(p):
    if p.poll() is not None:return
    subprocess.run(['taskkill','/T','/F','/PID',str(p.pid)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                    check=False,timeout=10)
    if p.poll() is None:p.kill()

def lead_child(name,args,day,run,*,env=None,train=False):
    start=time.monotonic()
    status=action_now(day,run)
    if status.action!=('train' if train else 'score'):
        return {'started':False,'action':status.action}
    prefix=run/f'night{status.window}_{name}_{datetime.now(BEIJING).strftime("%Y%m%dT%H%M%S")}'
    out=prefix.with_suffix('.out'); err=prefix.with_suffix('.err')
    with out.open('wb') as o,err.open('wb') as e:
        p=subprocess.Popen([str(x) for x in args],stdout=o,stderr=e,env=env,
                           creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        why='completed'
        while p.poll() is None:
            now=datetime.now(BEIJING)
            current=action_now(day,run)
            if current.action in ('hard_stop','no_third_window') or (P/'STOP_BY_OWNER').exists() or (current.cutoff is None and now.hour>=12):
                # Train driver enters save at 11:58 by itself. An explicit owner stop
                # or noon is enforced here over descendants of this saved child PID only.
                why=current.action if not (P/'STOP_BY_OWNER').exists() else 'owner_hard_stop'
                kill_own(p)
                break
            time.sleep(.4)
        rc=p.wait(timeout=15)
    info=dict(started=True,stage=name,pid=p.pid,window=status.window,exit_code=rc,why=why,
       wall_s=time.monotonic()-start,log=out.name,error=err.name)
    put(prefix.with_suffix('.json'),info)
    return info

def results_summary(run):
    dry={}
    for domain in EXPECTED:
        p=run/domain/'SCORE_COMPLETE.json'
        if not p.exists():return False
        q=read(p)
        if q['domain']!=domain or q['status']!='complete':raise ValueError('invalid final score row')
        dry[domain]=q
    row=read(run/'FROZEN_BEST.json')
    if any(x['checkpoint_sha256']!=row['checkpoint_sha256'] for x in dry.values()):raise ValueError('mixed model versions')
    old={
      'synthetic_test':(76.10,None),'informed_rruff_473':(30.44,23.35),
      'informed_rruff_325':(28.92,24.35),'informed_opxrd_98':(17.35,9.69),
      'alphadiffract_rruff_734':(28.34,19.57),'rruff_1036':(26.93,None),'cnrs_461':(29.07,23.87)}
    txt=['# Gen3 三视图 Adaptive JS 最终汇总','',
         f'训练结束：第 {row["stop_epoch"]} 轮，{row["reason"]}；最佳模拟 Validation checkpoint 为第 {row["epoch"]} 轮。',
         f'模型：{run/row["checkpoint"]}',f'SHA-256：{row["checkpoint_sha256"]}','',
         '| 评价 | n | Gen3 Top-1 | Gen3 Top-2 | Gen3 Macro-F1 | V11 ERM85 Top-1 | V11 ERM85 Macro-F1 | 原始 / 校准 ECE |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x:'N/A' if x is None else f'{x:.2f}%'
    for name in EXPECTED:
        a=dry[name];b=a['pooled'] if name=='synthetic_test' else a
        acc,f1=old[name]
        txt.append(f'| {name} | {a["n"]} | {100*b["top1_acc"]:.2f}% | {100*b["top2_acc"]:.2f}% | {100*b["macro_f1"]:.2f}% | {fmt(acc)} | {fmt(f1)} | {100*b["ece_raw"]:.2f}% / {100*b["ece_calibrated"]:.2f}% |')
    txt.extend(['','合成 Test 行为按六种工况合并的结果，具体工况和等权 Macro-F1 见 JSON；V11 合成测试由旧模拟器生成，不是同卷比较。',
                '真实域各行按原队列，不改成员与标签；Gen3 使用自己的 3,500 点输入。RRUFF-325 是 RRUFF-473 子集，非独立验证。AlphaDiffract 的 734 行是作者发布名单，而非声称获得了作者的输入数组。',
                '温度只在冻结模型的模拟 Validation 上拟合。每晶系召回率、混淆矩阵、未观测支持及逐样本概率已单独保存。'])
    t=run/'最终汇总.md'; tmp=t.with_suffix('.tmp')
    tmp.write_text('\n'.join(txt)+'\n',encoding='utf-8');tmp.replace(t)
    put(run/'RUN_COMPLETE.json',dict(status='complete',run_id=run.name,checkpoint_sha256=row['checkpoint_sha256'],report=t.name,
          manifest={name:sha(run/name/'SCORE_COMPLETE.json') for name in EXPECTED},
          best_epoch=row['epoch'],stop_epoch=row['stop_epoch'],report_sha256=sha(t)))
    return True

def main(run,train_auth,stage0,cache):
    stage,auth,day=bind_run(run,train_auth,stage0,cache)
    st=action_now(day,run)
    if st.action not in ('train','score') or (run/'RUN_COMPLETE.json').exists():return
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join([str(HOME/'xrd_robustness/src'),
        str(LOCAL/'informedxrd_primary_20261207/official/deps'),str(P)])
    if st.action=='train':
        r=lead_child('train',[PY,'-B','-u',P/'gen3_formal_driver.py','--run-dir',run,'--auth',train_auth,
                        '--stage0',stage0,'--cache',cache],day,run,env=env,train=True)
        if r.get('exit_code')!=0 or action_now(day,run).action!='score':return
    best,_,_,_=require_frozen_best(run,run.name)
    fit_frozen_only(run,run.name)
    score_auth=run/'SCORING_AUTH.json'
    scope=dict(scope='gen3_final_scoring_after_freeze',run_id=run.name,checkpoint_sha256=best['checkpoint_sha256'],
               plan_commit='fe03fd0',gpu_budget_seconds=MAX_SCORE,domains=list(EXPECTED),owner_message_ids=OWNER_AUTH_IDS)
    if score_auth.exists() and read(score_auth)!=scope:raise ValueError('conflicting existing scoring authorization')
    if not score_auth.exists():put(score_auth,scope)
    if not (run/'synthetic_test/cpu_native_cache/TEST_CPU_COMPLETE.json').exists():
        oracle_env=env.copy()
        oracle_env.update(MAMBA_ROOT_PREFIX='E:/g3m',GSAS_II_PATH=str(GSAS_ROOT),
           PYTHONPATH=str(GSAS_ROOT),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        r=lead_child('test_cpu_cache',[MAMBA,'run','-p',CPU_ENV,'python','-B','-u',P/'gen3_test_reflection_cache.py',
                 '--run',run,'--approval',score_auth,'--shard',SEALED_SOURCE],day,run,env=oracle_env)
        if r.get('exit_code')!=0 or action_now(day,run).action!='score':return
    common=['--run',run,'--scoring-auth',score_auth,'--training-auth',train_auth]
    if not (run/'synthetic_test/SCORE_COMPLETE.json').exists():
        r=lead_child('synthetic_test',[PY,'-B','-u',P/'gen3_synthetic_scorer.py',*common],day,run,env=env)
        if r.get('exit_code')!=0 or action_now(day,run).action!='score':return
    if not results_summary(run):
        r=lead_child('frozen_real',[PY,'-B','-u',P/'gen3_real_scorer.py',*common],day,run,env=env)
        if r.get('exit_code')==0:results_summary(run)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ('run','auth','stage0','cache'):a.add_argument('--'+k,type=Path,required=True)
    q=a.parse_args();main(q.run,q.auth,q.stage0,q.cache)
