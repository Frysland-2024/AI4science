"""Guard and boundary regression for candidate runner integration."""
from pathlib import Path
from types import SimpleNamespace
import copy,sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
import torch
from native_runner_adapter import NativeRunnerPool,require_engineering_only
from v11_prefetch import enqueue_train_lookahead
import one_click_v11 as r

def test_queue_preserves_original_sampling_and_drain():
    class Pipeline:
        def render(self,rows,epoch,step):
            return (tuple(x.material_id for x in rows),epoch,step)
    records=[SimpleNamespace(material_id=str(i)) for i in range(30)]
    rng=np.random.default_rng(807)
    states={};perms={};nxt=0;history=[]
    pool=NativeRunnerPool(Pipeline())
    try:
        for step in range(4):
            nxt=enqueue_train_lookahead(pool,rng,records,batch_size=16,
                start_step=step,next_submit=nxt,max_steps=4,committed_states=states,
                sampling_mode="epoch_shuffle",sampling_seed=807,permutation_cache=perms)
            history.append(pool.get(step))
            states.pop(step)
            pool.resume()
            if step==1:
                pool.suspend()
                assert all(item[1] is None for item in pool.pending.values())
            if step==2:pool.resume()
        assert [len(x[0]) for x in history]==[16,14,16,14]
        assert [x[2] for x in history]==list(range(4))
        assert set(history[0][0]+history[1][0])==set(str(i) for i in range(30))
        assert set(history[2][0]+history[3][0])==set(str(i) for i in range(30))
    finally:pool.close()

def test_native_gate_fail_closed():
    args=SimpleNamespace(train_backend="gpu-native",mode="run",batch_size=16,microbatch_size=16)
    with pytest.raises(RuntimeError,match="LOCKED"):require_engineering_only(args)
    with pytest.raises(RuntimeError,match="LOCKED"):r.run_pipeline(args)
    native={"native_train_backend":{"backend":"candidate"}}
    with pytest.raises(RuntimeError,match="LOCKED"):r.verify_target_stage0_receipt(None,native)
    with pytest.raises(RuntimeError,match="compatibility review"):r.make_r_reference_gate_from_frozen_reports(native)
    args.mode="smoke"
    with pytest.raises(RuntimeError,match="bounded"):require_engineering_only(args,trial_name="formal",max_steps=10)
    with pytest.raises(RuntimeError,match="bounded"):require_engineering_only(args,trial_name="gpu_micro_smoke",max_steps=257)
    require_engineering_only(args,trial_name="gpu_micro_smoke",max_steps=16)
    args.batch_size=32
    with pytest.raises(ValueError,match="batch16"):require_engineering_only(args)

def test_native_trial_pending_validation_resume(tmp_path,monkeypatch):
    """Actual original trial loop with CPU synthetic fixtures; no formal metrics."""
    import native_runner_adapter as a
    class TorchCPU:
        def __getattr__(self,key):
            if key=="device":return lambda *args,**kwargs:torch.device("cpu")
            if key=="cuda":return SimpleNamespace(is_available=lambda:True,
                     manual_seed_all=lambda seed:None,is_bf16_supported=lambda:True)
            return getattr(torch,key)
    class Tiny(torch.nn.Module):
        parameter_count=6000000
        def __init__(self,cfg):
            super().__init__();self.w=torch.nn.Parameter(torch.tensor([0.]))
    class Pipe:
        def render(self,rows,epoch,step):
            n=len(rows)
            return np.ones((n,3),np.float32),np.ones((n,3),np.float32),np.zeros(n,np.int64)
    class Budget:
        reached=False
        def check(self,stage):return self.reached
        def request_stop(self,stage):pass
    b=Budget();updates=[];evaluations=[];pools=[]
    def make_pool(*args,**kwargs):
        pool=NativeRunnerPool(Pipe());pools.append(pool);return pool
    class Adapter:
        def __init__(self,model,opt,pool,**kwargs):
            self.model=model;self.pool=pool
        def step(self,*args):
            self.pool.resume()
            with torch.no_grad():self.model.w.add_(1)
            updates.append(1);return 1.,.5,.5,1.
    def validate(*args,**kwargs):
        assert pools[-1].paused
        assert all(x[1] is None for x in pools[-1].pending.values())
        evaluations.append(1)
        if len(evaluations)==1:
            b.reached=True
            kwargs["budget_check"]()
        return {p:{"macro_f1":.5} for p in r.VALIDATION_OOD_PROFILES}
    monkeypatch.setattr(a,"make_native_pool",make_pool)
    monkeypatch.setattr(a,"NativePairedRunner",Adapter)
    monkeypatch.setattr(r,"validate",validate)
    monkeypatch.setattr(r,"factory",lambda *args:None)
    monkeypatch.setattr(r,"contract",lambda args:{"native_train_backend":{"fixture":True}})
    args=SimpleNamespace(train_backend="gpu-native",mode="smoke",native_train_pack=tmp_path,
        batch_size=16,microbatch_size=16,sampling_mode="epoch_shuffle",eval_every=50,
        prefetch_workers=12,prefetch_batches=4,native_threads=1,worker_peak_cache=64,
        validation_bf16=False,_cloud_budget=b)
    libs=(np,TorchCPU(),torch.nn.functional,None,None,None,None,Tiny,lambda **kw:kw,None,None)
    records=[SimpleNamespace(material_id=str(i),label=0,split="train") for i in range(16)]
    params={"lambda_js":4.,"middle_stride":4,"kernel_size":9}
    call=lambda:r.trial_run("gpu_micro_smoke",params,123,50,tmp_path,records,records,{}, {},libs,args)
    with pytest.raises(r.V11BudgetPause):call()
    checkpoint=tmp_path/"trials/gpu_micro_smoke/last.pt"
    saved=torch.load(checkpoint,weights_only=False)
    assert saved["step"]==50 and saved["pending_validation"]["step"]==50
    assert len(updates)==50 and len(evaluations)==1 and pools[-1].closed
    b.reached=False
    result=call()
    assert result["completed_steps"]==50 and len(updates)==50 and len(evaluations)==2
    saved=torch.load(checkpoint,weights_only=False)
    assert saved["pending_validation"] is None and saved["history"][0]["step"]==50
    assert pools[-1].closed

def test_gen2_engineering_gate():
    args=SimpleNamespace(train_backend="gpu-native-gen2",mode="stage0",batch_size=16,microbatch_size=16,sampling_mode="epoch_shuffle")
    require_engineering_only(args,trial_name="gpu_micro_smoke",max_steps=6780)
    for mode in ("run","final","hpo","plan","smoke"):
        args.mode=mode
        with pytest.raises(RuntimeError,match="LOCKED"):
            require_engineering_only(args,trial_name="gpu_micro_smoke",max_steps=1)
        with pytest.raises(RuntimeError,match="LOCKED"):
            r.run_pipeline(args)
    args.mode="stage0"
    for n in (0,6781,None):
        with pytest.raises(RuntimeError,match="bounded"):
            require_engineering_only(args,trial_name="gpu_micro_smoke",max_steps=n)
    for key,value in (("batch_size",32),("microbatch_size",8),("sampling_mode","random")):
        old=getattr(args,key);setattr(args,key,value)
        with pytest.raises(RuntimeError,match="batch16"):
            require_engineering_only(args,trial_name="gpu_micro_smoke",max_steps=1)
        setattr(args,key,old)
    with pytest.raises(RuntimeError,match="LOCKED"):
        r.run_pipeline(args)
    with pytest.raises(RuntimeError,match="isolated"):
        r.trial_run("gpu_micro_smoke",{},1,1,r.ROOT/"server_runs",[],[],{}, {}, (None,)*11,args)
