"""Source-bound, isolated V11 V9-style recovery pilot; never enables formal/held-out modes."""
import argparse, datetime as dt, hashlib, inspect, json, math, os, subprocess, sys
from pathlib import Path
from contextlib import ExitStack

COMMIT="20a4d9789b0a49c2fa2abcad5ccb38423f3f3636"
SOURCE_SHA="cd239aa614a5eb80e30515b5ce87bf75b85aa2145e78fc625a12d5a45834bb51"
INIT="b526235deaca943f4ae7431ff7b9bf8b99631f2aedec453e4e2c4bee14c845f3"
PANEL="e6c1d1b8e86b972736f962e82d17e6ba69d042f200de23f818fa4bf61d671675"
STEPS=6780
UNIT=5*STEPS
LIMIT=20*STEPS
MODE="v9_recipe_recovery_20"
NAME="lambda25p73"
SEED=20261106
RECIPE=dict(learning_rate=1e-4,weight_decay=1e-4,scheduler="none",
            betas=[0.9,0.999],eps=1e-8,fused=True,amsgrad=False,gradient_clip=None)

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def digest(p):
    with Path(p).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def read(p): return json.loads(Path(p).read_bytes())

def patched(fn,edits,env):
    body=inspect.getsource(fn)
    for old,new in edits:
        require(body.count(old)==1,"Pinned source differs: "+old)
        body=body.replace(old,new,1)
    exec(compile(body,"<recovery:"+fn.__name__+">","exec"),env)
    return env[fn.__name__]

def idle():
    cmd = r"""$ErrorActionPreference='Stop'; $t=@(Get-ScheduledTask | Where-Object {$_.TaskName -in @('AI4science-V11-Paired380','AI4science-V11-SyntheticTest-After380','AI4science-V11-ERMOnly-20261208')}); $p=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {$_.CommandLine -match 'phase2380_campaign.py|phase2380_heldout.py|erm_only_runner.py|continuous_abc.py|priority_night.py|explore.py|day_a.py|eval_id.py'}); @{disabled=(@($t|Where-Object {$_.State -eq 'Disabled'}).Count -eq 3); other=$p.Count} | ConvertTo-Json -Compress"""
    result=json.loads(subprocess.check_output(["powershell","-NoProfile","-Command",cmd],text=True,timeout=20))
    require(result["disabled"] and result["other"]==0,"Existing V11 tasks/processes are not idle")

def setup(home):
    source=home/"_local/v11_paired380_release_delivery"
    require(source.is_dir(),"Missing pinned source")
    require(not os.environ.get("AI4SCIENCE_ROOT"),"Unexpected source override")
    sys.path.insert(0,str(source/"server_migration"))
    import phase2380_campaign as c
    import phase2380_runtime as rt
    import one_click_v11 as base
    require(c.require_clean_revision()==COMMIT and c.source_identity("gpu-native-gen2")==SOURCE_SHA,"Pinned source identity mismatch")
    require(rt.FROZEN_PANEL_CANONICAL==PANEL,"Validation panel mismatch")
    return c,rt,base

def build(base,rt,permit,plan,ref,torch):
    from graph_paired_step import CudaGraphPairedStep
    from native_runner_adapter import NativePairedRunner
    import train_microbatch as micro

    def norm_without_clipping(parameters):
        norms=[torch.linalg.vector_norm(p.grad.detach()) for p in parameters if p.grad is not None]
        require(bool(norms),"No gradients")
        return torch.linalg.vector_norm(torch.stack(norms))

    class NoClipGraph(CudaGraphPairedStep):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.metric_graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.metric_graph,stream=self.stream):
                self.norm=norm_without_clipping(self.model.parameters())
                self.metrics=torch.stack((self.loss.detach(),self.ce.detach(),self.js.detach(),self.norm))
        def __call__(self,first,second,labels):
            require(first.shape==self.first.shape and second.shape==self.second.shape and labels.shape==self.labels.shape and self.model.training,"Graph input identity mismatch")
            require(all(p.grad is g for p,g in self.grads),"Graph gradient storage invalidated")
            self.first.copy_(first); self.second.copy_(second); self.labels.copy_(labels)
            self.graph.replay(); self.metric_graph.replay()
            vals=self.metrics.cpu().tolist()
            require(all(math.isfinite(x) for x in vals),"Nonfinite objective/gradient norm")
            self.optimizer.step()
            return vals

    no_clip_eager=patched(micro.paired_optimizer_step,[
        ("grad_norm = torch.nn.utils.clip_grad_norm_(\n        model.parameters(), max_norm=10.0, error_if_nonfinite=True\n    )",
         "grad_norm = norm_without_clipping(model.parameters())\n    if not bool(torch.isfinite(grad_norm).item()):\n        raise RuntimeError('Nonfinite gradient norm')")],
        dict(vars(micro),norm_without_clipping=norm_without_clipping))
    class RecoveryNativeRunner(NativePairedRunner):
        def step(self,x,y,t):
            if len(t)!=16:
                self.pool.suspend(); self.graph=None
                try:
                    return no_clip_eager(self.model,self.optimizer,x,y,t,lambda_js=self.weight,
                        microbatch_size=16,loss_fn=self.loss_fn,torch=torch,F=self.F,amp=True)
                finally: self.pool.resume()
            if self.graph is None:
                self.pool.suspend()
                self.graph=NoClipGraph(self.model,self.optimizer,x,y,t,lambda_js=self.weight,
                    loss_fn=self.loss_fn,amp=True)
            self.pool.resume()
            return self.graph(x,y,t)

    def observed(path,h):
        original=ref/path.name
        if original.is_file():
            require(read(original)["sha256"]==h,"Stage B view/initialization mismatch: "+path.name)
        elif path.name=="paired_initialization.json": raise RuntimeError("Missing reference initialization")
        rt.record_pair_identity(path,h)
    def recovery_resolve(params,*,allow_matched_erm=False):
        return dict(base.resolve_v11_trial_params(params,allow_matched_erm=allow_matched_erm),**RECIPE)
    def recovery_contract(args):
        obj=base.contract(args)
        obj.update(fixed_optimizer=RECIPE, recovery_plan=plan,
                   final_steps=LIMIT,stopping_policy={"max_parent_epochs":20,"validation_every_parent_epochs":5,"early_stop":False},
                   selection="fixed six-profile simulated Validation; exploratory recovery only")
        return obj

    env=dict(vars(base),allow_recovery=permit,RecoveryNativeRunner=RecoveryNativeRunner,
             check_pair_observation=observed,resolve_v11_trial_params=recovery_resolve,contract=recovery_contract)
    patched(base.validate,[('"evaluation_parents":len(records)}',
        '"evaluation_parents":len(records),"per_class_f1":row["per_class_f1"],"confusion_matrix":row["confusion_matrix"],"predicted_class_counts":np.bincount(pred,minlength=7).tolist()}')],env)
    trial=patched(base.trial_run,[
        ("from native_runner_adapter import require_engineering_only,make_native_pool,NativePairedRunner\n        require_engineering_only(argv,trial_name=name,max_steps=max_steps)",
         "from native_runner_adapter import make_native_pool\n        allow_recovery(argv,name,params,seed,max_steps,study_dir,rung_stop_step)"),
        ('lite_final = trial_mode == "paired380_final"','lite_final = trial_mode == "v9_recipe_recovery_20"'),
        ('unit = 10 * ((len(train_records)+argv.batch_size-1)//argv.batch_size)','unit = 5 * ((len(train_records)+argv.batch_size-1)//argv.batch_size)'),
        ('horizons = (10 if lite_final else 5) * unit','horizons = 4 * unit'),
        ('tuple(range(unit,11*unit,unit)) if lite_final','tuple(range(unit,5*unit,unit)) if lite_final'),
        ('record_pair_identity(root/"paired_initialization.json",','check_pair_observation(root/"paired_initialization.json",'),
        ('record_pair_identity(root/f"paired_view_step_{step}.json",','check_pair_observation(root/f"paired_view_step_{step}.json",'),
        ('weight_decay=resolved["weight_decay"])','weight_decay=resolved["weight_decay"],betas=(0.9,0.999),eps=1e-8,fused=True,amsgrad=False)'),
        ('(10 if lite_hpo else 50)*steps_per_parent_epoch','5*steps_per_parent_epoch'),
        ('native_step=NativePairedRunner(', 'native_step=RecoveryNativeRunner('),
        ('fixed_lr_horizon=100*steps_per_parent_epoch\n                    group["lr"]=resolved["learning_rate"]*(\n                        .05+.95*.5*(1+math.cos(math.pi*step/fixed_lr_horizon))\n                    )',
         'require(group["lr"]==1e-4,"Constant LR drift")'),
        ('"last_parent_batch_count":int(targets.shape[0])}', '"last_parent_batch_count":int(targets.shape[0]),"grad_norm":float(norm)}'),
        ('"last_parent_batch_count":pending["last_parent_batch_count"],','"last_parent_batch_count":pending["last_parent_batch_count"],"grad_norm":pending["grad_norm"],'),
        ('write_json(root/"history.json",history)','write_json(root/"history.json",history)\n                atomically_save_torch(root/f"epoch{step//steps_per_parent_epoch}.pt",{"model":model.state_dict(),"step":step,"validation_ood_macro_f1":score,"contract":cfg},torch)'),
    ],dict(env,require=require))
    return trial,NoClipGraph,no_clip_eager,norm_without_clipping

def tests(torch,graph,eager,norm):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear=torch.nn.Linear(4,7)
        def forward(self,x):return {"logits":self.linear(x)}
    from torch.nn import functional as F
    def loss(a,b,t,w,torch,F):
        ce=(F.cross_entropy(a.float(),t)+F.cross_entropy(b.float(),t))/2
        js=((a.float()-b.float())**2).mean()
        return 100*(ce+w*js),ce,js
    for device,n in [("cpu",14),("cuda",16),("cuda",14)]:
        torch.manual_seed(91)
        m=Toy().to(device); other=Toy().to(device);other.load_state_dict(m.state_dict())
        x=torch.randn(n,4,device=device);y=torch.randn(n,4,device=device);labels=torch.arange(n,device=device)%7
        a=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4,fused=device=="cuda")
        b=torch.optim.AdamW(other.parameters(),lr=1e-4,weight_decay=1e-4,fused=device=="cuda")
        if device=="cuda" and n==16: result=graph(m,a,x,y,labels,lambda_js=25.73,loss_fn=loss,amp=True)(x,y,labels)
        else: result=eager(m,a,x,y,labels,lambda_js=25.73,microbatch_size=16,loss_fn=loss,torch=torch,F=F,amp=device=="cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=device=="cuda"):
            expected=loss(other(x)["logits"],other(y)["logits"],labels,25.73,torch,F)[0]
        expected.backward()
        raw=float(norm(other.parameters()).cpu())
        require(raw>10 and abs(result[-1]-raw)<=max(1e-3,raw*1e-5),"Unexpected clipped or different norm")
        for p,q in zip(m.parameters(),other.parameters()):
            require(torch.allclose(p.grad,q.grad,rtol=1e-5,atol=1e-5),"Gradient was altered")
        b.step()
        for p,q in zip(m.parameters(),other.parameters()):
            require(torch.allclose(p,q,rtol=1e-6,atol=1e-7),"Optimizer parity failed")
    print("NO_CLIP_CPU_CUDA_FULL_AND_SHORT_PARITY_PASS",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--home",required=True,type=Path)
    p.add_argument("--run",action="store_true")
    p.add_argument("--approval-sha")
    opt=p.parse_args();home=opt.home.resolve()
    here=home/"_local/v11_v9_recipe_recovery_20261207"
    study=here/"study";ref=home/"_local/v11_lambda_strength_20261207/study/trials/lambda25p73"
    c,rt,base=setup(home)
    import torch
    from hpo_lite_night_budget import OffPeakBudget,windows_ac,local_now
    import hpo_lite_night_budget as budget_module
    from cross_process_lock import process_lock
    plan={"schema":MODE,"source_commit":COMMIT,"source_sha256":SOURCE_SHA,"launcher_sha256":digest(__file__),
          "reference_init":INIT,"panel":PANEL,"weight":25.73,"seed":SEED,"max_steps":LIMIT,"eval_every":UNIT,
          "recipe":RECIPE,"backend":"gpu-native-gen2","batch":16,"microbatch":16,"sampler":"epoch_shuffle",
          "validation":"fixed six profiles; FP32; 23245 unique parents","heldout":"prohibited","only_this_batch":True}
    rt.publish(here/"contract.json",plan)
    require(read(ref/"paired_initialization.json")["sha256"]==INIT,"Stage B initialization mismatch")
    require(read(ref/"contract.json")["validation_panel_index_sha256"]==PANEL,"Stage B panel mismatch")
    receipt=here/"approval.json"
    if not opt.run:
        build(base,rt,None,plan,ref,torch)
        print("STATIC_PATCH_CHECK_PASS",rt.digest(here/"contract.json"),flush=True)
        return
    require(receipt.is_file() and digest(receipt)==opt.approval_sha,"Missing exact owner approval")
    approval=read(receipt)
    require(approval=={"schema":"v9-recovery-owner-approval-v1","contract_sha256":digest(here/"contract.json"),
       "scope":"lambda25.73 only; 20 epochs; no Test/RRUFF/CNRS; no further trials",
       "date":"2026-12-07","hours":3,"owner_request":"现在就开始吧，然后你负责在后台整理一下本地工作树并上传"},"Authorization scope mismatch")
    def bounds(w): return w.replace(hour=18,minute=0,second=0,microsecond=0),w.replace(hour=23,minute=0,second=0,microsecond=0)
    def permitted(w): return w.date()==dt.date(2026,12,7) and w.utcoffset()==dt.timedelta(hours=8) and bounds(w)[0]<=w<bounds(w)[1]-dt.timedelta(minutes=2)
    require(permitted(local_now()) and windows_ac(),"Outside authorized daytime AC window")
    require(c.target_identity()==read(rt.STUDY/"identity.json")["target"],"Target environment mismatch")
    with ExitStack() as stack:
        for lock in (rt.STUDY/".paired380.lock",home/"_local/v11_lambda_strength_20261207/study/.exploratory.lock",here/"recovery.lock"):
            stack.enter_context(process_lock(lock,timeout=1))
        idle()
        args=c.arguments(MODE,"gpu-native-gen2",3,arm="js")
        args.eval_every=UNIT;args.final_steps=LIMIT
        require((args.batch_size,args.microbatch_size,args.sampling_mode,args.validation_bf16)==(16,16,"epoch_shuffle",False),"Recipe mismatch")
        params=base.v11_architecture_trial_params("A0",25.73)
        def permit(a,n,p,s,h,root,stop):
            require(digest(receipt)==opt.approval_sha and a is args and n==NAME and p==params and s==SEED and h==stop==LIMIT
                    and Path(root).resolve()==study and a.mode==MODE and a.train_backend=="gpu-native-gen2"
                    and a.eval_every==UNIT and permitted(local_now()) and windows_ac(),"Unauthorized recovery trial")
        trial,graph,eager,norm=build(base,rt,permit,plan,ref,torch)
        tests(torch,graph,eager,norm)
        libs,tr,va,panels,sim=c.input_data(verify_arrays=True)
        require(len(tr)==108478 and len(va)==23245 and set(r.split for r in tr)=={"train"} and set(r.split for r in va)=={"validation"},"Split mismatch")
        env=dict(vars(budget_module),bounds=bounds,permitted=permitted)
        exec(compile(inspect.getsource(OffPeakBudget),"<recovery_budget>","exec"),env)
        budget=env["OffPeakBudget"](here/"gpu_budget.json",3,opt.approval_sha)
        args._cloud_budget=budget
        print("RECOVERY_PREFLIGHT_PASS; LAUNCH 135600 STEPS; HELDOUT LOCKED",flush=True)
        try:
            row=trial(NAME,params,SEED,LIMIT,study,tr,va,{},sim,libs,args,validation_panels=panels,
                validation_panel_index_sha256=PANEL,rung_stop_step=LIMIT)
            rt.publish(here/"COMPLETE.json",row)
            print("RECOVERY_COMPLETE",json.dumps(row),flush=True)
        finally: budget.close("recovery_exit")
if __name__=="__main__":main()
