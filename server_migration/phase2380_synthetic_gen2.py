"""Gen2 spectrum rendering with reference parity on Validation, not Test."""
import json

from concurrent.futures import ThreadPoolExecutor
from xrd_robustness.gpu_renderer_v11 import PreparedView, finish_view_fast
from xrd_robustness.gen2_renderer_cuda import render_cuda_batch, VirtualGridLimitExceeded
from xrd_robustness.preferred_orientation import resolve_preferred_orientation, apply_preferred_orientation
from xrd_robustness.perturbation_strategy import PerturbationContext
from xrd_robustness.simulator_v11 import sample_line_profile_parameters
from xrd_robustness.training.runner import PeakRecord


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


class Gen2Eval:
    """Same frozen evaluation context; no Train-only wrapper or split relabeling."""
    def __init__(self, fac, config, np, torch, reference, profiles, device):
        self.fac=fac; self.config=config; self.np=np; self.torch=torch; self.reference=reference
        self.profiles=tuple(profiles); self.device=device
        self.executor=ThreadPoolExecutor(max_workers=4,thread_name_prefix="gen2-eval")
        self.fallbacks=0; self.gpu_parents=0
    def prepare(self, row, table, view, profile):
        ctx=PerturbationContext(material_id=row.material_id,split=row.split,epoch=0,global_step=0,view_id=view,profile=profile)
        ctx.validate()
        draw=self.fac.strategy.sample_parameters(self.fac.strategy.sample_state(ctx),ctx)
        params=resolve_preferred_orientation(table,draw.parameters)
        if params.preferred_orientation_active:
            areas,params,_=apply_preferred_orientation(table,params)
        else: areas=table.intensities
        sampled=sample_line_profile_parameters(self.config,rng_seed=draw.rng_seed)
        return PreparedView(table.positions+params.delta_2theta_deg,areas,params,draw.rng_seed,
                            sampled["crystallite_size_nm"],sampled["microstrain"])
    def render(self,rows,peaks,fac,*,epoch,global_step,profile):
        need(fac is self.fac and epoch==global_step==0 and profile in self.profiles,"profile/context drift")
        need(all(r.split in ("validation","test") for r in rows),"evaluation split drift")
        n=len(rows); np=self.np; torch=self.torch
        def prep(row):
            return tuple(self.prepare(row,peaks[row.material_id],v,profile) for v in (1,2))
        pairs=list(self.executor.map(prep,rows))
        views=[p[v] for v in (0,1) for p in pairs]
        try:
            raw=render_cuda_batch(views,self.config,device=self.device,precision="float64",max_elements=12_000_000,grid=fac.grid).cpu().numpy()
        except VirtualGridLimitExceeded:
            if n>1:
                a=self.render(rows[:n//2],peaks,fac,epoch=epoch,global_step=global_step,profile=profile)
                b=self.render(rows[n//2:],peaks,fac,epoch=epoch,global_step=global_step,profile=profile)
                return tuple(torch.cat((x,y),0) for x,y in zip(a,b))
            self.fallbacks+=1
            print("GEN2_MEMORY_BOUND_EXACT_CPU_FALLBACK",profile,flush=True)
            return self.reference(rows,peaks,fac,epoch=epoch,global_step=global_step,profile=profile)
        finished=np.stack(list(self.executor.map(lambda v:finish_view_fast(*v,grid=fac.grid),zip(raw,views,strict=True)))).astype(np.float32,copy=False)
        need(np.isfinite(finished).all(),"nonfinite spectrum")
        self.gpu_parents+=n
        return torch.from_numpy(finished[:n]),torch.from_numpy(finished[n:]),torch.tensor([r.label for r in rows],dtype=torch.long)
    def close(self): self.executor.shutdown(wait=True,cancel_futures=True)


def validation_fixture(manifest, development_cache):
    """Bounded stratified fixture, never enumerate or load the Test split."""
    selected={k:[] for k in range(7)}
    with manifest.open(encoding="utf8") as handle:
        for line in handle:
            row=json.loads(line)
            if row.get("split")!="validation":
                continue
            k=int(row["label"])
            if len(selected[k])>=4:
                continue
            material_id=row["material_id"]
            if not material_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in material_id):
                continue
            path=development_cache/(material_id+".npz")
            if path.is_file():
                selected[k].append(PeakRecord(material_id=material_id,label=k,split="validation",peak_table_path=path.resolve()))
            if all(len(items)==4 for items in selected.values()):
                break
    rows=[r for items in selected.values() for r in items]
    need(len(rows)>=14 and all(selected.values()),"Gen2 Validation fixture unavailable; refusing Test access")
    return rows


def parity_gate(engine,rows,peaks,model):
    engine.gpu_parents = engine.fallbacks = 0
    torch=engine.torch
    report={}
    def probabilities(x):
        a,b=(model(t.to(engine.device))["logits"].float() for t in x[:2])
        return 0.5*(torch.softmax(a,-1)+torch.softmax(b,-1))
    with torch.inference_mode():
        for profile in engine.profiles:
            max_abs=max_prob=0.0
            disagreements=0
            for at in range(0,len(rows),16):
                group=rows[at:at+16]
                kw=dict(epoch=0,global_step=0,profile=profile)
                ref=engine.reference(group,peaks,engine.fac,**kw)
                got=engine.render(group,peaks,engine.fac,**kw)
                need(torch.equal(ref[2],got[2]),"Gen2 Validation parity labels differ")
                need(all(bool(torch.isfinite(t).all()) for t in (*ref[:2],*got[:2])),
                     "Nonfinite Gen2 Validation parity spectrum")
                max_abs=max(max_abs,max(float((a-b).abs().max()) for a,b in zip(ref[:2],got[:2])))
                p,q=probabilities(ref),probabilities(got)
                need(bool(torch.isfinite(p).all() and torch.isfinite(q).all()),
                     "Nonfinite Gen2 Validation parity probabilities")
                max_prob=max(max_prob,float((p-q).abs().max()))
                disagreements+=int((p.argmax(1)!=q.argmax(1)).sum())
            need(max_abs<=5e-5 and max_prob<=1e-4 and disagreements==0,
                 "Gen2 Validation parity failed; refusing Test access: "+profile)
            report[profile]=dict(max_abs_spectrum=max_abs,max_abs_probability=max_prob,prediction_mismatches=disagreements)
    need(engine.gpu_parents>0,"Gen2 Validation parity did not exercise the GPU")
    return dict(status="PASS",validation_parents=len(rows),profiles=report)
