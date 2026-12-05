"""Independent Train-only pipeline experiments; never used by formal runner."""
import numpy as np
import torch
from gpu_native_train_pipeline import GpuNativeTrainPipeline
from graph_paired_step import CudaGraphPairedStep
from xrd_robustness.gpu_renderer_v11 import finish_view_fast
from xrd_robustness.gpu_renderer_v11_cuda import render_cuda_batch,VirtualGridLimitExceeded
from xrd_robustness.packed_peak_store import prepare_packed_view

class PinnedPipeline(GpuNativeTrainPipeline):
    """Move staging copies to the producer; preserve the original spectrum bytes."""
    def render(self,rows,epoch,step):
        pair=super().render(rows,epoch,step)
        return tuple(torch.from_numpy(x).pin_memory() for x in pair)

class ExposurePipeline(GpuNativeTrainPipeline):
    """Larger physical batches, with frozen batch16 contexts per parent.

    Larger effective training batches remain protocol experiments even if
    these generated spectra match the baseline. The parent order is unchanged.
    """
    def __init__(self,*a,render_chunk=32,**kw):
        super().__init__(*a,**kw)
        if render_chunk not in (16,32,64,128):raise ValueError("bounded chunk")
        self.render_chunk=render_chunk
    def render(self,rows,epoch,step):
        rows=tuple(rows)
        if not 1<=len(rows)<=128 or len({r.material_id for r in rows})!=len(rows):
            raise ValueError("invalid exposure batch")
        if any(r.split!="train" or self.store.index[r.material_id]["label"]!=int(r.label) for r in rows):
            raise ValueError("Train only")
        # The caller supplies the first reference batch16 step, not the
        # experimental optimizer step. Each parent retains original RNG context.
        left=[];right=[]
        with self.lock:
            for at in range(0,len(rows),self.render_chunk):
                group=rows[at:at+self.render_chunk]
                tables={r.material_id:self.store[r.material_id] for r in group}
                views=[prepare_packed_view(self.factory,tables[r.material_id],r.material_id,
                    epoch,step+(at+j)//16,v,self.config)
                    for v in (1,2) for j,r in enumerate(group)]
                try:
                    with torch.cuda.device(self.device),torch.cuda.stream(self.stream):
                        raw=render_cuda_batch(views,self.config,device=self.device,
                            precision="float64",max_elements=self.max_elements).cpu().numpy()
                    n=len(group)
                    out=np.stack([finish_view_fast(a,v) for a,v in zip(raw,views,strict=True)])
                    left.append(out[:n]);right.append(out[n:])
                except VirtualGridLimitExceeded:
                    # Use separate Gen1 instance (avoid recursive lock).
                    ref=GpuNativeTrainPipeline(self.factory,self.store,self.config,device=self.device,
                                               max_elements=self.max_elements)
                    for k in range(0,len(group),16):
                        a,b,_=ref.render(group[k:k+16],epoch,step+(at+k)//16)
                        left.append(a);right.append(b)
                    self.memory_bound_cpu_fallbacks+=ref.memory_bound_cpu_fallbacks
        return tuple(torch.from_numpy(a).pin_memory() for a in
            (np.concatenate(left),np.concatenate(right),np.asarray([r.label for r in rows],np.int64)))

class LargeBatchGraph:
    """Same loss and eager optimizer, new effective batch (exploration only)."""
    def __init__(self,model,opt,first,second,labels,*,loss_fn,weight,micro):
        self.model=model;self.opt=opt;self.loss_fn=loss_fn
        self.weight=weight;self.micro=micro
        self.x=torch.empty_like(first);self.y=torch.empty_like(second);self.t=torch.empty_like(labels)
        self.x.copy_(first);self.y.copy_(second);self.t.copy_(labels)
        self.graph=torch.cuda.CUDAGraph()
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        from torch.nn import functional as F
        def fb():
            vals=[];n=len(self.t)
            for at in range(0,n,micro):
                z=min(at+micro,n);w=(z-at)/n
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    a=model(self.x[at:z])["logits"];b=model(self.y[at:z])["logits"]
                    loss,ce,js=loss_fn(a,b,self.t[at:z],weight,torch,F)
                (loss*w).backward()
                vals.append(torch.stack((loss.detach(),ce.detach(),js.detach())))
            return torch.stack(vals)
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=True);fb()
        torch.cuda.current_stream().wait_stream(self.stream)
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph,stream=self.stream):
            self.vals=fb()
        self.grads=[(p,p.grad) for p in model.parameters() if p.grad is not None]
    def __call__(self,x,y,t):
        if x.shape!=self.x.shape or y.shape!=self.y.shape or t.shape!=self.t.shape:
            raise ValueError("static batch mismatch")
        if any(p.grad is not g for p,g in self.grads):raise RuntimeError("gradient storage changed")
        self.x.copy_(x);self.y.copy_(y);self.t.copy_(t)
        self.graph.replay()
        v=self.vals.cpu().numpy()
        if not np.isfinite(v).all():raise RuntimeError("nonfinite objective")
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),10.,error_if_nonfinite=True)
        self.opt.step()
        n=len(t);weights=np.asarray([min(self.micro,n-at)/n for at in range(0,n,self.micro)])
        return [*np.sum(v.astype(np.float64)*weights[:,None],axis=0).tolist(),float(norm.cpu())]
