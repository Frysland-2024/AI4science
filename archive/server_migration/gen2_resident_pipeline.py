"""Exact CPU-side pipeline candidate with bounded parallel preparation and finish."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from gpu_native_train_pipeline import GpuNativeTrainPipeline
from xrd_robustness.packed_peak_store import prepare_packed_view
from xrd_robustness.gpu_renderer_v11 import finish_view_fast
from xrd_robustness.gpu_renderer_v11_cuda import render_cuda_batch,VirtualGridLimitExceeded

class ResidentPipeline(GpuNativeTrainPipeline):
    def __init__(self,*a,workers=1,max_elements=12000000,tail=False,resident,**kw):
        super().__init__(*a,max_elements=max_elements,**kw)
        if workers not in (1,2,4,8):raise ValueError("bounded workers")
        self.executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix="gen2-physics")
        self.workers=workers
        from xrd_robustness.gen2_resident_cuda import RendererWorkspace,render_cuda_batch
        self.workspace=RendererWorkspace(max_elements,device=self.device)
        self.resident=resident
        self.renderer=render_cuda_batch
    def close(self):self.executor.shutdown(wait=True,cancel_futures=True)
    def render(self,rows,epoch,step):
        rows=tuple(rows)
        if not 1<=len(rows)<=16 or len({r.material_id for r in rows})!=len(rows):
            raise ValueError("batch16 required")
        if any(r.split!="train" or self.store.index[r.material_id]["label"]!=int(r.label) for r in rows):
            raise ValueError("Train membership")
        try:
            with self.lock:
                def prep(r):
                    table=self.store[r.material_id]
                    return tuple(prepare_packed_view(self.factory,table,r.material_id,
                        epoch,step,v,self.config) for v in (1,2))
                pairs=list(map(prep,rows)) if self.workers==1 else list(self.executor.map(prep,rows))
                views=[p[v] for v in (0,1) for p in pairs]
                with torch.cuda.device(self.device),torch.cuda.stream(self.stream):
                    starts=[self.store.index[r.material_id]["bounds"]["positions"][0] for _ in (0,1) for r in rows]
                    raw=self.renderer(views,self.config,workspace=self.workspace,resident=self.resident,starts=starts,device=self.device,
                        precision="float64",max_elements=self.max_elements)
                finish=lambda x:finish_view_fast(*x)
                items=zip(raw,views,strict=True)
                finished=np.stack(list(map(finish,items) if self.workers==1 else self.executor.map(finish,items)))
                n=len(rows)
                return tuple(torch.from_numpy(x).pin_memory() for x in
                    (finished[:n],finished[n:],np.asarray([r.label for r in rows],dtype=np.int64)))
        except VirtualGridLimitExceeded:
            pair=super().render(rows,epoch,step)
            return tuple(torch.from_numpy(x).pin_memory() for x in pair)
