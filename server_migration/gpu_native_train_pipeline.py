"""Experimental ordered Train-only GPU-native data pipeline.

One optional future overlaps exact physical data preparation with the previous
optimizer step. No held-out access, random parent selection, or optimizer
updates occur here. The CPU NumPy RNG sequence and same-parent labels remain
unchanged. No production runner or Stage 0 gate is modified.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import json
import numpy as np
import torch
from xrd_robustness.gpu_renderer_v11 import finish_view_fast
from xrd_robustness.gpu_renderer_v11_cuda import render_cuda_batch,VirtualGridLimitExceeded
from xrd_robustness.packed_peak_store import prepare_packed_view,_load_source


class GpuNativeTrainPipeline:
    def __init__(self,factory,store,line_profile,*,device="cuda",max_elements=12_000_000):
        self.factory=factory;self.store=store;self.config=line_profile
        self.device=torch.device(device)
        if self.device.type!="cuda":raise ValueError("GPU pipeline requires CUDA")
        self.max_elements=max_elements
        self.stream=torch.cuda.Stream(device=self.device)
        self.lock=Lock()
        self.memory_bound_cpu_fallbacks=0

    def render(self,rows,epoch,step):
        rows=tuple(rows)
        if not 1<=len(rows)<=16 or len({r.material_id for r in rows})!=len(rows):
            raise ValueError("Original effective parent batch must be 1..16 unique parents")
        if any(r.split!="train" or self.store.index[r.material_id]["label"]!=int(r.label)
               for r in rows):
            raise ValueError("Non-Train or mismatched label")
        with self.lock:
            tables={r.material_id:self.store[r.material_id] for r in rows}
            views=[prepare_packed_view(self.factory,tables[r.material_id],r.material_id,
                        epoch,step,v,self.config) for v in (1,2) for r in rows]
            try:
                with torch.cuda.device(self.device),torch.cuda.stream(self.stream):
                    # Exact FP64 kernel only; no experimental FP32 path.
                    raw=render_cuda_batch(views,self.config,device=self.device,
                            precision="float64",max_elements=self.max_elements).cpu().numpy()
            except VirtualGridLimitExceeded:
                # Rare valid large geometry: rerender the whole batch with the
                # original reference path and exact same contexts. Do not catch
                # malformed geometry, CUDA errors, or any other exceptions.
                pairs=[]
                for r in rows:
                    table,source_sha=_load_source(r.peak_table_path)
                    if source_sha!=self.store.index[r.material_id]["source_sha256"]:
                        raise RuntimeError("CPU fallback source hash mismatch")
                    pairs.append(self.factory.make_pair_from_peaks(table,material_id=r.material_id,
                            split="train",epoch=epoch,global_step=step,profile="train"))
                self.memory_bound_cpu_fallbacks+=1
                print("NATIVE_MEMORY_BOUND_CPU_FALLBACK",json.dumps(
                    {"step":step,"epoch":epoch,"parents":len(rows),
                     "count":self.memory_bound_cpu_fallbacks}),flush=True)
                return (np.stack([pair.first.xrd for pair in pairs]),
                        np.stack([pair.second.xrd for pair in pairs]),
                        np.asarray([r.label for r in rows],dtype=np.int64))
            finished=np.stack([finish_view_fast(a,v) for a,v in zip(raw,views,strict=True)])
            n=len(rows)
            return finished[:n],finished[n:],np.asarray([r.label for r in rows],dtype=np.int64)


class OrderedNativePrefetch:
    """Exactly one outstanding future, ordered by absolute optimizer step.

    Capture/recreate any CUDA Graph before using this queue. Close/drain the
    queue before a new graph capture or checkpoint-resume boundary.
    """
    def __init__(self,pipeline):
        self.pipeline=pipeline
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="v11-native")
        self.pending=None
        self.closed=False
    def submit(self,rows,epoch,step):
        if self.closed or self.pending is not None:
            raise RuntimeError("Native prefetch queue is closed or full")
        self.pending=(step,self.pool.submit(self.pipeline.render,tuple(rows),epoch,step))
    def get(self,step):
        if self.pending is None or self.pending[0]!=step:
            raise RuntimeError("Out-of-order native prefetch")
        _,future=self.pending
        self.pending=None
        return future.result()
    def close(self):
        if not self.closed:
            self.closed=True
            self.pool.shutdown(wait=True,cancel_futures=True)
            self.pending=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
