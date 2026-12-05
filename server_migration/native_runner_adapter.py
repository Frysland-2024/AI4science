"""Guarded V11 runner integration candidate. Formal use is deliberately locked.

Adapter implements the existing enqueue_train_lookahead protocol. Only the
main caller samples parents. Draining GPU work before graph capture or
Validation preserves the original checkpoint and budget boundaries.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json
import torch
from gpu_native_train_pipeline import GpuNativeTrainPipeline
from graph_paired_step import CudaGraphPairedStep
from train_microbatch import paired_optimizer_step
from xrd_robustness.packed_peak_store import PackedTrainStore

ROOT=Path(__file__).resolve().parents[1]
SOURCES=(
    "server_migration/native_runner_adapter.py",
    "server_migration/gpu_native_train_pipeline.py",
    "server_migration/packed_cpu_fallback.py",
    "server_migration/graph_paired_step.py",
    "xrd_robustness/src/xrd_robustness/gpu_renderer_v11.py",
    "xrd_robustness/src/xrd_robustness/gpu_renderer_v11_cuda.py",
    "xrd_robustness/src/xrd_robustness/gpu_renderer_v11_kernels.cu",
    "xrd_robustness/src/xrd_robustness/packed_peak_store.py",
)
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

GEN2_SOURCES = SOURCES + (
    "server_migration/gen2_multilane.py",
    "server_migration/gen2_physical.py",
    "xrd_robustness/src/xrd_robustness/gen2_renderer_cuda.py",
    "xrd_robustness/src/xrd_robustness/gen2_renderer_kernels.cu",
)
GEN2_BACKEND = "gpu-native-gen2-fp64-two-lane-graph"
def native_contract(pack,source_manifest_sha,*,gen2=False):
    if pack is None:raise ValueError("GPU-native requires --native-train-pack")
    path=Path(pack)/"pack_manifest.json"
    receipt=json.loads(path.read_text(encoding="utf8"))
    if (receipt.get("format")!="v11-train-packed-invariants-v1"
        or receipt.get("split")!="train" or receipt.get("parents")!=108478
        or receipt.get("source_manifest_sha256")!=source_manifest_sha
        or receipt.get("all_source_hashes_and_shapes_verified") is not True):
        raise RuntimeError("Native pack identity mismatch")
    return {"backend":GEN2_BACKEND if gen2 else "gpu-native-fp64-graph-v1",
            "pack_manifest_sha256":sha(path),
            "source_hashes":{name:sha(ROOT/name) for name in (GEN2_SOURCES if gen2 else SOURCES)},
            "queue_depth":3 if gen2 else 2,"precision":"original-BF16-required",
            "formal_execution":"LOCKED_PENDING_REVIEWED_STAGE0_AND_GRADIENT_COMPATIBILITY" if gen2 else
                "LOCKED_PENDING_REVIEWED_STAGE0_AND_GRADIENT_COMPATIBILITY"}

def require_engineering_only(args,*,trial_name=None,max_steps=None):
    backend=getattr(args,"train_backend","cpu")
    if getattr(args,"mode",None) in ("paired380_hpo","paired380_final","paired380_engineering","paired380_rate_probe"):
        from phase2380_runtime import verify_runtime_trial
        verify_runtime_trial(args,trial_name,max_steps)
        return
    if backend=="gpu-native-gen2":
        if getattr(args,"mode",None)!="stage0" or trial_name is None:
            raise RuntimeError("Gen2 formal execution LOCKED; isolated engineering trial only")
        if trial_name!="gpu_micro_smoke" or not isinstance(max_steps,int) or not 1<=max_steps<=6780:
            raise RuntimeError("Gen2 requires a bounded disposable trial")
        if getattr(args,"batch_size",None)!=16 or getattr(args,"microbatch_size",None)!=16 or getattr(args,"sampling_mode",None)!="epoch_shuffle":
            raise RuntimeError("Gen2 requires frozen batch16 epoch_shuffle protocol")
        return
    if backend!="gpu-native":return
    if getattr(args,"mode",None) not in ("plan","smoke"):
        raise RuntimeError("GPU-native formal execution LOCKED; target Stage0 and compatibility review required")
    if trial_name is not None and (args.mode!="smoke" or trial_name!="gpu_micro_smoke"
                                   or not 1<=max_steps<=256):
        raise RuntimeError("Native trial adapter restricted to bounded engineering smoke")
    if getattr(args,"batch_size",16)!=16 or getattr(args,"microbatch_size",16)!=16:
        raise ValueError("Native candidate requires original batch16/micro16")

class NativeRunnerPool:
    prefetch_batches=2
    def __init__(self,pipeline):
        self.pipeline=pipeline
        self.pending={}
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="v11-runner-native")
        self.paused=True
        self.closed=False
    def _launch(self,key):
        item=self.pending[key]
        if item[1] is None and item[2] is None:
            item[1]=self.executor.submit(self.pipeline.render,*item[0])
    def submit(self,key,records,*,epoch,global_step,profile):
        if self.closed or key in self.pending or len(self.pending)>=self.prefetch_batches:
            raise RuntimeError("Native prefetch queue unavailable")
        if profile!="train" or key!=global_step:raise ValueError("Native Train step mismatch")
        self.pending[key]=[(tuple(records),epoch,global_step),None,None]
        if not self.paused:self._launch(key)
    def get(self,key):
        if not self.pending or key!=next(iter(self.pending)):
            raise RuntimeError("Out-of-order native prefetch")
        args,future,result=self.pending.pop(key)
        if result is not None:return result
        if future is not None:return future.result()
        return self.pipeline.render(*args)
    def suspend(self):
        self.paused=True
        for item in self.pending.values():
            if item[1] is not None:
                item[2]=item[1].result();item[1]=None
    def resume(self):
        if self.closed:raise RuntimeError("Native pool closed")
        self.paused=False
        for key in self.pending:self._launch(key)
    def close(self):
        if not self.closed:
            self.closed=True
            self.executor.shutdown(wait=True,cancel_futures=True)
            self.pending.clear()

class NativePairedRunner:
    def __init__(self,model,optimizer,pool,*,lambda_js,loss_fn,F,amp):
        if not amp:raise RuntimeError("Native graph candidate requires BF16")
        self.model=model;self.optimizer=optimizer;self.pool=pool
        self.weight=lambda_js;self.loss_fn=loss_fn;self.F=F;self.graph=None
    def step(self,x,y,t):
        if len(t)!=16:
            self.pool.suspend()
            self.graph=None
            try:return paired_optimizer_step(self.model,self.optimizer,x,y,t,
                lambda_js=self.weight,microbatch_size=16,loss_fn=self.loss_fn,
                torch=torch,F=self.F,amp=True)
            finally:self.pool.resume()
        if self.graph is None:
            self.pool.suspend()
            self.graph=CudaGraphPairedStep(self.model,self.optimizer,x,y,t,
                  lambda_js=self.weight,loss_fn=self.loss_fn,amp=True)
        self.pool.resume()
        return self.graph(x,y,t)

def make_native_pool(factory,pack,sim,records,expected_identity,*,device="cuda",lane_factory=None):
    store=PackedTrainStore(pack)
    gen2=expected_identity.get("backend")==GEN2_BACKEND
    if expected_identity["source_hashes"]!={name:sha(ROOT/name) for name in (GEN2_SOURCES if gen2 else SOURCES)}:
        raise RuntimeError("Native implementation changed after contract")
    if expected_identity["pack_manifest_sha256"]!=sha(Path(pack)/"pack_manifest.json"):
        raise RuntimeError("Native pack changed after contract")
    if len(records)==108478:
        if list(store.index)!=[r.material_id for r in records]:
            raise RuntimeError("Native pack Train order mismatch")
    if any(r.split!="train" or store.index[r.material_id]["label"]!=int(r.label) for r in records):
        raise RuntimeError("Native Train membership mismatch")
    if gen2:
        from gen2_multilane import MultiLanePool
        from gen2_physical import ParallelPhysicalPipeline
        if lane_factory is None:
            raise RuntimeError("Gen2 requires an independent view factory per lane")
        lanes=[]
        try:
            for _ in range(2):
                lanes.append(ParallelPhysicalPipeline(lane_factory(),store,sim["line_profile"],
                    device=device,workers=1,tail=True))
            return MultiLanePool(lanes)
        except BaseException:
            for lane in lanes:
                lane.close()
            raise
    return NativeRunnerPool(GpuNativeTrainPipeline(factory,store,sim["line_profile"],device=device))
