"""Bounded independent render lanes; exact step order and capture drain."""
from concurrent.futures import ThreadPoolExecutor
from native_runner_adapter import NativeRunnerPool

class MultiLanePool(NativeRunnerPool):
    def __init__(self,pipelines):
        if len(pipelines) not in (2,3):raise ValueError("bounded render lanes")
        self.pipelines=tuple(pipelines)
        self.pipeline=self.pipelines[0]
        self.pending={}
        self.executor=ThreadPoolExecutor(max_workers=len(pipelines),thread_name_prefix="gen2-lane")
        self.paused=True;self.closed=False
        self.prefetch_batches=len(pipelines)+1
    def _launch(self,key):
        item=self.pending[key]
        if item[1] is None and item[2] is None:
            lane=self.pipelines[key%len(self.pipelines)]
            item[1]=self.executor.submit(lane.render,*item[0])
    @property
    def fallbacks(self):
        return sum(p.memory_bound_cpu_fallbacks for p in self.pipelines)
    def close(self):
        super().close()
        for p in self.pipelines:
            if hasattr(p,"close"):p.close()
