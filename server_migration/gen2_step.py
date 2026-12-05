"""Isolated Gen2 engineering candidates; no formal runner hook."""
import math
import torch
from graph_paired_step import CudaGraphPairedStep

class GuardedClipGraph(CudaGraphPairedStep):
    """Capture original clip operation, combine finite checks and metric copy.

    AdamW is still the original eager optimizer. No parameter update is
    permitted until both the loss and preclip norm have been checked.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.clip_graph=torch.cuda.CUDAGraph()
        # Clip only disposable captured gradients, never model parameters.
        with torch.cuda.graph(self.clip_graph,stream=self.stream):
            self.norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),10.,
                                                     error_if_nonfinite=False)
            self.metrics=torch.stack((self.loss.detach(),self.ce.detach(),
                                       self.js.detach(),self.norm.detach()))
    def __call__(self,first,second,labels):
        if (first.shape!=self.first.shape or second.shape!=self.second.shape
            or labels.shape!=self.labels.shape or not self.model.training):
            raise ValueError("Incompatible static graph inputs")
        if any(p.grad is not g for p,g in self.grads):
            raise RuntimeError("Graph gradient storage invalidated")
        self.first.copy_(first);self.second.copy_(second);self.labels.copy_(labels)
        self.graph.replay()
        self.clip_graph.replay()
        metrics=self.metrics.cpu().tolist()
        if not math.isfinite(metrics[0]) or not math.isfinite(metrics[3]):
            raise RuntimeError("Nonfinite objective or preclip gradient norm")
        self.optimizer.step()
        return metrics
