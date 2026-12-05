"""Experimental static-batch CUDA Graph for the original paired objective.

Only forward/backward is captured. Finite checks, clipping and AdamW step
remain eager and unchanged. No joint forward, new batch size, or optimizer.
Create a fresh graph on resume and use eager fallback for a short last batch.
"""
import torch
from torch.nn import functional as F


class CudaGraphPairedStep:
    def __init__(self, model, optimizer, first, second, labels, *,
                 lambda_js, loss_fn, amp, warmup=3):
        if first.device.type!="cuda" or first.shape!=second.shape or len(labels)!=16:
            raise ValueError("Graph supports only original full batch16")
        if not model.training or not 1<=warmup<=4:
            raise ValueError("Invalid graph warmup")
        # Only GroupNorm-based deterministic training architectures; no running
        # state or stochastic layers. Capture is an engineering candidate.
        for layer in model.modules():
            if isinstance(layer,(torch.nn.modules.batchnorm._BatchNorm,
                    torch.nn.modules.dropout._DropoutNd)):
                raise ValueError("Graph warmup must not modify model buffers or RNG")
        self.model=model
        self.optimizer=optimizer
        self.first=torch.empty_like(first)
        self.second=torch.empty_like(second)
        self.labels=torch.empty_like(labels)
        self.first.copy_(first);self.second.copy_(second);self.labels.copy_(labels)
        self.weight=float(lambda_js)
        self.loss_fn=loss_fn
        self.amp=bool(amp)
        self.graph=torch.cuda.CUDAGraph()
        self.stream=torch.cuda.Stream(device=first.device)
        self.stream.wait_stream(torch.cuda.current_stream(first.device))

        def forward_backward():
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.amp,
                                cache_enabled=True):
                a=self.model(self.first)["logits"]
                b=self.model(self.second)["logits"]
                loss,ce,js=self.loss_fn(a,b,self.labels,self.weight,torch,F)
            loss.backward()
            return loss,ce,js

        with torch.cuda.stream(self.stream):
            for _ in range(warmup):
                optimizer.zero_grad(set_to_none=True)
                forward_backward()
        torch.cuda.current_stream(first.device).wait_stream(self.stream)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph,stream=self.stream):
            self.loss,self.ce,self.js=forward_backward()
        self.grads=[(p,p.grad) for p in model.parameters() if p.grad is not None]
        if not self.grads:raise RuntimeError("Graph captured no gradients")

    def __call__(self,first,second,labels):
        if (first.shape!=self.first.shape or second.shape!=self.second.shape
            or labels.shape!=self.labels.shape or not self.model.training):
            raise ValueError("Incompatible static graph inputs")
        if any(p.grad is not g for p,g in self.grads):
            raise RuntimeError("Graph gradient storage invalidated; recreate graph")
        self.first.copy_(first)
        self.second.copy_(second)
        self.labels.copy_(labels)
        self.graph.replay()
        # Check BEFORE any optimizer update. Backward may already have run,
        # but a non-finite objective cannot mutate model parameters.
        if not bool(torch.isfinite(self.loss).item()):
            raise RuntimeError("Nonfinite paired graph objective")
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),10.,
                                           error_if_nonfinite=True)
        self.optimizer.step()
        return torch.stack((self.loss.detach(),self.ce.detach(),self.js.detach(),
                            norm.detach())).cpu().tolist()
