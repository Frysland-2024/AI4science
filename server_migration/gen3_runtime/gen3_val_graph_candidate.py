"""Replay only a fixed-shaped FP32 inference graph against one frozen-in-memory snapshot."""
import torch
class ReplayFP32:
 def __init__(self,model):
  self.owner=model;self.graph=None;self.x=None;self.y=None
  self.model=model.model
 @torch.inference_mode()
 def _forward(self,values):
  with torch.autocast(values.device.type,enabled=False):
   y=self.model(values.flatten(0,1))['logits'].reshape(values.shape[0],values.shape[1],7)
   return y.float().softmax(dim=2).mean(dim=0)
 @torch.inference_mode()
 def __call__(self,values):
  if values.shape!=(2,64,3500):return self.owner.probabilities(values)
  if values.dtype!=torch.float32 or values.device!=self.owner.device:
   raise ValueError('fixed replay tensor type drift')
  if self.graph is None:
   self.model.eval()
   self.x=torch.empty_like(values);self.x.copy_(values)
   other=torch.cuda.Stream(device=self.owner.device)
   other.wait_stream(torch.cuda.current_stream())
   with torch.cuda.stream(other):
    for _ in range(3):self._forward(self.x)
   torch.cuda.current_stream().wait_stream(other)
   self.graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(self.graph):self.y=self._forward(self.x)
  else:self.x.copy_(values)
  self.graph.replay()
  if not bool((torch.isfinite(values).all()&torch.isfinite(self.y).all()).item()):raise FloatingPointError('nonfinite FP32 replay')
  return self.y.clone()
