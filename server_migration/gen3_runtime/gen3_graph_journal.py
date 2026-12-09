"""Fixed-block replay leaves exact training checkpoints untouched."""
import json,math,os,time
import numpy as np
import torch
from gen3_validation import ValidationJournal,describe,sha,put
from gen3_val_graph_candidate import ReplayFP32
class GraphJournal(ValidationJournal):
 def _restore_or_make(self,profile,start,stop,model,panel,may_continue,mini):
  if self.fixed_views is None or mini!=64:
   return super()._restore_or_make(profile,start,stop,model,panel,may_continue,mini)
  st=f'{profile}_{start:05d}_{stop:05d}'
  p=self.dir/(st+'.npz');j=self.dir/(st+'.json')
  if j.exists():return super()._restore_or_make(profile,start,stop,model,panel,may_continue,mini)
  if not may_continue():return None
  t=time.perf_counter()
  link=dict(recipe_sha256=sha(self.contract),profile=profile,start=start,stop=stop)
  inputs=self.fixed_views.get(profile,start,stop,model.device)
  f=getattr(self,'_graph',None)
  if f is None:f=self._graph=ReplayFP32(model)
  chunks=[]
  for b in range(0,stop-start,mini):
   n=min(b+mini,stop-start)
   chunks.append(f(inputs[:,b:n,:].contiguous()))
  pred=torch.cat(chunks,0).cpu().numpy()
  describe(self.labels[start:stop],pred)
  tmp=p.with_suffix('.partial')
  with tmp.open('wb') as file:
   np.savez(file,probabilities=pred,labels=self.labels[start:stop]);file.flush();os.fsync(file.fileno())
  os.replace(tmp,p)
  elapsed=time.perf_counter()-t
  put(j,{**link,'sha256':sha(p),'render_and_inference_s':elapsed})
  return pred,elapsed
