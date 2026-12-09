"""Optional lossless replay of the exact frozen synthetic Validation two views."""
from pathlib import Path
import os,json,time
import numpy as np
import torch
from run_pilot1000 import sha,put
from health_reports import VAL_PROFILES
N=23245
MINI=64
BLOCK=1024
SHAPE=(N,2,3500)
PHYSICAL=('gen3_cu_candidate_profiles.py','gen3_keyed_noise.py','alpha_dynamic_noise.py',
          'cuda_batched.py','batch_cw_geometry.py','fcj_cuda.cu','gen3_panel_candidate.py')

def physics_binding():
 root=Path(__file__).resolve().parent
 return {p:sha(root/p) for p in PHYSICAL}

def build(destination, reflection_cache, cache, panel, active):
 destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
 source=sha(Path(reflection_cache)/'PACKED_RECEIPT.json')
 files={}; t=time.monotonic()
 for p in VAL_PROFILES:
  path=destination/(p+'.npy')
  a=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=SHAPE)
  for start in range(0,N,BLOCK):
   for b in range(start,min(start+BLOCK,N),MINI):
    if not active():raise RuntimeError('cache estimation stopped')
    e=min(b+MINI,min(start+BLOCK,N))
    rows=cache.get('validation',range(b,e))
    x,y=panel.validation(rows,p)
    if not np.array_equal(y.cpu().numpy(),[j.label for j in rows]):
     raise ValueError('rendered Validation labels differ')
    a[b:e]=x.cpu().numpy().transpose(1,0,2)
  a.flush();del a
  files[p]=dict(size=path.stat().st_size,sha256=sha(path))
 receipt=dict(schema='gen3_lossless_fixed_synthetic_validation_v1',scope='synthetic_validation_only',
             subjects=N,profiles=files,packed_receipt_sha256=source,physics_binding=physics_binding(),wall_s=time.monotonic()-t)
 put(destination/'FIXED_VAL_RECEIPT.json',receipt)
 return receipt

class FixedValidationViews:
 def __init__(self,directory,packed_receipt_sha256,expected_digest):
  d=Path(directory); f=d/'FIXED_VAL_RECEIPT.json'; k=json.loads(f.read_text())
  if (sha(f)!=expected_digest or k['scope']!='synthetic_validation_only' or k['subjects']!=N
    or k['packed_receipt_sha256']!=packed_receipt_sha256 or k['physics_binding']!=physics_binding()
    or set(k['profiles'])!=set(VAL_PROFILES)):raise ValueError('fixed validation provenance mismatch')
  self.arrays={}
  for p,h in k['profiles'].items():
   x=d/(p+'.npy')
   if x.stat().st_size!=h['size'] or sha(x)!=h['sha256']:raise ValueError('fixed Val spectrum hash mismatch')
   a=np.load(x,mmap_mode='r',allow_pickle=False)
   if a.shape!=SHAPE or a.dtype!=np.float32:raise ValueError('fixed Val shape or dtype mismatch')
   self.arrays[p]=a
 def get(self,profile,start,stop,device):
  if not 0<=start<stop<=N:raise ValueError('invalid fixed validation cursor')
  a=np.ascontiguousarray(self.arrays[profile][start:stop].transpose(1,0,2))
  return torch.from_numpy(a).pin_memory().to(device,non_blocking=True)
def build_nominal(destination,reflection_cache,cache,panel,active):
 destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
 path=destination/'train_nominal.npy'
 rows=cache.rows['train']
 if len(rows)!=108478:raise ValueError('full exact Train nominal cache required')
 a=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(len(rows),3500))
 t=time.monotonic()
 for b in range(0,len(rows),48):
  if not active():raise RuntimeError('nominal cache estimation stopped')
  e=min(b+48,len(rows))
  batch=cache.get('train',range(b,e))
  x,y=panel._panel(batch,[(0,'nominal')],0,0,seed=20261106)
  if not np.array_equal(y.cpu().numpy(),[q.label for q in batch]):raise ValueError('nominal labels differ')
  a[b:e]=x[0].cpu().numpy()
 a.flush();del a
 receipt=dict(scope='train_only_gpu_nominal_spectra',subjects=len(rows),packed_receipt_sha256=sha(Path(reflection_cache)/'PACKED_RECEIPT.json'),
     physics_binding=physics_binding(),size=path.stat().st_size,sha256=sha(path),wall_s=time.monotonic()-t)
 put(destination/'NOMINAL_RECEIPT.json',receipt);return receipt

class TrainNominalViews:
 def __init__(self,directory,cache,packed_receipt_sha256,expected_digest):
  d=Path(directory); f=d/'NOMINAL_RECEIPT.json'; k=json.loads(f.read_text()); p=d/'train_nominal.npy'
  if (sha(f)!=expected_digest or k['scope']!='train_only_gpu_nominal_spectra' or k['subjects']!=108478
    or k['packed_receipt_sha256']!=packed_receipt_sha256 or k['physics_binding']!=physics_binding()
    or p.stat().st_size!=k['size'] or sha(p)!=k['sha256']):raise ValueError('Train nominal provenance mismatch')
  self.index={j['material_id']:i for i,j in enumerate(cache.rows['train'])}
  if len(self.index)!=108478:raise ValueError('Train material identity mismatch')
  self.q=np.load(p,mmap_mode='r',allow_pickle=False)
  if self.q.shape!=(108478,3500) or self.q.dtype!=np.float32:raise ValueError('Train nominal shape')
 def make(self,panel,rows,epoch,step):
  if any(z.split!='train' for z in rows):raise ValueError('cross split Train nominal access')
  a=self.q[[self.index[z.material_id] for z in rows]]
  q=torch.from_numpy(np.ascontiguousarray(a)).pin_memory().to(panel.dev,non_blocking=True)
  later,y=panel._panel(rows,[(1,'train'),(2,'train')],epoch,step,seed=20261106)
  values=torch.cat((q[None,:,:],later),0)
  return values,y
