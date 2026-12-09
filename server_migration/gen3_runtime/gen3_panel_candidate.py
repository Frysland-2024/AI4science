"""Train/Validation-only three- or two-view pipeline candidate. No launch entry."""
from __future__ import annotations
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,math
import numpy as np
import torch
from alpha_dynamic_noise import standardize_0_100
from batch_cw_geometry import batch_parameters
from cuda_batched import RaggedCudaFCJ
from gen3_keyed_noise import KeyedCudaNoise,view_seed_keys
from gen3_cu_candidate_profiles import PROFILES,WAVE,POL,SHL,draw
from pack_gen3_reflection_store import EXPECTED,open_shard
from run_pilot1000 import sha


@dataclass(frozen=True)
class Row:
    material_id:str
    parent_id:str
    label:int
    split:str
    reflections:np.ndarray
    metric:np.ndarray

class CachedRows:
    def __init__(self,root,*,production,verified_inventory=None):
        self.root=Path(root)
        p=self.root/'PACKED_RECEIPT.json'
        self.receipt=json.loads(p.read_text())
        r=self.receipt
        ind=self.root/'index.jsonl'
        if r['format']!='gen3-native-reflection-mmap-v1' or sha(ind)!=r['index_hash']:
            raise ValueError('unbound or bad reflection index')
        self.rows={k:[] for k in EXPECTED}
        self.shards=OrderedDict()
        for line in ind.read_text().splitlines():
            x=json.loads(line)
            if x['split'] not in self.rows or not 0<=x['label']<7 or x['begin']>=x['stop']:
                raise ValueError('invalid cache record')
            self.rows[x['split']].append(x)
        lengths={k:len(v) for k,v in self.rows.items() if v}
        if r['counts']!=lengths or any(len({x['parent_id'] for x in vv})!=len(vv) for vv in self.rows.values()):
            raise ValueError('bad cached counts or duplicate parent')
        if len({x['parent_id'] for vv in self.rows.values() for x in vv})!=sum(lengths.values()):
            raise ValueError('cache cross-split identity overlap')
        if production:
            if (lengths!=EXPECTED or not verified_inventory or r['origin'].get('verified_scope')!='train+validation'):
                raise ValueError('production requires sealed exact Train/Validation cache')
            for k,v in self.rows.items():
                fingerprint=hashlib.sha256('\n'.join(f"{q['parent_id']}|{q['material_id']}|{q['label']}"
                    for q in sorted(v,key=lambda x:x['parent_id'])).encode()).hexdigest()
                if fingerprint!=verified_inventory[k]['canonical_parent_mapping_sha256']:
                    raise ValueError('canonical parent/label mismatch')
        elif lengths!={'train':14} or r['origin'].get('scope')!='train-only engineering smoke':
            raise ValueError('unverified source for engineering smoke')
        for ls in self.rows.values():
            ls.sort(key=lambda x:x['material_id'])
        self.verified_shards=set()

    def _shard(self,i):
        if i not in self.verified_shards:
            s=self.receipt['shards'][i]
            if s['shard']!=i:raise ValueError('packed shard index conflict')
            for f,q in s['arrays'].items():
                p=self.root/f
                if p.stat().st_size!=q['bytes'] or sha(p)!=q['sha256']:
                    raise ValueError('packed shard integrity failure')
            self.verified_shards.add(i)
        x=self.shards.pop(i,None)
        if x is None:x=open_shard(self.root,i)
        self.shards[i]=x
        # Returned row views keep their own mmap refs even after LRU eviction.
        # Keep these read-only mmap handles open; pages remain OS-demand-paged.
        if len(self.shards)>128:self.shards.popitem(last=False)
        return x

    def prepare(self, active):
        """Verify and map every pinned shard once at launch, outside steady-state timing."""
        for i in range(len(self.receipt["shards"])):
            if not active():return False
            self._shard(i)
        return True

    def get(self,split,ids):
        if split not in self.rows:raise ValueError('held-out assets not available here')
        ans=[]
        for i in ids:
            r=self.rows[split][int(i)]
            a,b=self._shard(r['shard'])
            ans.append(Row(r['material_id'],r['parent_id'],r['label'],split,a[r['begin']:r['stop']],b[r['metric_row']]))
        return ans

def texture_candidate(r:Row):
    # Native reflections within nominal observable grid. Match V11 low-index
    # lexicographic ranking, including canonical Friedel sign.
    def go(a,d):
        if not len(a):return []
        first=np.argmax(a!=0,axis=1)
        a=a*np.sign(a[np.arange(len(a)),first])[:,None]
        idx=np.lexsort((a[:,2],a[:,1],a[:,0],-d,np.abs(a).max(1),np.abs(a).sum(1)))
        unique=[]
        for i in idx:
            h=tuple(map(int,a[i]))
            if h not in unique:unique.append(h)
            if len(unique)==16:break
        return unique
    d=r.reflections['d']
    low=WAVE/(2*math.sin(math.radians(79.98/2)))
    high=WAVE/(2*math.sin(math.radians(10/2)))
    pick=(d>=low)&(d<=high)&(r.reflections['fsq']>0.)
    planes=go(r.reflections['hkl'][pick],d[pick])
    if not planes:raise FloatingPointError(f'no in-window texture reflection: {r.material_id}')
    padded=np.asarray(planes+[planes[0]]*(16-len(planes)),np.int32)
    return padded,len(planes)

def chunks(counts,cap):
    first=0
    running=0
    for t,n in enumerate(counts):
        if not 0<n<=cap:raise ValueError('per-parent reflection capacity exceeded, no row dropped')
        if running+n>cap:
            yield slice(first,t)
            first=t;running=0
        running+=n
    if first<len(counts):yield slice(first,len(counts))

class Panel:
    def __init__(self,device='cuda:0'):
        self.rend=RaggedCudaFCJ(device)
        self.noise=KeyedCudaNoise(device)
        self.dev=self.rend.dev
        self.grid=torch.arange(3500,device=self.dev,dtype=torch.float64)*.02+10.
        self.grid32=self.grid.float()
        # Native Cheby polynomial anchored over 0.02–130°, not cropped support.
        a=2*(self.grid-.02)/(130.-.02)-1.
        self.basis=torch.stack([a*0+1,a,2*a*a-1,4*a*a*a-3*a],0)
        self.cap=196608

    def _device(self,a,dtype):
        return torch.from_numpy(np.ascontiguousarray(a).copy()).to(dtype=dtype).pin_memory().to(self.dev,non_blocking=True)

    def _panel(self,items,views,epoch,step,*,seed):
        n=len(items)
        if not n or not views or len({x.material_id for x in items})!=n:
            raise ValueError('missing or duplicate parents')
        gathered=np.concatenate([r.reflections for r in items])
        packed=np.empty((len(gathered),6),dtype=np.float64)
        packed[:,:3]=gathered['hkl']
        packed[:,3]=gathered['d']
        packed[:,4]=gathered['fsq']
        packed[:,5]=gathered['mult']
        bulk=torch.from_numpy(packed).pin_memory().to(self.dev,non_blocking=True)
        hkl,d,f,mult=bulk[:,:3].contiguous(),bulk[:,3],bulk[:,4],bulk[:,5]
        G=self._device(np.stack([r.metric for r in items]),torch.float64)
        spectra=[]
        lens=[len(r.reflections) for r in items]
        off=np.cumsum([0]+lens)
        labels=self._device(np.array([r.label for r in items],np.int64),torch.long)
        mids=[r.material_id for r in items]
        if any(prof=='ood_texture' for _,prof in views):
            t,c=zip(*[texture_candidate(r) for r in items])
            axis=self._device(np.stack(t),torch.float64)
            num=self._device(np.array(c),torch.int64)
        else:
            axis=torch.ones((n,16,3),device=self.dev,dtype=torch.float64)
            num=torch.ones(n,device=self.dev,dtype=torch.int64)
        largest=max(lens)
        cap=max(self.cap,largest)
        if cap>393216:raise MemoryError('reflection cohort exceeds verified maximum capacity; no silent rejection')
        topology=[]
        for ss in chunks(lens,cap):
            rid=slice(int(off[ss.start]),int(off[ss.stop]))
            count=lens[ss]
            ids=torch.repeat_interleave(torch.arange(len(count),device=self.dev),self._device(np.asarray(count),torch.long),
                                      output_size=int(sum(count)))
            det_root=torch.linalg.det(G[ss]).sqrt()
            prefix=self._device(np.cumsum([0]+list(count),dtype=np.int32),torch.int32)
            topology.append((ss,rid,count,ids,det_root,prefix))
        for v,prof in views:
            k=view_seed_keys(seed,epoch,step,mids,v,device=self.dev)
            u=(torch.zeros((n,16),device=self.dev) if prof=='nominal' else self.noise.uniform(k,16))
            opt=draw(u,axis,num,prof)
            out=[]
            for ss,rid,count,ids,det_root,prefix in topology:
                p=type(opt.sample)(**{key:v[ss] for key,v in vars(opt.sample).items()})
                refl=batch_parameters(hkl[rid],d[rid],mult[rid],f[rid],G[ss],ids,p,
                    wavelength=WAVE,polarization=POL,azimuth=0.,U=opt.U[ss],V=opt.V[ss],W=opt.W[ss],
                    X=opt.X[ss],Y=opt.Y[ss],Z=opt.Z[ss],metric_det_root=det_root).float().contiguous()
                out.append(self.rend.render_ragged(self.grid32,refl,count,SHL,capacity=cap,device_offset=prefix))
            phys=torch.cat(out,0)
            q=(opt.background_coeff@self.basis).float()
            y=phys+q*(1.+(opt.background_add_ratio.float()*phys.amax(1))[:,None])
            if opt.poisson is not None:y=self.noise.transform(k,y,opt.poisson,opt.gaussian)
            spectra.append(standardize_0_100(y))
        values=torch.stack(spectra)
        spreads=values.amax(-1)-values.amin(-1)
        if not bool((torch.isfinite(values).all()&(spreads>0.).all()).item()):
            bad=torch.nonzero(~torch.isfinite(values).all(-1)|(spreads<=0.)).cpu().tolist()
            raise FloatingPointError(f'nonfinite/empty Gen3 spectrum at {[ (views[i],mids[j]) for i,j in bad ]}')
        return values,labels

    def train(self,rows,epoch,step):
        if any(r.split!='train' for r in rows):raise ValueError('only Train parents in training panel')
        return self._panel(rows,[(0,'nominal'),(1,'train'),(2,'train')],epoch,step,seed=20261106)

    def validation(self,rows,profile):
        if profile not in PROFILES or any(r.split!='validation' for r in rows):
            raise ValueError('only known frozen Validation profiles and parents')
        return self._panel(rows,[(1,profile),(2,profile)],0,0,seed=20260721)
