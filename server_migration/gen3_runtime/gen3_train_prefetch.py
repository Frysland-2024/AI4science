"""Single persistent CPU prefetch, same batch cursor and pooled CUDA transfers."""
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from gen3_panel_candidate import Panel, chunks, math, view_seed_keys, draw, batch_parameters, standardize_0_100, WAVE, POL, SHL, texture_candidate
def cpu_arrays(rows):
    g=np.concatenate([x.reflections for x in rows])
    p=np.empty((len(g),6),dtype=np.float64)
    p[:,:3]=g['hkl']; p[:,3]=g['d'];p[:,4]=g['fsq'];p[:,5]=g['mult']
    return (torch.from_numpy(p).pin_memory(),
            torch.from_numpy(np.stack([r.metric for r in rows])).pin_memory(),
            torch.from_numpy(np.array([r.label for r in rows],np.int64)).pin_memory())

class PreparedPanel(Panel):
    def _panel(self,items,views,epoch,step,*,seed,cpu_pack=None):
        n=len(items)
        if not n or not views or len({x.material_id for x in items})!=n:
            raise ValueError('missing or duplicate parents')
        if cpu_pack is None:cpu_pack=cpu_arrays(items)
        reflected,metric,labels=cpu_pack
        bulk=reflected.to(self.dev,non_blocking=True)
        hkl,d,f,mult=bulk[:,:3].contiguous(),bulk[:,3],bulk[:,4],bulk[:,5]
        G=metric.to(self.dev,non_blocking=True)
        spectra=[]
        lens=[len(r.reflections) for r in items]
        off=np.cumsum([0]+lens)
        labels=labels.to(self.dev,non_blocking=True)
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


    def train_prepared(self, items, cpu_pack, nominal, epoch, step):
        if any(x.split!='train' for x in items):raise ValueError('prepared batch leaves Train')
        q=nominal.to(self.dev,non_blocking=True)
        later,y=self._panel(items,[(1,'train'),(2,'train')],epoch,step,seed=20261106,cpu_pack=cpu_pack)
        return torch.cat((q[None,:,:],later),0),y

class TrajectoryPrefetch:
    def __init__(self,cache,nominal):
        self.cache=cache;self.nominal=nominal;self.executor=ThreadPoolExecutor(max_workers=1)
        self.future=None;self.cursor=None
    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=True)
    def _stage(self,indices):
        rows=self.cache.get('train',indices)
        q=self.nominal.q[[self.nominal.index[z.material_id] for z in rows]]
        return rows,cpu_arrays(rows),torch.from_numpy(np.ascontiguousarray(q)).pin_memory()
    def feed(self,k,indices):
        if self.future is not None and self.cursor==k:
            f=self.future;self.future=None
            return f.result()
        if self.future is not None:self.future.cancel()
        return self._stage(indices)
    def offer(self,k,indices):
        if self.future is not None:raise ValueError('overfull prefetch')
        self.cursor=k;self.future=self.executor.submit(self._stage,indices)
