"""GPU cuRAND streams keyed by the existing stable (run,parent,epoch,step,view) seed.

Parameter draws, Poisson draws, and Gaussian noise occupy separate Philox
subsequences. Partitioning a batch cannot change any parent/view result.
"""
from pathlib import Path
import ctypes as C
import hashlib
import os
import numpy as np
import torch
from fcj_nvrtc import check,func,P,U,I,S,Q,lib
from alpha_dynamic_noise import alpha_dynamic_noise

CODE=r'''
#include <curand_kernel.h>
extern "C" __global__ void param_samples(const unsigned long long* key,
                    int rows, int nf, float* out) {
    int j=threadIdx.x+blockDim.x*blockIdx.x;
    if(j>=rows*nf)return;
    curandStatePhilox4_32_10_t st;
    curand_init(key[j/nf], 0x400000000UL+(j%nf),0,&st);
    out[j]=curand_uniform(&st);
}
extern "C" __global__ void noise_draws(const unsigned long long* key, const float* x,
               const float* peak, const float* lam, int rows,int n,float* c,float* z) {
    int j=threadIdx.x+blockDim.x*blockIdx.x;
    if(j>=rows*n)return;
    int row=j/n,col=j%n;
    curandStatePhilox4_32_10_t st;
    curand_init(key[row], (unsigned long long)col,0,&st);
    double rate=(double)(x[j]/(peak[row]>0.f?peak[row]:1.f)*lam[row]);
    c[j]=(float)curand_poisson(&st,rate);
    curand_init(key[row], (unsigned long long)col+0x100000000ULL,0,&st);
    z[j]=curand_normal(&st);
}
'''

def view_seed_keys(run_seed,epoch,step,materials,view,*,device):
    # Same payload and first 64 bits as frozen V11 stable_view_seed.
    a=np.asarray([int.from_bytes(hashlib.sha256(
        f'{int(run_seed)}:{int(epoch)}:{int(step)}:{m}:{int(view)}'.encode('utf-8')).digest()[:8],
        'big') for m in materials],dtype=np.uint64).view(np.int64)
    return torch.as_tensor(a,device=device)

class KeyedCudaNoise:
    def __init__(self,device='cuda:0'):
        self.dev=torch.device(device)
        self._dir=os.add_dll_directory(str(lib))
        nv=C.WinDLL(str(lib/'nvrtc64_120_0.dll'))
        self.drv=C.WinDLL('nvcuda.dll')
        torch.cuda.set_device(self.dev)
        torch.empty(1,device=self.dev)
        torch.cuda.synchronize(self.dev)
        check(func(self.drv,'cuInit',[U]),0)
        program=P()
        check(func(nv,'nvrtcCreateProgram',[C.POINTER(P),Q,Q,I,P,P]),C.byref(program),CODE.encode(),
              b'gen3_keyed_noise.cu',0,None,None)
        cc=torch.cuda.get_device_capability(self.dev)
        flags=[f'--gpu-architecture=compute_{cc[0]}{cc[1]}'.encode(),b'--std=c++17',
               f'--include-path={lib.parent/"include"}'.encode(),b'--fmad=false']
        arr=(Q*len(flags))(*flags)
        try:
            rc=func(nv,'nvrtcCompileProgram',[P,I,C.POINTER(Q)])(program,len(flags),arr)
            if rc:
                n=S()
                check(func(nv,'nvrtcGetProgramLogSize',[P,C.POINTER(S)]),program,C.byref(n))
                ll=C.create_string_buffer(n.value)
                check(func(nv,'nvrtcGetProgramLog',[P,P]),program,ll)
                raise RuntimeError(ll.value.decode(errors='replace'))
            n=S()
            check(func(nv,'nvrtcGetPTXSize',[P,C.POINTER(S)]),program,C.byref(n))
            ptx=C.create_string_buffer(n.value)
            check(func(nv,'nvrtcGetPTX',[P,P]),program,ptx)
        finally:
            check(func(nv,'nvrtcDestroyProgram',[C.POINTER(P)]),C.byref(program))
        self.mod=P()
        check(func(self.drv,'cuModuleLoadData',[C.POINTER(P),P]),C.byref(self.mod),ptx)
        self.launch=func(self.drv,'cuLaunchKernel',[P,U,U,U,U,U,U,U,P,C.POINTER(P),P])
        self.handles={}
        for name in ('param_samples','noise_draws'):
            fp=P()
            check(func(self.drv,'cuModuleGetFunction',[C.POINTER(P),P,Q]),C.byref(fp),self.mod,name.encode())
            self.handles[name]=fp

    def _launch(self,name,n,*args):
        vals=[P(z.data_ptr()) if isinstance(z,torch.Tensor) else I(z) for z in args]
        table=(P*len(vals))(*(C.addressof(z) for z in vals))
        check(self.launch,self.handles[name],(n+127)//128,1,1,128,1,1,0,
              torch.cuda.current_stream(self.dev).cuda_stream,table,None)

    def _keys(self,keys):
        if keys.device!=self.dev or keys.ndim!=1 or keys.dtype!=torch.int64 or not keys.is_contiguous() or not len(keys):
            raise ValueError('expected contiguous int64 per-view Philox keys on render device')

    def uniform(self,keys,n_features):
        self._keys(keys)
        if type(n_features)!=int or not 0<n_features<=1024:
            raise ValueError('invalid parameter field count')
        out=torch.empty((len(keys),n_features),device=self.dev,dtype=torch.float32)
        self._launch('param_samples',out.numel(),keys,len(keys),n_features,out)
        return out

    def draws(self,keys,signal,lam,*,sigma_check=None):
        self._keys(keys)
        if (signal.ndim!=2 or signal.shape[0]!=len(keys) or signal.shape[1]<1
                or lam.shape!=(len(keys),) or any(x.device!=self.dev or x.dtype!=torch.float32 for x in (signal,lam))):
            raise ValueError('mismatched keyed noise inputs')
        signal=signal.clamp_min(0.).contiguous()
        safe=torch.isfinite(signal).all()&torch.isfinite(lam).all()&(lam>0).all()&(lam<=2e6).all()
        if sigma_check is not None:safe=safe&sigma_check
        if not bool(safe.item()):
            raise ValueError('non-finite or invalid physical source/Poisson rate')
        peak=signal.amax(1)
        c=torch.empty_like(signal)
        z=torch.empty_like(signal)
        self._launch('noise_draws',signal.numel(),keys,signal,peak,lam.contiguous(),len(keys),signal.shape[1],c,z)
        return c,z

    def transform(self,keys,signal,lam,sigma):
        if (sigma.device!=self.dev or sigma.shape!=lam.shape or sigma.dtype!=torch.float32):
            raise ValueError('invalid Gaussian parameters')
        c,z=self.draws(keys,signal,lam,sigma_check=torch.isfinite(sigma).all()&(sigma>=0).all())
        return alpha_dynamic_noise(signal,lam,sigma,draw_counts=c,draw_gaussian=z)
