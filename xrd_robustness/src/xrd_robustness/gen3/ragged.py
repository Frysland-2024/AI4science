# Copyright 2010, UChicago Argonne, LLC, Operator of Argonne National Laboratory. All rights reserved.
# Gen3 forward-only port by OpenAI Dot for AI4science. See LICENSE_GSASII.txt.
# This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.
"""Ragged CUDA launch and ordered tile rejection for Gen3 CW FCJ.

This is an engineering candidate. It does not set any physical profile or change
limits on intensity contributions. All tested scalar contributions are retained.
"""
from pathlib import Path
import ctypes as C
import numpy as np
import torch
from .fcj_nvrtc import FixedCudaFCJ, check, func, P, U, I, S, Q

CODE=r'''
extern "C" __global__ void render_ragged(const float* x,int nx,const float* meta,const int* nq,
        const float* shifts,const float* weights,const int* offsets,float* y) {
    int row=blockIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x;
    int end_j=min(nx-1,(int)((blockIdx.x+1)*blockDim.x-1));
    int begin_j=blockIdx.x*blockDim.x;
    float lo=x[begin_j],hi=x[end_j],value=0.f;
    float a=x[min(j,nx-1)];
    __shared__ int active[128];
    __shared__ int count;
    for(int r=offsets[row];r<offsets[row+1];r+=128) {
        int i=r+threadIdx.x;
        active[threadIdx.x]=(i<offsets[row+1] && lo<meta[8*i+2] && hi>=meta[8*i+1])?i:-1;
        __syncthreads();
        // Preserve accumulation order exactly; no floating-point atomics.
        if(threadIdx.x==0) {
            int p=0;
            for(int t=0;t<128;++t) {int k=active[t]; if(k!=-1)active[p++]=k;}
            count=p;
        }
        __syncthreads();
        if(j<nx) for(int k=0;k<count;++k) {
            int i=active[k];
            const float *m=meta+8*i;
            if(a<m[1] || a>=m[2])continue;
            const float center100=100.f*m[0];
            const float z0=(a-m[0])*100.f+center100;
            float term=0.f;
            for(int q=0;q<nq[i];++q) {
                float z=z0-shifts[MAXQ*i+q], z2=z*z;
                float f=m[3]/(m[5]+4.f*z2)+m[4]*expf(fmaxf(-20.f,m[6]*z2));
                term+=weights[MAXQ*i+q]*f;
            }
            value+=m[7]*term;
        }
        __syncthreads();
    }
    if(j<nx)y[row*nx+j]=value;
}
'''

class RaggedCudaFCJ(FixedCudaFCJ):
    def __init__(self,device='cuda:0'):
        super().__init__(device)
        from .fcj_nvrtc import lib
        nv=C.WinDLL(str(lib/'nvrtc64_120_0.dll'))
        code=Path(__file__).with_name('fcj_cuda.cu').read_bytes()+CODE.encode()
        p=P()
        check(func(nv,'nvrtcCreateProgram',[C.POINTER(P),Q,Q,I,P,P]),C.byref(p),code,b'gen3_ragged_fcj.cu',0,None,None)
        cc=torch.cuda.get_device_capability(self.dev)
        flags=(Q*3)(f'--gpu-architecture=compute_{cc[0]}{cc[1]}'.encode(),b'--std=c++14',b'--fmad=false')
        rc=func(nv,'nvrtcCompileProgram',[P,I,C.POINTER(Q)])(p,len(flags),flags)
        if rc:
            n=S()
            check(func(nv,'nvrtcGetProgramLogSize',[P,C.POINTER(S)]),p,C.byref(n))
            log=C.create_string_buffer(n.value)
            check(func(nv,'nvrtcGetProgramLog',[P,P]),p,log)
            raise RuntimeError(log.value.decode(errors='replace'))
        n=S()
        check(func(nv,'nvrtcGetPTXSize',[P,C.POINTER(S)]),p,C.byref(n))
        ptx=C.create_string_buffer(n.value)
        check(func(nv,'nvrtcGetPTX',[P,P]),p,ptx)
        check(func(nv,'nvrtcDestroyProgram',[C.POINTER(P)]),C.byref(p))
        self.batch_mod=P()
        check(func(self.drv,'cuModuleLoadData',[C.POINTER(P),P]),C.byref(self.batch_mod),ptx)
        self.batch_kernel=P()
        check(func(self.drv,'cuModuleGetFunction',[C.POINTER(P),P,Q]),C.byref(self.batch_kernel),self.batch_mod,b'render_ragged')

    def render_ragged(self,x,refl,counts,shl,*,capacity=196608):
        if (not isinstance(counts,(tuple,list)) or not counts or len(counts)>65535
            or any(type(c)!=int or c<0 for c in counts) or sum(counts)!=len(refl)
            or len(refl)>capacity or x.ndim!=1 or len(x)==0 or refl.shape!=(len(refl),4)
            or any(t.device!=self.dev or t.dtype!=torch.float32 or not t.is_contiguous() for t in (x,refl))):
            raise ValueError('invalid ragged CUDA workload or capacity overflow (no dropping allowed)')
        n=len(refl)
        if not n:return x.new_zeros((len(counts),len(x)))
        offset=torch.from_numpy(np.cumsum([0]+list(counts),dtype=np.int32)).pin_memory().to(self.dev,non_blocking=True)
        meta=torch.empty((n,8),device=self.dev)
        nq=torch.empty((n,),dtype=torch.int32,device=self.dev)
        shifts=torch.empty((n,200),device=self.dev)
        weights=torch.empty_like(shifts)
        self._call('prepare_fcj',n,refl,n,float(shl),self.table,meta,nq,shifts,weights)
        y=x.new_empty((len(counts),len(x)))
        args=[x,len(x),meta,nq,shifts,weights,offset,y]
        args=[P(z.data_ptr()) if isinstance(z,torch.Tensor) else I(z) for z in args]
        v=(P*len(args))(*(C.addressof(a) for a in args))
        check(self.launch,self.batch_kernel,(len(x)+127)//128,len(counts),1,128,1,1,0,torch.cuda.current_stream(self.dev).cuda_stream,v,None)
        return y
