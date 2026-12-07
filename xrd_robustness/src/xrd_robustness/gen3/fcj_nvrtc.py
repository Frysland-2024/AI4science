# Copyright 2010, UChicago Argonne, LLC, Operator of Argonne National Laboratory. All rights reserved.
# Gen3 forward-only port by OpenAI Dot for AI4science. See LICENSE_GSASII.txt.
# This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.
"""Minimal NVRTC/driver harness for local Gen3 renderer parity; not a launcher."""
from pathlib import Path
import ctypes as C
import os
import numpy as np
import torch
from .fcj_reference import ORDERS

U=C.c_uint; I=C.c_int; P=C.c_void_p; S=C.c_size_t; Q=C.c_char_p
lib=Path(os.environ.get('CUDA_PATH',r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6'))/'bin'
def func(d,n,args):
    f=getattr(d,n);f.argtypes=args;f.restype=C.c_int;return f

def check(f,*x):
    rc=f(*x)
    if rc!=0:raise RuntimeError(f'{f.__name__} returned status {rc}')

class FixedCudaFCJ:
    def __init__(self,device='cuda:0'):
        self.dev=torch.device(device)
        self._dir=os.add_dll_directory(str(lib))
        nv=C.WinDLL(str(lib/'nvrtc64_120_0.dll'))
        drv=C.WinDLL('nvcuda.dll')
        self.drv=drv
        torch.cuda.set_device(self.dev)
        torch.empty(1,device=self.dev)
        torch.cuda.synchronize(self.dev)
        check(func(drv,'cuInit',[U]),0)
        code=(Path(__file__).with_name('fcj_cuda.cu')).read_bytes()
        p=P()
        check(func(nv,'nvrtcCreateProgram',[C.POINTER(P),Q,Q,I,P,P]),C.byref(p),code,b'gen3_fcj.cu',0,None,None)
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
        self.mod=P()
        check(func(drv,'cuModuleLoadData',[C.POINTER(P),P]),C.byref(self.mod),ptx)
        self.launch=func(drv,'cuLaunchKernel',[P,U,U,U,U,U,U,U,P,C.POINTER(P),P])
        self.handles={}
        for name in ('prepare_fcj','render_fcj'):
            f=P()
            check(func(drv,'cuModuleGetFunction',[C.POINTER(P),P,Q]),C.byref(f),self.mod,name.encode())
            self.handles[name]=f
        tbl=np.zeros((len(ORDERS),200,2),np.float32)
        for k,order in enumerate(ORDERS):
            p,q=np.polynomial.legendre.leggauss(order)
            tbl[k,:order//2,0]=p[order//2:];tbl[k,:order//2,1]=q[order//2:]
        self.table=torch.as_tensor(tbl,device=self.dev)
    def _call(self,name,threads,*args):
        params=[P(a.data_ptr()) if isinstance(a,torch.Tensor) else I(a) if isinstance(a,int) else C.c_float(a) for a in args]
        v=(P*len(params))(*(C.addressof(a) for a in params))
        check(self.launch,self.handles[name],(threads+127)//128,1,1,128,1,1,0,
             torch.cuda.current_stream(self.dev).cuda_stream,v,None)
    def render(self,x,refl,shl):
        assert x.contiguous().data_ptr()==x.data_ptr() and refl.is_contiguous()
        assert x.dtype==refl.dtype==torch.float32 and refl.ndim==2 and refl.shape[1]==4
        n=len(refl)
        out=torch.empty_like(x)
        if n==0:return out.zero_()
        q=torch.empty(n,device=self.dev,dtype=torch.int32)
        m=torch.empty((n,8),device=self.dev)
        s=torch.empty((n,200),device=self.dev)
        w=torch.empty_like(s)
        self._call('prepare_fcj',n,refl,n,float(shl),self.table,m,q,s,w)
        self._call('render_fcj',len(x),x,len(x),m,q,s,w,n,out)
        return out
