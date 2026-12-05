"""Experimental dedicated CUDA V11 renderer, without external build dependencies.

Uses NVRTC and CUDA driver API in PyTorch's current context. All kernels run on
the current torch stream; output gathering follows original peak order. The
reference CPU simulator is not modified. This module is not a formal runner.
"""
import ctypes as C
import ctypes.util
from functools import lru_cache
from pathlib import Path
import os
import sys
import numpy as np
import torch
from .simulator import SimulationGrid
from .simulator_v11 import resolve_line_profile


def _check(code, operation):
    if code:
        raise RuntimeError(f"{operation} failed with CUDA/NVRTC status {code}")


@lru_cache(maxsize=1)
def _libraries():
    if sys.platform=="win32":
        roots=[Path(torch.__file__).resolve().parent/"lib"]
        if os.environ.get("CUDA_PATH"):
            roots.append(Path(os.environ["CUDA_PATH"])/"bin")
        roots.append(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6")/"bin")
        handles=[]
        candidates=[]
        for root in roots:
            if root.is_dir():
                options=sorted(p for p in root.glob("nvrtc64_*.dll") if ".alt." not in p.name)
                if options:
                    handles.append(os.add_dll_directory(str(root)))
                    candidates=options
                    break
        if not candidates:
            raise RuntimeError("NVRTC DLL unavailable in PyTorch or CUDA Toolkit")
        nvrtc=C.CDLL(str(candidates[-1]))
        driver=C.WinDLL("nvcuda.dll")
    else:
        handles=[]
        nvrtc=C.CDLL(ctypes.util.find_library("nvrtc") or "libnvrtc.so")
        driver=C.CDLL(ctypes.util.find_library("cuda") or "libcuda.so.1")
    # Keep DLL-directory handles alive throughout the process.
    return nvrtc,driver,handles


@lru_cache(maxsize=8)
def _compiled(device_index,precision):
    nvrtc,driver,_=_libraries()
    source=Path(__file__).with_name("gen2_resident_kernels.cu").read_bytes()
    major,minor=torch.cuda.get_device_capability(device_index)
    opts=[f"--gpu-architecture=compute_{major}{minor}".encode(),b"--fmad=false",
          b"--std=c++11"]
    if precision=="float32":opts.append(b"-DFAST_FP32=1")
    options=(C.c_char_p*len(opts))(*opts)
    program=C.c_void_p()
    _check(nvrtc.nvrtcCreateProgram(C.byref(program),C.c_char_p(source),
        C.c_char_p(b"v11_gpu_renderer.cu"),C.c_int(0),None,None),"nvrtcCreateProgram")
    try:
        status=nvrtc.nvrtcCompileProgram(program,C.c_int(len(opts)),options)
        if status:
            n=C.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(program,C.byref(n))
            buf=C.create_string_buffer(n.value)
            nvrtc.nvrtcGetProgramLog(program,buf)
            raise RuntimeError("NVRTC compile failed: "+buf.value.decode(errors="replace"))
        size=C.c_size_t()
        _check(nvrtc.nvrtcGetPTXSize(program,C.byref(size)),"nvrtcGetPTXSize")
        ptx=C.create_string_buffer(size.value)
        _check(nvrtc.nvrtcGetPTX(program,ptx),"nvrtcGetPTX")
        module=C.c_void_p()
        _check(driver.cuModuleLoadData(C.byref(module),C.cast(ptx,C.c_void_p)),"cuModuleLoadData")
    finally:
        nvrtc.nvrtcDestroyProgram(C.byref(program))
    functions={}
    for name in ("geometry","normalize_peaks","gather_spectrum","pack_resident"):
        f=C.c_void_p()
        _check(driver.cuModuleGetFunction(C.byref(f),module,C.c_char_p(name.encode())),"cuModuleGetFunction "+name)
        functions[name]=f
    # Keep the module loaded; cached for the lifetime of the bounded process.
    return driver,module,functions


def _launch(compiled,name,grid,block,args,stream):
    driver,_,functions=compiled
    objects=[C.c_void_p(x.data_ptr()) if torch.is_tensor(x) else x for x in args]
    pointers=(C.c_void_p*len(objects))(*[C.cast(C.byref(x),C.c_void_p) for x in objects])
    _check(driver.cuLaunchKernel(functions[name],*[C.c_uint(x) for x in grid],
        C.c_uint(block),C.c_uint(1),C.c_uint(1),C.c_uint(0),C.c_void_p(stream),
        pointers,None),"cuLaunchKernel "+name)


from .gpu_renderer_v11_cuda import VirtualGridLimitExceeded


@torch.no_grad()
def render_cuda_batch(views,line_profile,*,workspace,resident,starts,device="cuda",precision="float64",
                      max_elements=12_000_000,grid=SimulationGrid()):
    """Deterministic sparse CUDA gather. Explicit hard bound on virtual bins."""
    if not views or precision!="float64" or not 4096<=max_elements<=32_000_000:
        raise ValueError("Invalid renderer options")
    dev=torch.device(device)
    if dev.type!="cuda":raise ValueError("CUDA required")
    index=torch.cuda.current_device() if dev.index is None else dev.index
    with torch.cuda.device(index):
        cfg=resolve_line_profile(line_profile)
        axis=grid.values
        step=float(axis[1]-axis[0]);axis0=float(axis[0]);n=len(axis)
        if len(starts)!=len(views):raise ValueError("Resident view identity")
        counts=[];indices=[];areas=[];attrs=[]
        for view,source_start in zip(views,starts,strict=True):
            p=np.asarray(view.positions,dtype=np.float64)
            a=np.asarray(view.intensities,dtype=np.float64)
            f=float(view.params.fwhm_deg);s=float(view.size_nm);e=float(view.strain)
            if p.ndim!=1 or a.shape!=p.shape or not np.isfinite(p).all() or not np.isfinite(a).all() or np.any(a<0) or np.any(np.diff(p)<0):
                raise ValueError("Invalid or unsorted peak table")
            valid=a>0
            p=p[valid];a=a[valid]
            if np.any((p<=0)|(p>=180)) or not np.isfinite([f,s,e]).all() or min(f,s)<=0 or e<0:
                raise ValueError("Invalid peak geometry")
            counts.append(len(p))
            attrs.append((float(view.params.delta_2theta_deg),f,s,e))
            if len(p):
                ix=int(source_start)+np.flatnonzero(valid)
                if ix[0]<0 or ix[-1]>=resident.numel():raise ValueError("Resident index out of bounds")
                indices.append(ix.astype(np.int64));areas.append(a)
        count=sum(counts)
        output=torch.zeros((len(views),n),device=dev,dtype=torch.float32)
        if not count:return output.cpu().numpy()
        offsets_cpu=np.concatenate(([0],np.cumsum(counts,dtype=np.int64))).astype(np.int32)
        row_offsets=torch.as_tensor(offsets_cpu,device=dev)
        row=torch.as_tensor(np.repeat(np.arange(len(views),dtype=np.int32),counts),device=dev)
        ix=torch.as_tensor(np.concatenate(indices),device=dev)
        area=torch.as_tensor(np.concatenate(areas),device=dev)
        attributes=torch.as_tensor(np.asarray(attrs,np.float64),device=dev)
        packed=torch.empty((count,5),dtype=torch.float64,device=dev)
        compiled=_compiled(index,precision)
        stream=torch.cuda.current_stream(index).cuda_stream
        _launch(compiled,"pack_resident",((count+127)//128,1,1),128,
            (resident,ix,area,row,attributes,C.c_int(count),packed),stream)
        first=torch.empty(count,device=dev,dtype=torch.int32)
        last=torch.empty_like(first)
        fwhm=torch.empty(count,device=dev,dtype=torch.float64)
        eta=torch.empty_like(fwhm)
        lengths=torch.empty(count,device=dev,dtype=torch.int64)
        maxrad=torch.zeros(len(views),device=dev,dtype=torch.int32)
        invalid=torch.zeros(1,device=dev,dtype=torch.int32)
        compiled=_compiled(index,precision)
        stream=torch.cuda.current_stream(index).cuda_stream
        i=C.c_int;d=C.c_double
        _launch(compiled,"geometry",((count+127)//128,1,1),128,
                (packed,row,i(count),d(axis0),d(step),d(cfg["caglioti_u_deg2"]),
                 d(cfg["caglioti_v_deg2"]),d(cfg["scherrer_shape_factor"]),
                 d(cfg["wavelength_angstrom"]),d(cfg["truncate_fwhm"]),
                 i(cfg["use_scherrer"]),i(cfg["use_microstrain"]),
                 first,last,fwhm,eta,lengths,maxrad,invalid),stream)
        offsets=torch.cat((torch.zeros(1,device=dev,dtype=torch.int64),lengths.cumsum(0)))
        # Workspace is private to a render lane; all kernels and copies are
        # issued on that lane's stream. Device-side capacity guard prevents
        # out-of-bounds access before the single host completion check.
        values=workspace.values
        if values.numel()!=max_elements or values.device!=packed.device:
            raise RuntimeError("Workspace identity mismatch")
        _launch(compiled,"normalize_peaks",(count,1,1),128,
                (packed,first,last,fwhm,eta,offsets,d(axis0),d(step),values,invalid,
                 i(count),C.c_longlong(max_elements)),stream)
        _launch(compiled,"gather_spectrum",((n+127)//128,len(views),1),128,
                (packed,first,last,offsets,row_offsets,maxrad,values,d(axis0),d(step),i(n),output,
                 i(count),C.c_longlong(max_elements),invalid),stream)
        workspace.total.copy_(offsets[-1:],non_blocking=True)
        workspace.invalid.copy_(invalid,non_blocking=True)
        # Even for an over-capacity case, output is initialized and safe.
        host=torch.empty((len(views),n),dtype=torch.float32,pin_memory=True)
        host.copy_(output,non_blocking=True)
        torch.cuda.current_stream(index).synchronize()
        total=int(workspace.total[0]);bad=int(workspace.invalid[0])
        if bad or total<=0:raise RuntimeError("Invalid V11 geometry or peak area")
        if total>max_elements:
            if len(views)==1:raise VirtualGridLimitExceeded("Single view exceeds CUDA virtual-grid memory bound")
            mid=len(views)//2
            return np.concatenate([render_cuda_batch(v,line_profile,workspace=workspace,resident=resident,starts=st,device=dev,
                precision=precision,max_elements=max_elements,grid=grid)
                for v,st in ((views[:mid],starts[:mid]),(views[mid:],starts[mid:]))])
        return host.numpy()

class RendererWorkspace:
    """Explicit 96 MB default scratch per lane; never share between streams."""
    def __init__(self,capacity=12_000_000,device="cuda"):
        if not 4096<=capacity<=32_000_000:raise ValueError("Invalid workspace capacity")
        self.values=torch.empty(capacity,dtype=torch.float64,device=device)
        self.total=torch.empty(1,dtype=torch.int64,pin_memory=True)
        self.invalid=torch.empty(1,dtype=torch.int32,pin_memory=True)
