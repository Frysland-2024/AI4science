# Copyright 2010, UChicago Argonne, LLC, Operator of Argonne National Laboratory. All rights reserved.
# Gen3 forward-only port by OpenAI Dot for AI4science. See LICENSE_GSASII.txt.
# This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.
"""Vectorized verified Bragg-Brentano PXC geometry for ragged Gen3 batches.

View parameters are explicit. This module does not invent stochastic settings.
"""
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class PXCViews:
    size:torch.Tensor
    strain_eq:torch.Tensor
    strain_ax:torch.Tensor
    zero:torch.Tensor
    shift:torch.Tensor
    transparency:torch.Tensor
    rough_a:torch.Tensor
    rough_b:torch.Tensor
    texture:torch.Tensor
    texture_axes:torch.Tensor

def batch_parameters(hkl,d,multi,f2,metric,view_index,views:PXCViews, *,
        wavelength,polarization,azimuth,U,V,W,X,Y,Z):
    n=d.numel(); b=metric.shape[0]
    if (d.shape!=(n,) or hkl.shape!=(n,3) or multi.shape!=d.shape
        or f2.shape!=d.shape or metric.shape!=(b,3,3)
        or view_index.shape!=(n,) or view_index.dtype!=torch.int64
        or views.texture_axes.shape!=(b,3)
        or any(getattr(views,k).shape!=(b,) for k in vars(views) if k!='texture_axes')):
        raise ValueError('malformed reflection/view buffers')
    sel=lambda a:a.index_select(0,view_index)
    rad=180/math.pi
    bragg=2*(wavelength/(2*d)).asin()*rad
    r=bragg/rad
    t=(bragg-.09/(math.pi*200.)*(4*sel(views.shift)*(r/2).cos()
       +100*sel(views.transparency)*r.sin())+sel(views.zero))/(2*rad)
    center=(2*rad)*t
    tan=t.tan(); ct=t.cos(); sn=t.sin()
    G=sel(metric)
    Hv=torch.bmm(hkl.unsqueeze(1),G).squeeze(1)
    hh=(Hv*hkl).sum(1)
    strain_cos=(Hv[:,2].square()/(hh*G[:,2,2])).clamp(0,1)
    size=sel(views.size)
    eq,ax=sel(views.strain_eq),sel(views.strain_ax)
    sa=1.8*wavelength/(math.pi*size*ct)
    sb=.018*eq*ax*tan/(math.pi*(eq.square()*strain_cos+ax.square()*(1-strain_cos)).sqrt())
    gather=lambda x:sel(x) if isinstance(x,torch.Tensor) else x
    U,V,W,X,Y,Z=map(gather,(U,V,W,X,Y,Z))
    sig=(U*tan.square()+V*tan+W).clamp_min(.001)
    gam=(X/ct+Y*tan+(sa+sb)+Z).clamp_min(.001)
    ca=math.cos(azimuth/rad)**2
    cb=1-ca
    pola=((1-polarization)*ca+polarization*cb)*(2*t).cos().square()+(1-polarization)*cb+polarization*ca
    lor=1/(2*sn.square()*ct)
    orient=sel(views.texture_axes)
    A=torch.bmm(orient.unsqueeze(1),G).squeeze(1)
    cs=((Hv*orient).sum(1).square()/(hh*(A*orient).sum(1))).clamp(0,1)
    md=sel(views.texture)
    pore=(md.square()*cs+(1-cs)/md).pow(-1.5)
    a,b=sel(views.rough_a),sel(views.rough_b)
    rough=(a+(1-a)*(-b/sn).exp())/(a+(1-a)*(-b).exp())
    # Determinant once per view avoids one CUDA solver call per reflection.
    amp=sel(torch.linalg.det(metric).sqrt())*multi*pola*lor*pore*rough*f2
    return torch.stack((center,sig,gam,amp),1)
