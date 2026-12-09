# Copyright 2010, UChicago Argonne, LLC, Operator of Argonne National Laboratory. All rights reserved.
# Gen3 forward-only port by OpenAI Dot for AI4science. See LICENSE_GSASII.txt.
# This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.
"""Forward-only GSAS-II PXC, P1 explicit-atom geometry subset.

As audited against v5.5.2 feb99aa: zero offset plus native Bragg or capillary
displacement, native widths for isotropic size and uniaxial microstrain,
March-Dollase via the reciprocal metric in P1 and optional smooth
Suortti roughness, and chebyschev-1 background. Non-zero extinction,
non-P1 symmetry averaging, multi-wavelength and anisotropic size are not
implicit fallbacks. This source does not define stochastic profile ranges.
"""
import math
import torch

def cos_sq(hkl,axis,metric):
    Hv=hkl@metric
    Av=axis@metric
    return ((Hv@axis).square()/((Hv*hkl).sum(1)*(Av*axis).sum())).clamp(0,1)

def pxc_parameters(hkl,d,multi,f2,metric,*,wavelength,pol,azimuth,U,V,W,X,Y,Z,
                   size,strain_equatorial,strain_axial,lg_size=1.,lg_strain=1.,
                   zero=0.,geometry='Debye-Scherrer',radius=200.,dx=0.,dy=0.,
                   shift=0.,transparency=0.,rough_a=1.,rough_b=0.,md=1.,
                   md_axis=(0,0,1),strain_axis=(0,0,1),scale=1.):
    if hkl.ndim!=2 or hkl.shape[-1]!=3 or d.shape!=multi.shape or d.shape!=f2.shape or len(hkl)!=len(d):
        raise ValueError('PXC reflection arrays must have one row for each explicit P1 reflection')
    rad=180/math.pi
    bragg=2*(wavelength/(2*d)).asin()*rad
    r=bragg/rad
    coeff=.09/(math.pi*radius)
    if geometry=='Bragg-Brentano':
        center=bragg-coeff*(4*shift*(r/2).cos()+100*transparency*r.sin())+zero
    elif geometry=='Debye-Scherrer':
        center=bragg-2*coeff*(dx*r.cos()+dy*r.sin())+zero
    else: raise ValueError('unvalidated geometry')
    t=center/rad/2
    tn=t.tan()
    ct=t.cos()
    sa=1.8*wavelength/(math.pi*size*ct)
    vec=torch.as_tensor(strain_axis,dtype=d.dtype,device=d.device)
    c=cos_sq(hkl,vec,metric)
    sb=.018*strain_equatorial*strain_axial*tn/(math.pi*(strain_equatorial**2*c+strain_axial**2*(1-c)).sqrt())
    ss=((sa*(1-lg_size)).square()+(sb*(1-lg_strain)).square())/(8*math.log(2))
    gg=sa*lg_size+sb*lg_strain
    sig=(U*tn.square()+V*tn+W+ss).clamp_min(.001)
    gam=(X/ct+Y*tn+gg+Z).clamp_min(.001)
    ca=math.cos(azimuth/rad)**2
    s2=1-ca
    pola=((1-pol)*ca+pol*s2)*(2*t).cos().square()+(1-pol)*s2+pol*ca
    lor=1/(2*t.sin().square()*ct)
    cs=cos_sq(hkl,torch.as_tensor(md_axis,dtype=d.dtype,device=d.device),metric)
    pore=(md**2*cs+(1-cs)/md).pow(-1.5)
    rough=(rough_a+(1-rough_a)*(-rough_b/t.sin()).exp())/(rough_a+(1-rough_a)*math.exp(-rough_b))
    if geometry!='Bragg-Brentano' and rough_b!=0: raise ValueError('Suortti applies to the reflection geometry only')
    amp=scale*torch.linalg.det(metric).sqrt()*multi*pola*lor*pore*rough*f2
    return torch.stack((center,sig,gam,amp),1)

def cheb_background(x,coeff):
    if len(x)<2:raise ValueError('at least two angle bins')
    u=2*(x-x[0])/(x[-1]-x[0])-1
    out=torch.zeros_like(u)+coeff[0]
    if len(coeff)==1:return out
    prev,cur=torch.ones_like(u),u
    out=out+coeff[1]*cur
    for c in coeff[2:]:
        nxt=2*u*cur-prev
        out=out+c*nxt
        prev,cur=cur,nxt
    return out
