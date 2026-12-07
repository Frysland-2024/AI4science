# Copyright 2010, UChicago Argonne, LLC, Operator of Argonne National Laboratory. All rights reserved.
# Gen3 forward-only port by OpenAI Dot for AI4science. See LICENSE_GSASII.txt.
# This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.
"""Forward CW FCJ kernel, source-referenced to GSAS-II v5.5.2 feb99aa.

FCJ/TCH formulas and numerical conventions audited against sources/pypowder.for,
powsubs/{psvfcjo,psvoigt,lorentz,gauleg}.for, GSAS-II open source license;
third-party attribution to UChicago Argonne and the named original authors.
Tensor version functions as a traceable parity scaffold, not a Stage 0 renderer.
"""
from functools import lru_cache
import math
import numpy as np
import torch

ORDERS=(2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,40,50,60,70,80,90,100,110,120,140,160,180,200,220,240,260,280,300,400)
RPD=.017453292519943
S2F=2.35482005

@lru_cache(maxsize=128)
def _quad(order,device,dtype):
    p,q=np.polynomial.legendre.leggauss(order)
    return (torch.as_tensor(p[order//2:].copy(),device=device,dtype=dtype),
            torch.as_tensor(q[order//2:].copy(),device=device,dtype=dtype))

def _width(sig,gam):
    f=S2F*sig.sqrt().clamp_min(.001)
    h=(f**5+2.69269*f**4*gam+2.42843*f**3*gam**2+
       4.47163*f**2*gam**3+.07842*f*gam**4+gam**5).log().mul(.2).exp()
    r=gam/h
    return h, r*(1.36603+r*(-.47719+r*.11116))

def _pv(x,w,eta):
    n=w.square()+4*x.square()
    l=(2*w/3.1415292654)/n
    l=torch.where(w.abs()>5e-6,l,0.)
    ex=(-.5*x.square()/(w/S2F).square()).clamp_min(-20.)
    g=S2F*ex.exp()/(2.506628275*w)
    return eta*l+(1-eta)*g

def fcj_forward(x,center,sig,gam,shl):
    """Return one profile per parameter tuple; no overlap addition or background.

    x & center are degrees 2theta; sig is centidegree squared, gam centidegree.
    Unnormalized native PYPSVFCJO amplitude per centidegree.
    Use fixed-length blocks for a bounded memory working set.
    """
    if x.ndim!=1 or center.ndim!=1 or any(t.shape!=center.shape for t in (sig,gam,shl)):
        raise ValueError('one shared axis and flat, aligned peak parameters required')
    if len(center)==0:
        return x.new_empty((0,len(x)))
    if not bool(torch.isfinite(x).all() and torch.isfinite(torch.stack((center,sig,gam,shl))).all()
        and (sig>=0).all() and (gam>=0).all() and (shl>=0).all()):
        raise ValueError('nonfinite/negative CW parameters')
    width,eta=_width(sig,gam)
    # Upstream wrapper rounds dtt and ttheta to float32 independently.
    dtt=(x[None,:]-center[:,None])*100
    tc=center*100.
    theta=tc*.01
    cs,ss=(theta*RPD).cos(),(theta*RPD).sin()
    emin=((1+shl.square()).sqrt()*cs).clamp(-1.,1.).acos()/RPD
    einfl=cs.clamp(-1.,1.).acos()/RPD
    span=(theta-emin).abs()
    desire=torch.where(gam>0,300.*span/gam.clamp_min(torch.finfo(x.dtype).tiny),span*200.).floor()
    out=_pv(dtt,width[:,None],eta[:,None])
    for order in ORDERS:
        previous=ORDERS[ORDERS.index(order)-1] if order!=ORDERS[0] else -1
        take=(desire>previous)&((desire<=order) if order!=ORDERS[-1] else torch.ones_like(desire,dtype=torch.bool))&(shl!=0.)
        if not bool(take.any()):
            continue
        p,w=_quad(order,x.device,x.dtype)
        delta=emin[take,None]+(theta-emin)[take,None]*p
        dt=(delta*RPD); c=dt.cos(); s=dt.sin()
        r=torch.where(tc[take,None]>4500.,c.square()-cs[take,None].square(),
                      ss[take,None].square()-s.square())
        f=torch.where(r>0.,cs[take,None].abs()/r.clamp_min(torch.finfo(x.dtype).tiny).sqrt(),1.)
        ab=shl[take,None]
        g1=torch.where((delta-emin[take,None]).abs()>(einfl[take,None]-emin[take,None]).abs(),
                       ab*f,-1.+ab*f)/c
        wg=w*g1
        px=dtt[take,:,None]+tc[take,None,None]-delta[:,None,:]*100.
        raw=_pv(px,width[take,None,None],eta[take,None,None])
        out[take]=(raw*wg[:,None,:]).sum(-1)/wg.sum(-1)[:,None]
    return out
