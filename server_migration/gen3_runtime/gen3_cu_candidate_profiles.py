"""Gen3 Cu candidate profiles with explicit source-derived laws; not formal config.

Upstream Alpha worker distributes size/strain and U,V,W; adapt its centered
coefficient spans to the independent lab-Cu calibration, never copy the
20 keV baselines. V11 six stress mechanisms are transferred to native PXC
operations. No model performance or external spectra define these settings.
"""
from dataclasses import dataclass
import math
import torch
from batch_cw_geometry import PXCViews

PROFILES=('ood_shift_negative','ood_shift_positive','ood_broadening',
          'ood_noise','ood_background','ood_texture')
WAVE=1.54184
U,V,W,X,Y,Z=7.0259303218302005,-7.320380537238317,5.599634544625381,.6381476602900595,5.843245087004413,0.
SHL=.06275876812631911
POL=.7
BASE_SIZE=.65
BASE_EQ=2300.
BASE_AX=10000.
# Native TCH width scaling anchor is equatorial at 40 degrees 2theta; report
# actual FCJ widths off-anchor, not a false promise of constant FWHM.
t=math.tan(math.radians(20))
f=2.35482005*math.sqrt(U*t*t+V*t+W)
g=X/math.cos(math.radians(20))+Y*t+1.8*WAVE/(math.pi*BASE_SIZE*math.cos(math.radians(20)))+.018*BASE_EQ*t/math.pi
ANCHOR_FWHM=(f**5+2.69269*f**4*g+2.42843*f**3*g*g+4.47163*f*f*g**3+.07842*f*g**4+g**5)**.2*.01

@dataclass(frozen=True)
class Draw:
    sample:PXCViews
    U:torch.Tensor
    V:torch.Tensor
    W:torch.Tensor
    X:torch.Tensor
    Y:torch.Tensor
    Z:torch.Tensor
    poisson:torch.Tensor|None
    gaussian:torch.Tensor|None
    background_add_ratio:torch.Tensor
    background_coeff:torch.Tensor

def draw(uniform,texture_candidates,texture_counts,profile):
    if uniform.ndim!=2 or uniform.shape[1]!=16 or texture_candidates.shape!=(len(uniform),16,3) or texture_counts.shape!=(len(uniform),):
        raise ValueError('invalid keyed parameter field buffers')
    r=uniform.to(torch.float64).T
    zero=torch.zeros_like(r[0])
    const=lambda x:zero+x
    size,eqa,ax=map(const,(BASE_SIZE,BASE_EQ,BASE_AX))
    u,v,w,x,y,z=map(const,(U,V,W,X,Y,Z))
    shift=zero
    md=const(1.)
    ratio=zero
    bg=torch.stack([const(1.),zero,zero,zero],1)
    axis=torch.stack([zero,zero,const(1.)],1)
    l=s=None
    if profile=='train':
        size=.1+.9*r[0]
        eqa=500.+9500.*r[1]
        u=U+3.*(r[2]-.5)
        v=V+(r[3]-.5)
        w=W+4.*(r[4]-.5)
        l=1.+99.*r[5]
        s=.001+.099*r[6]
    elif profile=='nominal':
        pass
    elif profile in PROFILES:
        if profile.startswith('ood_shift_'):
            shift=(.2+.3*r[7])*(1. if profile.endswith('positive') else -1.)
        if profile in ('ood_broadening','ood_texture'):
            h=(.20+.15*r[8] if profile=='ood_broadening' else .08+.12*r[8])/ANCHOR_FWHM
            u,v,w=u*h*h,v*h*h,w*h*h
            x,y,z=x*h,y*h,z*h
            size,eqa,ax=size/h,eqa*h,ax*h
        if profile=='ood_noise':
            l=torch.exp(math.log(100.)+r[5]*math.log(25.))
            s=5.*r[6]/l
        elif profile=='ood_texture':
            l=torch.exp(math.log(2500.)+r[5]*math.log(16.))
            s=2.*r[6]/l
        else:
            l=const(40000.)
            s=zero
        if profile in ('ood_background','ood_texture'):
            if profile=='ood_background':
                ratio=.02+.03*r[9]
                variation=.35+.55*r[10]
            else:
                ratio=torch.where(r[11]<=.5,.02*r[9],zero)
                variation=.15+.3*r[10]
                shift=torch.where(r[12]<=.5,.4*r[7]-.2,zero)
            signed=(r[13:16].T-.5)*2.
            norm=signed.abs().sum(1,keepdim=True).clamp_min(1e-15)
            bg=torch.cat([const(1.).unsqueeze(1),variation.unsqueeze(1)*signed/norm],1)
        if profile=='ood_texture':
            md=.5+.3*r[4]
            q=torch.minimum((r[3]*texture_counts).long(),texture_counts-1)
            ix=torch.arange(len(q),device=q.device)
            axis=texture_candidates[ix,q].to(torch.float64)
    else:
        raise ValueError('unknown or held-out profile')
    return Draw(PXCViews(size,eqa,ax,shift,zero,zero,const(1.),zero,md,axis),u,v,w,x,y,z,
                None if l is None else l.float(),None if s is None else s.float(),ratio,bg)

def nominal_mid_width():
    return ANCHOR_FWHM
