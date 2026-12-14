"""Batched FP32 form of the pinned AlphaDiffract Poisson/Gaussian augmentation."""
from __future__ import annotations
import torch

def _row_minmax(t):
    lo=t.amin(dim=-1,keepdim=True)
    span=t.amax(dim=-1,keepdim=True)-lo
    return (t-lo)/torch.where(span>0,span,1.),lo,span

def alpha_dynamic_noise(clean,lam,sigma,*,generator=None,draw_counts=None,draw_gaussian=None):
    """A row is a spectrum; independent row parameters. Optional draws support parity.

    Inputs are renderer intensities before normalization. Returns the upstream
    transform output before the final trainer standardization.
    """
    if clean.ndim!=2 or lam.shape!=clean.shape[:1] or sigma.shape!=lam.shape:
        raise ValueError("one lambda and sigma per spectrum")
    if (draw_counts is None)!=(draw_gaussian is None):
        raise ValueError("inject both draws or neither")
    if draw_counts is not None and (draw_counts.shape!=clean.shape or draw_gaussian.shape!=clean.shape):
        raise ValueError("draw shape must match spectra")
    with torch.autocast(device_type=clean.device.type,enabled=False):
        x=clean.float().clamp_min(0.)
        lam,sigma=lam.float().reshape(-1,1),sigma.float().reshape(-1,1)
        m=x.amax(dim=-1,keepdim=True)
        rate=x/torch.where(m>0,m,1.)*lam
        counts=torch.poisson(rate,generator=generator) if draw_counts is None else draw_counts.float()
        pp=counts*m/lam
        norm,lo,span=_row_minmax(pp)
        g=torch.randn(norm.shape,dtype=norm.dtype,device=norm.device,generator=generator) if draw_gaussian is None else draw_gaussian.float()
        norm2,_,_=_row_minmax(norm+g*sigma)
        return (norm2*span+lo).clamp_min(0.)

def standardize_0_100(transformed):
    """OpenAlphaDiffract's trainer-domain min/max range, not a physical rescaling."""
    z,_,_=_row_minmax(transformed.float())
    return 100.*z
