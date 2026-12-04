"""Experimental V11 Train-only batched renderer. CPU reference is untouched.

Geometry and virtual-grid area normalization follow simulator_v11 exactly.
NumPy parameter, background and detector RNG are deliberately retained. This
is a hybrid candidate, not an authorized production renderer or new protocol.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch

from .simulator import SimulationGrid, _max_normalize
from .simulator_v11 import resolve_line_profile, sample_line_profile_parameters
from .preferred_orientation import (apply_preferred_orientation,
    resolve_preferred_orientation, march_dollase_factor)
from .measurement_models import generate_background_profile, apply_noise_model
from .perturbation_strategy import PerturbationContext


@dataclass
class PreparedView:
    positions: np.ndarray
    intensities: np.ndarray
    params: object
    seed: int
    size_nm: float
    strain: float


def orientation_fast(table, params):
    """Same weighted reflection-family mean; vectorized, not point scaling."""
    if not params.preferred_orientation_active:
        return table.intensities
    params = resolve_preferred_orientation(table, params)
    matching = table._hkl_to_indices[tuple(params.preferred_hkl)]
    v = table.reciprocal_vectors
    axis = v[matching[0]] / np.linalg.norm(v[matching[0]])
    units = v / np.linalg.norm(v, axis=1, keepdims=True)
    factors = march_dollase_factor(units @ axis, params.march_parameter)
    weights = table.multiplicities.astype(np.float64)
    idx = table.reflection_peak_indices
    denominator = np.bincount(idx, weights=weights, minlength=len(table.positions))
    numerator = np.bincount(idx, weights=factors * weights, minlength=len(table.positions))
    if np.any(denominator <= 0):
        raise ValueError("Missing reflection family")
    result = table.intensities * (numerator / denominator)
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("Invalid orientation")
    return result


def prepare_view(factory, table, material_id, epoch, step, view_id, config,
                 *, fast_orientation=False):
    context = PerturbationContext(material_id=material_id, split="train",
        epoch=epoch, global_step=step, view_id=view_id, profile="train")
    state = factory.strategy.sample_state(context)
    draw = factory.strategy.sample_parameters(state, context)
    params = resolve_preferred_orientation(table, draw.parameters)
    if fast_orientation:
        areas = orientation_fast(table, params)
    elif params.preferred_orientation_active:
        areas, params, _ = apply_preferred_orientation(table, params)
    else:
        areas = table.intensities
    sampled = sample_line_profile_parameters(config, rng_seed=draw.rng_seed)
    return PreparedView(table.positions + params.delta_2theta_deg, areas, params,
                        draw.rng_seed, sampled["crystallite_size_nm"], sampled["microstrain"])


@torch.no_grad()
def render_raw_batch(views, line_profile, *, device="cuda", precision="float64",
                     max_elements=1_000_000, grid=SimulationGrid(),
                     deterministic=True):
    """Batched local-support TCH renderer, bounded temporary tensor storage.

    All virtual bins (including outside observation window) contribute to area.
    GPU scatter accumulation is deterministic when requested; original order
    and CPU renderer remain available. Float32 is an experimental fast path.
    """
    if not views or max_elements < 4096 or precision not in ("float64","float32"):
        raise ValueError("Invalid renderer options")
    cfg = resolve_line_profile(line_profile)
    axis = grid.values
    step = float(axis[1] - axis[0])
    n = len(axis)
    count = np.asarray([len(v.positions) for v in views], dtype=np.int64)
    if not count.sum():
        return torch.zeros((len(views), n), dtype=torch.float32, device=device)
    center_np = np.concatenate([v.positions for v in views])
    area_np = np.concatenate([v.intensities for v in views])
    if (not np.isfinite(center_np).all() or not np.isfinite(area_np).all()
        or np.any(area_np < 0) or np.any((center_np[area_np>0] <= 0)|(center_np[area_np>0]>=180))):
        raise ValueError("Invalid peak geometry")
    # Transfer one packed array instead of many per-view/per-peak transfers.
    rows = np.repeat(np.arange(len(views),dtype=np.int64),count)
    attrs = np.asarray([[v.params.fwhm_deg,v.size_nm,v.strain] for v in views],dtype=np.float64)
    if not np.isfinite(attrs).all() or np.any(attrs[:,:2]<=0) or np.any(attrs[:,2]<0):
        raise ValueError("Invalid line profile parameters")
    packed = np.column_stack((center_np,area_np,attrs[rows]))
    valid = area_np > 0
    rows = torch.as_tensor(rows[valid],device=device)
    a = torch.as_tensor(packed[valid],device=device,dtype=torch.float64)
    out_dtype = torch.float64 if precision=="float64" else torch.float32
    out = torch.zeros(len(views)*n,device=device,dtype=out_dtype)
    if not len(a):
        return out.reshape(len(views),n).float()
    center,area,base,size,strain = a.unbind(1)
    theta = center*(math.pi/360)
    tan = torch.tan(theta)
    hg = (cfg["caglioti_u_deg2"]*tan*tan + cfg["caglioti_v_deg2"]*tan + base**2).sqrt()
    bs = (cfg["scherrer_shape_factor"]*cfg["wavelength_angstrom"]/(size*10*torch.cos(theta)))*(180/math.pi) if cfg["use_scherrer"] else 0.
    bl = (4*strain*tan)*(180/math.pi) if cfg["use_microstrain"] else 0.
    hl = torch.zeros_like(hg)+bs+bl
    h = (hg**5+2.69269*hg**4*hl+2.42843*hg**3*hl**2+4.47163*hg**2*hl**3+0.07842*hg*hl**4+hl**5)**0.2
    h = torch.where(hl<=1e-15,hg,h)
    r=hl/h
    eta=(1.36603*r-0.47719*r**2+0.11116*r**3).clamp(0,1)
    eta=torch.where(hl<=1e-15,0.,eta)
    radius=cfg["truncate_fwhm"]*h
    first=torch.floor((center-radius-float(axis[0]))/step).long()
    last=torch.ceil((center+radius-float(axis[0]))/step).long()
    width=int((last-first+1).max().item())
    if width>max_elements or width<=0:
        raise RuntimeError("Virtual support exceeds bounded renderer capacity")
    chunk=max(1,max_elements//width)
    off=torch.arange(width,device=device)
    previous=torch.are_deterministic_algorithms_enabled()
    warn_only=torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        if deterministic and not previous:
            torch.use_deterministic_algorithms(True)
        for start in range(0,len(a),chunk):
            sl=slice(start,start+chunk)
            ix=first[sl,None]+off[None,:]
            support=ix<=last[sl,None]
            # Form offsets in FP64 to protect bin boundary and center precision.
            z=((float(axis[0])+ix.to(torch.float64)*step-center[sl,None])/h[sl,None]).to(out_dtype)
            hh=h[sl,None].to(out_dtype)
            ee=eta[sl,None].to(out_dtype)
            z2=z*z
            g=(math.sqrt(4*math.log(2)/math.pi)/hh)*torch.exp(-4*math.log(2)*z2)
            l=2/(math.pi*hh*(1+4*z2))
            kernel=((1-ee)*g+ee*l)*support
            integral=kernel.sum(1,keepdim=True)*step
            kernel=kernel*(area[sl,None].to(out_dtype)/integral)
            visible=support & (ix>=0) & (ix<n)
            target=rows[sl,None]*n+ix.clamp(0,n-1)
            # Avoid a nonzero mask compaction synchronization for every chunk.
            out.scatter_add_(0,target.reshape(-1),(kernel*visible).reshape(-1))
    finally:
        if deterministic and not previous:
            torch.use_deterministic_algorithms(False,warn_only=warn_only)
    return out.reshape(len(views),n).float()


def finish_view(raw, view, grid=SimulationGrid()):
    """Reuse original background/noise functions and NumPy RNG sequence.

    CPU renderer returns float32 BEFORE reference scaling. Preserve this
    boundary; no new RNG distribution or altered normalization is introduced.
    """
    p=view.params
    if p.noise_stage!="before_normalization":
        raise ValueError("Experimental backend only supports V11 pre-normalization noise")
    signal=np.asarray(raw,dtype=np.float64)
    peak=float(np.max(signal))
    if peak>0:signal=signal/peak
    rng=np.random.default_rng(view.seed)
    background,_=generate_background_profile(grid.values,
        p.background_to_peak_ratio if p.background_active else 0.,
        model=p.background_type,order=p.background_order,variation=p.background_variation,
        anchor_count=p.background_anchor_count,length_scale=p.background_gp_length_scale,
        floor_fraction=p.background_floor_fraction,rng=rng)
    signal=signal+background
    if p.noise_active:
        signal,_=apply_noise_model(signal,rng=rng,model=p.noise_model,
            gaussian_std=p.noise_std_ratio,poisson_count_scale=p.poisson_count_scale,
            electronic_noise_std=p.electronic_noise_std_ratio,
            electronic_noise_std_counts=p.electronic_noise_std_counts)
    return _max_normalize(np.clip(signal,0.,None))


def render_pairs(factory, rows, tables, epoch, step, config, *,
                 precision="float64", fast_orientation=False, device="cuda",
                 deterministic=True):
    """Return same-parent views in original parent order (experimental)."""
    views=[prepare_view(factory,tables[r.material_id],r.material_id,epoch,step,v,config,
                        fast_orientation=fast_orientation)
           for v in (1,2) for r in rows]
    raw=render_raw_batch(views,config,device=device,precision=precision,
                         deterministic=deterministic).cpu().numpy()
    finished=np.stack([finish_view(a,v) for a,v in zip(raw,views,strict=True)])
    n=len(rows)
    return finished[:n],finished[n:],np.asarray([r.label for r in rows],dtype=np.int64)


# Cached grid-dependent powers are immutable. All per-view RNG calls remain
# in the original order, including a zero-amplitude polynomial background.
from functools import lru_cache
from .measurement_models import (_normalized_axis, _normalize_nonnegative_shape,
                                 _gaussian_process_shape)


@lru_cache(maxsize=16)
def _background_powers(grid, order):
    axis = _normalized_axis(grid.values)
    centered = 2.0 * axis - 1.0
    powers = np.vstack([centered**power for power in range(order+1)])
    powers.setflags(write=False)
    return powers


@lru_cache(maxsize=8)
def _normalized_grid(grid):
    axis=_normalized_axis(grid.values)
    axis.setflags(write=False)
    return axis


def finish_view_fast(raw, view, grid=SimulationGrid()):
    """Exact CPU nuisance candidate without unused diagnostic calculations.

    Preserve arithmetic ordering, NumPy generator, and the existing FP32
    renderer boundary. Do not skip zero-amplitude background RNG draws.
    """
    p=view.params
    p.validate()
    if p.noise_stage!="before_normalization":
        raise ValueError("Unsupported noise stage")
    signal=np.asarray(raw,dtype=np.float64)
    if not np.isfinite(signal).all() or np.any(signal<0):
        raise ValueError("Invalid raw intensity")
    peak=float(np.max(signal))
    if peak>0:signal=signal/peak
    rng=np.random.default_rng(view.seed)
    order=int(p.background_order)
    variation=float(p.background_variation)
    amplitude=p.background_to_peak_ratio if p.background_active else 0.
    if p.background_type=="flat":
        raw_shape=np.ones_like(signal)
    elif p.background_type=="polynomial":
        coef=np.zeros(order+1,dtype=np.float64)
        for i,c in enumerate((0.8,0.15,0.05)):
            if i<=order:coef[i]=c
        if variation>0.:
            scales=np.asarray([0.10 if i==0 else 0.12/(i+1.) for i in range(order+1)],
                              dtype=np.float64)
            coef+=rng.normal(0.,variation*scales)
        raw_shape=np.sum(coef[:,None]*_background_powers(grid,order),axis=0)
    elif p.background_type=="gaussian_process":
        raw_shape=_gaussian_process_shape(_normalized_grid(grid),variation=variation,
            anchor_count=int(p.background_anchor_count),
            length_scale=float(p.background_gp_length_scale),rng=rng)
    else:raise ValueError("Unsupported background model")
    shape=_normalize_nonnegative_shape(raw_shape)
    floor=float(p.background_floor_fraction)
    signal=signal+float(amplitude)*(floor+(1.-floor)*shape)
    if p.noise_active:
        if p.noise_model=="additive_gaussian":
            if p.electronic_noise_std_counts>0:raise ValueError("Invalid count noise")
            signal=signal+rng.normal(0.,float(p.noise_std_ratio),size=signal.shape)
        elif p.noise_model in ("poisson","poisson_gaussian"):
            scale=float(p.poisson_count_scale)
            counts=rng.poisson(np.clip(signal,0.,None)*scale)
            readout=(rng.normal(0.,float(p.electronic_noise_std_counts),size=signal.shape)
                     if p.electronic_noise_std_counts>0 else np.zeros(signal.shape,dtype=np.float64))
            signal=(counts.astype(np.float64)+readout)/scale
            legacy=(rng.normal(0.,float(p.electronic_noise_std_ratio),size=signal.shape)
                    if p.electronic_noise_std_ratio>0 else np.zeros(signal.shape,dtype=np.float64))
            signal+=legacy
        else:raise ValueError("Unsupported noise model")
    return _max_normalize(np.clip(signal,0.,None))
