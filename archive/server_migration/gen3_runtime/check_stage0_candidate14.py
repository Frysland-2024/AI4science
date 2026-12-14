"""Owner Train-14 nominal comparison at candidate parameters; no training/evaluation."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.signal import find_peaks, peak_widths
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from fcj_nvrtc import FixedCudaFCJ
from alpha_dynamic_noise import standardize_0_100
from cw_geometry import pxc_parameters, cheb_background
from run_pilot1000 import sha,ensure,put
from verify_reflection_only import OWNER14_SHA

w=Path(__file__).resolve().parent
p=w/'stage0_train14_native'
m=w/'receipts/HEALTH_GATE_14_TRAIN_PARENT_MANIFEST.json'
assert sha(m)==OWNER14_SHA
meta=json.loads((p/'NATIVE_REFERENCE_RECEIPT.json').read_text())
assert meta['manifest_sha256']==OWNER14_SHA and len(meta['cases'])==28 and meta['scope']=='train'
ensure()
g=FixedCudaFCJ(); dev=g.dev
tensor=lambda x:torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float64,device=dev)

def rel(x,y):
    return float(np.abs(x-y).sum()/np.abs(y).sum())
def peaks(x,y):
    idx,_=find_peaks(y,prominence=.001*np.max(y))
    idx=idx[np.argsort(-y[idx],kind='stable')[:5]]
    width=peak_widths(y,idx,rel_height=.5)[0]*.02 if len(idx) else []
    return [(int(i),float(f)) for i,f in zip(idx,width,strict=True)]

byid={}
for item in meta['cases']:
    file=p/item['reference']
    assert sha(file)==item['reference_sha256']
    slot=byid.setdefault(item['material_id'],{})
    slot[item['guard_upper_deg']]=item
fig,axes=plt.subplots(7,2,figsize=(15,15),sharex=True,layout='constrained')
results=[]
for a,row in zip(axes.flat,json.loads(m.read_text())['parents'],strict=True):
    ensure()
    mid=row['material_id']; spec=byid[mid][130]; wide_spec=byid[mid][160]
    assert spec['parent_record_sha256']==wide_spec['parent_record_sha256']==row['record_sha256']
    with np.load(p/spec['reference'],allow_pickle=False) as n,np.load(p/wide_spec['reference'],allow_pickle=False) as wide:
        x,y,b,G,ins=map(n.__getitem__,('axis','ycalc','background','metric','instrument'))
        guard=wide['ycalc']
        ref=n['reflection']
    q=w/'pilot_130_train1000'/'outputs'/mid
    chk=json.loads((q/'checked.json').read_text())
    assert sha(q/'reflections.npz')==chk['npz_sha256'] and chk['record_sha256']==row['record_sha256']
    with np.load(q/'reflections.npz',allow_pickle=False) as cached:
        hkl,d,mult,fsq,metric=map(cached.__getitem__,('hkl','d','multiplicity','fsq','reciprocal_metric'))
    assert np.array_equal(hkl,ref[:,:3]) and np.array_equal(mult,ref[:,3])
    assert np.array_equal(d,ref[:,4]) and np.array_equal(fsq,ref[:,9]) and np.array_equal(metric,G)
    angles=tensor(x)
    kw=dict(zip(('U','V','W','X','Y','Z','pol','azimuth'),ins[:8].tolist(),strict=True))
    refl=pxc_parameters(*map(tensor,(hkl,d,mult,fsq,metric)),wavelength=1.54184,
        geometry='Bragg-Brentano',size=.65,strain_equatorial=2300.,strain_axial=10000.,
        rough_a=1.,rough_b=0.,md=1.,zero=0.,shift=0.,transparency=0.,**kw)
    base=cheb_background(angles,[1.,0.,0.]).cpu().numpy()
    guess=g.render(angles.float(),refl.float().contiguous(),float(ins[8])).cpu().numpy()+base
    assert np.isfinite(guess).all() and np.ptp(guess)>0
    yn,gn=standardize_0_100(tensor(np.stack([y,guess]))).cpu().numpy()
    pk=peaks(x,y-b)
    inds=[i for i,_ in peaks(x,guess-base)]
    gpk,_=find_peaks(guess-base)
    qa=peak_widths(guess-base,gpk,rel_height=.5)[0]*.02
    widths=dict(zip(gpk,qa,strict=True))
    strong=[]
    for i,f in pk:
        j=int(gpk[np.argmin(np.abs(gpk-i))])
        strong.append(dict(native_2theta=float(x[i]),gpu_2theta=float(x[j]),abs_delta_deg=float(abs(x[j]-x[i])),
          native_prominence_fwhm_deg=f,gpu_prominence_fwhm_deg=float(widths[j]),also_gpu_top5=j in inds))
    val=dict(material_id=mid,system=row['system'],strong_peaks=strong,
      native_gpu_relative_l1=rel(guess,y),normalized_max_abs=float(np.max(np.abs(yn-gn))),
      baseline_max_abs=float(np.max(np.abs(base-b))),candidate_guard130_vs160_relative_l1=rel(y-b,guard-b),
      candidate_exact_nominal_grid_and_normalization=bool(np.allclose(x,10+.02*np.arange(3500),rtol=0.,atol=1e-10)
         and yn.min()==gn.min()==0. and np.allclose([yn.max(),gn.max()],[100.,100.],atol=1e-5,rtol=0.)))
    results.append(val)
    a.plot(x,yn,'k-',lw=.95,label='native GSAS-II')
    a.plot(x,gn,'--',lw=.65,color='#c53654',label='CUDA FCJ')
    a.set_ylim(-5,108)
    a.set_title(f"{row['system']}  |  {mid}  |  {row['complexity_selection']}",fontsize=10)
    if a is axes.flat[0]:a.legend(fontsize=8,loc='upper right')
fig.supxlabel('2θ (°)');fig.supylabel('Intensity (0–100, identical normalization)')
fig.suptitle('Train-only Cu nominal candidate: native GSAS-II vs CUDA',fontsize=16)
png=p/'gen3_stage0_sim_overlay_candidate.png';fig.savefig(png,dpi=160);plt.close(fig)
summary=dict(scope='Train only; candidate nominal overlay, not formal Stage 0 or three-view gate',
  manifest_sha256=OWNER14_SHA,figure=png.name,figure_sha256=sha(png),case_count=len(results),
  worst_normalized_max_abs=max(z['normalized_max_abs'] for z in results),
  worst_guard130_vs160=max(z['candidate_guard130_vs160_relative_l1'] for z in results),
  worst_native_gpu_relative_l1=max(z['native_gpu_relative_l1'] for z in results),
  worst_baseline_max_abs=max(z['baseline_max_abs'] for z in results),
  peak_max_abs_delta_deg=max(q['abs_delta_deg'] for z in results for q in z['strong_peaks']),
  width_median_abs_delta_deg=float(np.median([abs(q['native_prominence_fwhm_deg']-q['gpu_prominence_fwhm_deg'])
                                          for z in results for q in z['strong_peaks']])),
  all_nominal_grid_and_normalization=all(z['candidate_exact_nominal_grid_and_normalization'] for z in results),
  cases=results)
put(p/'CANDIDATE_CUDA_REPORT.json',summary)
print({k:v for k,v in summary.items() if k!='cases'})
