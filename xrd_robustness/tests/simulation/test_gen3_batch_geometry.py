"""No-data regression for vectorized Bragg-Brentano geometry."""
import torch

from xrd_robustness.gen3.batch_geometry import PXCViews, batch_parameters
from xrd_robustness.gen3.cw_geometry import pxc_parameters


def test_batch_geometry_matches_per_view_reference():
    t=lambda x:torch.as_tensor(x,dtype=torch.float64)
    hkl=t([[1,0,0],[1,1,0],[1,1,1],[2,1,0],[0,2,1]])
    d=t([2.12,1.9,1.7,3.6,.93]); m=t([2,2,2,2,2]); f=t([4,7,10,12,3])
    G=t([[[.08,.01,0],[.01,.15,0],[0,0,.1]], [[.1,-.02,0],[-.02,.1,0],[0,0,.2]]])
    p=PXCViews(t([.65,.12]),t([2300,10000]),t([10000,8100]),t([.12,-.2]),
               t([30,-20]),t([.015,0]),t([1,.83]),t([0,.04]),t([1,.63]),t([[0,0,1],[1,0,1]]))
    inst=dict(wavelength=1.54184,azimuth=0.,U=7.,V=-7.4,W=5.6,X=.63,Y=5.84,Z=0.)
    actual=batch_parameters(hkl,d,m,f,G,torch.tensor([0,0,1,1,1]),p,polarization=.7,**inst)
    expected=[]
    for i,s in enumerate((slice(0,2),slice(2,None))):
        expected.append(pxc_parameters(hkl[s],d[s],m[s],f[s],G[i],geometry='Bragg-Brentano',
                    pol=.7,size=float(p.size[i]),strain_equatorial=float(p.strain_eq[i]),strain_axial=float(p.strain_ax[i]),
                    zero=float(p.zero[i]),shift=float(p.shift[i]),transparency=float(p.transparency[i]),
                    rough_a=float(p.rough_a[i]),rough_b=float(p.rough_b[i]),md=float(p.texture[i]),md_axis=p.texture_axes[i],
                    **inst))
    assert torch.allclose(actual,torch.cat(expected),atol=5e-12,rtol=5e-12)
