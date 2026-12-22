"""No-data regression for the bounded batched Gen3 CUDA renderer."""
import sys

import pytest
import torch

from xrd_robustness.gen3.fcj_nvrtc import lib
from xrd_robustness.gen3.ragged import RaggedCudaFCJ


@pytest.mark.skipif(
    sys.platform != 'win32' or not torch.cuda.is_available()
    or not (lib / 'nvrtc64_120_0.dll').is_file(),
    reason='requires local Windows CUDA NVRTC',
)
def test_ragged_fcj_retains_exact_order_and_rejects_over_capacity():
    impl = RaggedCudaFCJ()
    dev = impl.dev
    x = torch.arange(3500, device=dev, dtype=torch.float32)*.02+10
    a = torch.tensor([[9.990, 3.5, 1.5, 7.0], [29.882, 8., 2., 5.], [79.991, 8.2, 5.1, 9.]],
                     device=dev, dtype=torch.float32)
    repeated = a.repeat(90,1)
    b = repeated.clone()
    b[:,0] += torch.linspace(0,4,len(b),device=dev)
    empty = a[:0]
    shl = .062758768126
    expected = torch.stack([impl.render(x,r,shl) for r in (a,empty,b)])
    joined=torch.cat((a,b))
    actual=impl.render_ragged(x,joined,[len(a),0,len(b)],shl)
    assert torch.equal(expected,actual)
    assert torch.equal(impl.render_ragged(x,empty,[0,0],shl),x.new_zeros((2,len(x))))
    for counts, capacity in (([len(a),len(b)],len(joined)-1),([len(a)],len(joined))):
        with pytest.raises(ValueError,match='capacity'):
            impl.render_ragged(x,joined,counts,shl,capacity=capacity)
