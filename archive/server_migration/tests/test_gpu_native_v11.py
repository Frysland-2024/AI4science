from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"server_migration"),str(ROOT/"xrd_robustness/src")]
from xrd_robustness.gpu_renderer_v11 import (PreparedView,prepare_view,render_raw_batch,
    finish_view,finish_view_fast)
from xrd_robustness.gpu_renderer_v11_cuda import render_cuda_batch
from xrd_robustness.packed_peak_store import pack_train,PackedTrainStore,prepare_packed_view
from packed_cpu_fallback import render_packed_cpu_batch
from xrd_robustness.simulator_v11 import render_tch_pseudo_voigt_peaks
from xrd_robustness.simulator import SimulationGrid
from xrd_robustness.simulation_interfaces import PeakTable
from xrd_robustness.physics import PhysicsParameterSampler
from xrd_robustness.training.runner import PeakRecord,build_online_view_factory
from xrd_robustness.models.ml4pxrd_resnet1d import ML4PXRDResNet1D,ML4PXRDResNet1DConfig
from one_click_v11 import loss_js,V11_ARCHITECTURES
from train_microbatch import paired_optimizer_step
from graph_paired_step import CudaGraphPairedStep
from validation_cached_fast import cached_probabilities
from torch.nn import functional as F

def fixture():
    cfg=json.loads((ROOT/"xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json").read_text())
    factory=build_online_view_factory(PhysicsParameterSampler.from_mapping({**cfg,"run_seed":807}),cfg)[0]
    table=PeakTable(
        positions=np.array([10.01,25.0,35.0,79.98]),
        intensities=np.array([1.,.8,.6,1.2]),
        hkls=np.array([[1,0,0],[-1,0,0],[1,1,0],[1,1,1],[2,0,0]]),
        multiplicities=np.array([2,3,8,12,6]),
        reciprocal_vectors=np.array([[1.,0.,0.],[-1.,0.,0.],[1.,1.,0.],[1.,1.,1.],[2.,0.,0.]]),
        reflection_peak_indices=np.array([0,0,1,2,3]))
    return cfg,factory,table

def raw_ref(view,config):
    return render_tch_pseudo_voigt_peaks(view.positions,view.intensities,SimulationGrid().values,
        view.params.fwhm_deg,line_profile=config,crystallite_size_nm=view.size_nm,
        microstrain=view.strain,normalize=False)

def test_finish_and_packed_parameters(tmp_path):
    cfg,factory,table=fixture()
    manifest=tmp_path/"training_records.v1.jsonl"
    manifest.write_text('{"split":"train"}\n')
    source=tmp_path/"train"/"fixture.npz";source.parent.mkdir()
    np.savez(source,**{key:getattr(table,key) for key in
        ("positions","intensities","hkls","multiplicities","reciprocal_vectors","reflection_peak_indices")})
    record=PeakRecord("fixture",2,"train",source)
    pack=tmp_path/"packed"
    receipt=pack_train([record],pack,manifest)
    assert receipt["parents"]==1 and receipt["split"]=="train"
    store=PackedTrainStore(pack)
    for step in range(24):
        ref=prepare_view(factory,table,"fixture",0,step,1,cfg["line_profile"])
        fast=prepare_packed_view(factory,store["fixture"],"fixture",0,step,1,cfg["line_profile"])
        assert (ref.seed,ref.params,ref.size_nm,ref.strain)==(fast.seed,fast.params,fast.size_nm,fast.strain)
        np.testing.assert_allclose(ref.intensities,fast.intensities,rtol=1e-14,atol=0.)
        raw=raw_ref(ref,cfg["line_profile"])
        np.testing.assert_array_equal(finish_view(raw,ref),finish_view_fast(raw,fast))
        original=factory.make_pair_from_peaks(table,material_id="fixture",split="train",
            epoch=0,global_step=step,profile="train").first.xrd
        np.testing.assert_array_equal(original,finish_view_fast(raw,fast))
    with pytest.raises(ValueError,match="Non-Train"):
        pack_train([PeakRecord("bad",1,"validation",source)],tmp_path/"bad",manifest)
    with (pack/"positions.bin").open("r+b") as f:f.write(b"bad")
    with pytest.raises(ValueError,match="Corrupt"):
        PackedTrainStore(pack)

def test_packed_cpu_fallback_matches_original_pair(tmp_path):
    cfg,factory,table=fixture()
    manifest=tmp_path/"training_records.v1.jsonl"
    manifest.write_text('{"split":"train"}\n')
    source=tmp_path/"train"/"fixture.npz"
    source.parent.mkdir()
    np.savez(source,**{key:getattr(table,key) for key in
        ("positions","intensities","hkls","multiplicities","reciprocal_vectors","reflection_peak_indices")})
    record=PeakRecord("fixture",2,"train",source)
    pack=tmp_path/"packed"
    pack_train([record],pack,manifest)
    store=PackedTrainStore(pack)
    for step in (0,7):
        first,second,labels=render_packed_cpu_batch(
            factory,store,[record],cfg["line_profile"],epoch=0,step=step)
        reference=factory.make_pair_from_peaks(table,material_id="fixture",split="train",
            epoch=0,global_step=step,profile="train")
        np.testing.assert_array_equal(labels,np.array([2],dtype=np.int64))
        np.testing.assert_array_equal(first[0],reference.first.xrd)
        np.testing.assert_array_equal(second[0],reference.second.xrd)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def test_gen2_grid_overflow_uses_exact_packed_cpu_fallback(tmp_path):
    cfg,factory,table=fixture()
    manifest=tmp_path/"training_records.v1.jsonl"
    manifest.write_text('{"split":"train"}\n')
    source=tmp_path/"train"/"fixture.npz"
    source.parent.mkdir()
    np.savez(source,**{key:getattr(table,key) for key in
        ("positions","intensities","hkls","multiplicities","reciprocal_vectors","reflection_peak_indices")})
    record=PeakRecord("fixture",2,"train",source)
    pack=tmp_path/"packed"
    pack_train([record],pack,manifest)
    store=PackedTrainStore(pack)
    from gen2_physical import ParallelPhysicalPipeline
    pipeline=ParallelPhysicalPipeline(factory,store,cfg["line_profile"],workers=1,
                                      max_elements=4096,tail=True)
    try:
        actual=pipeline.render([record],0,7)
    finally:
        pipeline.close()
    reference=factory.make_pair_from_peaks(table,material_id="fixture",split="train",
        epoch=0,global_step=7,profile="train")
    assert pipeline.memory_bound_cpu_fallbacks==1
    np.testing.assert_array_equal(actual[0].cpu().numpy()[0],reference.first.xrd)
    np.testing.assert_array_equal(actual[1].cpu().numpy()[0],reference.second.xrd)
    np.testing.assert_array_equal(actual[2].cpu().numpy(),np.array([2],dtype=np.int64))


def synthetic_views():
    return [PreparedView(np.array([9.99,25.01,35.437,79.98,80.01]),
                         np.array([.7,1.2,4.1,0.,.9]),
                         SimpleNamespace(fwhm_deg=.08+.01*i),1,100.+i,.0001)
            for i in range(4)]

def test_torch_batched_cpu_edge_support():
    views=synthetic_views()
    actual=render_raw_batch(views,None,device="cpu").numpy()
    for a,v in zip(actual,views):
        np.testing.assert_array_equal(a,raw_ref(v,None))

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def test_cuda_kernel_edge_support_and_determinism():
    views=synthetic_views()
    actual=render_cuda_batch(views,None).cpu().numpy()
    np.testing.assert_array_equal(actual,render_cuda_batch(views,None).cpu().numpy())
    # Force a bounded split, but each individual view still fits.
    np.testing.assert_array_equal(actual,render_cuda_batch(views,None,max_elements=4096).cpu().numpy())
    for a,v in zip(actual,views):
        np.testing.assert_array_equal(a,raw_ref(v,None))

@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),reason="CUDA BF16 required")
@pytest.mark.parametrize("architecture",list(V11_ARCHITECTURES))
def test_graph_preserves_paired_training(architecture):
    stride,kernel=V11_ARCHITECTURES[architecture]
    torch.manual_seed(177)
    pairs=[(torch.rand(16,3501,device="cuda"),torch.rand(16,3501,device="cuda"),
            torch.randint(0,7,(16,),device="cuda")) for _ in range(3)]
    def model_and_opt():
        torch.manual_seed(187)
        m=ML4PXRDResNet1D(ML4PXRDResNet1DConfig(model_id="18",stage_transition_strides=stride,
                          residual_kernel_size=kernel)).cuda().train()
        return m,torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4)
    ref,opt=model_and_opt()
    baseline=[paired_optimizer_step(ref,opt,*p,lambda_js=25.7305,microbatch_size=16,
                  loss_fn=loss_js,torch=torch,F=F,amp=True) for p in pairs]
    new,newopt=model_and_opt()
    graph=CudaGraphPairedStep(new,newopt,*pairs[0],lambda_js=25.7305,loss_fn=loss_js,amp=True)
    results=[graph(*p) for p in pairs]
    np.testing.assert_array_equal(np.asarray(results),np.asarray(baseline))
    for (k,v),(kk,w) in zip(ref.state_dict().items(),new.state_dict().items()):
        assert k==kk and torch.equal(v,w)
    for a,b in zip(ref.parameters(),new.parameters()):
        assert torch.equal(a.grad,b.grad)

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def test_cached_validation_probabilities():
    torch.manual_seed(177)
    model=ML4PXRDResNet1D().cuda().train()
    rng=np.random.default_rng(81)
    a=rng.random((37,3501),dtype=np.float32);b=rng.random((37,3501),dtype=np.float32)
    original=cached_probabilities(model,a,b,optimized=False)
    fast=cached_probabilities(model,a,b,optimized=True)
    np.testing.assert_array_equal(original,fast)
    assert model.training


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),reason="CUDA BF16 required")
def test_graph_short_epoch_boundary_and_recreation():
    torch.manual_seed(583)
    pairs=[(torch.rand(n,3501,device="cuda"),torch.rand(n,3501,device="cuda"),
            torch.randint(0,7,(n,),device="cuda")) for n in (16,14,16,16)]
    def model_and_opt():
        torch.manual_seed(187)
        m=ML4PXRDResNet1D().cuda().train()
        return m,torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4)
    def eager(m,o,p):
        return paired_optimizer_step(m,o,*p,lambda_js=25.7305,microbatch_size=16,
                  loss_fn=loss_js,torch=torch,F=F,amp=True)
    ref,opt=model_and_opt()
    baseline=[eager(ref,opt,p) for p in pairs]
    new,newopt=model_and_opt()
    graph=None;actual=[]
    for p in pairs:
        if len(p[2])!=16:
            # The formal epoch remainder is not padded or dropped.
            graph=None
            actual.append(eager(new,newopt,p))
        else:
            if graph is None:
                graph=CudaGraphPairedStep(new,newopt,*p,lambda_js=25.7305,loss_fn=loss_js,amp=True)
            actual.append(graph(*p))
    np.testing.assert_array_equal(np.asarray(actual),np.asarray(baseline))
    for v,w in zip(ref.state_dict().values(),new.state_dict().values()):
        assert torch.equal(v,w)
