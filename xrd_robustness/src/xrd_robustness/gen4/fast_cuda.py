# Copyright 2010, UChicago Argonne, LLC, Operator of Argonne National Laboratory. All rights reserved.
# Gen4 accelerated forward-only port reusing verified Gen3 CUDA kernels. See gen3/LICENSE_GSASII.txt.
"""Gen4 zero-loss GPU engineering speedups ported from Gen3 Stage 0 throughput release.

Provides:
  1. FastRaggedCudaFCJ: warp-level __ballot_sync + __popc parallel tile compaction
     CUDA kernel (exact port of Gen3 cuda_batched.py) with device_offset reuse and
     reusable GPU scratch workspace (zero per-step large allocation churn).
  2. fast_batch_parameters: exact Gen3 Bragg-Brentano PXC geometry accepting a
     precomputed metric_det_root tensor (avoids redundant per-view linalg.det).
  3. Gen4NominalCache & build_gen4_nominal_cache: lossless precomputed View-0 nominal
     spectra for Train parents, bound by SHA-256 to PACKED_RECEIPT.json and Gen3 physics.
  4. Gen4TrajectoryPrefetch: single-thread persistent CPU prefetcher overlapping mmap
     loading, reflection packing, pinned-memory staging, and nominal View-0 slicing
     behind GPU forward/backward execution.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Callable, Sequence

import numpy as np
import torch

from xrd_robustness.gen3.batch_geometry import PXCViews
from xrd_robustness.gen3.fcj_nvrtc import FixedCudaFCJ, I, P, Q, S, check, func, lib as nvrtc_lib
from xrd_robustness.gen3 import alpha_noise, batch_geometry, cu_candidate_profiles, keyed_noise

from .physics import GRID_BINS, PROFILES

WARP_BALLOT_CODE = r"""
extern "C" __global__ void render_ragged_ballot(const float* x,int nx,const float* meta,const int* nq,
        const float* shifts,const float* weights,const int* offsets,float* y) {
    int row=blockIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x;
    int end_j=min(nx-1,(int)((blockIdx.x+1)*blockDim.x-1));
    int begin_j=blockIdx.x*blockDim.x;
    float lo=x[begin_j],hi=x[end_j],value=0.f;
    float a=x[min(j,nx-1)];
    __shared__ int active[128];
    __shared__ unsigned masks[4];
    for(int r=offsets[row];r<offsets[row+1];r+=128) {
        int i=r+threadIdx.x;
        const bool keep=i<offsets[row+1] && lo<meta[8*i+2] && hi>=meta[8*i+1];
        const int l=threadIdx.x&31, warp=threadIdx.x>>5;
        const unsigned bits=__ballot_sync(0xffffffffU,keep);
        if(l==0)masks[warp]=bits;
        __syncthreads();
        const int count=__popc(masks[0])+__popc(masks[1])+__popc(masks[2])+__popc(masks[3]);
        int prefix=0;
        #pragma unroll
        for(int k=0;k<4;++k) if(k<warp)prefix+=__popc(masks[k]);
        if(keep)active[prefix+__popc(bits&((1U<<l)-1U))]=i;
        __syncthreads();
        if(j<nx) for(int k=0;k<count;++k) {
            int i=active[k];
            const float *m=meta+8*i;
            if(a<m[1] || a>=m[2])continue;
            const float center100=100.f*m[0];
            const float z0=(a-m[0])*100.f+center100;
            float term=0.f;
            for(int q=0;q<nq[i];++q) {
                float z=z0-shifts[MAXQ*i+q], z2=z*z;
                float f=m[3]/(m[5]+4.f*z2)+m[4]*expf(fmaxf(-20.f,m[6]*z2));
                term+=weights[MAXQ*i+q]*f;
            }
            value+=m[7]*term;
        }
        __syncthreads();
    }
    if(j<nx)y[row*nx+j]=value;
}
"""


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def gen3_physics_binding() -> dict[str, str]:
    """Cryptographic fingerprint of the exact mature Gen3 physics modules used by Gen4."""
    files = {
        "cu_candidate_profiles.py": Path(cu_candidate_profiles.__file__),
        "batch_geometry.py": Path(batch_geometry.__file__),
        "keyed_noise.py": Path(keyed_noise.__file__),
        "alpha_noise.py": Path(alpha_noise.__file__),
        "fcj_cuda.cu": Path(alpha_noise.__file__).with_name("fcj_cuda.cu"),
    }
    return {k: _file_sha256(p) for k, p in files.items()}


class FastRaggedCudaFCJ(FixedCudaFCJ):
    """Warp-ballot parallel CUDA FCJ renderer with reusable GPU scratch workspace.

    Preserves exact floating-point accumulation order (no atomics, --fmad=false) so
    outputs are bit-identical to Gen3's verified cuda_batched.RaggedCudaFCJ.
    """

    def __init__(self, device: str = "cuda:0") -> None:
        super().__init__(device)
        nv = C.WinDLL(str(nvrtc_lib / "nvrtc64_120_0.dll"))
        fcj_cu = Path(alpha_noise.__file__).with_name("fcj_cuda.cu")
        code = fcj_cu.read_bytes() + WARP_BALLOT_CODE.encode()
        p = P()
        check(
            func(nv, "nvrtcCreateProgram", [C.POINTER(P), Q, Q, I, P, P]),
            C.byref(p),
            code,
            b"gen4_ragged_fcj_ballot.cu",
            0,
            None,
            None,
        )
        cc = torch.cuda.get_device_capability(self.dev)
        flags = (Q * 3)(f"--gpu-architecture=compute_{cc[0]}{cc[1]}".encode(), b"--std=c++14", b"--fmad=false")
        rc = func(nv, "nvrtcCompileProgram", [P, I, C.POINTER(Q)])(p, len(flags), flags)
        if rc:
            n = S()
            check(func(nv, "nvrtcGetProgramLogSize", [P, C.POINTER(S)]), p, C.byref(n))
            log = C.create_string_buffer(n.value)
            check(func(nv, "nvrtcGetProgramLog", [P, P]), p, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        n = S()
        check(func(nv, "nvrtcGetPTXSize", [P, C.POINTER(S)]), p, C.byref(n))
        ptx = C.create_string_buffer(n.value)
        check(func(nv, "nvrtcGetPTX", [P, P]), p, ptx)
        check(func(nv, "nvrtcDestroyProgram", [C.POINTER(P)]), C.byref(p))
        self.batch_mod = P()
        check(func(self.drv, "cuModuleLoadData", [C.POINTER(P), P]), C.byref(self.batch_mod), ptx)
        self.batch_kernel = P()
        check(
            func(self.drv, "cuModuleGetFunction", [C.POINTER(P), P, Q]),
            C.byref(self.batch_kernel),
            self.batch_mod,
            b"render_ragged_ballot",
        )
        self._ws_cap = 0
        self._ws_meta: torch.Tensor | None = None
        self._ws_nq: torch.Tensor | None = None
        self._ws_shifts: torch.Tensor | None = None
        self._ws_weights: torch.Tensor | None = None

    def _workspace(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if n > self._ws_cap:
            alloc = max(n, min(393216, max(16384, n + (n // 4))))
            self._ws_meta = torch.empty((alloc, 8), dtype=torch.float32, device=self.dev)
            self._ws_nq = torch.empty((alloc,), dtype=torch.int32, device=self.dev)
            self._ws_shifts = torch.empty((alloc, 200), dtype=torch.float32, device=self.dev)
            self._ws_weights = torch.empty((alloc, 200), dtype=torch.float32, device=self.dev)
            self._ws_cap = alloc
        assert self._ws_meta is not None and self._ws_nq is not None
        assert self._ws_shifts is not None and self._ws_weights is not None
        return (
            self._ws_meta[:n],
            self._ws_nq[:n],
            self._ws_shifts[:n],
            self._ws_weights[:n],
        )

    def render_ragged(
        self,
        x: torch.Tensor,
        refl: torch.Tensor,
        counts: Sequence[int],
        shl: float,
        *,
        capacity: int = 196608,
        device_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            not isinstance(counts, (tuple, list))
            or not counts
            or len(counts) > 65535
            or any(type(c) is not int or c < 0 for c in counts)
            or sum(counts) != len(refl)
            or len(refl) > capacity
            or x.ndim != 1
            or len(x) == 0
            or refl.shape != (len(refl), 4)
            or any(t.device != self.dev or t.dtype != torch.float32 or not t.is_contiguous() for t in (x, refl))
        ):
            raise ValueError("invalid ragged CUDA workload or capacity overflow (no dropping allowed)")
        n = len(refl)
        if not n:
            return x.new_zeros((len(counts), len(x)))
        offset = (
            torch.from_numpy(np.cumsum([0] + list(counts), dtype=np.int32))
            .pin_memory()
            .to(self.dev, non_blocking=True)
            if device_offset is None
            else device_offset
        )
        meta, nq, shifts, weights = self._workspace(n)
        self._call("prepare_fcj", n, refl, n, float(shl), self.table, meta, nq, shifts, weights)
        y = x.new_empty((len(counts), len(x)))
        args = [x, len(x), meta, nq, shifts, weights, offset, y]
        args = [P(z.data_ptr()) if isinstance(z, torch.Tensor) else I(z) for z in args]
        v = (P * len(args))(*(C.addressof(a) for a in args))
        check(
            self.launch,
            self.batch_kernel,
            (len(x) + 127) // 128,
            len(counts),
            1,
            128,
            1,
            1,
            0,
            torch.cuda.current_stream(self.dev).cuda_stream,
            v,
            None,
        )
        return y


def fast_batch_parameters(
    hkl: torch.Tensor,
    d: torch.Tensor,
    multi: torch.Tensor,
    f2: torch.Tensor,
    metric: torch.Tensor,
    view_index: torch.Tensor,
    views: PXCViews,
    *,
    wavelength: float,
    polarization: float,
    azimuth: float,
    U,
    V,
    W,
    X,
    Y,
    Z,
    metric_det_root: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Gen3 Bragg-Brentano PXC geometry with optional precomputed metric_det_root."""
    n = d.numel()
    b = metric.shape[0]
    if (
        d.shape != (n,)
        or hkl.shape != (n, 3)
        or multi.shape != d.shape
        or f2.shape != d.shape
        or metric.shape != (b, 3, 3)
        or view_index.shape != (n,)
        or view_index.dtype != torch.int64
        or views.texture_axes.shape != (b, 3)
        or any(getattr(views, k).shape != (b,) for k in vars(views) if k != "texture_axes")
    ):
        raise ValueError("malformed reflection/view buffers")
    sel = lambda a: a.index_select(0, view_index)
    rad = 180.0 / math.pi
    bragg = 2.0 * (wavelength / (2.0 * d)).asin() * rad
    r = bragg / rad
    t = (
        bragg
        - 0.09 / (math.pi * 200.0) * (4.0 * sel(views.shift) * (r / 2.0).cos() + 100.0 * sel(views.transparency) * r.sin())
        + sel(views.zero)
    ) / (2.0 * rad)
    center = (2.0 * rad) * t
    tan = t.tan()
    ct = t.cos()
    sn = t.sin()
    G = sel(metric)
    Hv = torch.bmm(hkl.unsqueeze(1), G).squeeze(1)
    hh = (Hv * hkl).sum(1)
    strain_cos = (Hv[:, 2].square() / (hh * G[:, 2, 2])).clamp(0.0, 1.0)
    size = sel(views.size)
    eq, ax = sel(views.strain_eq), sel(views.strain_ax)
    sa = 1.8 * wavelength / (math.pi * size * ct)
    sb = 0.018 * eq * ax * tan / (math.pi * (eq.square() * strain_cos + ax.square() * (1.0 - strain_cos)).sqrt())
    gather = lambda x: sel(x) if isinstance(x, torch.Tensor) else x
    U, V, W, X, Y, Z = map(gather, (U, V, W, X, Y, Z))
    sig = (U * tan.square() + V * tan + W).clamp_min(0.001)
    gam = (X / ct + Y * tan + (sa + sb) + Z).clamp_min(0.001)
    ca = math.cos(azimuth / rad) ** 2
    cb = 1.0 - ca
    pola = ((1.0 - polarization) * ca + polarization * cb) * (2.0 * t).cos().square() + (1.0 - polarization) * cb + polarization * ca
    lor = 1.0 / (2.0 * sn.square() * ct)
    orient = sel(views.texture_axes)
    A = torch.bmm(orient.unsqueeze(1), G).squeeze(1)
    cs = ((Hv * orient).sum(1).square() / (hh * (A * orient).sum(1))).clamp(0.0, 1.0)
    md = sel(views.texture)
    pore = (md.square() * cs + (1.0 - cs) / md).pow(-1.5)
    a, b_r = sel(views.rough_a), sel(views.rough_b)
    rough = (a + (1.0 - a) * (-b_r / sn).exp()) / (a + (1.0 - a) * (-b_r).exp())
    det_r = torch.linalg.det(metric).sqrt() if metric_det_root is None else metric_det_root
    amp = sel(det_r) * multi * pola * lor * pore * rough * f2
    return torch.stack((center, sig, gam, amp), dim=1)


def cpu_pack_rows(rows) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Pack Gen4Row reflections + multi-task targets into contiguous pinned CPU tensors."""
    gathered = np.concatenate([r.reflections for r in rows])
    packed = np.empty((len(gathered), 6), dtype=np.float64)
    packed[:, :3] = gathered["hkl"]
    packed[:, 3] = gathered["d"]
    packed[:, 4] = gathered["fsq"]
    packed[:, 5] = gathered["mult"]
    metrics = np.stack([r.metric for r in rows]).astype(np.float64, copy=False)
    labels_cs = np.array([r.label_cs for r in rows], dtype=np.int64)
    labels_sg = np.array([r.label_sg for r in rows], dtype=np.int64)
    base_lp = np.stack([r.lattice_params for r in rows]).astype(np.float32, copy=False)
    lens = [len(r.reflections) for r in rows]
    pin = torch.cuda.is_available()
    t_bulk = torch.from_numpy(packed)
    t_met = torch.from_numpy(np.ascontiguousarray(metrics))
    t_cs = torch.from_numpy(labels_cs)
    t_sg = torch.from_numpy(labels_sg)
    t_lp = torch.from_numpy(np.ascontiguousarray(base_lp))
    if pin:
        t_bulk = t_bulk.pin_memory()
        t_met = t_met.pin_memory()
        t_cs = t_cs.pin_memory()
        t_sg = t_sg.pin_memory()
        t_lp = t_lp.pin_memory()
    return (t_bulk, t_met, t_cs, t_sg, t_lp, lens)


def build_gen4_nominal_cache(
    destination: str | Path,
    store,
    panel,
    *,
    batch_size: int = 64,
    seed: int = 20261209,
    active: Callable[[], bool] | None = None,
) -> dict:
    """Precompute exact View-0 nominal spectra for all Gen4 Train parents (Gen3-equivalent speedup)."""
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    rows = store.rows["train"]
    n = len(rows)
    out_path = dest / "train_nominal.npy"
    arr = np.lib.format.open_memmap(out_path, mode="w+", dtype="float32", shape=(n, GRID_BINS))
    t0 = time.monotonic()
    for start in range(0, n, batch_size):
        if active is not None and not active():
            raise RuntimeError("Gen4 nominal cache build interrupted")
        stop = min(start + batch_size, n)
        batch = store.get("train", range(start, stop))
        res = panel.render_views(batch, [(0, "nominal")], 0, 0, seed=seed)
        if not np.array_equal(res.labels_cs.cpu().numpy(), [r.label_cs for r in batch]):
            raise ValueError("nominal cache CS label alignment mismatch")
        arr[start:stop] = res.views[0].cpu().numpy()
    arr.flush()
    del arr
    receipt = {
        "schema": "ai4science.gen4.train_nominal_gen3_physics.v1",
        "scope": "train_only_gpu_nominal_spectra",
        "subjects": n,
        "grid_bins": GRID_BINS,
        "packed_index_hash": store.index_hash,
        "packed_receipt_sha256": _file_sha256(store.root / "PACKED_RECEIPT.json"),
        "physics_binding": gen3_physics_binding(),
        "size": out_path.stat().st_size,
        "sha256": _file_sha256(out_path),
        "wall_s": round(time.monotonic() - t0, 3),
    }
    (dest / "NOMINAL_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


class Gen4NominalCache:
    """Verified memory-mapped reader for Gen4 Train View-0 nominal spectra."""

    def __init__(self, directory: str | Path, store, *, verify_sha256: bool = True) -> None:
        self.root = Path(directory)
        receipt_path = self.root / "NOMINAL_RECEIPT.json"
        self.receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        npy_path = self.root / "train_nominal.npy"
        n = len(store.rows["train"])
        if (
            self.receipt.get("schema") != "ai4science.gen4.train_nominal_gen3_physics.v1"
            or self.receipt.get("scope") != "train_only_gpu_nominal_spectra"
            or self.receipt.get("subjects") != n
            or self.receipt.get("packed_index_hash") != store.index_hash
            or self.receipt.get("physics_binding") != gen3_physics_binding()
            or npy_path.stat().st_size != self.receipt.get("size")
        ):
            raise ValueError("Gen4 Train nominal cache provenance mismatch")
        if verify_sha256 and _file_sha256(npy_path) != self.receipt["sha256"]:
            raise ValueError("Gen4 Train nominal cache SHA-256 mismatch")
        self.index = {row["material_id"]: i for i, row in enumerate(store.rows["train"])}
        if len(self.index) != n:
            raise ValueError("duplicate Train material_id in store")
        self.q = np.load(npy_path, mmap_mode="r", allow_pickle=False)
        if self.q.shape != (n, GRID_BINS) or self.q.dtype != np.float32:
            raise ValueError("unexpected Gen4 Train nominal array shape or dtype")

    def slice_pinned(self, rows) -> torch.Tensor:
        idx = [self.index[r.material_id] for r in rows]
        a = np.ascontiguousarray(self.q[idx])
        t = torch.from_numpy(a)
        return t.pin_memory() if torch.cuda.is_available() else t


def build_gen4_fixed_validation_cache(
    destination: str | Path,
    store,
    panel,
    *,
    batch_size: int = 64,
    seed: int = 20260721,
    active: Callable[[], bool] | None = None,
) -> dict:
    """Precompute exact lossless Gen3 6-profile two-view synthetic Validation cache for fast E5/E10/... checks."""
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    rows = store.rows["validation"]
    n = len(rows)
    files: dict[str, dict] = {}
    t0 = time.monotonic()
    for prof in PROFILES:
        out_path = dest / f"{prof}.npy"
        arr = np.lib.format.open_memmap(out_path, mode="w+", dtype="float32", shape=(n, 2, GRID_BINS))
        for start in range(0, n, batch_size):
            if active is not None and not active():
                raise RuntimeError("Gen4 fixed validation cache build interrupted")
            stop = min(start + batch_size, n)
            batch = store.get("validation", range(start, stop))
            res = panel.validation_batch(batch, prof, seed=seed)
            arr[start:stop] = res.views.cpu().numpy().transpose(1, 0, 2)
        arr.flush()
        del arr
        files[prof] = {"size": out_path.stat().st_size, "sha256": _file_sha256(out_path)}
    receipt = {
        "schema": "ai4science.gen4.fixed_validation_gen3_physics.v1",
        "scope": "synthetic_validation_only",
        "subjects": n,
        "grid_bins": GRID_BINS,
        "profiles": files,
        "packed_index_hash": store.index_hash,
        "packed_receipt_sha256": _file_sha256(store.root / "PACKED_RECEIPT.json"),
        "physics_binding": gen3_physics_binding(),
        "wall_s": round(time.monotonic() - t0, 3),
    }
    (dest / "FIXED_VAL_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


class Gen4FixedValidationCache:
    """Verified memory-mapped reader for lossless 6-profile synthetic Validation views."""

    def __init__(self, directory: str | Path, store, *, verify_sha256: bool = True) -> None:
        self.root = Path(directory)
        receipt_path = self.root / "FIXED_VAL_RECEIPT.json"
        self.receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        n = len(store.rows["validation"])
        if (
            self.receipt.get("schema") != "ai4science.gen4.fixed_validation_gen3_physics.v1"
            or self.receipt.get("scope") != "synthetic_validation_only"
            or self.receipt.get("subjects") != n
            or self.receipt.get("grid_bins") != GRID_BINS
            or self.receipt.get("packed_index_hash") != store.index_hash
            or self.receipt.get("physics_binding") != gen3_physics_binding()
            or set(self.receipt.get("profiles", {})) != set(PROFILES)
        ):
            raise ValueError("Gen4 fixed validation cache provenance mismatch")
        self.n = n
        self.arrays: dict[str, np.ndarray] = {}
        for prof, meta in self.receipt["profiles"].items():
            p = self.root / f"{prof}.npy"
            if p.stat().st_size != meta["size"]:
                raise ValueError(f"fixed validation size mismatch for {prof}")
            if verify_sha256 and _file_sha256(p) != meta["sha256"]:
                raise ValueError(f"fixed validation SHA-256 mismatch for {prof}")
            arr = np.load(p, mmap_mode="r", allow_pickle=False)
            if arr.shape != (n, 2, GRID_BINS) or arr.dtype != np.float32:
                raise ValueError(f"fixed validation array shape/dtype mismatch for {prof}")
            self.arrays[prof] = arr

    def get(self, profile: str, start: int, stop: int, device: torch.device | str) -> torch.Tensor:
        if profile not in self.arrays or not 0 <= start < stop <= self.n:
            raise ValueError(f"invalid fixed validation slice: {profile}[{start}:{stop}]")
        a = np.ascontiguousarray(self.arrays[profile][start:stop].transpose(1, 0, 2))
        t = torch.from_numpy(a)
        dev = torch.device(device)
        if dev.type == "cuda":
            return t.pin_memory().to(dev, non_blocking=True)
        return t.to(dev)


class Gen4TrajectoryPrefetch:
    """Single-worker background CPU prefetcher overlapping mmap reads & pinned packing with GPU work."""

    def __init__(self, store, nominal_cache: Gen4NominalCache | None = None) -> None:
        self.store = store
        self.nominal = nominal_cache
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.cursor: int | None = None

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)

    def _stage(self, indices):
        rows = self.store.get("train", indices)
        pack = cpu_pack_rows(rows)
        nom = self.nominal.slice_pinned(rows) if self.nominal is not None else None
        return rows, pack, nom

    def feed(self, step: int, indices):
        if self.future is not None and self.cursor == step:
            f = self.future
            self.future = None
            self.cursor = None
            return f.result()
        if self.future is not None:
            self.future.cancel()
            self.future = None
            self.cursor = None
        return self._stage(indices)

    def offer(self, step: int, indices) -> None:
        if self.future is not None:
            raise ValueError("overfull Gen4 prefetch slot")
        self.cursor = step
        self.future = self.executor.submit(self._stage, indices)
