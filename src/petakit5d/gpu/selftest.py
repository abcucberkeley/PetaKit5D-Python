"""Check the GPU installation: python -m petakit5d.gpu.selftest [--json FILE] [--size NZ NY NX].

Reports the CuPy, CUDA, NVRTC and cuFFT versions and libraries, the GPUs and the one chosen
(with its free memory), runs a kernel compiled at run time and FFT round trips of a (z, y, x)
volume against NumPy (the half spectrum along x, and MATLAB's fftn and ifftn), reports cpp-tiff's
GPU read (its version, nvCOMP's, ``gpu_available`` with its reason, ``PETAKIT5D_GPU_IO``) with a
small LZW round trip read into GPU memory, and cpp-zarr's GPU read and write (its version,
nvCOMP's, ``gpu_available``, whether results are written from GPU memory here) with a small
blosc zstd array read into GPU memory and written from it, and ``auto``'s write rule here (its
priors and decisions for this GPU and thread count, the read guard's bound, whether the nvidia_fs
module is loaded and ``CPPZARR_GDS``), and times each step. Exit status 0 when all checks pass, 1
when one fails, 2 without a usable GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

_SOURCE = r"""
template <typename T>
__global__ void add_scaled(T* x, const T* y, const T a, const long long n) {
    const long long step = (long long)blockDim.x * gridDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += step)
        x[i] = x[i] + a * y[i];
}
"""


def run(size: tuple[int, ...] = (72, 96, 80)) -> dict[str, Any]:
    """The checks as a dict ('ok': all passed); see the module."""
    t = {}
    r: dict[str, Any] = {
        "ok": False,
        "times": t,
        "env": {
            k: os.environ.get(k)
            for k in (
                "CUDA_VISIBLE_DEVICES",
                "PETAKIT5D_CACHE_DIR",
                "PETAKIT5D_GPU_TARGET",
                "PETAKIT5D_CUFFT_LIBRARY",
                "PETAKIT5D_GPU_IO",
            )
        },
    }
    t0 = time.perf_counter()
    from petakit5d.gpu import device, fft, kernels

    t["import_petakit5d_gpu"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    count = device.gpu_count()
    t["import_cupy_and_count"] = time.perf_counter() - t0
    r["count"] = {
        "usable": count.usable,
        "found": count.found,
        "reason": count.reason,
        "devices": [d._asdict() for d in count.devices],
    }
    if count.usable == 0:
        r["error"] = count.reason or "No GPU is found."
        return r
    import cupy as cp
    import numpy as np

    r["versions"] = {
        "cupy": cp.__version__,
        "numpy": np.__version__,
        "cuda_driver": cp.cuda.runtime.driverGetVersion(),
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "nvrtc": ".".join(map(str, kernels.nvrtc_version())),
        "nvrtc_archs": kernels.nvrtc_archs(),
    }
    t0 = time.perf_counter()
    dev = device.select_device()
    t["context"] = time.perf_counter() - t0
    r["device"] = dev._asdict()
    # a kernel compiled at run time: x + a * y in float32 and float64, exact for these values
    t0 = time.perf_counter()
    mod = kernels.load_source(
        _SOURCE, name="selftest.cu", name_expressions=("add_scaled<float>", "add_scaled<double>")
    )
    t["kernel_load"] = time.perf_counter() - t0
    r["kernel"] = mod.info._asdict()
    n = 1 << 20
    ok = True
    for dt, name in ((np.float32, "add_scaled<float>"), (np.float64, "add_scaled<double>")):
        x = cp.arange(n, dtype=dt)
        y = cp.full(n, 2, dtype=dt)
        mod[name]((n + 255) // 256, 256, (x, y, dt(3), np.int64(n)))
        ok = ok and bool((x.get() == np.arange(n, dtype=dt) + dt(6)).all())
    cp.cuda.Device().synchronize()
    t["kernel_run"] = time.perf_counter() - t0 - t["kernel_load"]
    r["kernel_ok"] = ok
    # FFT round trips of a (z, y, x) volume against NumPy: the half spectrum along x, and MATLAB's
    # fftn / ifftn (its plan, spectra in its layout)
    t0 = time.perf_counter()
    info = fft.cufft_info()
    t["cufft_load"] = time.perf_counter() - t0
    r["cufft"] = info
    rng = np.random.default_rng(0)
    a = rng.random(size, dtype=np.float32)
    t0 = time.perf_counter()
    plan = fft.get_plan(size)
    mplan = fft.get_matlab_plan(size)
    t["fft_plan"] = time.perf_counter() - t0
    g = cp.asarray(a)
    t0 = time.perf_counter()
    s = plan.forward(g)
    back = plan.inverse(s.copy())
    ms = mplan.forward(g)
    full = mplan.to_native(ms)
    mback = mplan.inverse(ms, real=True)
    cp.cuda.Device().synchronize()
    t["fft_run"] = time.perf_counter() - t0
    ref = np.fft.fftn(a.astype(np.float64))
    half = ref[..., : size[-1] // 2 + 1]
    scale = np.abs(ref).max()
    errs = {
        "r2c_rel_err": float(np.abs(s.get() - half).max() / scale),
        "c2r_roundtrip_rel_err": float(np.abs(back.get() / a.size - a).max() / np.abs(a).max()),
        "matlab_fftn_rel_err": float(np.abs(full.get() - ref).max() / scale),
        "matlab_ifftn_roundtrip_rel_err": float(np.abs(mback.get() - a).max() / np.abs(a).max()),
    }
    r["fft"] = {
        "size": list(size),
        "half_shape": list(plan.half_shape),
        "plan_dims": list(plan.dims),
        "work_bytes": plan.work_bytes,
        "matlab_plan_dims": list(mplan.dims),
        "matlab_work_bytes": mplan.work_bytes,
        **errs,
    }
    r["fft_ok"] = s.shape == half.shape and all(v < 1e-5 for v in errs.values())
    t0 = time.perf_counter()
    r["tiff"] = _tiff_check()
    t["tiff"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    r["zarr"] = _zarr_check()
    t["zarr"] = time.perf_counter() - t0
    r["io_rule"] = _rule_check()
    free, total = cp.cuda.runtime.memGetInfo()
    r["memory_after"] = {"free": int(free), "total": int(total)}
    r["ok"] = (
        r["kernel_ok"]
        and r["fft_ok"]
        and r["tiff"].get("roundtrip_ok", True)
        and r["zarr"].get("roundtrip_ok", True)
    )
    return r


def _tiff_check() -> dict[str, Any]:
    """cpp-tiff's GPU read: versions, whether it can run (and why not), and a small LZW file read
    into GPU memory against the CPU read (a failed round trip fails the selftest; a GPU read that
    can't run here doesn't: the tiles are then read on the CPU)"""
    from importlib import metadata

    import cupy as cp
    import numpy as np

    from petakit5d.gpu import tiff

    out: dict[str, Any] = {}
    for name in ("cpp-tiff", "nvidia-libnvcomp-cu12"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    try:
        import cpptiff

        # (the nvCOMP cpp-tiff loads, where it says: installed is not the same as loadable)
        if hasattr(cpptiff, "gpu_nvcomp_version"):
            out["nvcomp_loaded"] = cpptiff.gpu_nvcomp_version()
    except Exception as e:  # (report it)
        out["nvcomp_loaded"] = f"{type(e).__name__}: {e}"
    out["mode"] = tiff.mode()
    ok, why = tiff.usable()
    out["usable"] = ok
    out["reason"] = why
    if not ok:
        return out
    import tempfile

    import cpptiff

    a = (np.arange(3 * 40 * 56, dtype=np.uint32) * 2654435761 % 65521).astype(np.uint16)
    a = a.reshape(3, 40, 56)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "selftest.tif")
        cpptiff.write_tiff(path, a, compression="lzw")
        g = cp.empty(a.shape, dtype=a.dtype)
        try:
            cpptiff.read_tiff(path, out=g, stream=cp.cuda.get_current_stream())
            out["roundtrip_ok"] = bool((g.get() == a).all())
        except Exception as e:  # (report it)
            out["roundtrip_ok"] = False
            out["error"] = f"{type(e).__name__}: {e}"
    tiff.release()
    return out


def _zarr_check() -> dict[str, Any]:
    """cpp-zarr's GPU read and write: versions, whether they can run (and why not), and a small
    blosc zstd array read into GPU memory and written from it, against the CPU read (a failed
    round trip fails the selftest; a GPU path that can't run here doesn't: the arrays are then
    read and written on the CPU)"""
    from importlib import metadata

    import cupy as cp
    import numpy as np

    from petakit5d.gpu import io as gpu_io
    from petakit5d.gpu import zarr as gpu_zarr

    out: dict[str, Any] = {}
    for name in ("cpp-zarr", "nvidia-libnvcomp-cu12"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    out["mode"] = gpu_io.mode()
    ok, why = gpu_zarr.usable()
    out["usable"] = ok
    out["reason"] = why
    if not ok:
        return out
    try:
        out["nvcomp_loaded"] = list(gpu_zarr.nvcomp())
    except Exception as e:  # (report it)
        out["nvcomp_loaded"] = f"{type(e).__name__}: {e}"
    wok, wwhy, _ = gpu_zarr.write_usable()
    out["write_usable"] = wok
    out["write_reason"] = wwhy
    import tempfile

    import cppzarr

    from petakit5d import io
    from petakit5d.io.zarr import _write_zarr_gpu

    a = (np.arange(3 * 40 * 56, dtype=np.uint32) * 2654435761 % 65521).astype(np.uint16)
    a = a.reshape(3, 40, 56)
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "selftest.zarr")
        io.write_zarr(a, src, block_size=(2, 32, 32))
        g = cp.empty(a.shape, dtype=a.dtype)
        try:
            s = cp.cuda.get_current_stream()
            cppzarr.read_zarr(src, [0, 0, 0], list(a.shape), order="C", out=g, stream=s)
            ok = bool((g.get() == a).all())
            if wok:
                # (written from GPU memory only where results would be)
                dst = os.path.join(d, "written.zarr")
                _write_zarr_gpu(g, dst, block_size=(2, 32, 32), num_threads=1, stream=s)
                ok = ok and bool((io.read_zarr(dst) == a).all())
            out["roundtrip_ok"] = ok
        except Exception as e:  # (report it)
            out["roundtrip_ok"] = False
            out["error"] = f"{type(e).__name__}: {e}"
    gpu_io.zarr_used()
    gpu_io.release()
    return out


def _rule_check() -> dict[str, Any]:
    """``PETAKIT5D_GPU_IO=auto``'s write rule and read guard on this GPU (``gpu.io_rule``): the
    mode, the threads, the compute capability, the priors in use and the decisions they give for
    a 0.9 GB result with 1 and with 8 results left, before any timing; and what GPUDirect Storage
    reads would need (cpp-zarr uses cuFile where the nvidia-fs driver is loaded, unless
    ``CPPZARR_GDS`` says otherwise: ``gpu.io_rule.gds_in_use``)"""
    from petakit5d.core.threads import resolve_threads
    from petakit5d.gpu import io as gpu_io
    from petakit5d.gpu import io_rule

    threads = resolve_threads(None)
    out: dict[str, Any] = {"mode": gpu_io.mode()}
    out.update(io_rule.describe(threads, gpu_io._cc()))
    out["nvidia_fs_loaded"] = io_rule.nvidia_fs_loaded()
    out["CPPZARR_GDS"] = os.environ.get("CPPZARR_GDS")
    return out


def quick() -> str:
    """Why the current GPU gives wrong results or none, by a kernel and an FFT round trip on a few
    voxels; '' if it is fine."""
    import cupy as cp
    import numpy as np

    from petakit5d.gpu import fft, kernels

    try:
        name = "add_scaled<float>"
        mod = kernels.load_source(_SOURCE, name="selftest.cu", name_expressions=(name,))
        a = np.arange(16**3, dtype=np.float32)
        x, y = cp.asarray(a), cp.full(a.size, 2, dtype=np.float32)
        mod[name](16, 256, (x, y, np.float32(3), np.int64(a.size)))
        if not (x.get() == a + 6).all():
            return "wrong results of a kernel"
        v = (a % 7).reshape(16, 16, 16)
        plan = fft.get_plan(v.shape)
        back = plan.inverse(plan.forward(cp.asarray(v))).get() / v.size
        return "" if np.abs(back - v).max() < 1e-4 else "wrong results of an FFT"
    except Exception as e:  # noqa: BLE001 (whatever is wrong there: the CPU is left)
        return f"{type(e).__name__}: {' '.join(str(e).split())}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m petakit5d.gpu.selftest", description=__doc__.splitlines()[0]
    )
    ap.add_argument("--json", help="also write the results to this file")
    ap.add_argument("--size", type=int, nargs=3, default=[72, 96, 80], help="FFT size (z y x)")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        r = run(tuple(args.size))
    except Exception as e:  # (report any failure)
        r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    r["total_seconds"] = time.perf_counter() - t0
    text = json.dumps(r, indent=1, default=str)
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text)
    if r.get("ok"):
        return 0
    return 2 if "count" in r and r["count"]["usable"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
