"""Shared set-up of the tests of GPU reads and writes (test_gpu_zarr.py, test_gpu_write.py):
synthetic tiles, stand-ins for CuPy's arrays and streams, the module state made new for each
test, the GPU fixture's checks and the comparison of two result trees.

Not a test module (imported by the tests, which put this folder on sys.path, as tests/io does
with its bindings).
"""

from __future__ import annotations

import json
import os
import threading
import time
import types
import warnings

import numpy as np
import pytest

from petakit5d.decon import file as FR
from petakit5d.decon import rl_file as F
from petakit5d.gpu import io as gio
from petakit5d.gpu import io_rule, tiff
from petakit5d.gpu import zarr as gzarr
from petakit5d.testing.synth import CounterRNG, beads, decon_psf, write_tiff

XY, DZ, BG = 0.108, 0.2, 100
IM = (24, 40, 36)


def fresh_state(monkeypatch) -> None:
    """the GPU I/O modules' per-process state as new"""
    for mod in (tiff, gzarr):
        monkeypatch.setattr(mod, "_available", None)
        monkeypatch.setattr(mod, "_off", "")
        monkeypatch.setattr(mod, "_write_off", "")
        monkeypatch.setattr(mod, "_printed", False)
    monkeypatch.setattr(gzarr, "_nvcomp", None)
    monkeypatch.setattr(gzarr, "_swap_off", "")
    monkeypatch.setattr(gio, "_forked", False)
    monkeypatch.setattr(gio, "_fences", {})
    monkeypatch.setattr(gio, "_lost", [])
    monkeypatch.setattr(gio, "_warned", set())
    monkeypatch.setattr(gio, "_depth", 0)
    monkeypatch.setattr(gio, "_zarr_used", False)
    monkeypatch.setattr(gio, "_wprinted", False)
    monkeypatch.setattr(gio, "_lost_libs", set())
    monkeypatch.setattr(gio, "_wpath", set())
    monkeypatch.setattr(gio, "_streams", {})
    monkeypatch.setattr(gio, "_said_det", False)
    # (auto's write rule and the read guard: no timings of earlier tests)
    monkeypatch.setattr(io_rule, "_rules", {})
    monkeypatch.setattr(io_rule, "_guards", {})
    monkeypatch.delenv("PETAKIT5D_GPU_IO_MIN_BYTES", raising=False)
    F.drop_staged()


def frame(seed: int, shape=IM) -> np.ndarray:
    """six blurred beads on a background of 100 (uint16, (z, y, x)), with noise"""
    rng = CounterRNG(seed, "gpu_tiff")
    nz, ny, nx = shape
    u = rng.uniform((6, 3))
    pos = np.column_stack(
        [2 + (nz - 4) * u[:, 0], 6 + (ny - 12) * u[:, 1], 6 + (nx - 12) * u[:, 2]]
    )
    im = beads(shape, pos, (1.5, 1.2), 1000.0, float(BG))
    im = im + 20 * rng.uniform(shape, np.float32)
    return np.floor(im + np.float32(0.5)).astype(np.uint16)


def psf() -> np.ndarray:
    return np.floor(decon_psf((21, 21, 21), (2.0, 1.5)) + np.float32(0.5)).astype(np.uint16)


def write_matlab_zarr(fn, im, chunks=None, **kw) -> str:
    """``im`` ((z, y, x)) as MATLAB writes a zarr array: ``[ny, nx, nz]`` in order F, blosc zstd
    1 (``chunks`` in (z, y, x)); ``kw``: cpp-zarr's write options"""
    import cppzarr

    a = np.asfortranarray(np.moveaxis(np.asarray(im), 0, -1))
    if chunks is not None:
        kw["chunks"] = [int(chunks[1]), int(chunks[2]), int(chunks[0])]
    cppzarr.write_zarr(os.fspath(fn), a, order="F", **kw)
    return os.fspath(fn)


def make(folder, n=1, data=frame, ext=".zarr", block=(16, 32, 32)):
    """n tiles as native zarr arrays (blosc zstd, the port's writer), zarr arrays in MATLAB's
    layout (``ext`` '.mzarr': named .zarr) or LZW tiffs, and the PSF"""
    from petakit5d import io

    folder = os.fspath(folder)
    os.makedirs(os.path.join(folder, "data"), exist_ok=True)
    fns = []
    for k in range(n):
        fn = os.path.join(folder, "data", f"tile_{k:03d}{'.zarr' if ext == '.mzarr' else ext}")
        if ext == ".zarr":
            io.write_zarr(data(k + 1), fn, block_size=block)
        elif ext == ".mzarr":
            write_matlab_zarr(fn, data(k + 1), block)
        else:
            write_tiff(fn, data(k + 1))
        fns.append(fn)
    os.makedirs(os.path.join(folder, "psf"), exist_ok=True)
    write_tiff(os.path.join(folder, "psf", "psf.tif"), psf())
    return fns


class FakeOOM(MemoryError):
    pass


class FakeArray:
    """GPU memory's stand-in: a NumPy array with CuPy's get()"""

    def __init__(self, a):
        self.a = a
        self.shape, self.dtype, self.nbytes, self.size = a.shape, a.dtype, a.nbytes, a.size
        self.ndim = a.ndim

    def reshape(self, shape):
        return FakeArray(self.a.reshape(shape))

    def transpose(self, *axes):
        return FakeArray(self.a.transpose(*axes))

    def get(self):
        return self.a.copy()


class Stream:
    ptr = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def wait_event(self, ev):
        pass

    def synchronize(self):
        pass


class Event:
    done = True

    def __init__(self, *a, **kw):
        pass

    def record(self, stream=None):
        pass

    def synchronize(self):
        pass


def fake_cupy(oom=False):
    def empty(shape, dtype):
        if oom:
            raise FakeOOM("out of memory to allocate")
        return FakeArray(np.empty(shape, dtype))

    cuda = types.SimpleNamespace(
        get_current_stream=lambda: Stream(),
        Stream=lambda non_blocking=True: Stream(),
        Event=Event,
        Device=lambda: types.SimpleNamespace(id=0, compute_capability="80"),
        memory=types.SimpleNamespace(OutOfMemoryError=FakeOOM),
    )
    return types.SimpleNamespace(empty=empty, cuda=cuda)


class Spy:
    def __init__(self, result=(True, "")):
        self.calls = 0
        self.result = result

    def __call__(self, *a, **kw):
        self.calls += 1
        return self.result


def hide_gpu(monkeypatch) -> None:
    """the decon on the CPU whatever GPU is there (the stand-in tests hand it FakeArrays)"""
    from petakit5d.decon import rl

    monkeypatch.setattr(rl, "_gpu_device", lambda *a, **kw: None)


class StandInGpuError(RuntimeError):
    """the stand-in of cpp-tiff's and cpp-zarr's GpuError (1.9.0 on): ``work_may_still_run``
    given, or read from the libraries' texts as cpp-tiff's own class does"""

    def __init__(self, text, work_may_still_run=None):
        super().__init__(text)
        if work_may_still_run is None:
            work_may_still_run = any(
                t in text for t in ("its work may still write into out", "may still read the data")
            )
        self.work_may_still_run = work_may_still_run


# the library semantics a stand-in test runs with unless it sets them itself: rc2's floor
STAND_IN_SEMANTICS = "1.9"


def library_semantics(monkeypatch, version: str) -> None:
    """cpp-tiff's and cpp-zarr's failure semantics for a stand-in test, whatever is installed:
    '1.9' gives both modules a GpuError (the stand-in), '1.8' takes it away (every error but an
    allocation error then keeps its array)"""
    import cpptiff
    import cppzarr

    for lib in (cpptiff, cppzarr):
        if version == "1.8":
            monkeypatch.delattr(lib, "GpuError", raising=False)
        elif version == "1.9":
            monkeypatch.setattr(lib, "GpuError", StandInGpuError, raising=False)
        else:
            raise ValueError(version)


def zarr_usable() -> tuple[bool, str]:
    """``gpu.zarr.usable()`` and nvCOMP: cpp-zarr 1.9's GPU path runs without nvCOMP (on the
    host), but the port reads and writes compressed zarr arrays on the GPU only with it, so the
    GPU tests of zarr need it (a skip without it, a failure under PETAKIT5D_GPU_IO=required)"""
    ok, why = gzarr.usable()
    if not ok:
        return ok, why
    v, nwhy = gzarr.nvcomp()
    if v is None:
        return False, f"cpp-zarr has no nvCOMP: {nwhy}"
    return True, ""


def gpu_setup(monkeypatch, usable):
    """the GPU tests' fixture: CuPy, a usable GPU, the GPU path of ``usable`` (else a skip, or a
    failure under PETAKIT5D_GPU_IO=required); the size bound off, ``required`` for ``auto``,
    ``on`` and ``read``, and no CPU fallback inside cpp-tiff or cpp-zarr"""
    cp = pytest.importorskip("cupy")
    from petakit5d.gpu import device

    n, reason, _ = device.usable_gpu_count()
    if n == 0:
        pytest.skip(reason or "no usable GPU")
    device.select_device()
    ok, why = usable()
    if not ok:
        if gio.mode() == "required":
            pytest.fail(f"PETAKIT5D_GPU_IO=required, but {why}")
        pytest.skip(why)
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
    if gio.mode() in ("auto", "on", "read"):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    monkeypatch.setenv("CPPTIFF_GPU_STRICT", "1")
    monkeypatch.setenv("CPPZARR_GPU_STRICT", "1")
    return cp


# a kernel that keeps its stream busy for a number of clock cycles
SPIN = r"""
extern "C" __global__ void gr1_spin(long long cycles) {
    long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
}
"""


def late_kernels(monkeypatch, cp, cls, method, seconds=0.5, first=False) -> list[bool]:
    """A file's batches with the worst timing for the read-ahead of a zarr array in MATLAB's
    layout: ``cls.method``'s kernels, which read a batch's tile, start ``seconds`` late on the
    GPU, and a read-ahead takes the memory of its second array (the transposed tile) only once
    that tile is retired and freed. Returns a list that gets, for each read-ahead, whether that
    memory was the tile's while the kernels were still to run. ``first``: the first batch is read
    ahead too, with no tile before it."""
    import cppzarr

    spin = cp.RawKernel(SPIN, "gr1_spin")
    cycles = np.int64(cp.cuda.Device().attributes["ClockRate"] * 1000 * seconds)
    # (compiled first)
    spin((1,), (1,), (np.int64(1),))
    gzarr._swap_module(cp)
    cp.cuda.Device().synchronize()
    main, ahead = cp.cuda.get_current_stream(), gio.stream(cp, "cppzarr", "ahead")
    kernels, retire, read, swap = (
        getattr(cls, method),
        gio.retire,
        cppzarr.read_zarr,
        gzarr.swap_planes,
    )
    retired, last, taken = threading.Semaphore(int(first)), [0], []

    def late(self, *a, **kw):
        spin((1,), (1,), (cycles,))
        return kernels(self, *a, **kw)

    def retire_(a):
        retire(a)
        if a is not None:
            last[0] = int(a.data.ptr)
            retired.release()

    def read_(*a, **kw):
        out = read(*a, **kw)
        if kw.get("stream") is ahead:
            assert retired.acquire(timeout=60)
            time.sleep(0.05)  # (the tile is freed right after it is retired)
        return out

    def swap_(cp_, src, stream=None, *more):
        waiting = not main.done
        out = swap(cp_, src, stream, *more)
        if stream is ahead:
            taken.append(waiting and int(out.data.ptr) == last[0])
        return out

    monkeypatch.setattr(cls, method, late)
    monkeypatch.setattr(gio, "retire", retire_)
    monkeypatch.setattr(cppzarr, "read_zarr", read_)
    monkeypatch.setattr(gzarr, "swap_planes", swap_)
    return taken


def decon_file(fns, out, root, **kw):
    base = {
        "psf_file": os.path.join(root, "psf", "psf.tif"),
        "dz_psf": DZ,
        "background": BG,
        "rl_method": "omw",
        "decon_iter": 2,
        "edge_erosion": 0,
        "parse_cluster": False,
        "gpu_job": False,
    }
    base.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        FR.decon_file(fns, XY, DZ, out, **base)


def rl_decon_file(fn, out, root, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return F.rl_decon_file(
            fn,
            out,
            os.path.join(root, "psf", "psf.tif"),
            XY,
            DZ,
            DZ,
            background=BG,
            **{"decon_iter": 2, **kw},
        )


def _read_bytes(p):
    with open(p, "rb") as f:
        return f.read()


def _mat_equal(p, q, rel):
    """MAT files byte for byte but for the platform and time in the header text (its first 116
    bytes)"""
    x, y = _read_bytes(p), _read_bytes(q)
    cut = x.find(b", Platform: ")
    assert 0 < cut < 116, rel
    assert x[:cut] == y[:cut] and x[116:] == y[116:], rel


def compare_trees(a, b, *, zarr_bytes=False):
    """two result trees: tiff, text and other files byte for byte; MAT files as dev's
    _same_files; each zarr array by its .zarray text, its chunk-file set and its voxels (and its
    chunk bytes with ``zarr_bytes``). Returns the number of files and arrays compared."""
    from petakit5d import io

    def files(root):
        out = set()
        for dirpath, dirs, names in os.walk(root):
            if dirpath.endswith(".zarr"):
                out.add(os.path.relpath(dirpath, root))
                dirs[:] = []
                continue
            out.update(os.path.relpath(os.path.join(dirpath, n), root) for n in names)
        return out

    fa, fb = files(a), files(b)
    assert fa == fb, ("files only in one tree", sorted(fa ^ fb))
    seen = 0
    for dirpath, dirs, names in os.walk(a):
        rel = os.path.relpath(dirpath, a)
        if dirpath.endswith(".zarr"):
            q = os.path.join(b, rel)
            assert os.path.isdir(q), rel
            ka = sorted(os.listdir(dirpath))
            kb = sorted(os.listdir(q))
            assert ka == kb, (rel, set(ka) ^ set(kb))
            assert _read_bytes(os.path.join(dirpath, ".zarray")) == _read_bytes(
                os.path.join(q, ".zarray")
            ), rel
            np.testing.assert_array_equal(io.read_zarr(dirpath), io.read_zarr(q), err_msg=rel)
            if zarr_bytes:
                for k in ka:
                    assert _read_bytes(os.path.join(dirpath, k)) == _read_bytes(
                        os.path.join(q, k)
                    ), os.path.join(rel, k)
            dirs[:] = []
            seen += 1
            continue
        for name in names:
            p = os.path.join(dirpath, name)
            q = os.path.join(b, rel, name)
            r = os.path.join(rel, name)
            assert os.path.exists(q), r
            if name.endswith(".mat"):
                _mat_equal(p, q, r)
            else:
                assert _read_bytes(p) == _read_bytes(q), r
            seen += 1
    return seen


def zarray(path) -> dict:
    with open(os.path.join(path, ".zarray")) as f:
        return json.load(f)


def edit_zarray(path, **changes) -> None:
    meta = zarray(path)
    meta.update(changes)
    with open(os.path.join(path, ".zarray"), "w") as f:
        json.dump(meta, f, indent=4)


CONFIGS = {
    "omw_three_files": ({"rl_method": "omw"}, 3),
    "rl_three_files": ({"rl_method": "simplified", "decon_iter": 3}, 3),
    "omw_no_room": ({"rl_method": "omw", "_no_room": True}, 2),
    "omw_single": ({"rl_method": "omw"}, 1),
    "omw_single_mex": ({"rl_method": "omw", "_use_mex": True}, 2),
    "rl_single_mex": ({"rl_method": "simplified", "_use_mex": True}, 2),
    "single_results": ({"rl_method": "omw", "save_16bit": False}, 2),
    "edge_erosion": ({"rl_method": "omw", "edge_erosion": 4}, 2),
    "damp": ({"rl_method": "omw", "damp_factor": 1.5}, 2),
    "tiff_results": ({"rl_method": "omw", "save_zarr": False}, 2),
    "deskew_rotate": ({"rl_method": "omw", "deskew": True, "rotate": True}, 2),
    "all_zero": ({"rl_method": "omw", "_zero": True}, 2),
    "does_not_fit": ({"rl_method": "omw", "_no_fit": True}, 2),
    "single_tiles": ({"rl_method": "omw", "_cls": np.float32}, 3),
    # (the decon's FFT domain padded, parity row DC2: 38 = 2 x 19 and 92 = 4 x 23 are padded under
    # P = 13, so the tile is padded and given back on the per-file path)
    "omw_padded": ({"rl_method": "omw", "_shape": (38, 96, 92)}, 2),
    "omw_padded_mex": ({"rl_method": "omw", "_use_mex": True, "_shape": (38, 96, 92)}, 2),
    "rl_padded": ({"rl_method": "simplified", "fft_padding": "mirror", "_shape": (38, 96, 92)}, 2),
    "double_tiles": ({"rl_method": "simplified", "_cls": np.float64}, 2),
}


def config_setup(monkeypatch, tmp_path, config, ext=".zarr"):
    """the files and stand-ins of a decon_file config (tiles (40, 96, 88))"""
    from petakit5d.decon import rl_gpu
    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    kw, n = CONFIGS[config]
    kw = {"save_zarr": True, **kw}
    zero = kw.pop("_zero", False)
    no_room = kw.pop("_no_room", False)
    no_fit = kw.pop("_no_fit", False)
    use_mex = kw.pop("_use_mex", False)
    cls = kw.pop("_cls", None)
    shape = kw.pop("_shape", (40, 96, 88))
    data = (lambda k: np.zeros(shape, np.uint16)) if zero else (lambda k: frame(k, shape))
    if cls is not None:
        data = lambda k: (frame(k, shape) + np.float64(0.25)).astype(cls)  # noqa: E731
    fns = make(tmp_path, n, data, ext=ext)
    if no_room:
        monkeypatch.setattr(FR, "gpu_has_room", lambda *a: False)
    if use_mex:
        real_decon = rl_gpu._decon

        def mex(method, i, psfs, numit, kw2):
            return real_decon(method, i, psfs, numit, {**kw2, "use_mex": True})

        monkeypatch.setattr(rl_gpu, "_decon", mex)
    if no_fit:
        real_check = rl_gpu._check_memory

        def check(need, cached):
            real_check(need, cached)
            raise GPUOutOfMemoryError("parallel:gpu:array:OOM", "does not fit (stand-in)")

        monkeypatch.setattr(rl_gpu, "_check_memory", check)
    if kw.get("deskew"):
        kw.update(skew_angle=32.45)
    return fns, n, kw
