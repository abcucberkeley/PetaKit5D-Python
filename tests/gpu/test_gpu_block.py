"""The block tasks of the in-place large-file decon with their batches read into GPU memory and
their results written from it (decon.block's _GPUIO, gpu.zarr.read_box and write_region,
gpu.io.block_mips).

Without a GPU (stand-ins for the results in GPU memory and the region writes): a block task
writes each batch's result through the GPU writer and takes its block MIPs there, a batch whose
GPU write fails is written from a host copy by the CPU writer, and the flags and result are the
host path's.

With a GPU (``-m gpu``; PETAKIT5D_GPU_IO=required, CPPZARR_GPU_STRICT=1): ``decon_file``'s
in-place large-file decon of a native zarr gives the same result (by .zarray, chunk-file set and
voxels; under ``read`` the chunk bytes too) and the same MIP files with the switch off, read and
required, with each batch read into GPU memory once and, under required, each written from it
once; a box read equals ``io.read_zarr``'s; the block MIPs on the GPU equal
``tools.mip.block_mips``.
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_io_helpers as H  # noqa: E402

from petakit5d import io  # noqa: E402
from petakit5d.decon import block as B  # noqa: E402
from petakit5d.decon import large as L  # noqa: E402
from petakit5d.decon import rl  # noqa: E402
from petakit5d.decon import rl_file as F  # noqa: E402
from petakit5d.gpu import io as gio  # noqa: E402
from petakit5d.gpu import zarr as gzarr  # noqa: E402

BIG = (64, 112, 96)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    H.fresh_state(monkeypatch)
    yield
    F.drop_staged()


def _big(tmp_path, shape=BIG, matlab=False, cls=None):
    d = tmp_path / "data"
    d.mkdir(parents=True, exist_ok=True)
    fn = str(d / "big.zarr")
    im = H.frame(3, shape)
    if cls is not None:
        im = (im + np.float64(0.25)).astype(cls)
    if matlab:
        H.write_matlab_zarr(fn, im, (16, 32, 32))
    else:
        io.write_zarr(im, fn, block_size=(16, 32, 32))
    os.makedirs(tmp_path / "psf", exist_ok=True)
    H.write_tiff(str(tmp_path / "psf" / "psf.tif"), H.psf())
    return fn


def _in_place(fn, out, root, **kw):
    H.decon_file(
        [fn],
        out,
        str(root),
        **{
            "large_file": True,
            "large_method": "inplace",
            "save_zarr": True,
            "batch_size": (32, 64, 64),
            "block_size": (16, 32, 32),
            **kw,
        },
    )


def _block_trees(a, b, *, zarr_bytes=False):
    """the results and MIPs (the flags are removed when the result is published)"""
    return H.compare_trees(a, b, zarr_bytes=zarr_bytes)


# ---------------------------------------------------------------------------------------------
# stand-ins (no GPU)
# ---------------------------------------------------------------------------------------------


def _block_stand_ins(monkeypatch, fail_writes=()):
    """a GPU block task whose decon runs on the CPU, its results handed over as DeviceResults of
    FakeArrays inside the sink; region writes and block MIPs of the GPU by the CPU's functions"""
    from petakit5d.decon import rl_gpu
    from petakit5d.tools import mip

    log = {"writes": 0, "mips": 0, "failed": 0}
    real = L._rl_batch

    def rl_batch(rawdata, out_fn, psf_fn, xy, dz, dz_psf, box, kw):
        out = np.asarray(
            real(rawdata, out_fn, psf_fn, xy, dz, dz_psf, box, {**kw, "use_gpu": False})
        )
        if gio.sink_takes(H.FakeArray(out)):
            return gio.DeviceResult(H.FakeArray(np.ascontiguousarray(out)))
        return out

    def write_region(result, path, box, threads, stream, timed=True):
        log["writes"] += 1
        gio.counted()
        if log["writes"] in fail_writes:
            log["failed"] += 1
            return False
        io.write_zarr(result.array.a, path, bbox=box, create=False, num_threads=threads)
        return True

    def block_mips(a, box, mbs, stream=None):
        log["mips"] += 1
        return mip.block_mips(a.a, box, mbs, "uint16")

    def init(self, use_gpu, method, decon_iter, uint16):
        self.reads, self.writes, self.dev, self.stream, self.refuse = (
            False,
            uint16,
            None,
            None,
            None,
        )

    monkeypatch.setattr(L, "_rl_batch", rl_batch)
    H.hide_gpu(monkeypatch)
    monkeypatch.setattr(gio, "write_region", write_region)
    monkeypatch.setattr(gio, "block_mips", block_mips)
    monkeypatch.setattr(B._GPUIO, "__init__", init)
    monkeypatch.setattr(rl_gpu, "_to_host", lambda a: a.get())
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
    # (every batch from GPU memory: ``on``; auto's write rule has tests of its own)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "on")
    return log


def _run_block(tmp_path, name, use_gpu, n_threads=4):
    """decon_zarr_block over all batches of the big array into a result made as the in-place
    controller makes it; (result path, flag path)"""
    from petakit5d.decon.large import border_psf, border_size, in_place_batches

    fn = str(tmp_path / "data" / "big.zarr")
    psf = str(tmp_path / "psf" / "psf.tif")
    out = tmp_path / name
    os.makedirs(out / "flags", exist_ok=True)
    p = border_psf(psf, str(out), psf_gen=True, deskew=False, skew_angle=-32.45, dz_psf=H.DZ,
                   dz=H.DZ, threads=2)  # fmt: skip
    in_boxes, out_boxes = in_place_batches(BIG, (32, 64, 64), (16, 32, 32), border_size(p.shape, 0))
    res = str(out / "res.zarr")
    io.create_zarr(res, data_size=BIG, block_size=(16, 32, 32), dtype="uint16")
    n = in_boxes.shape[0]
    flag = str(out / "flags" / f"blocks_1_{n}.mat")
    done = B.decon_zarr_block(
        list(range(n)), fn, psf, res, flag, in_boxes.tolist(), out_boxes.tolist(), H.XY, H.DZ,
        background=H.BG, dz_psf=H.DZ, decon_iter=2, rl_method="omw", edge_erosion=0,
        use_gpu=use_gpu, mip_batch_size=(32, 32, 32),
    )  # fmt: skip
    assert done and all(done)
    return res, flag, n


@pytest.mark.parametrize("fail", [(), (2,)], ids=["gpu writes", "a failed write"])
def test_block_task_writes_results_from_gpu_memory(tmp_path, monkeypatch, fail):
    from petakit5d.io.matfile import read_mat

    _big(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    res0, flag0, n = _run_block(tmp_path, "cpu", False)
    log = _block_stand_ins(monkeypatch, fail_writes=fail)
    res1, flag1, _ = _run_block(tmp_path, "gpu", True)
    assert log["writes"] == n and log["failed"] == len(fail)
    assert log["mips"] == n - len(fail)
    H.compare_trees(res0, res1, zarr_bytes=True)
    m0, m1 = read_mat(flag0), read_mat(flag1)
    assert sorted(m0) == sorted(m1)
    for k in m0:
        if k == "t":
            continue
        a, b = np.asarray(m0[k], dtype=object).ravel(), np.asarray(m1[k], dtype=object).ravel()
        assert len(a) == len(b), k
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=k)


def test_no_sink_without_gpu_writes(monkeypatch):
    """single results, or writes that can't run: no sink (the results come back to the host)"""
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
    g = B._GPUIO(False, "omw", 2, True)
    with g.sink():
        assert not gio.sink_takes(H.FakeArray(np.zeros(BIG, np.uint16)))
    g.writes, g.refuse = False, "no nvCOMP"
    with g.sink(), pytest.raises(gio.GPUWriteError, match="no nvCOMP"):
        gio.sink_takes(H.FakeArray(np.zeros(BIG, np.uint16)))


def test_gpuio_is_off_for_cpu_tasks_and_other_methods(monkeypatch):
    called = []
    monkeypatch.setattr(gio, "select", lambda: called.append(1) or True)
    for args in [(False, "omw", 2, True), (True, "original", 2, True), (True, "omw", 0, True)]:
        g = B._GPUIO(*args)
        assert not g.reads and not g.writes
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    g = B._GPUIO(True, "omw", 2, True)
    assert not g.reads and not g.writes and called == []


# ---------------------------------------------------------------------------------------------
# on a GPU (PETAKIT5D_GPU_IO=required, CPPZARR_GPU_STRICT=1)
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def gpu(monkeypatch):
    return H.gpu_setup(monkeypatch, H.zarr_usable)


def _counters(monkeypatch):
    n = {"reads": 0, "writes": 0}
    real_read, real_write = gzarr.read_box, gio.write_region

    def read_box(*a, **kw):
        t = real_read(*a, **kw)
        n["reads"] += t is not None
        return t

    def write_region(*a, **kw):
        ok = real_write(*a, **kw)
        n["writes"] += bool(ok)
        return ok

    monkeypatch.setattr(gzarr, "read_box", read_box)
    monkeypatch.setattr(gio, "write_region", write_region)
    return n


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("erosion", [0, 3])
def test_in_place_decon_in_every_mode(gpu, tmp_path, monkeypatch, method, erosion):
    """off, read, on, auto and required: the reads and writes each mode makes, and off's voxels
    in every mode (read's chunk bytes too; on's and required's chunks are the GPU compressor's,
    auto's either)"""
    fn = _big(tmp_path)
    n = _counters(monkeypatch)
    got = {}
    for m in ("off", "read", "on", "auto", "required"):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", m)
        rl.clear_otf_cache()
        before = dict(n)
        _in_place(
            fn, str(tmp_path / m), tmp_path, gpu_job=True, rl_method=method, edge_erosion=erosion
        )
        got[m] = {k: n[k] - before[k] for k in n}
    nb = got["required"]["reads"]
    assert got["off"] == {"reads": 0, "writes": 0}
    assert nb >= 2 and got["read"] == {"reads": nb, "writes": 0}
    assert got["required"]["writes"] == nb, got
    assert got["on"] == got["required"], got
    assert got["auto"]["reads"] == nb and 0 <= got["auto"]["writes"] <= nb, got
    assert _block_trees(str(tmp_path / "off"), str(tmp_path / "read"), zarr_bytes=True) >= 2
    for m in ("on", "auto", "required"):
        assert _block_trees(str(tmp_path / "off"), str(tmp_path / m)) >= 2, m


@pytest.mark.gpu
@pytest.mark.parametrize("cls", [None, np.float32, np.float64], ids=["uint16", "single", "double"])
@pytest.mark.parametrize("shape", [BIG, (61, 107, 93)], ids=["even", "odd"])
def test_in_place_decon_of_matlab_layout_input(gpu, tmp_path, monkeypatch, cls, shape):
    """a MATLAB-layout input (order F, [ny, nx, nz]): every batch read into GPU memory once under
    read and required (the read-ahead included), off's result and MIPs (read: byte for byte)"""
    fn = _big(tmp_path, shape, matlab=True, cls=cls)
    n = _counters(monkeypatch)
    got = {}
    for m in ("off", "read", "required"):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", m)
        rl.clear_otf_cache()
        before = dict(n)
        _in_place(fn, str(tmp_path / m), tmp_path, gpu_job=True, rl_method="omw", edge_erosion=3)
        got[m] = {k: n[k] - before[k] for k in n}
    nb = got["read"]["reads"]
    assert got["off"] == {"reads": 0, "writes": 0}
    assert nb >= 2 and got["read"]["writes"] == 0 and got["required"]["reads"] == nb, got
    assert _block_trees(str(tmp_path / "off"), str(tmp_path / "read"), zarr_bytes=True) >= 2
    assert _block_trees(str(tmp_path / "off"), str(tmp_path / "required")) >= 2


@pytest.mark.gpu
@pytest.mark.parametrize("erosion", [0, 3])
def test_in_place_decon_of_matlab_layout_when_a_tile_is_retired_during_the_read_ahead(
    gpu, tmp_path, monkeypatch, erosion
):
    """off's result and MIPs where the next batch's read takes a tile's memory while the kernels
    that deconvolve the tile are still to run. (1.0.0rc4 wrote wrong voxels here: they read the
    next batch's data.) OMW on half spectra without FFT padding: nothing else waits for the
    kernels before the tile is retired (in 1.0.0rc4 an erosion did)."""
    from petakit5d.kernels.decon_gpu import LucyRFFTGPU

    fn = _big(tmp_path, (32, 448, 64), matlab=True)
    kw = {"gpu_job": True, "rl_method": "omw", "edge_erosion": erosion}
    kw["fft_padding"] = "none"
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    _in_place(fn, str(tmp_path / "off"), tmp_path, **kw)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "on")
    n = _counters(monkeypatch)
    taken = H.late_kernels(monkeypatch, gpu, LucyRFFTGPU, "omw")
    _in_place(fn, str(tmp_path / "on"), tmp_path, **kw)
    assert n == {"reads": 7, "writes": 7} and len(taken) == 6
    assert sum(taken) >= 3, taken  # (else the test shows nothing)
    assert _block_trees(str(tmp_path / "off"), str(tmp_path / "on")) >= 2


@pytest.mark.gpu
@pytest.mark.parametrize(
    "box",
    [
        (0, 0, 0, 64, 112, 96),
        (5, 7, 3, 41, 90, 77),
        (16, 32, 32, 48, 96, 64),
        (9, 0, 0, 10, 50, 40),
    ],
)
def test_box_read_of_matlab_layout_equals_the_cpu_read(gpu, tmp_path, box):
    fn = _big(tmp_path, matlab=True)
    t = gzarr.read_box(fn, box)
    ref = io.read_zarr(fn, input_bbox=box)
    assert t is not None and t.shape == ref.shape
    assert t.to_host().tobytes() == ref.tobytes()


@pytest.mark.gpu
def test_in_place_decon_of_single_results_reads_on_the_gpu_only(gpu, tmp_path, monkeypatch):
    fn = _big(tmp_path)
    n = _counters(monkeypatch)
    for m in ("off", "required"):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", m)
        rl.clear_otf_cache()
        _in_place(fn, str(tmp_path / m), tmp_path, gpu_job=True, rl_method="omw", save_16bit=False)
    assert n["reads"] >= 2 and n["writes"] == 0
    _block_trees(str(tmp_path / "off"), str(tmp_path / "required"))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "box",
    [
        (0, 0, 0, 64, 112, 96),
        (5, 7, 3, 41, 90, 77),
        (16, 32, 32, 48, 96, 64),
        (9, 0, 0, 10, 50, 40),
    ],
)
def test_box_read_equals_the_cpu_read(gpu, tmp_path, box):
    fn = _big(tmp_path)
    t = gzarr.read_box(fn, box)
    ref = io.read_zarr(fn, input_bbox=box)
    assert t is not None and t.shape == ref.shape
    assert t.to_host().tobytes() == ref.tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("box", [(0, 0, 0, 40, 70, 50), (13, 29, 31, 77, 101, 95)])
@pytest.mark.parametrize("mbs", [(32, 32, 32), (16, 64, 8), (100, 100, 100)])
def test_block_mips_on_the_gpu_equal_the_cpus(gpu, box, mbs):
    cp = gpu
    from petakit5d.tools import mip

    shape = tuple(box[q + 3] - box[q] for q in range(3))
    a = np.random.default_rng(5).integers(0, 65536, shape, dtype=np.uint16)
    want = mip.block_mips(a, box, mbs, "uint16")
    got = gio.block_mips(cp.asarray(a), box, mbs, cp.cuda.Stream(non_blocking=True))
    for w, g in zip(want, got, strict=True):
        assert w.shape == g.shape and w.dtype == g.dtype and w.tobytes() == g.tobytes()


def test_writer_stream_not_used_after_a_lost_write(tmp_path, monkeypatch):
    """after a GPU write whose work may still run (GPU writes off), the later batches go to the
    host path: no GPU write, no result left in GPU memory"""
    _big(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    res0, _, n = _run_block(tmp_path, "cpu", False)
    log = _block_stand_ins(monkeypatch)
    real = gio.write_region

    def lost_once(result, path, box, threads, stream, timed=True):
        if log["writes"] == 0:
            log["writes"] += 1
            gzarr.lost("a GPU write failed (the GPU did not finish compressing within 30 s)")
            return False
        return real(result, path, box, threads, stream, timed)

    monkeypatch.setattr(gio, "write_region", lost_once)
    res1, _, _ = _run_block(tmp_path, "gpu", True)
    assert log["writes"] == 1 and n >= 2
    H.compare_trees(res0, res1, zarr_bytes=True)


def test_gpuio_write_refuses_after_a_lost_write(monkeypatch):
    """a result already in GPU memory when the writes went off (the batch decon'd beside the
    failed write) goes to the host path: the writer stream is not used again"""
    calls = []
    monkeypatch.setattr(gio, "write_region", lambda *a: calls.append(a) or True)
    g = B._GPUIO(False, "omw", 2, True)
    g.writes = True
    r = gio.DeviceResult(H.FakeArray(np.zeros((2, 3, 4), np.uint16)))
    assert g.write(r, "x.zarr", (0, 0, 0, 2, 3, 4), 1) and len(calls) == 1
    gzarr.lost("a GPU write failed (the GPU did not finish compressing within 30 s)")
    assert not g.write(r, "x.zarr", (0, 0, 0, 2, 3, 4), 1) and len(calls) == 1


def test_room_check_counts_the_drivers_free_memory_only(tmp_path, monkeypatch):
    """Z8's read-ahead runs only with room for the tile and cpp-zarr's read buffers in the
    driver's free memory (not CuPy's cached blocks, which the running decon reuses); else the CPU
    read, with no GPU call"""
    import types

    fn = _big(tmp_path)
    free = {"v": 0}
    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(memGetInfo=lambda: (free["v"], 0)))
    )
    monkeypatch.setattr(gio, "cupy", lambda: fake)
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
    calls = []
    monkeypatch.setattr(gzarr, "read_box", lambda *a, **kw: calls.append(a) or "tile")
    g = B._GPUIO(False, "omw", 2, True)
    g.reads = True
    box = [0, 0, 0, 32, 64, 64]
    nbytes = 32 * 64 * 64 * 2
    free["v"] = 5 * nbytes + (256 << 20) - 1
    assert g.read(fn, box, True, 1) is None and calls == []
    free["v"] = 5 * nbytes + (256 << 20)
    assert g.read(fn, box, True, 1) == "tile" and len(calls) == 1
    free["v"] = 0
    assert g.read(fn, box, False, 1) == "tile"  # (a read at a batch's start: no check)
    # (MATLAB's layout: a tile more, for the transposed copy)
    calls.clear()
    mfn = H.write_matlab_zarr(tmp_path / "data" / "m.zarr", H.frame(3, BIG), (16, 32, 32))
    free["v"] = 6 * nbytes + (256 << 20) - 1
    assert g.read(mfn, box, True, 1) is None and calls == []
    free["v"] = 6 * nbytes + (256 << 20)
    assert g.read(mfn, box, True, 1) == "tile" and len(calls) == 1


def test_block_mips_out_of_memory_fall_back_to_the_host(monkeypatch):
    """Z8-S2: the GPU block MIPs, out of memory twice, come from the host copy (the same)"""
    from petakit5d.decon import rl_gpu
    from petakit5d.tools import mip

    tries = []

    def oom(*a, **kw):
        tries.append(1)
        raise MemoryError("Out of memory allocating 1,024 bytes")

    monkeypatch.setattr(gio, "block_mips", oom)
    monkeypatch.setattr(rl_gpu, "_to_host", lambda a: a.get())
    released = []
    monkeypatch.setattr(gio, "release", lambda call_end=False: released.append(1))
    monkeypatch.setattr(gio, "_free_pool", lambda: released.append(2))
    a = (np.arange(20 * 30 * 40) % 977).astype(np.uint16).reshape(20, 30, 40)
    g = B._GPUIO(False, "omw", 2, True)
    box, mbs = (4, 0, 8, 24, 30, 48), (16, 16, 16)
    got = g.mips(gio.DeviceResult(H.FakeArray(a)), box, mbs)
    want = mip.block_mips(a, box, mbs, "uint16")
    assert len(tries) == 2 and released == [1, 2]
    assert all(x.tobytes() == y.tobytes() for x, y in zip(got, want, strict=True))


def test_batch_that_doesnt_fit_runs_again_without_the_gpu_io(tmp_path, monkeypatch):
    """Z8-B2: a batch whose decon runs out of GPU memory beside the GPU I/O runs again on the GPU
    with the GPU I/O off for the rest of the task; the task completes with the host path's
    results"""
    _big(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    res0, _, n = _run_block(tmp_path, "cpu", False)
    log = _block_stand_ins(monkeypatch)
    calls = _flaky(monkeypatch, {2})  # (batch 2 doesn't fit beside the GPU I/O; its rerun does)
    released = []
    real_release = gio.release
    monkeypatch.setattr(gio, "release", lambda **kw: released.append(1) or real_release(**kw))
    res1, _, _ = _run_block(tmp_path, "gpu", True)
    # batch 2: in the sink, then without it on the GPU; later batches without it; all on the GPU
    assert calls[1] == (True, True) and calls[2] == (False, True)
    assert all(not c[0] for c in calls[3:]) and len(calls) == n + 1
    assert all(c[1] for c in calls)
    assert log["writes"] == 1 and released
    H.compare_trees(res0, res1, zarr_bytes=True)


def _block_parts(tmp_path, name):
    """the big array's batches, its PSF and a new result array, as the in-place controller makes
    them (for a task called more than once into one result)"""
    from petakit5d.decon.large import border_psf, border_size, in_place_batches

    out = tmp_path / name
    os.makedirs(out / "flags", exist_ok=True)
    p = border_psf(str(tmp_path / "psf" / "psf.tif"), str(out), psf_gen=True, deskew=False,
                   skew_angle=-32.45, dz_psf=H.DZ, dz=H.DZ, threads=2)  # fmt: skip
    ib, ob = in_place_batches(BIG, (32, 64, 64), (16, 32, 32), border_size(p.shape, 0))
    res = str(out / "res.zarr")
    io.create_zarr(res, data_size=BIG, block_size=(16, 32, 32), dtype="uint16")
    return res, str(out / "flags" / f"blocks_1_{ib.shape[0]}.mat"), ib, ob


def _task(tmp_path, res, flag, ib, ob, use_gpu=True, rl_method="omw", **kw):
    return B.decon_zarr_block(
        list(range(ib.shape[0])), str(tmp_path / "data" / "big.zarr"),
        str(tmp_path / "psf" / "psf.tif"), res, flag, ib.tolist(), ob.tolist(), H.XY, H.DZ,
        background=H.BG, dz_psf=H.DZ, decon_iter=2, rl_method=rl_method, edge_erosion=0,
        use_gpu=use_gpu, mip_batch_size=(32, 32, 32), **kw,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("fail", "beside"),
    [({2, 3}, True), ({2, 4, 5}, False)],
    ids=["beside the GPU I/O", "with the GPU I/O off"],
)
def test_batch_that_still_doesnt_fit_fails_the_task(tmp_path, monkeypatch, capsys, fail, beside):
    """a GPU task's batch that doesn't fit on the GPU after its retry (the pool's cached blocks,
    and beside the GPU I/O also its buffers, given back) is never deconvolved on the CPU: the
    task fails with a capacity error that names the batch, its size and what to do (MATLAB's
    identifier kept, the original chained); nothing is left running and no flag is written; a
    rerun of the task, once the batch fits, completes with the CPU task's result"""
    from petakit5d.decon.file import is_gpu_capacity_error
    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    _big(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    res0, _, n = _run_block(tmp_path, "cpu", False)
    assert n >= 4
    _block_stand_ins(monkeypatch)
    stand_in = L._rl_batch
    calls = _flaky(monkeypatch, fail)
    res, flag, ib, ob = _block_parts(tmp_path, "gpu")
    capsys.readouterr()
    with pytest.raises(GPUOutOfMemoryError) as info:
        _task(tmp_path, res, flag, ib, ob)
    err = info.value
    k = 2 if beside else 3  # (the batch that fails)
    size = " x ".join(str(int(ob[k - 1][q + 3]) - int(ob[k - 1][q])) for q in range(3))
    assert f"Batch {k} ({size} voxels, z, y, x) does not fit on the GPU" in str(err)
    assert "smaller batch_size or a GPU with more memory" in str(err)
    assert ("GPU reads' and writes' buffers" in str(err)) is beside
    assert err.identifier == "parallel:gpu:array:OOM" and is_gpu_capacity_error(err)
    assert isinstance(err.__cause__, GPUOutOfMemoryError) and err.__cause__ is not err
    assert all(c[1] for c in calls), calls  # (never on the CPU)
    assert len(calls) == max(fail)  # (nothing after the failed batch)
    assert "on the CPU" not in capsys.readouterr().out
    assert not os.path.exists(flag)
    assert [t.name for t in threading.enumerate() if t.name.startswith("pk5d-decon")] == []
    # the rerun, with the GPU's memory free again: the CPU task's result
    # half spectra are named first as a remedy where the task ran on full ones (as here)
    assert "use gpu_spectra='half'" in str(err)
    calls.clear()
    with pytest.raises(GPUOutOfMemoryError, match="fft_padding='none'") as info:
        _task(tmp_path, res, flag, ib, ob, gpu_spectra="half")
    assert "gpu_spectra" not in str(info.value)
    monkeypatch.setattr(L, "_rl_batch", stand_in)
    done = _task(tmp_path, res, flag, ib, ob)
    assert done and all(done) and os.path.exists(flag)
    H.compare_trees(res0, res, zarr_bytes=True)


@pytest.mark.parametrize(
    ("method", "dtype", "advised"),
    [("omw", "u2", True), ("simplified", "f4", True), ("original", "u2", False),
     ("omw", "f8", False)],
)  # fmt: skip
def test_half_spectra_are_advised_where_they_can_run(
    tmp_path, monkeypatch, capsys, method, dtype, advised
):
    """not for 'original', which has none, nor for double data, which runs on full spectra"""
    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    _big(tmp_path)
    fn = str(tmp_path / "data" / "big.zarr")
    a = io.read_zarr(fn)
    shutil.rmtree(fn)
    io.write_zarr(np.asarray(a, dtype), fn, block_size=(16, 32, 32))
    _block_stand_ins(monkeypatch)
    _flaky(monkeypatch, {1, 2, 3, 4})
    res, flag, ib, ob = _block_parts(tmp_path, "gpu")
    with pytest.raises(GPUOutOfMemoryError) as info:
        _task(tmp_path, res, flag, ib, ob, rl_method=method)
    assert ("gpu_spectra='half'" in str(info.value)) == advised
    # the job log's line, only where they run
    capsys.readouterr()
    if method != "original":
        with pytest.raises(GPUOutOfMemoryError):
            _flaky(monkeypatch, {1, 2, 3, 4})
            _task(tmp_path, res, flag, ib, ob, rl_method=method, gpu_spectra="half")
        assert ("run on half spectra" in capsys.readouterr().out) == advised


def test_block_task_releases_once_as_an_outermost_call(tmp_path, monkeypatch):
    """Z8-S1: a block task called as a task process calls it gives the libraries' buffers back
    once, at its end, not after every batch"""
    _big(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    log = _block_stand_ins(monkeypatch)
    real_call = F._decon_call

    def gpu_io_inside(*a, **kw):
        gio.counted()  # (GPU I/O inside each batch's RLdecon call, as a batch's GPU reads)
        return real_call(*a, **kw)

    monkeypatch.setattr(F, "_decon_call", gpu_io_inside)
    released = []
    monkeypatch.setattr(gio, "release", lambda call_end=False: released.append(1))
    _, _, n = _run_block(tmp_path, "gpu", True)
    assert n >= 2 and log["writes"] == n and released == [1]


@pytest.mark.gpu
def test_block_task_on_the_second_gpu_keeps_its_threads_there(gpu, tmp_path, monkeypatch):
    """the reader's and writer's threads work on the task's GPU (use_device), not device 0"""
    cp = gpu
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("needs two GPUs")
    from petakit5d.gpu import device

    _big(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    # (the task's GPU is device 1: every selection without an index picks it)
    real_select = device.select_device
    monkeypatch.setattr(
        device,
        "select_device",
        lambda index=None, need_bytes=0: real_select(1 if index is None else index, need_bytes),
    )
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    res0, _, _ = _run_block(tmp_path, "off1", True)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    seen = []
    real_read, real_write = gzarr.read_box, gio.write_region

    def read_box(*a, **kw):
        t = real_read(*a, **kw)
        if t is not None:
            seen.append(("read", cp.cuda.Device().id, t._a.device.id))
        return t

    def write_region(result, *a, **kw):
        seen.append(("write", cp.cuda.Device().id, result.array.device.id))
        return real_write(result, *a, **kw)

    monkeypatch.setattr(gzarr, "read_box", read_box)
    monkeypatch.setattr(gio, "write_region", write_region)
    try:
        res1, _, _ = _run_block(tmp_path, "gpu1", True)
    finally:
        real_select(0)
    assert seen and all(cur == 1 and arr == 1 for _, cur, arr in seen), seen
    H.compare_trees(res0, res1)


def _flaky(monkeypatch, fail_at, events=None):
    """L._rl_batch failing with a GPU capacity error at the calls numbered in ``fail_at``"""
    import time as _time

    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    stand_in = L._rl_batch
    calls = []

    def flaky(rawdata, out_fn, psf_fn, xy, dz, dz_psf, box, kw):
        sink = gio.sink_takes(H.FakeArray(np.zeros((2, 2, 2), np.uint16)))
        calls.append((sink, kw["use_gpu"]))
        if events is not None:
            events.append(("decon", len(calls), _time.perf_counter()))
        if len(calls) in fail_at:
            raise GPUOutOfMemoryError("parallel:gpu:array:OOM", "Out of memory on device.")
        return stand_in(rawdata, out_fn, psf_fn, xy, dz, dz_psf, box, kw)

    monkeypatch.setattr(L, "_rl_batch", flaky)
    return calls


def test_capacity_error_with_the_gpu_io_off_takes_the_plain_path(tmp_path, monkeypatch, capsys):
    """n1: once the GPU I/O is off for the task, a later batch's capacity error takes the switch
    off's path: the batch, on the host already, is not read again, no message about the GPU reads
    and writes, nothing to wait for; the pool's cached blocks are given back and it runs again on
    the GPU (and fits)"""
    from petakit5d import io as pio

    _big(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    res0, _, n = _run_block(tmp_path, "cpu", False)
    assert n >= 4
    _block_stand_ins(monkeypatch)
    # batch 2's first decon (beside the GPU I/O); batch 3's first (the I/O off by then)
    calls = _flaky(monkeypatch, {2, 4})
    reads, flushes, released = [], [], []
    real_read = pio.read_zarr
    monkeypatch.setattr(pio, "read_zarr", lambda *a, **kw: reads.append(1) or real_read(*a, **kw))
    monkeypatch.setattr(gio, "_free_pool", lambda: flushes.append(1))
    real_release = gio.release
    monkeypatch.setattr(gio, "release", lambda **kw: released.append(1) or real_release(**kw))
    capsys.readouterr()
    res1, _, _ = _run_block(tmp_path, "gpu", True)
    out = capsys.readouterr().out
    # batch 2: in the sink, then again without the GPU I/O (fits); batch 3: without the sink,
    # again on the GPU (fits); every decon on the GPU
    assert calls[1] == (True, True) and calls[2] == (False, True)
    assert calls[3] == (False, True) and calls[4] == (False, True)
    assert all(c[1] for c in calls) and len(calls) == n + 2
    assert len(reads) == n + 1  # (batch 2's second read only)
    assert flushes == [1, 1]  # (batch 2's fallback, batch 3's one before its GPU rerun)
    assert out.count("beside the GPU reads and writes") == 1
    assert "does not fit on the GPU (" not in out and "on the CPU" not in out
    # (released: batch 2's fallback and the task's end, nothing for batch 3)
    assert len(released) == 2
    H.compare_trees(res0, res1, zarr_bytes=True)


def test_fallback_waits_for_the_write_behind(tmp_path, monkeypatch):
    """n2: the fallback lets the write behind end before the batch runs again (its result's GPU
    memory and cpp-zarr's write buffers are given back first)"""
    import time as _time

    _big(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    events = []
    log = _block_stand_ins(monkeypatch)
    stand_write = gio.write_region

    def slow_write(result, path, box, threads, stream, timed=True):
        _time.sleep(0.5)
        ok = stand_write(result, path, box, threads, stream, timed)
        events.append(("write end", log["writes"], _time.perf_counter()))
        return ok

    monkeypatch.setattr(gio, "write_region", slow_write)
    _flaky(monkeypatch, {2}, events)
    _run_block(tmp_path, "gpu", True)
    t_write1 = next(t for kind, k, t in events if kind == "write end" and k == 1)
    t_rerun = next(t for kind, k, t in events if kind == "decon" and k == 3)
    assert t_write1 < t_rerun


def test_fallback_drops_the_batchs_gpu_tile(tmp_path, monkeypatch):
    """n2: the batch's own tile in GPU memory is let go before the batch is read again on the
    CPU and run again"""
    from petakit5d import io as pio

    fn = _big(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    _block_stand_ins(monkeypatch)

    def init(self, use_gpu, method, decon_iter, uint16):
        self.reads, self.writes, self.dev, self.stream, self.refuse = True, uint16, None, None, None

    monkeypatch.setattr(B._GPUIO, "__init__", init)
    monkeypatch.setattr(B._GPUIO, "room", lambda self, path, box: True)
    tiles = []

    def read_box(path, box, *, ahead=False, num_threads=None):
        t = gio.DeviceTile(H.FakeArray(pio.read_zarr(fn, input_bbox=list(box))), path, ahead)
        tiles.append(t)
        return t

    monkeypatch.setattr(gzarr, "read_box", read_box)
    monkeypatch.setattr(gio, "any_nonzero", lambda a: bool(np.any(a.a != 0)))
    calls = _flaky(monkeypatch, {2})
    _run_block(tmp_path, "gpu", True)
    # tiles[0]: batch 1 at its start; tiles[1]: batch 2 read ahead (batch 2's own, when it fails)
    assert calls[1][0] and tiles[1].taken
    assert len(calls) >= 3
