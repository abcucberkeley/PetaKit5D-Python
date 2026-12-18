"""Results written from GPU memory (petakit5d.gpu.io's result sink and write, gpu.zarr's and
gpu.tiff's writers, decon.rl_file's use of them).

Without a GPU (stand-ins for the result in GPU memory and the writers): the sink takes uint16
volumes only and only inside it, rl_decon_file writes such a result through the GPU writer of
its format, takes its MIPs from it and returns a host copy to a direct caller and none to
decon_file, what keeps the CPU writer (single results, the deskew and rotation, an eroded mask
file, the ``read`` switch), a failed GPU write falls back to the host copy and the CPU writer with
the same files (once; off for the process after an error that is not an allocation error, whose
array is kept), ``required`` raises; and the zarr GPU writer makes the ``.zarray`` write_zarr
makes.

With a GPU (``-m gpu``; PETAKIT5D_GPU_IO=required, CPPZARR_GPU_STRICT=1, CPPTIFF_GPU_STRICT=1):
``decon_file`` with zarr and tiff results gives the same files with the switch off, read and
required (tiff, text and MAT files byte for byte; zarr arrays by .zarray, chunk-file set and
voxels; under ``read`` also the chunk bytes), one GPU write per result the rule takes, the same
chunk bytes when written twice, and the MIPs on the GPU equal ``tools.mip.axis_max``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_io_helpers as H  # noqa: E402

from petakit5d import io  # noqa: E402
from petakit5d.decon import file as FR  # noqa: E402
from petakit5d.decon import rl  # noqa: E402
from petakit5d.decon import rl_file as F  # noqa: E402
from petakit5d.gpu import io as gio  # noqa: E402
from petakit5d.gpu import tiff as gtiff  # noqa: E402
from petakit5d.gpu import zarr as gzarr  # noqa: E402

IM = H.IM


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    H.fresh_state(monkeypatch)
    yield
    F.drop_staged()


# ---------------------------------------------------------------------------------------------
# the sink (no GPU)
# ---------------------------------------------------------------------------------------------


def _fa(shape, dtype=np.uint16):
    return H.FakeArray(np.zeros(shape, dtype))


def test_sink_takes_uint16_volumes_only_inside_it(monkeypatch):
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
    assert not gio.sink_takes(_fa(IM))
    with gio.result_sink("file"):
        assert gio.sink_takes(_fa(IM))
        assert not gio.sink_takes(_fa(IM, np.float32))
        assert not gio.sink_takes(_fa(IM[1:]))
        with gio.result_sink("file", lambda shape, dtype, nbytes: shape[0] > 30):
            assert not gio.sink_takes(_fa(IM))  # (the caller's rule)
        assert gio.sink_takes(_fa(IM))
        monkeypatch.setattr(gio, "_forked", True)
        assert not gio.sink_takes(_fa(IM))
    monkeypatch.setattr(gio, "_forked", False)
    assert not gio.sink_takes(_fa(IM))
    monkeypatch.delenv("PETAKIT5D_GPU_IO_MIN_BYTES")
    with gio.result_sink("file"):
        assert not gio.sink_takes(_fa(IM))  # (64 MiB)


class _Writes:
    def __init__(self):
        self.gpu = []  # (format, path) of the GPU writes
        self.mips = 0
        self.fail = None


def _write_stand_ins(monkeypatch, *, usable=(True, "", False), fail=None):
    """the result in GPU memory as a DeviceResult of a FakeArray (the CPU decon's result, inside
    the sink), the GPU writers writing its host copy with the CPU writers, the MIP of the GPU
    array by axis_max"""
    from petakit5d.decon import rl_gpu
    from petakit5d.tools import mip

    log = _Writes()
    log.fail = fail
    real_call = F._decon_call

    def decon_call(*a, **kw):
        r = list(real_call(*a, **kw))
        d = r[0]
        if isinstance(d, np.ndarray) and d.ndim == 3 and gio.sink_takes(H.FakeArray(d)):
            r[0] = gio.DeviceResult(H.FakeArray(np.ascontiguousarray(d)))
        return tuple(r)

    def zwrite(result, path, block_size, threads):
        log.gpu.append(("zarr", path))
        if log.fail is not None:
            if os.path.isdir(os.path.dirname(path)):
                os.makedirs(path, exist_ok=True)  # (a partial array, removed by the fallback)
            raise log.fail
        io.write_zarr(result.array.a, path, block_size=block_size, num_threads=threads)

    def twrite(result, path, threads):
        log.gpu.append(("tiff", path))
        if log.fail is not None:
            raise log.fail
        io.write_tiff(result.array.a, path, num_threads=threads)

    def gpu_max(a, axis):
        log.mips += 1
        return mip.axis_max(a.a, axis)

    monkeypatch.setattr(F, "_decon_call", decon_call)
    H.hide_gpu(monkeypatch)
    monkeypatch.setattr(F, "_gpu_tile", lambda path, threads: None)  # (the reads on the CPU)
    monkeypatch.setattr(rl_gpu, "_to_host", lambda a: a.get())
    monkeypatch.setattr(gio, "axis_max", gpu_max)
    monkeypatch.setattr(gzarr, "write_result", zwrite)
    monkeypatch.setattr(gtiff, "write_result", twrite)
    monkeypatch.setattr(gzarr, "write_usable", lambda: usable)
    monkeypatch.setattr(gtiff, "write_usable", lambda c="lzw": usable)
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
    # (every result from GPU memory: ``on``; auto's write rule has tests of its own)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "on")
    return log


def _cpu(tmp_path, fn, out, **kw):
    """the run of reference: the CPU decon and writers"""
    return H.rl_decon_file(fn, out, tmp_path, use_gpu=False, **kw)


@pytest.mark.parametrize("zarr", [True, False], ids=["zarr", "tiff"])
@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_device_result_written_through_the_gpu_writer(tmp_path, monkeypatch, zarr, method):
    (fn,) = H.make(tmp_path, ext=".zarr")
    ext = ".zarr" if zarr else ".tif"
    kw = {"rl_method": method, "save_zarr": zarr, "mip_axis": (1, 1, 1)}
    ref = _cpu(tmp_path, fn, str(tmp_path / "cpu" / f"t{ext}"), **kw)
    log = _write_stand_ins(monkeypatch)
    r = H.rl_decon_file(fn, str(tmp_path / "gpu" / f"t{ext}"), tmp_path, use_gpu=None, **kw)
    assert [f for f, _ in log.gpu] == ["zarr" if zarr else "tiff"] and log.mips == 3
    # (a direct caller gets the host copy)
    assert isinstance(r.decon, np.ndarray) and r.decon.tobytes() == ref.decon.tobytes()
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"), zarr_bytes=True)


def test_decon_file_asks_for_no_host_copy(tmp_path, monkeypatch):
    fns = H.make(tmp_path, 2)
    H.decon_file(fns, str(tmp_path / "cpu"), str(tmp_path), save_zarr=True)
    log = _write_stand_ins(monkeypatch)
    real = F.rl_decon_file
    got = []

    def fake(*args, **kw):
        r = real(*args, **{**kw, "use_gpu": None})
        got.append(r.decon)
        return r

    monkeypatch.setattr(F, "rl_decon_file", fake)
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 10**15)
    H.decon_file(fns, str(tmp_path / "gpu"), str(tmp_path), gpu_job=True, save_zarr=True)
    assert got == [None, None] and len(log.gpu) == 2
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"), zarr_bytes=True)


@pytest.mark.parametrize(
    "kw",
    [
        {"save_16bit": False},
        {"deskew": True, "rotate": True},
        {"_mask": True},
        {"_mode": "read"},
        {"_mode": "off"},
        {"use_gpu": False},
        {"rl_method": "original"},
        {"save_3d_stack": (False, True, True), "deskew": True, "rotate": True},
    ],
    ids=["single", "dsr", "mask file", "read", "off", "cpu", "original", "not saved"],
)
def test_results_kept_on_the_cpu_writer(tmp_path, monkeypatch, kw):
    """single results, the deskew and rotation, an eroded mask file, the switch, a CPU decon, the
    methods the GPU doesn't run, a result not written: no GPU write"""
    (fn,) = H.make(tmp_path)
    kw = {"save_zarr": True, "use_gpu": None, **kw}
    mask = kw.pop("_mask", False)
    mode = kw.pop("_mode", None)
    if kw.get("deskew"):
        kw["skew_angle"] = 32.45
    if mask:
        m = str(tmp_path / "mask.zarr")
        io.write_zarr(np.ones(IM, np.uint8), m)
        kw.update(edge_erosion=2, erode_maskfile=m)
    log = _write_stand_ins(monkeypatch)
    if mode:
        monkeypatch.setenv("PETAKIT5D_GPU_IO", mode)
    H.rl_decon_file(fn, str(tmp_path / "gpu" / "t.zarr"), tmp_path, **kw)
    assert log.gpu == [] and log.mips == 0


@pytest.mark.parametrize("semantics", ["1.8", "1.9"])
@pytest.mark.parametrize("zarr", [True, False], ids=["zarr", "tiff"])
def test_failed_gpu_write_falls_back_once_and_turns_it_off(
    tmp_path, monkeypatch, capsys, zarr, semantics
):
    """a plain error of a GPU write: one write tried, the CPU writer's result, GPU writes off for
    the process, one printed line; without the libraries' GpuError (1.8) the array is kept (the
    work may still run), with it (1.9 on) a plain RuntimeError is the data's or the call's, so
    nothing is kept"""
    import gc

    import cpptiff
    import cppzarr

    for lib in (cpptiff, cppzarr):
        if semantics == "1.8":
            monkeypatch.delattr(lib, "GpuError", raising=False)
        else:
            monkeypatch.setattr(lib, "GpuError", _GpuError, raising=False)
    fns = H.make(tmp_path, 2)
    ext = ".zarr" if zarr else ".tif"
    for k, fn in enumerate(fns):
        _cpu(tmp_path, fn, str(tmp_path / "cpu" / f"t{k}{ext}"), save_zarr=zarr)
    log = _write_stand_ins(monkeypatch, fail=RuntimeError("nvcompBatchedZstdCompressAsync failed"))
    # (the module's own rule, so that its "off" is seen: usable until a write failed)
    mod = gzarr if zarr else gtiff
    monkeypatch.setattr(
        mod,
        "write_usable",
        lambda *a: (False, mod._write_off, True) if mod._write_off else (True, "", False),
    )
    for k, fn in enumerate(fns):
        H.rl_decon_file(
            fn, str(tmp_path / "gpu" / f"t{k}{ext}"), tmp_path, use_gpu=None, save_zarr=zarr
        )
    gc.collect()
    # one GPU write tried; its array kept; off for the rest of the process; one printed line
    kept = 1 if semantics == "1.8" else 0
    assert len(log.gpu) == 1 and "nvcomp" in mod._write_off and len(gio._lost) == kept
    out = capsys.readouterr().out
    assert out.count("Results are written from host memory") == 1
    assert "the results are the same" in out
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"), zarr_bytes=True)


@pytest.mark.parametrize("zarr", [True, False], ids=["zarr", "tiff"])
def test_write_with_work_that_may_still_run_turns_the_library_off(tmp_path, monkeypatch, zarr):
    """a write whose work may still run: the library's GPU reads and writes are off at once (its
    buffers no longer released), the next result written on the CPU with no GPU call"""
    fns = H.make(tmp_path, 2)
    ext = ".zarr" if zarr else ".tif"
    text = (
        "The GPU did not finish compressing within 30 s"
        if zarr
        else "the GPU did not finish this write within CPPTIFF_GPU_TIMEOUT (1 s); its work may "
        "still read the data (keep the data alive)"
    )
    log = _write_stand_ins(monkeypatch, fail=RuntimeError(text))
    mod = gzarr if zarr else gtiff
    monkeypatch.setattr(
        mod,
        "write_usable",
        lambda *a: (False, mod._write_off, True) if mod._write_off else (True, "", False),
    )
    for k, fn in enumerate(fns):
        H.rl_decon_file(
            fn, str(tmp_path / "gpu" / f"t{k}{ext}"), tmp_path, use_gpu=None, save_zarr=zarr
        )
    lib = "cppzarr" if zarr else "cpptiff"
    assert len(log.gpu) == 1 and mod._off and mod._write_off and lib in gio._lost_libs
    assert len(gio._lost) == 1
    for k in range(2):
        assert os.path.exists(tmp_path / "gpu" / f"t{k}{ext}")


def test_allocation_error_retries_once_and_is_not_sticky(tmp_path, monkeypatch):
    (fn,) = H.make(tmp_path)
    _cpu(tmp_path, fn, str(tmp_path / "cpu" / "t.zarr"), save_zarr=True)
    err = RuntimeError("Could not allocate GPU memory (cuMemAlloc): out of memory")
    log = _write_stand_ins(monkeypatch, fail=err)
    H.rl_decon_file(fn, str(tmp_path / "gpu" / "t.zarr"), tmp_path, use_gpu=None, save_zarr=True)
    assert len(log.gpu) == 2 and gzarr._write_off == "" and gio._lost == []
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"), zarr_bytes=True)
    log.fail = None
    H.rl_decon_file(fn, str(tmp_path / "gpu2" / "t.zarr"), tmp_path, use_gpu=None, save_zarr=True)
    assert len(log.gpu) == 3


def test_required_raises_for_a_failed_write(tmp_path, monkeypatch):
    (fn,) = H.make(tmp_path)
    _write_stand_ins(monkeypatch, fail=RuntimeError("bad"))
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(gio.GPUWriteError, match="bad") as e:
        H.rl_decon_file(fn, str(tmp_path / "o" / "t.zarr"), tmp_path, use_gpu=None, save_zarr=True)
    assert e.value.identifier == "petakit5d:gpu:writeRequired"


def test_required_raises_when_the_gpu_write_cannot_run(tmp_path, monkeypatch):
    """a result the rule takes, with the GPU write unable to run (here: no nvCOMP): required
    raises as the decon hands the result over; a rule that doesn't take it (an older GPU)
    writes on the CPU"""
    (fn,) = H.make(tmp_path)
    log = _write_stand_ins(monkeypatch, usable=(False, "cpp-zarr has no nvCOMP: gone", True))
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    decons = []
    real = F._decon_call
    monkeypatch.setattr(F, "_decon_call", lambda *a, **kw: decons.append(1) or real(*a, **kw))
    with pytest.raises(gio.GPUWriteError, match="no nvCOMP"):
        H.rl_decon_file(fn, str(tmp_path / "o" / "t.zarr"), tmp_path, use_gpu=None, save_zarr=True)
    assert decons == []  # (refused before the decon: nit 6)
    monkeypatch.setattr(gzarr, "write_usable", lambda: (False, "compute capability 7.0", False))
    H.rl_decon_file(fn, str(tmp_path / "p" / "t.zarr"), tmp_path, use_gpu=None, save_zarr=True)
    assert log.gpu == [] and os.path.isdir(tmp_path / "p" / "t.zarr")


def test_capacity_error_rerun_writes_on_the_cpu(tmp_path, monkeypatch):
    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    fns = H.make(tmp_path, 1)
    H.decon_file(fns, str(tmp_path / "cpu"), str(tmp_path), save_zarr=True)
    log = _write_stand_ins(monkeypatch)
    real = F.rl_decon_file
    calls = []

    def fake(*args, **kw):
        calls.append(kw.get("use_gpu"))
        if kw.get("use_gpu"):
            raise GPUOutOfMemoryError("parallel:gpu:array:OOM", "No GPU for this test.")
        return real(*args, **kw)

    monkeypatch.setattr(F, "rl_decon_file", fake)
    H.decon_file(fns, str(tmp_path / "gpu"), str(tmp_path), gpu_job=True, save_zarr=True)
    assert calls == [True, False] and log.gpu == []
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"), zarr_bytes=True)


@pytest.mark.parametrize(
    ("shape", "block"),
    [((40, 96, 88), (256, 256, 256)), ((40, 96, 88), (16, 32, 32)), ((1, 96, 88), (8, 64, 64))],
)
@pytest.mark.parametrize("cls", [np.uint16, np.float32])
def test_gpu_zarr_writer_makes_write_zarrs_array(tmp_path, monkeypatch, shape, block, cls):
    """the GPU writer's .zarray is write_zarr's (text), and the region it writes the whole array"""
    import cppzarr

    from petakit5d.io.zarr import _write_zarr_gpu

    a = (np.arange(np.prod(shape)) % 1000).astype(cls).reshape(shape)
    seen = []
    real = cppzarr.write_zarr

    def write(path, data, start, stop, **kw):
        seen.append((list(start), list(stop), "stream" in kw, kw.get("sparse")))
        kw.pop("stream", None)
        return real(path, getattr(data, "a", data), start, stop, **kw)

    monkeypatch.setattr(cppzarr, "write_zarr", write)
    io.write_zarr(a, str(tmp_path / "cpu.zarr"), block_size=block)
    seen.clear()
    _write_zarr_gpu(
        H.FakeArray(a), str(tmp_path / "gpu.zarr"), block_size=block, num_threads=1, stream=0
    )
    assert seen == [([0, 0, 0], list(shape), True, False)]
    with (
        open(tmp_path / "cpu.zarr" / ".zarray", "rb") as f,
        open(tmp_path / "gpu.zarr" / ".zarray", "rb") as g,
    ):
        assert f.read() == g.read()
    H.compare_trees(str(tmp_path / "cpu.zarr"), str(tmp_path / "gpu.zarr"), zarr_bytes=True)


# ---------------------------------------------------------------------------------------------
# on a GPU (PETAKIT5D_GPU_IO=required, CPPZARR_GPU_STRICT=1, CPPTIFF_GPU_STRICT=1)
# ---------------------------------------------------------------------------------------------


def _both_usable():
    ok, why = H.zarr_usable()
    if not ok:
        return ok, why
    return gtiff.usable()


@pytest.fixture
def gpu(monkeypatch):
    return H.gpu_setup(monkeypatch, _both_usable)


def _write_counter(monkeypatch):
    """counts the results written from GPU memory by format"""
    real = gio.write_result
    n = {"zarr": 0, "tiff": 0}

    def write(result, path, zarr, *a, **kw):
        ok = real(result, path, zarr, *a, **kw)
        if ok:
            n["zarr" if zarr else "tiff"] += 1
        return ok

    monkeypatch.setattr(gio, "write_result", write)
    return n


def _expect_writes(kw, n, zarr):
    """the results the write rule takes in a config: uint16, written, nothing after the decon on
    the host, a format whose GPU write runs here (zarr: compute capability 8.0)"""
    if not kw.get("save_16bit", True) or kw.get("deskew") or kw.get("rotate"):
        return 0
    if kw.get("edge_erosion", 0) and kw.get("save_maskfile", False):
        return 0
    if zarr and not gzarr.write_usable()[0]:
        return 0
    return n


@pytest.mark.gpu
@pytest.mark.parametrize("ext", [".zarr", ".tif"], ids=["zarr_in", "tiff_in"])
@pytest.mark.parametrize("results", ["zarr", "tiff"])
@pytest.mark.parametrize(
    "config",
    [
        "omw_three_files",
        "rl_three_files",
        "omw_no_room",
        "omw_single",
        "omw_single_mex",
        "single_results",
        "edge_erosion",
        "damp",
        "deskew_rotate",
        "all_zero",
        "does_not_fit",
        "single_tiles",
        "double_tiles",
    ],
)
def test_decon_file_off_read_and_required_give_the_same_files(
    gpu, tmp_path, monkeypatch, ext, results, config
):
    fns, n, kw = H.config_setup(monkeypatch, tmp_path, config, ext=ext)
    kw["save_zarr"] = results == "zarr"
    if config == "all_zero":
        n_writes = 0  # (the result is the data: no decon on the GPU)
    elif config == "does_not_fit":
        n_writes = 0  # (the CPU rerun)
    else:
        n_writes = _expect_writes(kw, n, kw["save_zarr"])
    writes = _write_counter(monkeypatch)
    got = {}
    for m in ("off", "read", "required"):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", m)
        rl.clear_otf_cache()
        before = dict(writes)
        H.decon_file(fns, str(tmp_path / m), str(tmp_path), gpu_job=True, **kw)
        got[m] = sum(writes.values()) - sum(before.values())
    assert got["off"] == 0 and got["read"] == 0
    assert got["required"] == n_writes, (got, n_writes)
    assert H.compare_trees(str(tmp_path / "off"), str(tmp_path / "read"), zarr_bytes=True) >= n
    assert H.compare_trees(str(tmp_path / "off"), str(tmp_path / "required")) >= n


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("results", ["zarr", "tiff"])
def test_rl_decon_file_with_a_box_and_the_host_copy(gpu, tmp_path, monkeypatch, method, results):
    """decon_bbox, and a direct caller's array: the same either way; one GPU write"""
    (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, (40, 96, 88)))
    ext = ".zarr" if results == "zarr" else ".tif"
    writes = _write_counter(monkeypatch)
    r = {}
    for m in ("off", "required"):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", m)
        rl.clear_otf_cache()
        r[m] = H.rl_decon_file(
            fn,
            str(tmp_path / m / f"t{ext}"),
            tmp_path,
            rl_method=method,
            use_gpu=True,
            save_zarr=results == "zarr",
            decon_bbox=(2, 3, 4, 20, 35, 30),
            mip_axis=(1, 1, 1),
        )
    want = 1 if results == "tiff" or gzarr.write_usable()[0] else 0
    assert sum(writes.values()) == want
    assert r["off"].decon.tobytes() == r["required"].decon.tobytes()
    H.compare_trees(str(tmp_path / "off"), str(tmp_path / "required"))


@pytest.mark.gpu
def test_zarr_written_twice_has_the_same_bytes(gpu, tmp_path, monkeypatch):
    if not gzarr.write_usable()[0]:
        pytest.skip(gzarr.write_usable()[1])
    (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, (40, 96, 88)))
    writes = _write_counter(monkeypatch)
    for k in range(2):
        rl.clear_otf_cache()
        H.rl_decon_file(fn, str(tmp_path / f"r{k}" / "t.zarr"), tmp_path, save_zarr=True)
    assert writes["zarr"] == 2
    H.compare_trees(str(tmp_path / "r0"), str(tmp_path / "r1"), zarr_bytes=True)


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(37, 70, 53), (1, 70, 53), (5, 1, 9)])
def test_mips_on_the_gpu_equal_axis_max(gpu, shape):
    cp = gpu
    from petakit5d.tools import mip

    a = np.random.default_rng(2).integers(0, 65536, shape, dtype=np.uint16)
    a.reshape(-1)[:4] = 65535
    g = cp.asarray(a)
    for axis in (-3, -2, -1):
        want = mip.axis_max(a, axis)
        got = gio.axis_max(g, axis)
        assert got.shape == want.shape and got.dtype == want.dtype
        assert got.tobytes() == want.tobytes()


@pytest.mark.gpu
def test_tiff_written_from_gpu_memory_is_the_cpu_writers(gpu, tmp_path):
    cp = gpu
    a = np.random.default_rng(4).integers(0, 4000, (19, 266, 147), dtype=np.uint16)
    io.write_tiff(a, str(tmp_path / "cpu.tif"))
    gtiff.write_result(gio.DeviceResult(cp.asarray(a)), str(tmp_path / "gpu.tif"), 4)
    with open(tmp_path / "cpu.tif", "rb") as f, open(tmp_path / "gpu.tif", "rb") as g:
        assert f.read() == g.read()


@pytest.mark.parametrize("dtype", ["uint16", "single"])
def test_mips_of_a_device_result_of_another_class_go_through_the_host(tmp_path, monkeypatch, dtype):
    """save_mip_frame takes the MIPs of a uint16 result on the GPU; a result of another class, or
    MIPs of another class, through a host copy and the CPU's rules (the same files)"""
    from petakit5d.decon import rl_gpu
    from petakit5d.tools import mip

    a = (H.frame(1).astype(np.float32) * np.float32(1.5)) if dtype == "single" else H.frame(1)
    used = []
    monkeypatch.setattr(rl_gpu, "_to_host", lambda x: x.get())
    monkeypatch.setattr(
        gio, "axis_max", lambda x, axis: used.append(axis) or mip.axis_max(x.a, axis)
    )
    mip.save_mip_frame(a, str(tmp_path / "cpu" / "t_MIP_z.tif"), axis=(1, 1, 1))
    r = gio.DeviceResult(H.FakeArray(a))
    mip.save_mip_frame(r, str(tmp_path / "gpu" / "t_MIP_z.tif"), axis=(1, 1, 1))
    assert len(used) == (3 if dtype == "uint16" else 0)
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"))


class _GpuError(RuntimeError):
    def __init__(self, text, work_may_still_run=False):
        super().__init__(text)
        self.work_may_still_run = work_may_still_run


@pytest.mark.parametrize("semantics", ["1.8.4", "1.9"])
def test_not_enough_gpu_memory_for_a_write_frees_the_pool_and_retries(
    tmp_path, monkeypatch, semantics
):
    """B1: cpp-zarr's "Not enough GPU memory for this write" is an allocation error: nothing
    kept, the pool's cached blocks freed and the write tried once more (it succeeds here), the
    GPU writes stay on"""
    import cppzarr

    (fn,) = H.make(tmp_path)
    _cpu(tmp_path, fn, str(tmp_path / "cpu" / "t.zarr"), save_zarr=True)
    text = "Not enough GPU memory for this write (384 MiB more needed, 203 MiB free)"
    if semantics == "1.9":
        monkeypatch.setattr(cppzarr, "GpuError", _GpuError, raising=False)
        err = _GpuError("GPU: " + text, False)
    else:
        err = RuntimeError(text)
    log = _write_stand_ins(monkeypatch)
    real = gzarr.write_result
    tries = []

    def once(result, path, block_size, threads):
        tries.append(path)
        if len(tries) == 1:
            raise err
        return real(result, path, block_size, threads)

    monkeypatch.setattr(gzarr, "write_result", once)
    flushed = []
    monkeypatch.setattr(gio, "_free_pool", lambda: flushed.append(1))
    H.rl_decon_file(fn, str(tmp_path / "gpu" / "t.zarr"), tmp_path, use_gpu=None, save_zarr=True)
    assert len(tries) == 2 and flushed == [1] and len(log.gpu) == 1
    assert gio._lost == [] and gzarr._write_off == "" and not gio._lost_libs
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"), zarr_bytes=True)


@pytest.mark.parametrize("semantics", ["1.8.4 text", "1.9 GpuError"])
def test_lost_write_stops_the_librarys_reads_writes_and_releases(tmp_path, monkeypatch, semantics):
    """a write whose work may still run: cpp-zarr's later GPU reads and writes don't run, and its
    gpu_release_buffers is not called again"""
    import cppzarr

    fns = H.make(tmp_path, 2)
    if semantics == "1.9 GpuError":
        monkeypatch.setattr(cppzarr, "GpuError", _GpuError, raising=False)
        err = _GpuError("the GPU did not confirm the write", True)
    else:
        err = RuntimeError("The GPU did not finish compressing within 30 s")
    log = _write_stand_ins(monkeypatch, fail=err)
    released = []
    monkeypatch.setattr(cppzarr, "gpu_release_buffers", lambda: released.append(1), raising=False)
    gio.zarr_used()
    monkeypatch.setattr(
        gzarr,
        "write_usable",
        lambda *a: (False, gzarr._write_off, True) if gzarr._write_off else (True, "", False),
    )
    H.rl_decon_file(fns[0], str(tmp_path / "o" / "t0.zarr"), tmp_path, use_gpu=None, save_zarr=True)
    assert len(log.gpu) == 1 and "cppzarr" in gio._lost_libs and len(gio._lost) == 1
    reads = []
    monkeypatch.setattr(cppzarr, "read_zarr", lambda *a, **kw: reads.append(kw) or None)
    monkeypatch.setattr(gzarr, "_MIN_BYTES", 0)
    assert gzarr.read_tile(fns[1]) is None and reads == []
    gio.release()
    assert released == []
    H.rl_decon_file(
        fns[0], str(tmp_path / "p" / "t0.zarr"), tmp_path, use_gpu=False, save_zarr=True
    )
    assert len(log.gpu) == 1


def test_write_skipped_without_room_and_pool_given_back_when_it_makes_room(monkeypatch):
    """S2: a GPU write runs only with its memory free (its data's factor, measured), counting
    the pool's cached blocks, which are given back first; else the CPU writer, with no attempt"""
    import types

    state = {"free": 0, "pool": 0, "flushed": 0}

    class Pool:
        def free_bytes(self):
            return state["pool"]

        def free_all_blocks(self):
            state["flushed"] += 1
            state["free"] += state["pool"]
            state["pool"] = 0

    fake = types.SimpleNamespace(
        get_default_memory_pool=lambda: Pool(),
        cuda=types.SimpleNamespace(
            runtime=types.SimpleNamespace(memGetInfo=lambda: (state["free"], 0))
        ),
    )
    monkeypatch.setitem(sys.modules, "cupy", fake)
    n = 100 << 20
    need = gio.write_need("cppzarr", n)
    state.update(free=need, pool=0)
    assert gio._write_fits("cppzarr", n) and state["flushed"] == 0
    state.update(free=need // 2, pool=need)
    assert gio._write_fits("cppzarr", n) and state["flushed"] == 1
    state.update(free=need // 2, pool=need // 4)
    assert not gio._write_fits("cppzarr", n) and state["flushed"] == 1
    called = []
    r = gio.DeviceResult(H.FakeArray(np.zeros((4, 4, 4), np.uint16)))
    r.nbytes = n
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    assert not gio._gpu_write(r, lambda: called.append(1), None, gzarr, "cppzarr") and called == []
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(gio.GPUWriteError, match="not enough GPU memory"):
        gio._gpu_write(r, lambda: called.append(1), None, gzarr, "cppzarr")
    assert called == []


def test_writes_stop_at_the_bound(monkeypatch):
    called = []
    r = gio.DeviceResult(H.FakeArray(np.zeros((4, 4, 4), np.uint16)))
    for _ in range(gio._MAX_LOST):
        gio.keep(object())
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    assert not gio._gpu_write(r, lambda: called.append(1), None, gzarr, "cppzarr") and called == []
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(gio.GPUWriteError, match="off after"):
        gio._gpu_write(r, lambda: called.append(1), None, gzarr, "cppzarr")


@pytest.mark.gpu
@pytest.mark.parametrize("fails", [1, 2], ids=["retried", "on the host"])
@pytest.mark.parametrize("cls", [np.uint16, np.float32])
def test_any_nonzero_out_of_memory_never_fails(gpu, monkeypatch, fails, cls):
    """B2: any_nonzero makes no full-size temporary; out of GPU memory it gives back the
    buffers and the pool's blocks, tries again, then checks by pieces on the host"""
    cp = gpu
    real = gio._any_bits
    n = [0]

    def oom(a):
        n[0] += 1
        if n[0] <= fails:
            raise cp.cuda.memory.OutOfMemoryError(1 << 30, 0)
        return real(a)

    monkeypatch.setattr(gio, "_any_bits", oom)
    for a in (np.zeros((6, 7, 8), cls), np.eye(8, dtype=cls)[None].repeat(3, 0)):
        n[0] = 0
        assert gio.any_nonzero(cp.asarray(a)) == bool(np.any(a != 0))
    if cls == np.float32:
        for v in (np.nan, -0.0, np.float32(1e-42)):
            b = np.zeros((3, 4, 5), cls)
            b[1, 2, 3] = v
            n[0] = 0
            assert gio.any_nonzero(cp.asarray(b)) == F._any_nonzero(b), v


def test_a_write_that_cant_run_prints_one_line(tmp_path, monkeypatch, capsys):
    """nit 2: without nvCOMP (or another failure of the write rule) the results are written on
    the CPU with one printed line"""
    fns = H.make(tmp_path, 2)
    log = _write_stand_ins(monkeypatch, usable=(False, "cpp-zarr has no nvCOMP: gone", True))
    for k, fn in enumerate(fns):
        H.rl_decon_file(
            fn, str(tmp_path / "o" / f"t{k}.zarr"), tmp_path, use_gpu=None, save_zarr=True
        )
    out = capsys.readouterr().out
    assert out.count("Results are written from host memory (cpp-zarr has no nvCOMP: gone)") == 1
    assert log.gpu == []


def test_a_failed_write_without_lost_work_turns_the_writes_off(tmp_path, monkeypatch):
    """1.9: a GpuError without work that may still run (a CUDA error): the writes are off for
    the process, nothing kept, the library not lost (its buffers still released)"""
    import cppzarr

    monkeypatch.setattr(cppzarr, "GpuError", _GpuError, raising=False)
    fns = H.make(tmp_path, 2)
    log = _write_stand_ins(monkeypatch, fail=_GpuError("GPU: CUDA_ERROR_LAUNCH_FAILED", False))
    monkeypatch.setattr(
        gzarr,
        "write_usable",
        lambda *a: (False, gzarr._write_off, True) if gzarr._write_off else (True, "", False),
    )
    for k, fn in enumerate(fns):
        H.rl_decon_file(
            fn, str(tmp_path / "o" / f"t{k}.zarr"), tmp_path, use_gpu=None, save_zarr=True
        )
    assert len(log.gpu) == 1 and "CUDA_ERROR" in gzarr._write_off
    assert gio._lost == [] and not gio._lost_libs and gzarr._off == ""


def test_gpu_mips_out_of_memory_fall_back_to_the_host_copy(tmp_path, monkeypatch):
    """the one-piece result's MIPs on the GPU, out of memory twice (the libraries' buffers and
    the pool given back between), come from the host copy: the same files"""
    from petakit5d.decon import rl_gpu
    from petakit5d.tools import mip

    a = (np.arange(20 * 30 * 40) % 977).astype(np.uint16).reshape(20, 30, 40)
    mip.save_mip_frame(a, str(tmp_path / "cpu" / "t_MIP_z.tif"), axis=(1, 1, 1))
    tries, released = [], []

    def oom(x, axis):
        tries.append(axis)
        raise MemoryError("Out of memory allocating 1,024 bytes")

    monkeypatch.setattr(gio, "axis_max", oom)
    monkeypatch.setattr(gio, "release", lambda call_end=False: released.append(1))
    monkeypatch.setattr(gio, "_free_pool", lambda: released.append(2))
    monkeypatch.setattr(rl_gpu, "_to_host", lambda x: x.get())
    mip.save_mip_frame(
        gio.DeviceResult(H.FakeArray(a)), str(tmp_path / "gpu" / "t_MIP_z.tif"), axis=(1, 1, 1)
    )
    assert len(tries) == 2 and released == [1, 2]
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"))
