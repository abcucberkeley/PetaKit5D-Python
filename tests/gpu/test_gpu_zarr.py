"""Zarr arrays read straight into GPU memory for the GPU deconvolution (petakit5d.gpu.zarr), and
what both formats share (petakit5d.gpu.io).

Without a GPU: the switch's ``read`` value, the reasons the read can't run (no CuPy import, no
call of cpp-zarr's gpu_available), the rule (layout, class, dimensions, size), the nvCOMP rule
with stand-ins of cpp-zarr 1.8's and 1.9's semantics, the read's fallbacks (stand-ins for CuPy
and cpp-zarr's GPU API), the release of both libraries' buffers. A CPU decon of zarr files never
starts CUDA for it.

With a GPU (``-m gpu``; run them with PETAKIT5D_GPU_IO=required and CPPZARR_GPU_STRICT=1): the
tile equals ``io.read_zarr`` for the classes, codecs, chunkings and formats it may meet, arrays
outside the rule are read on the CPU, ``decon_file`` gives the same files with the switch off and
required (one GPU read a file), the read-ahead runs on its stream, a timed-out read keeps its
out, a forked child prints nothing, two GPUs keep to the selected one, and the self-test reports
the zarr read and write.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import warnings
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
from petakit5d.gpu import zarr as gzarr  # noqa: E402

IM = H.IM


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    H.fresh_state(monkeypatch)
    yield
    F.drop_staged()


# ---------------------------------------------------------------------------------------------
# the switch, the rule and the reasons (no GPU)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "reads", "writes"),
    [
        (None, True, True),
        ("auto", True, True),
        ("read", True, False),
        (" Read ", True, False),
        ("off", False, False),
        ("required", True, True),
    ],
)
def test_switch_read_keeps_the_cpu_writers(monkeypatch, value, reads, writes):
    if value is None:
        monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    else:
        monkeypatch.setenv("PETAKIT5D_GPU_IO", value)
    assert (gio.mode() != "off") is reads
    assert gio.writes_on() is writes


def _fake_cppzarr(monkeypatch, available=(True, ""), api=True, nvcomp=None):
    """cpp-zarr with (or without) the GPU API, gpu_available stubbed; ``nvcomp``: 1.9's
    gpu_nvcomp_version's pair, or None for 1.8's semantics (no such call)"""
    import cppzarr

    spy = H.Spy(available)
    if api:
        monkeypatch.setattr(cppzarr, "gpu_available", spy, raising=False)
        monkeypatch.setattr(cppzarr, "gpu_release_buffers", H.Spy(None), raising=False)
    else:
        for name in ("gpu_available", "gpu_release_buffers"):
            if hasattr(cppzarr, name):
                monkeypatch.delattr(cppzarr, name)
    if nvcomp is None:
        if hasattr(cppzarr, "gpu_nvcomp_version"):
            monkeypatch.delattr(cppzarr, "gpu_nvcomp_version")
    else:
        monkeypatch.setattr(cppzarr, "gpu_nvcomp_version", H.Spy(nvcomp), raising=False)
    return spy


def test_usable_switched_off(monkeypatch):
    spy = _fake_cppzarr(monkeypatch)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    ok, why = gzarr.usable()
    assert not ok and "switched off" in why and spy.calls == 0


def test_usable_not_linux(monkeypatch):
    spy = _fake_cppzarr(monkeypatch)
    monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    ok, why = gzarr.usable()
    assert not ok and "Linux" in why and spy.calls == 0


def test_usable_without_the_api(monkeypatch):
    _fake_cppzarr(monkeypatch, api=False)
    monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    ok, why = gzarr.usable()
    assert not ok and "no GPU read" in why


def test_usable_in_a_forked_child(monkeypatch):
    spy = _fake_cppzarr(monkeypatch)
    monkeypatch.setattr(gio, "_forked", True)
    ok, why = gzarr.usable()
    assert not ok and "forked" in why and spy.calls == 0


def test_usable_asks_gpu_available_once(monkeypatch):
    spy = _fake_cppzarr(monkeypatch, available=(False, "nvCOMP was not found"))
    monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    for _ in range(3):
        ok, why = gzarr.usable()
        assert not ok and "nvCOMP was not found" in why
    assert spy.calls == 1


def test_import_imports_nothing_heavy():
    code = (
        "import sys; import petakit5d.gpu.zarr, petakit5d.gpu.io; "
        "print(sorted(m for m in ('cupy', 'cppzarr', 'cpptiff', 'numpy') if m in sys.modules))"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "[]"


def _array(tmp_path, name="a.zarr", data=None, **kw):
    fn = str(tmp_path / name)
    io.write_zarr(H.frame(1) if data is None else data, fn, block_size=(16, 32, 32), **kw)
    return fn


@pytest.mark.parametrize(
    "case",
    [
        "native",
        "image",
        "single",
        "double",
        "matlab",
        "matlab image",
        "matlab 2d",
        "matlab uint8",
        "uint8",
        "2d",
        "small",
        "tif",
    ],
)
def test_file_rule(tmp_path, monkeypatch, case):
    import cppzarr

    monkeypatch.setattr(gzarr, "_MIN_BYTES", 0)
    im = H.frame(1)
    fn = str(tmp_path / "a.zarr")
    want = None
    if case == "native":
        io.write_zarr(im, fn)
        want = (IM, "uint16", True, "zyx")
    elif case == "image":
        io.write_zarr(im[0], fn)
        want = (IM[1:], "uint16", True, "zyx")
    elif case in ("single", "double"):
        io.write_zarr(im.astype({"single": np.float32, "double": np.float64}[case]), fn)
        want = (IM, {"single": "float32", "double": "float64"}[case], True, "zyx")
    elif case == "matlab":
        # (MATLAB's layout: order F, [ny, nx, nz]; read on the GPU and transposed there)
        cppzarr.write_zarr(fn, np.asfortranarray(np.moveaxis(im, 0, -1)), order="F")
        want = (IM, "uint16", True, "yxz")
    elif case == "matlab image":
        # ([ny, nx, 1]: an image, as io.read_zarr returns it)
        cppzarr.write_zarr(fn, np.asfortranarray(np.moveaxis(im[:1], 0, -1)), order="F")
        want = (IM[1:], "uint16", True, "yxz")
    elif case == "matlab 2d":
        cppzarr.write_zarr(fn, np.asfortranarray(im[0]), order="F")
    elif case == "matlab uint8":
        H.write_matlab_zarr(fn, im.astype(np.uint8))
    elif case == "uint8":
        io.write_zarr(im.astype(np.uint8), fn)
    elif case == "2d":
        io.create_zarr(fn, data_size=IM[1:], block_size=(32, 32), expand_2d_dim=False)
    elif case == "small":
        io.write_zarr(im, fn)
        monkeypatch.setattr(gzarr, "_MIN_BYTES", im.nbytes + 1)
    else:
        fn = str(tmp_path / "a.tif")
        H.write_tiff(fn, im)
    assert gzarr._file_rule(fn) == want


def test_matlab_layout_planes_wider_than_the_transposes_grid_go_to_the_cpu(tmp_path, monkeypatch):
    """a MATLAB-layout array whose planes have more than 65535 x 32 columns: that file's CPU read
    (the transpose's grid), never the process's MATLAB-layout reads off"""
    import cppzarr

    monkeypatch.setattr(gzarr, "_MIN_BYTES", 0)
    for nx, want in ((32 * gzarr._GRID_MAX, True), (32 * gzarr._GRID_MAX + 1, False)):
        fn = str(tmp_path / f"w{nx}.zarr")
        cppzarr.create_zarr(fn, [2, nx, 3], "uint16", chunks=[2, 4096, 3], order="F")
        assert (gzarr._file_rule(fn) is not None) == want, nx
    assert gzarr._swap_off == ""


def test_uncompressed_arrays_are_marked(tmp_path):
    fn = _array(tmp_path)
    H.edit_zarray(fn, compressor=None)
    assert gzarr._compressed(H.zarray(fn)) is False
    assert gzarr._compressed({"zarr_format": 3, "codecs": [{"name": "bytes"}]}) is False
    assert gzarr._compressed({"zarr_format": 3, "codecs": [{"name": "bytes"}, "zstd"]}) is True


_NO_CUDA = """
import os, sys, warnings
import numpy as np
import cppzarr
from petakit5d import io
from petakit5d.gpu import zarr as gzarr
calls = []
for name in ("gpu_available", "gpu_release_buffers", "gpu_nvcomp_version"):
    setattr(cppzarr, name, lambda *a, _n=name, **k: calls.append(_n) or (True, ""))
real_read, real_write = cppzarr.read_zarr, cppzarr.write_zarr
def read(*a, **kw):
    if kw.get("out") is not None and not isinstance(kw["out"], np.ndarray):
        calls.append("gpu read")
    return real_read(*a, **kw)
def write(path, data, *a, **kw):
    if not isinstance(data, np.ndarray) or kw.get("stream") is not None:
        calls.append("gpu write")
    return real_write(path, data, *a, **kw)
cppzarr.read_zarr, cppzarr.write_zarr = read, write
gzarr._MIN_BYTES = 0   # (the rule would take these small arrays)
from petakit5d.decon import rl_file as F, file as FR
from petakit5d.testing.synth import write_tiff, decon_psf
d = sys.argv[1]
im = (np.arange(12 * 20 * 18) % 400 + 100).astype(np.uint16).reshape(12, 20, 18)
for k in range(2):
    io.write_zarr(im, f"{d}/t{k}.zarr")
write_tiff(f"{d}/psf.tif", np.floor(decon_psf((11, 11, 11), (2.0, 1.5)) + 0.5).astype(np.uint16))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    F.rl_decon_file(f"{d}/t0.zarr", f"{d}/o/t0.zarr", f"{d}/psf.tif", 0.108, 0.2, 0.1,
                    rl_method="simplified", decon_iter=2, background=100, use_gpu=False,
                    save_zarr=True)
    FR.decon_file([f"{d}/t0.zarr", f"{d}/t1.zarr"], 0.108, 0.2, f"{d}/job",
                  psf_file=f"{d}/psf.tif", dz_psf=0.1, decon_iter=2, rl_method="simplified",
                  edge_erosion=0, gpu_job=False, parse_cluster=False, save_zarr=True)
from petakit5d.jobs import isolation
isolation._free_gpu_pools()
assert os.path.isdir(f"{d}/o/t0.zarr") and os.path.isdir(f"{d}/job/t1.zarr")
print("cupy" in sys.modules, calls)
"""


def test_cpu_decon_of_zarr_files_never_starts_the_gpu_path(tmp_path):
    """a CPU decon (use_gpu False, a CPU task) of zarr files with zarr results never imports
    CuPy, asks cpp-zarr's gpu_available or gpu_nvcomp_version, gives back its buffers, or reads
    or writes GPU memory (a fresh process)"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    env.pop("PETAKIT5D_GPU_IO", None)
    p = subprocess.run(
        [sys.executable, "-c", _NO_CUDA, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert p.returncode == 0, p.stderr[-3000:]
    assert p.stdout.strip().splitlines()[-1] == "False []"


# ---------------------------------------------------------------------------------------------
# the read's fallbacks, with stand-ins for CuPy and cpp-zarr's GPU read
# ---------------------------------------------------------------------------------------------


class _Reads:
    def __init__(self):
        self.gpu = 0
        self.released = 0
        self.outs = []


def _same_path(p) -> str:
    return os.path.normcase(os.path.normpath(os.fspath(p)))


def _gpu_read_stand_ins(
    monkeypatch, *, fail=None, oom=False, available=(True, ""), damaged=(), nvcomp=("6.1.0", "")
):
    """the GPU read with stand-ins: a selected GPU, CuPy's arrays as FakeArray, cpp-zarr's read
    into them from its CPU read (or raising ``fail``); the CPU reads of the arrays in ``damaged``
    raise as for a damaged array (paths compared as the system spells them: io.read_zarr hands
    cpp-zarr its path with forward slashes, which Windows' tmp_path doesn't have)"""
    import cppzarr

    real = cppzarr.read_zarr
    log = _Reads()
    damaged = {_same_path(p) for p in damaged}

    def read(path, *a, out=None, stream=None, **kw):
        if isinstance(out, H.FakeArray):
            log.gpu += 1
            log.outs.append(out)
            if fail is not None:
                raise fail
            out.a[...] = real(path, *a, **kw).reshape(out.shape)
            return out
        if _same_path(path) in damaged:
            raise RuntimeError("blosc decompression failed (stand-in of a damaged array)")
        return real(path, *a, out=out, **kw)

    def release():
        log.released += 1

    monkeypatch.setattr(cppzarr, "read_zarr", read)
    monkeypatch.setattr(cppzarr, "gpu_available", H.Spy(available), raising=False)
    monkeypatch.setattr(cppzarr, "gpu_release_buffers", release, raising=False)
    if nvcomp is None:
        if hasattr(cppzarr, "gpu_nvcomp_version"):
            monkeypatch.delattr(cppzarr, "gpu_nvcomp_version")
    else:
        monkeypatch.setattr(cppzarr, "gpu_nvcomp_version", H.Spy(nvcomp), raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(gzarr, "_MIN_BYTES", 0)
    monkeypatch.setattr(gzarr, "_select", lambda: True)
    monkeypatch.setattr(gzarr, "_cupy", lambda: H.fake_cupy(oom))
    H.hide_gpu(monkeypatch)
    monkeypatch.setattr(gio, "any_nonzero", lambda a: bool(np.any(a.a != 0)))
    monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    monkeypatch.delenv("PETAKIT5D_GPU_IO_MIN_BYTES", raising=False)
    return log


def test_read_tile_stand_in_equals_the_cpu_read(tmp_path, monkeypatch):
    log = _gpu_read_stand_ins(monkeypatch)
    (fn,) = H.make(tmp_path)
    t = gzarr.read_tile(fn)
    assert t is not None and log.gpu == 1 and t.shape == IM and t.dtype == np.uint16
    np.testing.assert_array_equal(t.to_host(), io.read_zarr(fn))
    with pytest.raises(RuntimeError, match="already used"):
        t.take()


def test_read_tile_of_one_plane_is_an_image(tmp_path, monkeypatch):
    _gpu_read_stand_ins(monkeypatch)
    fn = _array(tmp_path, data=H.frame(1)[:1])
    t = gzarr.read_tile(fn)
    assert t.shape == IM[1:]
    np.testing.assert_array_equal(t.to_host(), io.read_zarr(fn))


@pytest.mark.parametrize(
    ("semantics", "nvcomp", "compressed", "on_gpu"),
    [
        ("1.8: gpu_available false", None, True, False),
        ("1.9: no nvCOMP", (None, "libnvcomp.so.5 was not found"), True, False),
        ("1.9: no nvCOMP, uncompressed", (None, "libnvcomp.so.5 was not found"), False, True),
        ("1.9: nvCOMP", ("6.1.0", ""), True, True),
    ],
)
def test_nvcomp_rule(tmp_path, monkeypatch, capsys, semantics, nvcomp, compressed, on_gpu):
    """without nvCOMP a compressed array is read on the CPU (one printed line; the port's own
    read is faster than cpp-zarr's host route); an uncompressed one needs none"""
    available = (False, "nvCOMP was not found") if semantics.startswith("1.8") else (True, "")
    log = _gpu_read_stand_ins(monkeypatch, available=available, nvcomp=nvcomp)
    fns = [_array(tmp_path, f"a{k}.zarr") for k in range(2)]
    if not compressed:
        for fn in fns:
            H.edit_zarray(fn, compressor=None)
            io.write_zarr(H.frame(1), fn, create=False)
    for fn in fns:
        t = gzarr.read_tile(fn)
        assert (t is not None) is on_gpu, semantics
        if t is not None:
            np.testing.assert_array_equal(t.to_host(), io.read_zarr(fn))
    assert log.gpu == (2 if on_gpu else 0)
    out = capsys.readouterr().out
    if on_gpu:
        assert out == ""
    else:
        assert out.count("Zarr files are read on the CPU") == 1, out
        assert "the results are the same" in out
        monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
        with pytest.raises(gzarr.GPUZarrReadError, match="nvCOMP"):
            gzarr.read_tile(fns[0])


@pytest.mark.parametrize("case", ["off", "no gpu", "small"])
def test_read_tile_leaves_arrays_outside_the_rule_to_the_cpu(tmp_path, monkeypatch, case):
    log = _gpu_read_stand_ins(monkeypatch)
    fn = _array(tmp_path)
    if case == "no gpu":
        monkeypatch.setattr(gzarr, "_select", lambda: False)
    if case == "small":
        monkeypatch.setattr(gzarr, "_MIN_BYTES", 1 << 40)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off" if case == "off" else "required")
    assert gzarr.read_tile(fn) is None
    assert log.gpu == 0


def _swap_stand_in(monkeypatch, fail=None):
    """gpu.zarr.swap_planes on FakeArrays (raising ``fail``), its calls counted"""
    calls = []

    def swap(cp, src, stream=None, ahead=False):
        calls.append(src.shape)
        if fail is not None:
            raise fail
        return H.FakeArray(np.ascontiguousarray(np.swapaxes(src.a, 1, 2)))

    monkeypatch.setattr(gzarr, "swap_planes", swap)
    return calls


@pytest.mark.parametrize("ahead", [False, True])
@pytest.mark.parametrize(
    "box", [None, (0, 0, 0, *IM), (3, 5, 7, 21, 33, 30), (4, 0, 0, 5, 40, 36)], ids=str
)
def test_matlab_layout_read_stand_in_equals_the_cpu_read(tmp_path, monkeypatch, ahead, box):
    """an array in MATLAB's layout: cpp-zarr's read in order F into the Fortran view of a C
    (z, x, y) buffer, the planes turned around after it: io.read_zarr's values, shape and box"""
    log = _gpu_read_stand_ins(monkeypatch)
    calls = _swap_stand_in(monkeypatch)
    im = H.frame(1)
    fn = H.write_matlab_zarr(tmp_path / "m.zarr", im, (8, 16, 16))
    t = gzarr.read_tile(fn, ahead=ahead) if box is None else gzarr.read_box(fn, box, ahead=ahead)
    ref = io.read_zarr(fn, input_bbox=box)
    assert t is not None and log.gpu == 1 and t.ahead == ahead
    b = box or (0, 0, 0, *IM)
    assert calls == [(b[3] - b[0], b[5] - b[2], b[4] - b[1])]
    assert log.outs[0].shape == (b[4] - b[1], b[5] - b[2], b[3] - b[0])  # (the Fortran view)
    assert t.shape == ref.shape and t.dtype == ref.dtype
    assert t.to_host().tobytes() == ref.tobytes()


def test_matlab_layout_image_is_an_image(tmp_path, monkeypatch):
    _gpu_read_stand_ins(monkeypatch)
    _swap_stand_in(monkeypatch)
    fn = H.write_matlab_zarr(tmp_path / "m.zarr", H.frame(1)[:1])
    t = gzarr.read_tile(fn)
    ref = io.read_zarr(fn)
    assert t.shape == ref.shape == IM[1:]
    assert t.to_host().tobytes() == ref.tobytes()


def test_matlab_layout_transpose_out_of_memory_reads_on_the_cpu(tmp_path, monkeypatch):
    """no GPU memory for the transposed tile: the CPU read, not sticky; required raises"""
    log = _gpu_read_stand_ins(monkeypatch)
    calls = _swap_stand_in(monkeypatch, fail=H.FakeOOM("out of memory to allocate"))
    fn = H.write_matlab_zarr(tmp_path / "m.zarr", H.frame(1))
    assert gzarr.read_tile(fn) is None and gzarr.read_tile(fn) is None
    assert log.gpu == 2 and len(calls) == 2 and gzarr._swap_off == "" and gio._lost == []
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(gzarr.GPUZarrReadError, match="no GPU memory for the transposed tile"):
        gzarr.read_tile(fn)


def test_matlab_layout_transpose_failure_turns_the_layout_off(tmp_path, monkeypatch, capsys):
    """a failed transpose (its kernel's compile or launch): MATLAB-layout arrays are read on the
    CPU for the process (one line), native arrays still on the GPU; required raises"""
    log = _gpu_read_stand_ins(monkeypatch)
    calls = _swap_stand_in(monkeypatch, fail=RuntimeError("NVRTC_ERROR_COMPILATION"))
    fn = H.write_matlab_zarr(tmp_path / "m.zarr", H.frame(1))
    assert gzarr.read_tile(fn) is None and log.gpu == 1 and len(calls) == 1
    assert "NVRTC_ERROR_COMPILATION" in gzarr._swap_off and gzarr._off == ""
    out = capsys.readouterr().out
    assert out.count("MATLAB's layout are read on the CPU") == 1
    assert gzarr.read_tile(fn) is None and log.gpu == 1  # (no GPU call any more)
    assert gzarr.read_tile(_array(tmp_path)) is not None and log.gpu == 2
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(gzarr, "_swap_off", "")
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(gzarr.GPUZarrReadError, match="GPU transpose of MATLAB's layout failed"):
        gzarr.read_tile(fn)


@pytest.mark.parametrize("ahead", [False, True])
def test_matlab_layout_failed_read_keeps_its_buffer(tmp_path, monkeypatch, ahead):
    """a failed read whose work may still run keeps the C buffer it read into (the Fortran
    view's memory), and nothing is transposed"""
    import gc

    log = _gpu_read_stand_ins(
        monkeypatch, fail=RuntimeError("The GPU did not finish decompressing within 30 s")
    )
    calls = _swap_stand_in(monkeypatch)
    fn = H.write_matlab_zarr(tmp_path / "m.zarr", H.frame(1))
    assert gzarr.read_tile(fn, ahead=ahead) is None
    gc.collect()
    assert len(gio._lost) == 1 and calls == []
    assert gio._lost[0].shape == (IM[0], IM[2], IM[1])  # (the buffer, (z, x, y))
    assert np.shares_memory(gio._lost[0].a, log.outs[0].a)


@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_matlab_layout_tile_goes_to_the_decon(tmp_path, monkeypatch, method):
    """rl_decon_file of a MATLAB-layout zarr: one GPU read, the CPU read's result"""
    (fn,) = H.make(tmp_path)
    mfn = H.write_matlab_zarr(tmp_path / "data" / "m.zarr", io.read_zarr(fn))
    H.rl_decon_file(mfn, str(tmp_path / "cpu" / "t.tif"), tmp_path, rl_method=method, use_gpu=False)
    log = _gpu_read_stand_ins(monkeypatch)
    calls = _swap_stand_in(monkeypatch)
    rl.clear_otf_cache()
    H.rl_decon_file(mfn, str(tmp_path / "gpu" / "t.tif"), tmp_path, rl_method=method, use_gpu=None)
    assert log.gpu == 1 and len(calls) == 1
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"))


@pytest.mark.parametrize("ahead", [False, True])
def test_failed_read_keeps_its_out(tmp_path, monkeypatch, ahead):
    import gc

    log = _gpu_read_stand_ins(
        monkeypatch, fail=RuntimeError("The GPU did not finish decompressing within 30 s")
    )
    fn = _array(tmp_path)
    assert gzarr.read_tile(fn, ahead=ahead) is None
    gc.collect()
    assert len(gio._lost) == 1 and gio._lost[0] is log.outs[0]
    # (work that may still run: off at once, and cpp-zarr is no longer asked to release)
    assert "did not finish" in gzarr._off and log.released == 0


def test_timeout_with_an_allocation_error_keeps_its_out(tmp_path, monkeypatch):
    """cpp-zarr's timeout text names no marker: an error that also looks like an allocation
    error keeps out (texts may only keep more memory, never free more)"""
    err = RuntimeError(
        "The GPU did not finish decompressing within 30 s: Could not allocate GPU memory "
        "(cuMemAlloc): out of memory"
    )
    log = _gpu_read_stand_ins(monkeypatch, fail=err)
    fn = _array(tmp_path)
    assert gzarr.read_tile(fn) is None
    assert len(gio._lost) == 1 and gio._lost[0] is log.outs[0]


def test_allocation_failure_frees_its_out_and_is_not_sticky(tmp_path, monkeypatch):
    err = RuntimeError("Could not allocate GPU memory (cuMemAlloc): out of memory")
    log = _gpu_read_stand_ins(monkeypatch, fail=err)
    fn = _array(tmp_path)
    assert gzarr.read_tile(fn) is None and gio._lost == [] and gzarr._off == ""
    assert log.released == 1
    assert gzarr.read_tile(fn) is None and log.gpu == 2


def test_no_memory_for_the_tile(tmp_path, monkeypatch):
    log = _gpu_read_stand_ins(monkeypatch, oom=True)
    fn = _array(tmp_path)
    assert gzarr.read_tile(fn) is None and log.gpu == 0 and gzarr._off == ""
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(gzarr.GPUZarrReadError, match="no GPU memory"):
        gzarr.read_tile(fn)


def test_required_turns_cppzarr_off_after_lost_work(tmp_path, monkeypatch):
    """required mode: work that may still run keeps the tile and turns cpp-zarr off too; the
    next read raises without a GPU call"""
    log = _gpu_read_stand_ins(monkeypatch, fail=RuntimeError("the kernel timed out"))
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    fn = _array(tmp_path)
    with pytest.raises(gzarr.GPUZarrReadError, match="timed out") as e:
        gzarr.read_tile(fn)
    assert e.value.identifier == "petakit5d:gpu:zarrReadRequired"
    assert len(gio._lost) == 1 and "cppzarr" in gio._lost_libs and gzarr._off
    with pytest.raises(gzarr.GPUZarrReadError, match="timed out"):
        gzarr.read_tile(fn)
    assert log.gpu == 1 and log.released == 0


def test_reads_stop_at_the_bound_in_every_mode(tmp_path, monkeypatch):
    log = _gpu_read_stand_ins(monkeypatch)
    for _ in range(gio._MAX_LOST):
        gio.keep(object())
    fn = _array(tmp_path)
    assert gzarr.read_tile(fn) is None and log.gpu == 0
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(gzarr.GPUZarrReadError, match="off after 4 failed"):
        gzarr.read_tile(fn)
    assert log.gpu == 0


def test_bound_is_shared_with_the_tiff_reads(tmp_path, monkeypatch):
    """kept arrays of either format count towards one bound"""
    import cpptiff

    from petakit5d.gpu import tiff

    _gpu_read_stand_ins(monkeypatch)
    monkeypatch.setattr(cpptiff, "gpu_available", H.Spy(), raising=False)
    monkeypatch.setattr(cpptiff, "gpu_release_buffers", H.Spy(None), raising=False)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    for _ in range(gio._MAX_LOST):
        gio.keep(object())
    fn = str(tmp_path / "a.tif")
    H.write_tiff(fn, H.frame(1))
    monkeypatch.setattr(tiff, "_MIN_BYTES", 0)
    with pytest.raises(tiff.GPUTiffReadError, match="off after 4 failed"):
        tiff.read_tile(fn)
    with pytest.raises(gzarr.GPUZarrReadError, match="off after 4 failed"):
        gzarr.read_tile(_array(tmp_path))


class _GpuError(RuntimeError):
    """the stand-in of cpp-zarr 1.9's GpuError"""

    def __init__(self, text, work_may_still_run):
        super().__init__(text)
        self.work_may_still_run = work_may_still_run


@pytest.mark.parametrize(
    ("err", "kept", "off", "cpu", "damaged"),
    [
        (_GpuError("could not confirm that the GPU finished", True), True, True, 0, False),
        (_GpuError("CUDA_ERROR_LAUNCH_FAILED", False), False, True, 0, False),
        (
            _GpuError("Could not allocate GPU memory (cuMemAlloc): out of memory", False),
            False,
            False,
            0,
            False,
        ),
        (_GpuError("GPU: Not enough GPU memory for this read", False), False, False, 0, False),
        (_GpuError("its work may still write into out", False), True, True, 0, False),
        (
            RuntimeError("The chunk could not be decompressed: it may be damaged"),
            False,
            False,
            1,
            True,
        ),
        (RuntimeError("The chunk could not be decompressed"), False, True, 1, False),
        (
            TypeError("read_zarr() got an unexpected keyword argument 'stream'"),
            False,
            True,
            0,
            False,
        ),
    ],
    ids=[
        "may still run",
        "cuda error",
        "allocation",
        "not enough",
        "text",
        "damaged",
        "plain error, good file",
        "broken",
    ],
)
def test_gpu_error_class_decides_with_cpp_zarr_1_9(
    tmp_path, monkeypatch, err, kept, off, cpu, damaged
):
    """with cpp-zarr's GpuError: its work_may_still_run (or a text) keeps out and turns cpp-zarr
    off; another GpuError turns the read off (but for an allocation error) without the CPU read's
    check; a plain RuntimeError goes to the CPU read (a damaged array leaves the read on); another
    error type is a broken GPU path: off, with a warning"""
    import cppzarr

    monkeypatch.setattr(cppzarr, "GpuError", _GpuError, raising=False)
    log = _gpu_read_stand_ins(monkeypatch, fail=err)
    asked = []
    monkeypatch.setattr(gzarr, "_cpu_reads", lambda *a: asked.append(1) or not damaged)
    fn = _array(tmp_path)
    if isinstance(err, TypeError):
        with pytest.warns(gio.GPUIOPathWarning, match="cppzarr"):
            assert gzarr.read_tile(fn) is None
    else:
        assert gzarr.read_tile(fn) is None
    assert (len(gio._lost) == 1) is kept and (gzarr._off != "") is off and len(asked) == cpu
    assert ("cppzarr" in gio._lost_libs) is kept
    assert log.gpu == 1
    if isinstance(err, TypeError):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
        monkeypatch.setattr(gzarr, "_off", "")
        with pytest.raises(gzarr.GPUZarrReadError):
            gzarr.read_tile(fn)


@pytest.mark.parametrize(
    "err",
    [
        RuntimeError("The GPU did not finish decompressing within 30 s: a chunk may be damaged"),
        RuntimeError("could not confirm that the GPU finished; its work may still write into out"),
        _GpuError("lost", True),
    ],
    ids=["1.8 timeout", "1.9 text", "1.9 GpuError"],
)
@pytest.mark.parametrize("damaged", [True, False], ids=["damaged", "good"])
def test_work_that_may_still_run_turns_the_path_off_also_for_a_damaged_array(
    tmp_path, monkeypatch, capsys, err, damaged
):
    """after work that may still run, cpp-zarr's GPU reads and writes are off for the process
    whatever the CPU read gives (a damaged chunk that hangs nvCOMP), its buffers are no longer
    released, and the next array goes to the CPU with no GPU call"""
    import cppzarr

    fns = [_array(tmp_path, f"a{k}.zarr") for k in range(2)]
    if isinstance(err, _GpuError):
        monkeypatch.setattr(cppzarr, "GpuError", _GpuError, raising=False)
    log = _gpu_read_stand_ins(monkeypatch, fail=err, damaged={fns[0]} if damaged else set())
    assert gzarr.read_tile(fns[0]) is None
    assert gzarr._off and gzarr._write_off and "cppzarr" in gio._lost_libs
    assert len(gio._lost) == 1 and log.released == 0
    assert "read on the CPU" in capsys.readouterr().out
    assert gzarr.read_tile(fns[1]) is None and log.gpu == 1
    assert not gzarr.write_usable()[0]
    gio.release()
    assert log.released == 0


@pytest.mark.parametrize(
    "err",
    [
        RuntimeError(
            "Not enough GPU memory for this read (384 MiB more needed, 203 MiB free): free memory "
            "or read a smaller region"
        ),
        "gpuerror",
    ],
    ids=["1.8.4", "1.9"],
)
def test_not_enough_gpu_memory_is_an_allocation_error(tmp_path, monkeypatch, err):
    """B1: cpp-zarr's own free-memory check fails before anything is queued: nothing kept, the
    read not off, both libraries' buffers given back, the next read tried again"""
    import cppzarr

    if err == "gpuerror":
        monkeypatch.setattr(cppzarr, "GpuError", _GpuError, raising=False)
        err = _GpuError("GPU: Not enough GPU memory for this read (384 MiB more needed)", False)
    log = _gpu_read_stand_ins(monkeypatch, fail=err)
    fn = _array(tmp_path)
    assert gzarr.read_tile(fn) is None
    assert gio._lost == [] and gzarr._off == "" and gzarr._write_off == ""
    assert not gio._lost_libs and log.released == 1
    assert gzarr.read_tile(fn) is None and log.gpu == 2


def test_damaged_array_leaves_the_gpu_read_on(tmp_path, monkeypatch, capsys):
    """with 1.9's GpuError, a plain error on an array the CPU can't read either is the data's:
    the GPU read stays on, nothing is kept"""
    import cppzarr

    monkeypatch.setattr(cppzarr, "GpuError", _GpuError, raising=False)
    fns = [_array(tmp_path, f"a{k}.zarr") for k in range(2)]
    log = _gpu_read_stand_ins(monkeypatch, fail=RuntimeError("bad chunk"), damaged={fns[0]})
    for _ in range(gio._MAX_LOST + 1):
        assert gzarr.read_tile(fns[0]) is None
    assert gzarr._off == "" and gio._lost == [] and log.gpu == gio._MAX_LOST + 1
    assert capsys.readouterr().out == ""


def test_good_array_after_a_failed_read_turns_it_off(tmp_path, monkeypatch, capsys):
    fns = [_array(tmp_path, f"a{k}.zarr") for k in range(2)]
    log = _gpu_read_stand_ins(monkeypatch, fail=RuntimeError("bad chunk"), damaged={fns[1]})
    assert gzarr.read_tile(fns[0]) is None and "bad chunk" in gzarr._off
    assert "read on the CPU" in capsys.readouterr().out
    assert gzarr.read_tile(fns[1]) is None and log.gpu == 1


@pytest.mark.parametrize("why", ["unavailable", "no api", "not linux", "forked"])
def test_required_raises(tmp_path, monkeypatch, why):
    import cppzarr

    log = _gpu_read_stand_ins(
        monkeypatch,
        available=(False, "no driver") if why == "unavailable" else (True, ""),
    )
    if why == "no api":
        monkeypatch.delattr(cppzarr, "gpu_available")
    if why == "not linux":
        monkeypatch.setattr(sys, "platform", "win32")
    if why == "forked":
        monkeypatch.setattr(gio, "_forked", True)
    fn = _array(tmp_path)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(gzarr.GPUZarrReadError) as e:
        gzarr.read_tile(fn)
    assert e.value.identifier == "petakit5d:gpu:zarrReadRequired"
    assert isinstance(e.value, gio.GPUIORequiredError) and log.gpu == 0


@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_zarr_tile_goes_past_the_registry_to_the_decon(tmp_path, monkeypatch, method):
    (fn,) = H.make(tmp_path)
    H.rl_decon_file(fn, str(tmp_path / "cpu" / "t.tif"), tmp_path, rl_method=method, use_gpu=False)
    log = _gpu_read_stand_ins(monkeypatch)
    rl.clear_otf_cache()
    H.rl_decon_file(fn, str(tmp_path / "gpu" / "t.tif"), tmp_path, rl_method=method, use_gpu=None)
    assert log.gpu == 1
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"))


def test_read_ahead_stages_the_next_zarr_tile_once(tmp_path, monkeypatch):
    fns = H.make(tmp_path, 3)
    H.decon_file(fns, str(tmp_path / "cpu"), str(tmp_path), save_zarr=True)
    log = _gpu_read_stand_ins(monkeypatch)
    made = []
    real_tile = gzarr.read_tile

    def spy(path, *, ahead=False, **kw):
        t = real_tile(path, ahead=ahead, **kw)
        made.append((os.path.basename(path), ahead, t))
        return t

    monkeypatch.setattr(gzarr, "read_tile", spy)
    real = F.rl_decon_file

    def fake(*args, **kw):
        if kw.get("use_gpu"):
            kw["use_gpu"] = None
        return real(*args, **kw)

    monkeypatch.setattr(F, "rl_decon_file", fake)
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 10**15)
    H.decon_file(fns, str(tmp_path / "gpu"), str(tmp_path), gpu_job=True, save_zarr=True)
    assert [(n, a) for n, a, _ in made] == [
        ("tile_000.zarr", False),
        ("tile_001.zarr", True),
        ("tile_002.zarr", True),
    ]
    assert all(t is not None and t.taken for _, _, t in made) and log.gpu == 3
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"))


# ---------------------------------------------------------------------------------------------
# release() of both libraries
# ---------------------------------------------------------------------------------------------


def test_release_asks_both_libraries(monkeypatch):
    import cpptiff
    import cppzarr

    t, z = H.Spy(None), H.Spy(None)
    monkeypatch.setattr(cpptiff, "gpu_release_buffers", t, raising=False)
    monkeypatch.setattr(cppzarr, "gpu_release_buffers", z, raising=False)
    # cpp-zarr's only once its GPU path ran in this process
    assert gio.release() and (t.calls, z.calls) == (1, 0)
    gio.zarr_used()
    assert gio.release() and (t.calls, z.calls) == (2, 1)
    from petakit5d.jobs import isolation

    isolation._free_gpu_pools()
    assert (t.calls, z.calls) == (3, 2)
    # never in a forked child
    monkeypatch.setattr(gio, "_forked", True)
    assert not gio.release() and (t.calls, z.calls) == (3, 2)
    monkeypatch.setattr(gio, "_forked", False)
    monkeypatch.delitem(sys.modules, "cpptiff")
    monkeypatch.delattr(cppzarr, "gpu_release_buffers")
    assert not gio.release()


def test_buffers_released_at_the_end_of_an_outermost_call(tmp_path, monkeypatch):
    fns = H.make(tmp_path, 3)
    log = _gpu_read_stand_ins(monkeypatch)
    H.rl_decon_file(fns[0], str(tmp_path / "a" / "t.tif"), tmp_path, use_gpu=None)
    assert log.gpu == 1 and log.released == 1
    H.rl_decon_file(fns[0], str(tmp_path / "b" / "t.tif"), tmp_path, use_gpu=False)
    assert log.released == 1
    real = F.rl_decon_file
    seen = []

    def fake(*args, **kw):
        seen.append(log.released)
        return real(*args, **{**kw, "use_gpu": None})

    monkeypatch.setattr(F, "rl_decon_file", fake)
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 10**15)
    H.decon_file(fns, str(tmp_path / "c"), str(tmp_path), gpu_job=True)
    assert log.gpu == 4 and seen == [1, 1, 1] and log.released == 2


# ---------------------------------------------------------------------------------------------
# on a GPU (run with PETAKIT5D_GPU_IO=required, CPPZARR_GPU_STRICT=1)
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def gpu(monkeypatch):
    return H.gpu_setup(monkeypatch, H.zarr_usable)


@pytest.fixture
def gpu_any(monkeypatch):
    """the GPU fixture without the need for nvCOMP"""
    return H.gpu_setup(monkeypatch, gzarr.usable)


def _no_nvcomp() -> bool:
    import cppzarr

    f = getattr(cppzarr, "gpu_nvcomp_version", None)
    return f is not None and f()[0] is None


def _gpu_reads(monkeypatch):
    """counts cpp-zarr's reads into GPU memory"""
    import cppzarr

    real = cppzarr.read_zarr
    n = [0]

    def read(*a, **kw):
        if kw.get("out") is not None and not isinstance(kw["out"], np.ndarray):
            n[0] += 1
        return real(*a, **kw)

    monkeypatch.setattr(cppzarr, "read_zarr", read)
    return n


def _special_singles(shape):
    rng = np.random.default_rng(3)
    a = rng.standard_normal(shape).astype(np.float32) * 1000
    flat = a.reshape(-1)
    flat[:5] = [np.nan, -0.0, np.float32(1e-40), -np.float32(1e-42), np.inf]
    flat[-3:] = [np.float32(np.finfo(np.float32).tiny / 3), -np.inf, np.nan]
    return a


def _data(cls, shape):
    rng = np.random.default_rng(7)
    if cls == "uint16":
        return rng.integers(0, 65536, shape, dtype=np.uint16)
    if cls == "single":
        return _special_singles(shape)
    a = rng.standard_normal(shape) * 1e5
    a.reshape(-1)[:3] = [np.nan, -0.0, 5e-324]
    return a


def _check_tile(fn):
    t = gzarr.read_tile(fn)
    ref = io.read_zarr(fn)
    assert t is not None, fn
    assert t.shape == ref.shape and t.dtype == ref.dtype
    assert t.to_host().tobytes() == ref.tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("cls", ["uint16", "single", "double"])
@pytest.mark.parametrize("shape", [(37, 70, 53), (1, 70, 53)], ids=["3d", "image"])
@pytest.mark.parametrize("chunks", [(16, 32, 32), (37, 35, 53), (10, 64, 20)])
def test_gpu_read_equals_the_cpu_read(gpu, tmp_path, cls, shape, chunks):
    """the port's own arrays (blosc zstd 1): chunks that divide the array and that don't"""
    fn = str(tmp_path / "a.zarr")
    io.write_zarr(_data(cls, shape), fn, block_size=chunks)
    _check_tile(fn)


@pytest.mark.gpu
@pytest.mark.parametrize("cname", ["zstd", "lz4", "zlib", "blosclz", "lz4hc"])
@pytest.mark.parametrize("shuffle", [0, 1, 2], ids=["noshuffle", "shuffle", "bitshuffle"])
def test_gpu_read_of_blosc_codecs(gpu, tmp_path, cname, shuffle):
    """blosc's compressors with each shuffle (those nvCOMP doesn't decode go through cpp-zarr's
    host route inside its GPU read)"""
    if _no_nvcomp():
        pytest.skip("cpp-zarr has no nvCOMP here")
    fn = str(tmp_path / "a.zarr")
    io.create_zarr(fn, data_size=(29, 66, 47), block_size=(16, 32, 32), compressor=cname)
    meta = H.zarray(fn)
    meta["compressor"]["shuffle"] = shuffle
    H.edit_zarray(fn, compressor=meta["compressor"])
    io.write_zarr(_data("uint16", (29, 66, 47)), fn, create=False)
    _check_tile(fn)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "variant",
    ["gzip", "zstd codec", "uncompressed", "slash", "v3", "sharded", "bigendian", "fill"],
)
def test_gpu_read_of_other_arrays(gpu, tmp_path, variant):
    """other codecs, separators and formats, big-endian chunks, missing chunks with a nonzero
    fill value"""
    import cppzarr

    a = _data("uint16", (29, 66, 47))
    fn = str(tmp_path / "a.zarr")
    if variant in ("gzip", "zstd codec"):
        if _no_nvcomp():
            pytest.skip("cpp-zarr has no nvCOMP here")
        try:
            cppzarr.write_zarr(
                fn, a, cname="gzip" if variant == "gzip" else "zstd", order="C",
                chunks=(16, 32, 32), dimension_separator=".",
            )  # fmt: skip
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"this cpp-zarr writes no such array: {e}")
        if variant == "zstd codec" and H.zarray(fn)["compressor"].get("id") != "zstd":
            pytest.skip("this cpp-zarr writes blosc for cname zstd in Zarr v2")
    elif variant == "uncompressed":
        io.create_zarr(fn, data_size=a.shape, block_size=(16, 32, 32))
        H.edit_zarray(fn, compressor=None)
        io.write_zarr(a, fn, create=False)
    elif variant == "slash":
        io.write_zarr(a, fn, block_size=(16, 32, 32), dim_separator="/")
    elif variant == "v3":
        cppzarr.write_zarr(fn, a, order="C", chunks=(16, 32, 32), zarr_format=3)
    elif variant == "sharded":
        io.write_zarr(a, fn, block_size=(16, 64, 32), shard_size=(8, 32, 16))
    elif variant == "bigendian":
        # (cpp-zarr writes native arrays only: one uncompressed chunk of big-endian bytes)
        io.create_zarr(fn, data_size=a.shape, block_size=a.shape)
        H.edit_zarray(fn, dtype=">u2", compressor=None)
        with open(os.path.join(fn, "0.0.0"), "wb") as f:
            f.write(a.astype(">u2").tobytes())
    else:
        io.create_zarr(fn, data_size=a.shape, block_size=(16, 32, 32))
        H.edit_zarray(fn, fill_value=7)
        io.write_zarr(a, fn, create=False)
        os.remove(os.path.join(fn, "0.0.0"))  # (a missing chunk: the fill value)
        assert io.read_zarr(fn)[0, 0, 0] == 7
    _check_tile(fn)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", ["uint16", "single", "double"])
@pytest.mark.parametrize(
    "shape", [(37, 70, 53), (1, 70, 53), (5, 33, 1), (3, 1, 29)], ids=["3d", "image", "x1", "y1"]
)
@pytest.mark.parametrize("chunks", [(16, 32, 32), (37, 35, 53), (10, 64, 20), (7, 13, 11)])
def test_gpu_read_of_matlab_layout_equals_the_cpu_read(gpu, tmp_path, cls, shape, chunks):
    """arrays in MATLAB's layout ([ny, nx, nz], order F, as MATLAB writes them): read in order F
    on the GPU and transposed there, the CPU read's bits; chunks that divide the array and that
    don't, odd sizes"""
    fn = H.write_matlab_zarr(tmp_path / "m.zarr", _data(cls, shape), chunks)
    _check_tile(fn)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", ["uint16", "single", "double"])
@pytest.mark.parametrize(
    "box",
    [
        (0, 0, 0, 37, 70, 53),
        (5, 7, 3, 31, 61, 50),
        (16, 32, 32, 32, 64, 48),
        (9, 0, 0, 10, 70, 53),
        (0, 31, 0, 37, 33, 53),
        (36, 69, 52, 37, 70, 53),
    ],
    ids=str,
)
@pytest.mark.parametrize("ahead", [False, True])
def test_gpu_box_read_of_matlab_layout_equals_the_cpu_read(gpu, tmp_path, cls, box, ahead):
    """boxes of a MATLAB-layout array (the block tasks' batches): inside chunks, across chunk
    edges, one plane, one row, one voxel; on the read stream and on the read-ahead's"""
    cp = gpu
    fn = H.write_matlab_zarr(tmp_path / "m.zarr", _data(cls, (37, 70, 53)), (16, 32, 32))
    t = gzarr.read_box(fn, box, ahead=ahead)
    ref = io.read_zarr(fn, input_bbox=box)
    assert t is not None and t.shape == ref.shape and t.dtype == ref.dtype
    if not ahead:
        cp.cuda.get_current_stream().synchronize()
    assert t.to_host().tobytes() == ref.tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("when", ["before the read", "during the read"])
@pytest.mark.parametrize("matlab", [False, True], ids=["native", "matlab"])
def test_gpu_read_ahead_waits_for_a_retired_tiles_kernels(gpu, tmp_path, monkeypatch, matlab, when):
    """a tile retired while its kernels still wait on the GPU, before the next read-ahead starts
    or while it reads: the read-ahead takes the tile's memory again, but writes into it only once
    those kernels have read it. (Until 1.0.0rc4 the second array of a read in MATLAB's layout
    didn't wait for a tile retired during the read.)"""
    import cppzarr

    cp = gpu
    shape = (64, 512, 480)
    old, new = _data("uint16", shape), _data("uint16", shape)[::-1].copy()
    fns = [tmp_path / "old.zarr", tmp_path / "new.zarr"]
    for fn, im in zip(fns, (old, new), strict=True):
        if matlab:
            H.write_matlab_zarr(fn, im, (32, 128, 128))
        else:
            io.write_zarr(im, fn, block_size=(32, 128, 128))
    monkeypatch.setattr(gio, "_fences", {})
    tiles = [gzarr.read_box(fns[0], (0, 0, 0, *shape), ahead=True).take()]
    at = tiles[0].data.ptr
    seen = cp.empty(shape, np.uint16)
    spin = cp.RawKernel(_SPIN, "gr1_spin")
    hz = cp.cuda.Device().attributes["ClockRate"] * 1000
    spin((1,), (1,), (np.int64(1),))
    gzarr._swap_module(cp)  # (compiled first)
    cp.cuda.Device().synchronize()
    done = []
    main = cp.cuda.get_current_stream()

    def retire():
        spin((1,), (1,), (np.int64(hz // 2),))  # (0.5 s before the tile is read)
        seen[...] = tiles[0]
        gio.retire(tiles[0])
        tiles.clear()

    real = cppzarr.read_zarr

    def read(*a, **kw):
        out = real(*a, **kw)
        if when == "during the read":
            retire()
        done.append(main.done)
        return out

    if when == "before the read":
        retire()
    monkeypatch.setattr(cppzarr, "read_zarr", read)
    t = gzarr.read_box(fns[1], (0, 0, 0, *shape), ahead=True)
    assert len(done) == 1
    if matlab and when == "during the read":
        assert not done[0]  # (else the test shows nothing)
        assert t.array.data.ptr == at
    main.synchronize()
    assert seen.get().tobytes() == old.tobytes()
    assert t.to_host().tobytes() == new.tobytes()


@pytest.mark.gpu
def test_gpu_read_of_matlab_layout_v3_and_dot_separator(gpu, tmp_path):
    """MATLAB-layout arrays of Zarr v3 (the transpose codec) and with '.'-named chunk files"""
    im = _data("uint16", (21, 45, 38))
    for k, kw in enumerate(({"zarr_format": 3}, {"dimension_separator": "."})):
        fn = H.write_matlab_zarr(tmp_path / f"m{k}.zarr", im, (8, 16, 16), **kw)
        _check_tile(fn)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_zeros_and_nan_tile_is_not_deconvolved_on_the_gpu(gpu, tmp_path, monkeypatch, cls, method):
    """MATLAB's any ignores NaN: a tile of zeros and NaN read into GPU memory is returned as it
    is (the GPU all-zero check), as the CPU decon and MATLAB's RLdecon return it; the result has
    the input's NaN bits in place"""
    from petakit5d.core.dtypes import NAN

    (fn,) = H.make(tmp_path)  # (the PSF)
    a = np.zeros((40, 96, 88), cls)
    a[7, 11, 13] = NAN
    mfn = H.write_matlab_zarr(tmp_path / "data" / "nan.zarr", a, (16, 32, 32))
    reads = _gpu_reads(monkeypatch)
    out = {}
    for name, use_gpu in (("gpu", True), ("cpu", False)):
        rl.clear_otf_cache()
        o = str(tmp_path / name / "nan.zarr")
        H.rl_decon_file(mfn, o, tmp_path, rl_method=method, use_gpu=use_gpu, save_16bit=False,
                        save_zarr=True)  # fmt: skip
        out[name] = io.read_zarr(o)
    assert reads[0] == 1
    assert out["gpu"].dtype == out["cpu"].dtype and out["gpu"].tobytes() == out["cpu"].tobytes()
    r = out["gpu"]
    assert np.isnan(r[7, 11, 13]) and np.count_nonzero(r) == 1  # (as it was, not deconvolved)


@pytest.mark.gpu
def test_matlab_layout_transpose_of_wide_planes_and_many_planes(gpu):
    """the transpose kernel past one block row and past the grid's plane axis (a stride loop)"""
    cp = gpu
    for shape, cls in (((3, 2100, 37), np.uint16), ((70000, 2, 3), np.float64)):
        a = np.random.default_rng(1).integers(0, 65535, shape).astype(cls)
        got = gzarr.swap_planes(cp, cp.asarray(a))
        cp.cuda.get_current_stream().synchronize()
        assert got.get().tobytes() == np.ascontiguousarray(np.swapaxes(a, 1, 2)).tobytes()


@pytest.mark.gpu
def test_arrays_in_matlabs_layout_of_other_classes_go_to_the_cpu(gpu, tmp_path):
    fn = H.write_matlab_zarr(tmp_path / "m.zarr", H.frame(1).astype(np.uint8))
    assert gzarr.read_tile(fn) is None


@pytest.mark.gpu
@pytest.mark.parametrize("cls", ["uint8", "int16", "uint32"])
def test_arrays_of_other_classes_go_to_the_cpu(gpu, tmp_path, cls):
    import cppzarr

    fn = str(tmp_path / "a.zarr")
    cppzarr.write_zarr(fn, np.ones((5, 30, 20), dtype=cls), order="C")
    assert gzarr.read_tile(fn) is None


@pytest.mark.gpu
@pytest.mark.parametrize("config", list(H.CONFIGS))
def test_decon_file_of_zarr_files_off_and_required(gpu, tmp_path, monkeypatch, config):
    """zarr inputs: the same files with the switch off and required (``read``: the results by
    the CPU writers, so that this compares the reads alone); every file read on the GPU once"""
    fns, n, kw = H.config_setup(monkeypatch, tmp_path, config)
    reads = _gpu_reads(monkeypatch)
    out = {}
    for m in ("off", "read"):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", m)
        rl.clear_otf_cache()
        before = reads[0]
        H.decon_file(fns, str(tmp_path / m), str(tmp_path), gpu_job=True, **kw)
        out[m] = reads[0] - before
    assert out["off"] == 0
    assert out["read"] == n, out
    assert H.compare_trees(str(tmp_path / "off"), str(tmp_path / "read"), zarr_bytes=True) >= n


@pytest.mark.gpu
@pytest.mark.parametrize("config", list(H.CONFIGS))
def test_decon_file_of_matlab_layout_zarr_off_and_required(gpu, tmp_path, monkeypatch, config):
    """zarr inputs in MATLAB's layout: the same files with the switch off and required (``read``,
    as above); every file read on the GPU once (the next one by the read-ahead)"""
    fns, n, kw = H.config_setup(monkeypatch, tmp_path, config, ext=".mzarr")
    from petakit5d.io.imagesize import zarr_layout, zarr_meta

    assert zarr_layout(zarr_meta(fns[0])) == "yxz"
    reads = _gpu_reads(monkeypatch)
    out = {}
    for m in ("off", "read"):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", m)
        rl.clear_otf_cache()
        before = reads[0]
        H.decon_file(fns, str(tmp_path / m), str(tmp_path), gpu_job=True, **kw)
        out[m] = reads[0] - before
    assert out["off"] == 0
    assert out["read"] == n, out
    assert H.compare_trees(str(tmp_path / "off"), str(tmp_path / "read"), zarr_bytes=True) >= n


_SPIN = r"""
extern "C" __global__ void gr1_spin(long long cycles) {
    long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
}
"""


@pytest.mark.gpu
@pytest.mark.parametrize("ahead", [True, False])
def test_read_ahead_of_matlab_layout_is_whole_when_handed_over(gpu, tmp_path, monkeypatch, ahead):
    """the read-ahead's tile of a MATLAB-layout array is whole when read_tile returns (the next
    file's decon uses it on another stream): a ~50 ms kernel queued on the read's stream before
    the transpose, and the stream is done at the return; a read at a file's start leaves the
    ordering to the decon's stream (an event) and returns at once"""
    cp = gpu
    fn = H.write_matlab_zarr(tmp_path / "m.zarr", _data("uint16", (37, 70, 53)), (16, 32, 32))
    spin = cp.RawKernel(_SPIN, "gr1_spin")
    hz = cp.cuda.Device().attributes["ClockRate"] * 1000
    real = gzarr.swap_planes
    seen = {}

    def slow(cp_, src, stream=None, ahead=False):
        spin((1,), (1,), (np.int64(hz // 20),), stream=stream)
        seen["stream"] = stream
        return real(cp_, src, stream, ahead)

    # (compiled first: the transpose's module and the spin kernel)
    assert gzarr.read_tile(fn) is not None
    spin((1,), (1,), (np.int64(1),))
    cp.cuda.Device().synchronize()
    monkeypatch.setattr(gzarr, "swap_planes", slow)
    t = gzarr.read_tile(fn, ahead=ahead)
    done = seen["stream"].done
    assert t is not None and t.ahead == ahead
    assert done if ahead else not done
    cp.cuda.get_current_stream().synchronize()
    assert t.to_host().tobytes() == io.read_zarr(fn).tobytes()


@pytest.mark.gpu
def test_read_ahead_of_zarr_runs_on_its_stream_while_the_gpu_computes(gpu, tmp_path, monkeypatch):
    cp = gpu
    fns = H.make(tmp_path, 2, lambda k: H.frame(k, (64, 256, 256)), block=(64, 128, 128))
    state = {}
    real = gzarr.read_tile

    def spy(path, *, ahead=False, **kw):
        if ahead:
            state["busy"] = not cp.cuda.get_current_stream().done
        t = real(path, ahead=ahead, **kw)
        if ahead:
            state["tile"] = t
            state["stream"] = gio._streams.get((cp.cuda.Device().id, "cppzarr", "ahead"))
        return t

    monkeypatch.setattr(gzarr, "read_tile", spy)
    H.decon_file(fns, str(tmp_path / "o"), str(tmp_path), gpu_job=True, decon_iter=10)
    assert state["tile"] is not None and state["tile"].ahead and state["tile"].taken
    assert state["stream"] is not None and state["stream"].ptr != 0
    assert state["busy"], "the read-ahead ran after the GPU had finished"


@pytest.mark.gpu
def test_memory_back_after_a_task(gpu, tmp_path):
    cp = gpu
    from petakit5d.decon import rl_gpu
    from petakit5d.gpu import fft, memory

    fns = H.make(tmp_path, 2, lambda k: H.frame(k, (64, 256, 256)), block=(64, 128, 128))
    memory.release_cached()
    free0, _ = cp.cuda.runtime.memGetInfo()
    with memory.task_scope():
        H.decon_file(fns, str(tmp_path / "o"), str(tmp_path), gpu_job=True, save_zarr=True)
    free1, _ = cp.cuda.runtime.memGetInfo()
    kept = fft.cached_plan_bytes() + rl_gpu._cached_otf_bytes("omw")
    assert free0 - free1 <= kept + (64 << 20), (free0 - free1, kept)


@pytest.mark.gpu
def test_timed_out_read_keeps_its_out_out_of_the_pool(gpu, tmp_path, monkeypatch):
    """a read whose GPU work can't finish within CPPZARR_GPU_TIMEOUT (every multiprocessor held
    by other work on another stream): its out is kept and the next allocation gets other memory.
    Skipped where the read finishes in time."""
    cp = gpu
    import cppzarr

    shape = (64, 1024, 1024)
    a = np.random.default_rng(1).integers(1, 3000, shape, dtype=np.uint16)
    fn = str(tmp_path / "big.zarr")
    io.write_zarr(a, fn, block_size=(64, 256, 256))
    w = gzarr.read_tile(fn)
    del w
    cp.cuda.Device().synchronize()
    ptrs = []
    real = cppzarr.read_zarr

    def spy(*args, **kw):
        o = kw.get("out")
        if o is not None and not isinstance(o, np.ndarray):
            ptrs.append(o.data.ptr)
        return real(*args, **kw)

    monkeypatch.setattr(cppzarr, "read_zarr", spy)
    spin = cp.RawKernel(
        r"""extern "C" __global__ void spin(long long cycles){
            long long t0 = clock64(); while (clock64() - t0 < cycles) {} }""",
        "spin",
    )
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    rate = props["clockRate"] * 1000
    busy = cp.cuda.Stream(non_blocking=True)
    with busy:
        spin((props["multiProcessorCount"] * 8,), (256,), (np.int64(4 * rate),))
    monkeypatch.setenv("CPPZARR_GPU_TIMEOUT", "1")
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    t = gzarr.read_tile(fn)
    if t is not None:
        cp.cuda.Device().synchronize()
        pytest.skip("this cpp-zarr build finished the read within the timeout")
    assert len(gio._lost) == 1 and gio._lost[0].data.ptr == ptrs[-1]
    b = cp.empty(shape, dtype=cp.uint16)
    assert b.data.ptr != ptrs[-1]
    cp.cuda.Device().synchronize()


_GPU_FORK = """
import os, sys
import numpy as np
from petakit5d import io
from petakit5d.gpu import device, zarr as gzarr
from petakit5d.gpu import io as gio
device.select_device()
p = sys.argv[1]
io.write_zarr((np.arange(16 * 128 * 128) % 4000).astype(np.uint16).reshape(16, 128, 128), p)
t = gzarr.read_tile(p, ahead=True)
g = t.take()
gio.retire(g)
del g, t
sys.stdout.flush(); sys.stderr.flush()
pid = os.fork()
if pid == 0:
    gio.release()   # (nothing in a forked child)
    os.write(1, b"child ran\\n")
    os._exit(0)
_, st = os.waitpid(pid, 0)
print("status", st, len(gio._streams), len(gio._fences), flush=True)
os._exit(0)
"""


@pytest.mark.gpu
def test_forked_child_after_a_zarr_read_ahead_prints_nothing(gpu, tmp_path):
    env = dict(os.environ, PETAKIT5D_GPU_IO_MIN_BYTES="0")
    p = subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c", _GPU_FORK,
         str(tmp_path / "s.zarr")],
        capture_output=True, text=True, env=env, timeout=300,
    )  # fmt: skip
    assert p.returncode == 0, p.stderr[-3000:]
    assert p.stderr == "", p.stderr[-3000:]
    assert "child ran" in p.stdout and "status 0 1 2" in p.stdout


_NO_NVCOMP = """
import io as _io, contextlib, json, os, sys
import numpy as np
from petakit5d import io
from petakit5d.gpu import device, zarr as gzarr
device.select_device()
d = sys.argv[1]
out = {"nvcomp": gzarr.nvcomp()[0], "usable": gzarr.usable()[0]}
a = (np.arange(29 * 66 * 47, dtype=np.uint32) * 2654435761 % 65521).astype(np.uint16)
a = a.reshape(29, 66, 47)
plain = os.path.join(d, "plain.zarr")
io.create_zarr(plain, data_size=a.shape, block_size=(16, 32, 32))
z = json.load(open(os.path.join(plain, ".zarray")))
z["compressor"] = None
json.dump(z, open(os.path.join(plain, ".zarray"), "w"))
io.write_zarr(a, plain, create=False)
big = os.path.join(d, "big.zarr")
io.create_zarr(big, data_size=a.shape, block_size=a.shape)
z = json.load(open(os.path.join(big, ".zarray")))
z["compressor"], z["dtype"] = None, ">u2"
json.dump(z, open(os.path.join(big, ".zarray"), "w"))
open(os.path.join(big, "0.0.0"), "wb").write(a.astype(">u2").tobytes())
packed = os.path.join(d, "packed.zarr")
io.write_zarr(a, packed, block_size=(16, 32, 32))
os.environ["PETAKIT5D_GPU_IO"] = "required"
for name, p in (("plain", plain), ("bigendian", big)):
    t = gzarr.read_tile(p)
    out[name] = t is not None and t.to_host().tobytes() == io.read_zarr(p).tobytes()
os.environ["PETAKIT5D_GPU_IO"] = "auto"
buf = _io.StringIO()
with contextlib.redirect_stdout(buf):
    out["packed_tile"] = gzarr.read_tile(packed) is not None
out["packed_line"] = buf.getvalue()
ok, why, failure = gzarr.write_usable()
out["write"] = [ok, why, failure]
print("RESULT " + json.dumps(out))
"""


@pytest.mark.gpu
def test_gpu_reads_of_real_cpp_zarr_without_nvcomp(gpu_any, tmp_path):
    """cpp-zarr 1.9 runs its GPU path without nvCOMP (CPPZARR_NVCOMP=0, a fresh process): the
    port still reads uncompressed and big-endian arrays into GPU memory (the CPU read's values),
    reads a compressed one on the CPU with one line, and writes no result from GPU memory"""
    import cppzarr

    if not hasattr(cppzarr, "gpu_nvcomp_version"):
        pytest.skip("this cpp-zarr needs nvCOMP for its GPU path (1.8)")
    env = dict(os.environ, CPPZARR_NVCOMP="0", PETAKIT5D_GPU_IO_MIN_BYTES="0")
    p = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", _NO_NVCOMP, str(tmp_path)],
        capture_output=True, text=True, env=env, timeout=300,
    )  # fmt: skip
    assert p.returncode == 0, p.stderr[-3000:]
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    r = json.loads(line[-1][7:])
    assert r["nvcomp"] is None and r["usable"], r
    assert r["plain"] and r["bigendian"], r
    assert not r["packed_tile"] and "no nvCOMP" in r["packed_line"], r
    assert r["packed_line"].count("read on the CPU") == 1, r
    assert r["write"][0] is False and "nvCOMP" in r["write"][1] and r["write"][2], r


@pytest.mark.gpu
def test_two_gpus_keep_to_the_selected_one(gpu, tmp_path):
    cp = gpu
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("needs two GPUs")
    (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, (64, 256, 256)), block=(64, 128, 128))
    code = textwrap.dedent(
        f"""
        import cupy as cp
        from petakit5d.gpu import device, zarr as gzarr
        cp.cuda.Device(0).use()
        cp.zeros(1)
        cp.cuda.Device(1).use()
        cp.zeros(1)
        f0 = cp.cuda.Device(0).mem_info[0]
        f1 = cp.cuda.Device(1).mem_info[0]
        device.select_device(1)
        gzarr._select = lambda: True
        t = gzarr.read_tile({fn!r})
        a = t.take()
        print(a.device.id, cp.cuda.Device(0).mem_info[0] == f0, f1 - cp.cuda.Device(1).mem_info[0])
        """
    )
    env = dict(os.environ, PETAKIT5D_GPU_IO_MIN_BYTES="0")
    p = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env
    )
    assert p.returncode == 0, p.stderr[-3000:]
    dev, same0, used1 = p.stdout.split()[-3:]
    assert dev == "1" and same0 == "True" and int(used1) > 64 * 256 * 256 * 2


@pytest.mark.gpu
def test_selftest_reports_the_zarr_read_and_write(gpu):
    from petakit5d.gpu import selftest

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = selftest.run((24, 32, 40))
    assert r["zarr"]["usable"] and r["zarr"]["roundtrip_ok"], r["zarr"]
    assert r["zarr"]["cpp-zarr"] is not None and "write_usable" in r["zarr"]


@pytest.mark.parametrize("lib", ["zarr", "tiff"])
@pytest.mark.parametrize(("cc", "ok"), [("61", False), ("70", True), ("80", True)])
def test_gpus_below_compute_capability_7_are_not_usable(monkeypatch, lib, cc, ok):
    """cpp-tiff 1.8.2's gpu_available checks only the driver and a GPU: the port refuses a
    selected device below 7.0 itself, with a reason (for both libraries)"""
    import types

    import cpptiff
    import cppzarr

    from petakit5d.gpu import tiff

    mod, cl = (gzarr, cppzarr) if lib == "zarr" else (tiff, cpptiff)
    monkeypatch.setattr(cl, "gpu_available", H.Spy((True, "")), raising=False)
    monkeypatch.setattr(cl, "gpu_release_buffers", H.Spy(None), raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    fake = H.fake_cupy()
    fake.cuda.Device = lambda: types.SimpleNamespace(id=0, compute_capability=cc)
    monkeypatch.setattr(mod, "_cupy", lambda: fake)
    got, why = mod.usable()
    assert got is ok
    if not ok:
        assert "compute capability is 6.1" in why


@pytest.mark.parametrize("op", ["read", "write"])
def test_cpptiffs_refusal_after_an_earlier_timeout_is_a_broken_path(tmp_path, monkeypatch, op):
    """cpp-tiff 1.8.2 refuses every call while an earlier call's timed-out work runs: never
    damaged data (no CPU read asked), nothing kept (this call queued nothing), the library stays
    lost (no buffer frees)"""
    import cpptiff

    from petakit5d.gpu import tiff

    text = (
        "the GPU is still running the work of an earlier call that timed out, so GPU reads and "
        "writes cannot run until it ends"
    )
    if op == "write":
        text = 'GPU write of "/x/y.tif": ' + text
    e = RuntimeError(text)
    assert gio.classify(cpptiff, e) == (False, False, True)
    released = []
    monkeypatch.setattr(cpptiff, "gpu_release_buffers", lambda: released.append(1), raising=False)
    asked = []
    out = object()
    with pytest.warns(gio.GPUIOPathWarning):
        if op == "read":
            gio.read_failed(tiff, "cpptiff", e, out, lambda: asked.append(1) or True)
        else:
            r = gio.DeviceResult(H.FakeArray(np.zeros((2, 2, 2), np.uint16)))

            def call():
                raise e

            assert not gio._gpu_write(r, call, None, tiff, "cpptiff")
    assert asked == [] and gio._lost == [] and released == []
    assert "cpptiff" in gio._lost_libs and tiff._off and tiff._write_off
    gio.release()
    assert released == []


@pytest.mark.gpu
def test_a_real_gpu_error_is_classified_by_its_class(gpu, tmp_path, monkeypatch):
    """cpp-zarr 1.9: a read timed out behind a kernel that holds every multiprocessor raises
    cppzarr.GpuError with work_may_still_run True (kept, the library lost); the next read, while
    that work runs, raises GpuError with work_may_still_run False and the earlier-timeout text (a
    broken path, never damaged data). Classified from the class, not the texts. Skipped with a
    cpp-zarr that has no GpuError (1.8)."""
    cp = gpu
    import cppzarr

    if not isinstance(getattr(cppzarr, "GpuError", None), type):
        pytest.skip("this cpp-zarr has no GpuError (1.9 has)")
    fn = _array(
        tmp_path, data=np.random.default_rng(1).integers(1, 3000, (64, 512, 512)).astype(np.uint16)
    )
    out = cp.empty((64, 512, 512), cp.uint16)
    s = cp.cuda.Stream(non_blocking=True)
    cppzarr.read_zarr(fn, [0, 0, 0], [64, 512, 512], order="C", out=out, stream=s)  # (warm)
    cp.cuda.Device().synchronize()
    spin = cp.RawKernel(
        r"""extern "C" __global__ void spin(long long cycles){
            long long t0 = clock64(); while (clock64() - t0 < cycles) {} }""",
        "spin",
    )
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    busy = cp.cuda.Stream(non_blocking=True)
    with busy:
        spin(
            (props["multiProcessorCount"] * 8,), (256,), (np.int64(6 * props["clockRate"] * 1000),)
        )
    monkeypatch.setenv("CPPZARR_GPU_TIMEOUT", "1")
    errs = []
    for _ in range(2):
        try:
            cppzarr.read_zarr(fn, [0, 0, 0], [64, 512, 512], order="C", out=out, stream=s)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    cp.cuda.Device().synchronize()
    if not errs:
        pytest.skip("the read finished within the timeout here")
    first = errs[0]
    assert isinstance(first, cppzarr.GpuError), repr(first)
    assert first.work_may_still_run is True
    assert gio.classify(cppzarr, first) == (True, False, False)
    if len(errs) > 1:
        second = errs[1]
        assert isinstance(second, cppzarr.GpuError) and second.work_may_still_run is False
        assert gio.earlier_timeout(second), str(second)
        assert gio.classify(cppzarr, second) == (False, False, True)
