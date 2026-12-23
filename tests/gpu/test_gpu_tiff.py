"""Tiff files read straight into GPU memory for the GPU deconvolution (petakit5d.gpu.tiff).

Without a GPU: the switch, the reasons the read can't run (no CuPy import, no call of cpp-tiff's
gpu_available), the fallbacks of the read (with stand-ins for CuPy and cpp-tiff's GPU API), the
tile's way past the registry to the decon, the read-ahead's staging in a decon task and the
release of cpp-tiff's buffers. A CPU decon never starts CUDA for it.

With a GPU (``-m gpu``; run them with PETAKIT5D_GPU_IO=required and CPPTIFF_GPU_STRICT=1): the
tile equals ``io.read_tiff`` for the classes, layouts and codecs it may meet, files outside the
rule are read on the CPU, any-nonzero on the GPU equals the host's, ``decon_file`` gives the same
bytes with the switch off and required (read-ahead, no room, the options after the decon, zarr
output, an all-zero tile, a file that doesn't fit), the read-ahead runs on its own stream while
the GPU computes, the memory goes back after a task, and a second GPU keeps the first one's
memory untouched.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
import types
import warnings

import numpy as np
import pytest

from petakit5d.decon import file as FR
from petakit5d.decon import rl
from petakit5d.decon import rl_file as F
from petakit5d.gpu import io as gio
from petakit5d.gpu import tiff
from petakit5d.gpu import zarr as gzarr
from petakit5d.testing.synth import CounterRNG, beads, decon_psf, write_tiff

XY, DZ, BG = 0.108, 0.2, 100
IM = (24, 40, 36)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    """each test sees the module's per-process state as new, and its own switch"""
    for mod in (tiff, gzarr):
        monkeypatch.setattr(mod, "_available", None)
        monkeypatch.setattr(mod, "_off", "")
        monkeypatch.setattr(mod, "_write_off", "")
        monkeypatch.setattr(mod, "_printed", False)
    monkeypatch.setattr(gzarr, "_nvcomp", None)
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
    F.drop_staged()
    yield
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


def make(folder, n=1, data=frame):
    folder = os.fspath(folder)
    os.makedirs(os.path.join(folder, "data"), exist_ok=True)
    fns = []
    for k in range(n):
        fn = os.path.join(folder, "data", f"tile_{k:03d}.tif")
        write_tiff(fn, data(k + 1))
        fns.append(fn)
    os.makedirs(os.path.join(folder, "psf"), exist_ok=True)
    write_tiff(os.path.join(folder, "psf", "psf.tif"), psf())
    return fns


# ---------------------------------------------------------------------------------------------
# the switch and the reasons (no GPU)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "mode"),
    [
        (None, "auto"),
        ("", "auto"),
        ("auto", "auto"),
        (" Auto ", "auto"),
        ("off", "off"),
        ("0", "off"),
        ("FALSE", "off"),
        ("required", "required"),
        ("read", "read"),
        ("READ", "read"),
        ("on", "on"),
        (" On ", "on"),
    ],
)
def test_switch(monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    else:
        monkeypatch.setenv("PETAKIT5D_GPU_IO", value)
    assert tiff.mode() == mode


@pytest.mark.parametrize("value", ["true", "1", "yes", "require"])
def test_switch_warns_once_of_other_values_and_is_auto(monkeypatch, value):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", value)
    with pytest.warns(tiff.GPUTiffSettingWarning, match="PETAKIT5D_GPU_IO"):
        assert tiff.mode() == "auto"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert tiff.mode() == "auto"  # (once)


@pytest.mark.parametrize(
    ("var", "value"), [("PETAKIT5D_GPU_IO", "yes"), ("PETAKIT5D_GPU_IO_MIN_BYTES", "lots")]
)
def test_bad_settings_never_stop_a_call(tmp_path, monkeypatch, var, value):
    """a bad value doesn't stop a decon that never reads on the GPU (a CPU-only machine, use_gpu
    None), nor usable() (the selftest's call)"""
    monkeypatch.setenv(var, value)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    (fn,) = make(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tiff.usable()
        _rl_decon_file(fn, str(tmp_path / "o" / "t.tif"), tmp_path, rl_method="omw", use_gpu=None)
    assert (tmp_path / "o" / "t.tif").is_file()


class _Spy:
    def __init__(self, result=(True, "")):
        self.calls = 0
        self.result = result

    def __call__(self, *a, **kw):
        self.calls += 1
        return self.result


def _fake_cpptiff(monkeypatch, available=(True, ""), api=True):
    """cpp-tiff with (or without) the GPU API, gpu_available stubbed"""
    import cpptiff

    spy = _Spy(available)
    if api:
        monkeypatch.setattr(cpptiff, "gpu_available", spy, raising=False)
        monkeypatch.setattr(cpptiff, "gpu_release_buffers", _Spy(None), raising=False)
    else:
        for name in ("gpu_available", "gpu_release_buffers"):
            if hasattr(cpptiff, name):
                monkeypatch.delattr(cpptiff, name)
    return spy


def test_usable_switched_off(monkeypatch):
    spy = _fake_cpptiff(monkeypatch)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    ok, why = tiff.usable()
    assert not ok and "switched off" in why and spy.calls == 0


def test_usable_not_linux(monkeypatch):
    spy = _fake_cpptiff(monkeypatch)
    monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    ok, why = tiff.usable()
    assert not ok and "Linux" in why and spy.calls == 0


def test_usable_without_the_api(monkeypatch):
    _fake_cpptiff(monkeypatch, api=False)
    monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    ok, why = tiff.usable()
    assert not ok and "1.8.2" in why


def test_usable_asks_gpu_available_once(monkeypatch):
    spy = _fake_cpptiff(monkeypatch, available=(False, "nvCOMP was not found"))
    monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    for _ in range(3):
        ok, why = tiff.usable()
        assert not ok and "nvCOMP was not found" in why
    assert spy.calls == 1


def test_usable_in_a_forked_child(monkeypatch):
    spy = _fake_cpptiff(monkeypatch)
    monkeypatch.setattr(gio, "_forked", True)
    ok, why = tiff.usable()
    assert not ok and "forked" in why and spy.calls == 0


_NO_CUDA = """
import os, sys, warnings
import numpy as np
import cpptiff
from petakit5d.gpu import tiff
calls = []
for name in ("gpu_available", "gpu_release_buffers"):
    if hasattr(cpptiff, name):
        setattr(cpptiff, name, lambda *a, _n=name, **k: calls.append(_n) or (True, ""))
real_read = cpptiff.read_tiff
def read(*a, **kw):
    if kw.get("out") is not None and not isinstance(kw["out"], np.ndarray):
        calls.append("gpu read")
    return real_read(*a, **kw)
cpptiff.read_tiff = read
tiff._MIN_BYTES = 0   # (the rule would take these small files)
from petakit5d.decon import rl_file as F, file as FR
from petakit5d.testing.synth import write_tiff, decon_psf
d = sys.argv[1]
im = (np.arange(12 * 20 * 18) % 400 + 100).astype(np.uint16).reshape(12, 20, 18)
for k in range(2):
    write_tiff(f"{d}/t{k}.tif", im)
write_tiff(f"{d}/psf.tif", np.floor(decon_psf((11, 11, 11), (2.0, 1.5)) + 0.5).astype(np.uint16))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    F.rl_decon_file(f"{d}/t0.tif", f"{d}/o/t0.tif", f"{d}/psf.tif", 0.108, 0.2, 0.1,
                    rl_method="simplified", decon_iter=2, background=100, use_gpu=False)
    FR.decon_file([f"{d}/t0.tif", f"{d}/t1.tif"], 0.108, 0.2, f"{d}/job", psf_file=f"{d}/psf.tif",
                  dz_psf=0.1, decon_iter=2, rl_method="simplified", edge_erosion=0, gpu_job=False,
                  parse_cluster=False)
from petakit5d.gpu import memory  # (the end of a task: nothing of cpp-tiff's to give back)
from petakit5d.jobs import isolation
isolation._free_gpu_pools()
assert os.path.isfile(f"{d}/o/t0.tif") and os.path.isfile(f"{d}/job/t1.tif")
print("cupy" in sys.modules, calls)
"""


def test_cpu_decon_never_starts_the_gpu_read(tmp_path):
    """a CPU decon (use_gpu False, a CPU task) never imports CuPy, asks gpu_available or reads
    into GPU memory (a fresh process)"""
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
    last = p.stdout.strip().splitlines()[-1]
    # _free_gpu_pools releases cpp-tiff's buffers where it has the call; nothing else ran
    assert last in ("False []", "False ['gpu_release_buffers']"), last


def test_import_imports_nothing_heavy():
    code = (
        "import sys; import petakit5d.gpu.tiff; "
        "print(sorted(m for m in ('cupy', 'cpptiff', 'numpy') if m in sys.modules))"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "[]"


# ---------------------------------------------------------------------------------------------
# the read's fallbacks, with stand-ins for CuPy and cpp-tiff's GPU read
# ---------------------------------------------------------------------------------------------


class _FakeOOM(MemoryError):
    pass


class FakeArray:
    """GPU memory's stand-in: a NumPy array with CuPy's get()"""

    def __init__(self, a):
        self.a = a
        self.shape, self.dtype, self.nbytes, self.size = a.shape, a.dtype, a.nbytes, a.size

    def reshape(self, shape):
        return FakeArray(self.a.reshape(shape))

    def get(self):
        return self.a.copy()


class _Stream:
    ptr = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def wait_event(self, ev):
        pass


class _Event:
    def __init__(self, *a, **kw):
        pass

    def record(self, stream=None):
        pass


def _fake_cupy(oom=False):
    def empty(shape, dtype):
        if oom:
            raise _FakeOOM("out of memory to allocate")
        return FakeArray(np.empty(shape, dtype))

    cuda = types.SimpleNamespace(
        get_current_stream=lambda: _Stream(),
        Stream=lambda non_blocking=True: _Stream(),
        Event=_Event,
        Device=lambda: types.SimpleNamespace(id=0),
        memory=types.SimpleNamespace(OutOfMemoryError=_FakeOOM),
    )
    return types.SimpleNamespace(empty=empty, cuda=cuda)


class _Reads:
    def __init__(self):
        self.gpu = 0
        self.released = 0
        self.outs = []  # the outs of the GPU reads


def _gpu_read_stand_ins(monkeypatch, *, fail=None, oom=False, available=(True, ""), damaged=()):
    """the GPU read with stand-ins: a selected GPU, CuPy's arrays as FakeArray, cpp-tiff's read
    into them from its CPU read (or raising ``fail``); the CPU reads of the files in ``damaged``
    raise as for a damaged file"""
    import cpptiff

    real = cpptiff.read_tiff
    log = _Reads()

    def read(path, *a, out=None, stream=None, **kw):
        if isinstance(out, FakeArray):
            log.gpu += 1
            log.outs.append(out)
            if fail is not None:
                raise fail
            out.a[...] = real(path, num_threads=1).reshape(out.shape)
            return out
        if os.fspath(path) in damaged:
            raise RuntimeError("TIFFReadEncodedStrip: Read error (stand-in of a damaged file)")
        return real(path, *a, out=out, **kw)

    def release():
        log.released += 1

    monkeypatch.setattr(cpptiff, "read_tiff", read)
    monkeypatch.setattr(cpptiff, "gpu_available", _Spy(available), raising=False)
    monkeypatch.setattr(cpptiff, "gpu_release_buffers", release, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(tiff, "_MIN_BYTES", 0)
    monkeypatch.setattr(tiff, "_select", lambda: True)
    monkeypatch.setattr(tiff, "_cupy", lambda: _fake_cupy(oom))
    monkeypatch.setattr(gio, "any_nonzero", lambda a: bool(np.any(a.a != 0)))
    # (the decon on the CPU whatever GPU is there: it gets FakeArrays)
    monkeypatch.setattr(rl, "_gpu_device", lambda *a, **kw: None)
    monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)
    monkeypatch.delenv("PETAKIT5D_GPU_IO_MIN_BYTES", raising=False)
    return log


def _read(p):
    from petakit5d import io

    return io.read_tiff(str(p))


def test_read_tile_stand_in_equals_the_cpu_read(tmp_path, monkeypatch):
    log = _gpu_read_stand_ins(monkeypatch)
    (fn,) = make(tmp_path)
    t = tiff.read_tile(fn)
    assert t is not None and log.gpu == 1 and t.shape == IM and t.dtype == np.uint16
    np.testing.assert_array_equal(t.to_host(), _read(fn))
    assert t.taken
    with pytest.raises(RuntimeError, match="already used"):
        t.take()


def test_read_tile_of_one_page_is_an_image(tmp_path, monkeypatch):
    _gpu_read_stand_ins(monkeypatch)
    fn = str(tmp_path / "page.tif")
    write_tiff(fn, frame(1)[0])
    t = tiff.read_tile(fn)
    assert t.shape == IM[1:]
    np.testing.assert_array_equal(t.to_host(), _read(fn))


@pytest.mark.parametrize(
    "case", ["small", "uint8", "int16", "color", "imagej", "zarr", "off", "no gpu"]
)
def test_read_tile_leaves_files_outside_the_rule_to_the_cpu(tmp_path, monkeypatch, case):
    import cpptiff

    log = _gpu_read_stand_ins(monkeypatch)
    fn = str(tmp_path / "f.tif")
    im = frame(1)
    if case == "small":
        monkeypatch.setattr(tiff, "_MIN_BYTES", im.nbytes + 1)
    if case in ("uint8", "int16"):
        im = im.astype(case)
    if case == "color":
        cpptiff.write_tiff(fn, np.zeros((4, 16, 16, 3), np.uint16))
    elif case == "imagej":
        tf = pytest.importorskip("tifffile")
        tf.imwrite(fn, im, imagej=True)
    elif case == "zarr":
        fn = str(tmp_path / "f.zarr")
    else:
        write_tiff(fn, im)
    if case == "off":
        monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    if case == "no gpu":
        monkeypatch.setattr(tiff, "_select", lambda: False)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off" if case == "off" else "required")
    assert tiff.read_tile(fn) is None
    assert log.gpu == 0


def test_read_tile_failure_reads_on_the_cpu_and_stays_off(tmp_path, monkeypatch, capsys):
    log = _gpu_read_stand_ins(monkeypatch, fail=RuntimeError("the kernel timed out"))
    fns = make(tmp_path, 2)
    assert tiff.read_tile(fns[0]) is None
    # (1.8.2: work that may still run; cpp-tiff off, its buffers no longer released)
    assert log.gpu == 1 and log.released == 0
    assert "timed out" in tiff._off
    out = capsys.readouterr().out
    assert "read on the CPU" in out and "the results are the same" in out
    # the rest of the process: no more GPU reads, no second line
    assert tiff.read_tile(fns[1]) is None and log.gpu == 1
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("ahead", [False, True])
def test_failed_read_keeps_its_out(tmp_path, monkeypatch, ahead):
    """after an error other than an allocation error, the read's out stays referenced for the
    process (cpp-tiff's work may still write into it), at a file's start and in the read-ahead"""
    import gc

    log = _gpu_read_stand_ins(monkeypatch, fail=RuntimeError("the GPU did not finish within 1 s"))
    (fn,) = make(tmp_path)
    assert tiff.read_tile(fn, ahead=ahead) is None
    gc.collect()
    assert len(log.outs) == 1 and len(gio._lost) == 1 and gio._lost[0] is log.outs[0]


def test_allocation_error_after_a_timed_out_wait_keeps_its_out(tmp_path, monkeypatch):
    """cpp-tiff 1.8.2: when its wait after an error times out, the text says its work may still
    write into out, whatever the first error was (here an allocation error): out is kept"""
    import gc

    err = RuntimeError(
        "the GPU did not finish this read within CPPTIFF_GPU_TIMEOUT (30 s); its work may still "
        "write into out (keep out alive and do not reuse it): Could not allocate GPU memory "
        "(cuMemAlloc): out of memory"
    )
    log = _gpu_read_stand_ins(monkeypatch, fail=err)
    (fn,) = make(tmp_path)
    assert tiff.read_tile(fn) is None
    gc.collect()
    assert len(gio._lost) == 1 and gio._lost[0] is log.outs[0]


def test_required_turns_cpptiff_off_after_lost_work(tmp_path, monkeypatch):
    """required mode: work that may still run keeps the tile and turns cpp-tiff off too; the next
    read raises without a GPU call; kept arrays stay bounded"""
    log = _gpu_read_stand_ins(monkeypatch, fail=RuntimeError("the kernel timed out"))
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    (fn,) = make(tmp_path)
    with pytest.raises(tiff.GPUTiffReadError, match="timed out"):
        tiff.read_tile(fn)
    with pytest.raises(tiff.GPUTiffReadError, match="timed out"):
        tiff.read_tile(fn)
    assert len(gio._lost) == 1 and log.gpu == 1 and "cpptiff" in gio._lost_libs
    monkeypatch.setattr(tiff, "_off", "")
    monkeypatch.setattr(gio, "_lost_libs", set())
    for _ in range(gio._MAX_LOST):
        gio.keep(object())
    with pytest.raises(tiff.GPUTiffReadError, match="off after"):
        tiff.read_tile(fn)
    assert log.gpu == 1


@pytest.mark.parametrize(
    ("ret", "none"), [((None, "nvCOMP was not found"), True), (("6.1.0", ""), False)]
)
def test_no_nvcomp_helper_reads_cpptiffs_pair(monkeypatch, ret, none):
    import cpptiff

    monkeypatch.setattr(cpptiff, "gpu_nvcomp_version", lambda: ret, raising=False)
    assert _no_nvcomp() is none


def test_allocation_failure_frees_its_out(tmp_path, monkeypatch):
    log = _gpu_read_stand_ins(
        monkeypatch, fail=RuntimeError("Could not allocate GPU memory (cuMemAlloc): out of memory")
    )
    (fn,) = make(tmp_path)
    assert tiff.read_tile(fn) is None and log.gpu == 1 and gio._lost == []


def test_cupys_out_of_memory_as_cpptiffs_gpu_error_is_an_allocation_error(tmp_path, monkeypatch):
    """cpp-tiff 1.9.0 raises CuPy's out-of-memory error inside read_tiff(gpu=True) as its
    GpuError (the wrapper's own conversion, used here): an allocation failure, so the read's out
    is freed, nothing kept and the GPU read stays on"""
    import cpptiff

    wrappers = sys.modules.get("cpptiff.cpptiffwrappers")
    conv = getattr(wrappers, "_gpu_library_call", None)
    real = getattr(wrappers, "GpuError", None)
    if not isinstance(real, type) or conv is None:
        pytest.skip("this cpp-tiff has no GpuError (1.9.0 or newer has)")
    monkeypatch.setattr(cpptiff, "GpuError", real)  # (the installed class, not the stand-in)

    class OutOfMemoryError(MemoryError):
        pass

    OutOfMemoryError.__module__ = "cupy.cuda.memory"  # (as CuPy's: what the wrapper checks)

    def alloc():
        raise OutOfMemoryError(
            "Out of memory allocating 1,073,741,824 bytes (allocated so far: 0 bytes)."
        )

    with pytest.raises(cpptiff.GpuError) as info:
        conv("the CuPy array could not be made", alloc)
    err = info.value
    assert not err.work_may_still_run
    assert gio.classify(cpptiff, err) == (False, False, False)
    assert gio.is_alloc_error(err)
    log = _gpu_read_stand_ins(monkeypatch, fail=err)
    fns = make(tmp_path, 2)
    assert tiff.read_tile(fns[0]) is None and gio._lost == [] and tiff._off == ""
    assert log.released >= 1
    assert tiff.read_tile(fns[1]) is None and log.gpu == 2  # (the GPU read still on)


@pytest.mark.parametrize(
    "why",
    [
        "Could not allocate GPU memory (cuMemAlloc): CUDA_ERROR_OUT_OF_MEMORY (out of memory)",
        "The GPU kernels could not be loaded (CUDA_ERROR_OUT_OF_MEMORY): the NVIDIA driver may be "
        "too old",
        "cuModuleGetFunction (ct_lzw): CUDA_ERROR_NOT_FOUND (named symbol not found)",
    ],
)
def test_cpptiffs_earlier_setup_error_is_classified_as_the_setup_error(why):
    """cpp-tiff 1.9.1 returns a GPU setup error again within 3 s with a note that it is an
    earlier attempt's: the note changes neither the keep, the damage, the broken path, the
    allocation-error retry nor the earlier-timeout refusal"""
    import cpptiff

    cls = getattr(cpptiff, "GpuError", None)
    if not isinstance(cls, type):
        pytest.skip("this cpp-tiff has no GpuError (1.9.0 or newer has)")
    note = (
        " (the error of an earlier attempt to set up this GPU, 0.4 s ago, not tried again until "
        "3 s after it)"
    )
    first, again = cls("GPU: " + why), cls("GPU: " + why + note)
    assert not first.work_may_still_run and not again.work_may_still_run
    assert gio.classify(cpptiff, again) == gio.classify(cpptiff, first) == (False, False, False)
    assert gio.is_alloc_error(again) == gio.is_alloc_error(first)
    assert not gio.earlier_timeout(again)


class _GpuError(RuntimeError):
    def __init__(self, text, work_may_still_run=False):
        super().__init__(text)
        self.work_may_still_run = work_may_still_run


def test_damaged_file_leaves_the_gpu_read_on(tmp_path, monkeypatch, capsys):
    """with 1.9's GpuError, a plain error on a file the CPU can't read either is the data's: the
    GPU read stays on for the next files (the caller's CPU read reports the file), nothing kept"""
    import cpptiff

    monkeypatch.setattr(cpptiff, "GpuError", _GpuError, raising=False)
    fns = make(tmp_path, 2)
    log = _gpu_read_stand_ins(monkeypatch, fail=RuntimeError("bad strip"), damaged={fns[0]})
    for _ in range(gio._MAX_LOST + 1):
        assert tiff.read_tile(fns[0]) is None
    assert tiff._off == "" and gio._lost == [] and log.gpu == gio._MAX_LOST + 1
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "text",
    [
        "the GPU did not finish this read within CPPTIFF_GPU_TIMEOUT (1 s); its work may still "
        "write into out (keep out alive and do not reuse it)",
        "could not confirm that the GPU finished this read (CUDA_ERROR_LAUNCH_FAILED); its work "
        "may still write into out",
    ],
)
def test_work_that_may_still_run_turns_the_read_off_also_for_a_damaged_file(
    tmp_path, monkeypatch, text
):
    """the F5 rule (a damaged file keeps the GPU read on) does not hold after work that may
    still run: off at once, the next file on the CPU with no GPU call"""
    fns = make(tmp_path, 2)
    log = _gpu_read_stand_ins(monkeypatch, fail=RuntimeError(text), damaged={fns[0]})
    assert tiff.read_tile(fns[0]) is None
    assert tiff._off and tiff._write_off and "cpptiff" in gio._lost_libs
    assert tiff.read_tile(fns[1]) is None and log.gpu == 1


def test_good_file_after_a_failed_read_turns_it_off(tmp_path, monkeypatch):
    fns = make(tmp_path, 2)
    _gpu_read_stand_ins(monkeypatch, fail=RuntimeError("bad strip"), damaged={fns[1]})
    assert tiff.read_tile(fns[0]) is None and "bad strip" in tiff._off


_FORK = """
import os, sys
from petakit5d.gpu import io as gio
class Cuda:  # (a CUDA object's stand-in: destroying it in a child would be a CUDA call)
    def __del__(self):
        os.write(2, b"destroyed in the child\\n")
gio._streams[0] = Cuda()
gio._fences[0] = Cuda()
pid = os.fork()
if pid == 0:
    os.write(1, f"child forked={gio._forked} streams={len(gio._streams)}\\n".encode())
    os._exit(0)
_, st = os.waitpid(pid, 0)
print("status", st, flush=True)
os._exit(0)  # (the parent keeps them too)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_forked_child_keeps_the_parents_cuda_objects():
    """renew_in_child renews only the lock: the parent's stream and events are not destroyed (no
    CUDA call) in a child, which prints nothing"""
    p = subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c", _FORK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p.returncode == 0, p.stderr
    assert p.stderr == ""
    assert "child forked=True streams=1" in p.stdout and "status 0" in p.stdout


def test_forked_child_does_not_take_a_staged_tile(tmp_path, monkeypatch):
    _gpu_read_stand_ins(monkeypatch)
    (fn,) = make(tmp_path)
    t = tiff.read_tile(fn)
    F.stage_tile(fn, t)
    monkeypatch.setattr(gio, "_forked", True)
    assert F._gpu_tile(fn, 1) is None and not t.taken


def test_buffers_released_at_the_end_of_an_outermost_call(tmp_path, monkeypatch):
    """a direct rl_decon_file or decon_file call gives back cpp-tiff's buffers at its end, once;
    not between a call's files, and not without a GPU read"""
    fns = make(tmp_path, 3)
    log = _gpu_read_stand_ins(monkeypatch)
    _rl_decon_file(fns[0], str(tmp_path / "a" / "t.tif"), tmp_path, rl_method="omw", use_gpu=None)
    assert log.gpu == 1 and log.released == 1
    _rl_decon_file(fns[0], str(tmp_path / "b" / "t.tif"), tmp_path, rl_method="omw", use_gpu=False)
    assert log.released == 1
    real = F.rl_decon_file
    seen = []

    def fake(*args, **kw):
        seen.append(log.released)  # (nothing released between the files)
        return real(*args, **{**kw, "use_gpu": None})

    monkeypatch.setattr(F, "rl_decon_file", fake)
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 10**15)
    _decon_file(fns, str(tmp_path / "c"), str(tmp_path), gpu_job=True)
    assert log.gpu == 4 and seen == [1, 1, 1] and log.released == 2


def test_read_tile_allocation_failure_is_not_sticky(tmp_path, monkeypatch):
    err = RuntimeError("Could not allocate GPU memory (cuMemAlloc): out of memory")
    log = _gpu_read_stand_ins(monkeypatch, fail=err)
    (fn,) = make(tmp_path)
    assert tiff.read_tile(fn) is None and log.released == 1 and tiff._off == ""
    assert tiff.read_tile(fn) is None and log.gpu == 2


def test_read_tile_without_memory_for_the_tile(tmp_path, monkeypatch):
    log = _gpu_read_stand_ins(monkeypatch, oom=True)
    (fn,) = make(tmp_path)
    assert tiff.read_tile(fn) is None and log.gpu == 0 and tiff._off == ""
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(tiff.GPUTiffReadError, match="no GPU memory"):
        tiff.read_tile(fn)


@pytest.mark.parametrize("why", ["error", "unavailable", "no api", "not linux"])
def test_required_raises(tmp_path, monkeypatch, why):
    import cpptiff

    log = _gpu_read_stand_ins(
        monkeypatch,
        fail=RuntimeError("bad") if why == "error" else None,
        available=(False, "nvCOMP was not found") if why == "unavailable" else (True, ""),
    )
    if why == "no api":
        monkeypatch.delattr(cpptiff, "gpu_available")
    if why == "not linux":
        monkeypatch.setattr(sys, "platform", "win32")
    (fn,) = make(tmp_path)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(tiff.GPUTiffReadError) as e:
        tiff.read_tile(fn)
    assert e.value.identifier == "petakit5d:gpu:tiffReadRequired"
    assert log.gpu == (1 if why == "error" else 0)


def test_unavailable_says_so_once(tmp_path, monkeypatch, capsys):
    _gpu_read_stand_ins(monkeypatch, available=(False, "nvCOMP was not found"))
    fns = make(tmp_path, 2)
    assert tiff.read_tile(fns[0]) is None and tiff.read_tile(fns[1]) is None
    out = capsys.readouterr().out
    assert out.count("nvCOMP was not found") == 1 and "the results are the same" in out


def test_size_bound_for_tests(tmp_path, monkeypatch):
    _gpu_read_stand_ins(monkeypatch)
    monkeypatch.setattr(tiff, "_MIN_BYTES", 1 << 40)
    (fn,) = make(tmp_path)
    assert tiff.read_tile(fn) is None
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
    assert tiff.read_tile(fn) is not None
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "lots")
    with pytest.warns(tiff.GPUTiffSettingWarning, match="MIN_BYTES"):
        assert tiff.read_tile(fn) is None  # (the default bound, here 1 TiB)


# ---------------------------------------------------------------------------------------------
# the tile's way to the decon, the staging, the release (stand-ins, the decon on the CPU)
# ---------------------------------------------------------------------------------------------


def _decon_file(fns, out, root, **kw):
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


def _rl_decon_file(fn, out, root, **kw):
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
            decon_iter=2,
            **kw,
        )


def _same_files(a, b):
    """byte for byte, except a MAT file's platform and time in its header text (its first 116
    bytes): the time differs when the two runs end in different seconds, and the platform when a
    test stands in for Linux's GPU read on another system"""
    for dirpath, _, names in os.walk(a):
        for name in names:
            p = os.path.join(dirpath, name)
            q = os.path.join(b, os.path.relpath(p, a))
            with open(p, "rb") as f, open(q, "rb") as g:
                x, y = f.read(), g.read()
            if name.endswith(".mat"):
                cut = x.find(b", Platform: ")
                assert 0 < cut < 116, os.path.relpath(p, a)
                assert x[:cut] == y[:cut] and x[116:] == y[116:], os.path.relpath(p, a)
            else:
                assert x == y, os.path.relpath(p, a)


@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_tile_goes_past_the_registry_to_the_decon(tmp_path, monkeypatch, method):
    """rl_decon_file with a tile: the decon gets it (the CPU decon here, no GPU), the result is
    the CPU read's"""
    (fn,) = make(tmp_path)
    _rl_decon_file(fn, str(tmp_path / "cpu" / "t.tif"), tmp_path, rl_method=method, use_gpu=False)
    log = _gpu_read_stand_ins(monkeypatch)
    rl.clear_otf_cache()
    _rl_decon_file(fn, str(tmp_path / "gpu" / "t.tif"), tmp_path, rl_method=method, use_gpu=None)
    assert log.gpu == 1
    _same_files(str(tmp_path / "cpu"), str(tmp_path / "gpu"))


def test_registered_checks_still_run_for_a_tile(tmp_path, monkeypatch):
    from petakit5d.params.spec import MatlabArgumentError

    _gpu_read_stand_ins(monkeypatch)
    (fn,) = make(tmp_path)
    t = tiff.read_tile(fn)
    with pytest.raises(MatlabArgumentError):
        F._registered(rl.decon_lucy, (t, psf(), 2), {"background": "x"})
    assert not t.taken


def test_all_zero_tile_is_the_result(tmp_path, monkeypatch):
    (fn,) = make(tmp_path, data=lambda k: np.zeros(IM, np.uint16))
    _rl_decon_file(fn, str(tmp_path / "cpu" / "t.tif"), tmp_path, rl_method="omw", use_gpu=False)
    log = _gpu_read_stand_ins(monkeypatch)
    _rl_decon_file(fn, str(tmp_path / "gpu" / "t.tif"), tmp_path, rl_method="omw", use_gpu=None)
    assert log.gpu == 1
    _same_files(str(tmp_path / "cpu"), str(tmp_path / "gpu"))


@pytest.mark.parametrize(
    "kw", [{"use_gpu": False}, {"flip_zstack": True}, {"rl_method": "original"}, {"decon_iter": 0}]
)
def test_rl_decon_file_reads_on_the_cpu_outside_the_rule(tmp_path, monkeypatch, kw):
    log = _gpu_read_stand_ins(monkeypatch)
    (fn,) = make(tmp_path)
    kw = {"rl_method": "omw", "use_gpu": None, **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F.rl_decon_file(
            fn, str(tmp_path / "o" / "t.tif"), str(tmp_path / "psf" / "psf.tif"), XY, DZ, DZ,
            background=BG, **{"decon_iter": 2, **kw},
        )  # fmt: skip
    assert log.gpu == 0


def _decon_on_the_cpu_with_tiles(monkeypatch):
    """decon_file's GPU job with its RLdecon on the CPU (use_gpu None without a GPU), so that it
    takes the tiles; records the calls"""
    real = F.rl_decon_file
    calls = []

    def fake(*args, **kw):
        calls.append(kw.get("use_gpu"))
        if kw.get("use_gpu"):
            kw["use_gpu"] = None
        return real(*args, **kw)

    monkeypatch.setattr(F, "rl_decon_file", fake)
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 10**15)
    return calls


def test_read_ahead_stages_the_next_tile_once(tmp_path, monkeypatch):
    fns = make(tmp_path, 3)
    _decon_file(fns, str(tmp_path / "cpu"), str(tmp_path))
    log = _gpu_read_stand_ins(monkeypatch)
    made = []
    real_tile = tiff.read_tile

    def spy(path, *, ahead=False, **kw):
        t = real_tile(path, ahead=ahead, **kw)
        made.append((os.path.basename(path), ahead, t))
        return t

    monkeypatch.setattr(tiff, "read_tile", spy)
    calls = _decon_on_the_cpu_with_tiles(monkeypatch)
    _decon_file(fns, str(tmp_path / "gpu"), str(tmp_path), gpu_job=True)
    assert calls == [True, True, True]
    # the first file at its start, the next two by the read-ahead; each used once
    assert [(n, a) for n, a, _ in made] == [
        ("tile_000.tif", False),
        ("tile_001.tif", True),
        ("tile_002.tif", True),
    ]
    assert all(t is not None and t.taken for _, _, t in made) and log.gpu == 3
    assert F._staged is None
    _same_files(str(tmp_path / "cpu"), str(tmp_path / "gpu"))


def test_staged_tile_of_another_file_is_dropped(tmp_path, monkeypatch):
    fns = make(tmp_path, 2)
    _gpu_read_stand_ins(monkeypatch)
    real = F.rl_decon_file
    seen = []

    def fake(*args, **kw):
        seen.append(other.taken)  # (dropped before this file's decon)
        return real(*args, **{**kw, "use_gpu": None})

    monkeypatch.setattr(F, "rl_decon_file", fake)
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 10**15)
    other = tiff.read_tile(fns[1])
    F.stage_tile(fns[1], other)
    # (only the first file: the second's tile is not used)
    _decon_file(fns[0], str(tmp_path / "gpu"), str(tmp_path), gpu_job=True)
    assert seen == [True] and F._staged is None


def test_staged_tile_of_a_finished_file_is_dropped_at_the_end(tmp_path, monkeypatch):
    fns = make(tmp_path, 2)
    _gpu_read_stand_ins(monkeypatch)
    _decon_on_the_cpu_with_tiles(monkeypatch)
    # the second file has a result already: its decon doesn't run, its staged tile goes
    _decon_file(fns[1], str(tmp_path / "gpu"), str(tmp_path), gpu_job=True)
    t = tiff.read_tile(fns[1])
    F.stage_tile(fns[1], t)
    _decon_file(fns[1], str(tmp_path / "gpu"), str(tmp_path), gpu_job=True)
    assert t.taken and F._staged is None


def test_take_staged_is_once_and_for_its_file(tmp_path, monkeypatch):
    _gpu_read_stand_ins(monkeypatch)
    fns = make(tmp_path, 2)
    t = tiff.read_tile(fns[0])
    F.stage_tile(fns[0], t)
    assert F.take_staged(fns[1]) is None and t.taken  # (another file's: dropped)
    t = tiff.read_tile(fns[0])
    F.stage_tile(fns[0], t)
    assert F.take_staged(fns[0]) is t and F.take_staged(fns[0]) is None


def test_cpu_rerun_after_a_capacity_error_reads_on_the_cpu(tmp_path, monkeypatch):
    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    fns = make(tmp_path, 2)
    _decon_file(fns[0], str(tmp_path / "cpu"), str(tmp_path))
    log = _gpu_read_stand_ins(monkeypatch)
    real = F.rl_decon_file
    calls = []
    staged = []

    def fake(*args, **kw):
        calls.append(kw.get("use_gpu"))
        if kw.get("use_gpu"):
            # the read-ahead staged the next tile, then the decon ran out of GPU memory
            t = tiff.read_tile(fns[1], ahead=True)
            F.stage_tile(fns[1], t)
            staged.append(t)
            raise GPUOutOfMemoryError("parallel:gpu:array:OOM", "No GPU for this test.")
        # (the rerun: no tile kept on the GPU, cpp-tiff's buffers given back)
        staged.append((F._staged, log.released))
        return real(*args, **kw)

    monkeypatch.setattr(F, "rl_decon_file", fake)
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 10**15)
    _decon_file(fns[0], str(tmp_path / "gpu"), str(tmp_path), gpu_job=True)
    assert calls == [True, False] and staged[1] == (None, 1)
    assert staged[0].taken and F._staged is None and log.released >= 1
    _same_files(str(tmp_path / "cpu"), str(tmp_path / "gpu"))


def test_release_asks_cpptiff_only_when_it_has_the_call(monkeypatch):
    import cpptiff

    spy = _Spy(None)
    monkeypatch.setattr(cpptiff, "gpu_release_buffers", spy, raising=False)
    assert tiff.release() and spy.calls == 1
    from petakit5d.jobs import isolation

    isolation._free_gpu_pools()
    assert spy.calls == 2
    monkeypatch.delattr(cpptiff, "gpu_release_buffers")
    assert not tiff.release()
    monkeypatch.delitem(sys.modules, "cpptiff")
    assert not tiff.release()


# ---------------------------------------------------------------------------------------------
# on a GPU (run with PETAKIT5D_GPU_IO=required, CPPTIFF_GPU_STRICT=1)
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def gpu(monkeypatch):
    cp = pytest.importorskip("cupy")
    from petakit5d.gpu import device

    n, reason, _ = device.usable_gpu_count()
    if n == 0:
        pytest.skip(reason or "no usable GPU")
    ok, why = tiff.usable()
    if not ok:
        if tiff.mode() == "required":
            pytest.fail(f"PETAKIT5D_GPU_IO=required, but {why}")
        pytest.skip(why)
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
    if tiff.mode() == "auto":
        monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    # (no CPU fallback inside cpp-tiff either: cpp-tiff reads it on each call)
    monkeypatch.setenv("CPPTIFF_GPU_STRICT", "1")
    return cp


def _no_nvcomp() -> bool:
    """cpp-tiff 1.8.2's semantics: nvCOMP is optional (gpu_available() is the driver and a GPU),
    and without it zstd and deflate strips are decoded on the host, which strict mode refuses;
    gpu_nvcomp_version() is (version, why), the version None without nvCOMP"""
    import cpptiff

    f = getattr(cpptiff, "gpu_nvcomp_version", None)
    return f is not None and f()[0] is None


def _gpu_reads(monkeypatch):
    """counts cpp-tiff's reads into GPU memory"""
    import cpptiff

    real = cpptiff.read_tiff
    n = [0]

    def read(*a, **kw):
        if kw.get("out") is not None and not isinstance(kw["out"], np.ndarray):
            n[0] += 1
        return real(*a, **kw)

    monkeypatch.setattr(cpptiff, "read_tiff", read)
    return n


def _special_singles(shape):
    rng = np.random.default_rng(3)
    a = rng.standard_normal(shape).astype(np.float32) * 1000
    flat = a.reshape(-1)
    flat[:5] = [np.nan, -0.0, np.float32(1e-40), -np.float32(1e-42), np.inf]
    flat[-3:] = [np.float32(np.finfo(np.float32).tiny / 3), -np.inf, np.nan]
    return a


@pytest.mark.gpu
@pytest.mark.parametrize("cls", ["uint16", "single", "double"])
@pytest.mark.parametrize("compression", ["lzw", "zstd", "none"])
@pytest.mark.parametrize("shape", [(37, 70, 53), (70, 53)], ids=["3d", "2d"])
def test_gpu_read_equals_the_cpu_read(gpu, tmp_path, cls, compression, shape):
    import cpptiff

    from petakit5d import io

    rng = np.random.default_rng(7)
    if cls == "uint16":
        a = rng.integers(0, 65536, shape, dtype=np.uint16)
    elif cls == "single":
        a = _special_singles(shape)
    else:
        a = rng.standard_normal(shape) * 1e5
        a.reshape(-1)[:3] = [np.nan, -0.0, 5e-324]
    fn = str(tmp_path / "a.tif")
    cpptiff.write_tiff(fn, a, compression=compression)
    if compression == "zstd" and _no_nvcomp():
        pytest.skip("cpp-tiff has no nvCOMP here: zstd strips are decoded on the host")
    t = tiff.read_tile(fn)
    assert t is not None and t.shape == a.shape and t.dtype == a.dtype
    g = t.to_host()
    ref = io.read_tiff(fn)
    assert g.tobytes() == ref.tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "variant",
    ["bigtiff", "classic", "rows7", "rows1", "tiled", "predictor", "bigendian", "bigendian_pred"],
)
@pytest.mark.parametrize("compression", [None, "zlib", "lzw"])
@pytest.mark.parametrize("cls", ["uint16", "float32"])
def test_gpu_read_of_other_layouts(gpu, tmp_path, variant, compression, cls):
    """classic and BigTIFF, strips of other sizes, tiles, deflate and LZW with the horizontal
    predictor, big-endian files (files of other writers than cpp-tiff's: the tile equals the CPU
    read; LZW through tifffile needs imagecodecs)"""
    tf = pytest.importorskip("tifffile")
    from petakit5d import io

    if compression == "lzw" or ("pred" in variant and cls == "float32"):
        # (tifffile writes LZW, and the floating-point predictor, only with imagecodecs)
        pytest.importorskip("imagecodecs")
    if compression == "zlib" and _no_nvcomp():
        pytest.skip("cpp-tiff has no nvCOMP here: deflate strips are decoded on the host")
    if "pred" in variant and compression is None:
        pytest.skip("the predictor needs a compression")
    rng = np.random.default_rng(5)
    a = rng.integers(0, 4000, (19, 66, 47)).astype(cls)
    fn = str(tmp_path / "a.tif")
    kw = {"compression": compression, "photometric": "minisblack"}
    if variant == "bigtiff":
        kw["bigtiff"] = True
    if variant.startswith("rows"):
        kw["rowsperstrip"] = int(variant[4:])
    if variant == "tiled":
        kw["tile"] = (32, 32)
    if "pred" in variant:
        kw["predictor"] = True
    if variant.startswith("bigendian"):
        kw["byteorder"] = ">"
    tf.imwrite(fn, a, **kw)
    if "pred" in variant:
        with tf.TiffFile(fn) as f:
            assert f.pages[0].predictor != 1  # (the file has the predictor)
    ref = io.read_tiff(fn)
    t = tiff.read_tile(fn)
    assert t is not None and t.to_host().tobytes() == ref.tobytes()


@pytest.mark.gpu
def test_gpu_read_of_a_file_matlab_wrote(gpu, tmp_path):
    """an input of the golden store (MATLAB's writetiff)"""
    from petakit5d import io

    root = os.environ.get("PETAKIT5D_GOLDEN_DIR")
    if not root or not os.path.isdir(root):
        pytest.skip("PETAKIT5D_GOLDEN_DIR is not set")
    found = None
    for dirpath, _, names in os.walk(root):
        for name in sorted(names):
            if name.endswith(".tif"):
                p = os.path.join(dirpath, name)
                rule = tiff._file_rule(p)
                if rule is not None and len(rule[0]) == 3:
                    found = p
                    break
        if found:
            break
    if found is None:
        pytest.skip("no 3D uint16, single or double tiff in the golden store")
    t = tiff.read_tile(found)
    assert t.to_host().tobytes() == io.read_tiff(found).tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("cls", ["uint8", "int16", "uint32", "int32", "int8"])
def test_files_of_other_classes_go_to_the_cpu(gpu, tmp_path, cls):
    import cpptiff

    fn = str(tmp_path / "a.tif")
    cpptiff.write_tiff(fn, np.ones((5, 30, 20), dtype=cls))
    assert tiff.read_tile(fn) is None


@pytest.mark.gpu
@pytest.mark.parametrize("cls", ["uint16", "float32", "float64"])
def test_any_nonzero_on_the_gpu(gpu, cls):
    cp = gpu
    cases = [np.zeros((4, 5, 6), cls)]
    a = np.zeros((4, 5, 6), cls)
    a[3, 4, 5] = 1
    cases.append(a)
    if cls != "uint16":
        for v in (np.nan, -0.0, np.finfo(cls).tiny / 4, -np.finfo(cls).tiny / 4, np.inf):
            a = np.zeros((4, 5, 6), cls)
            a[2, 1, 3] = v
            cases.append(a)
    cases.append(np.zeros((0, 5, 6), cls))
    for a in cases:
        assert tiff.any_nonzero(cp.asarray(a)) == F._any_nonzero(a), a[a != 0]


_CONFIGS = {
    "omw_three_files": ({"rl_method": "omw"}, 3),
    "rl_three_files": ({"rl_method": "simplified", "decon_iter": 3}, 3),
    "omw_no_room": ({"rl_method": "omw", "_no_room": True}, 2),
    "omw_single": ({"rl_method": "omw"}, 1),
    "omw_single_mex": ({"rl_method": "omw", "_use_mex": True}, 2),
    "rl_single_mex": ({"rl_method": "simplified", "_use_mex": True}, 2),
    "single_results": ({"rl_method": "omw", "save_16bit": False}, 2),
    "edge_erosion": ({"rl_method": "omw", "edge_erosion": 4}, 2),
    "damp": ({"rl_method": "omw", "damp_factor": 1.5}, 2),
    "zarr": ({"rl_method": "omw", "save_zarr": True}, 2),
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


def _compare_trees(a, b):
    """tiff, text and other files byte for byte; MAT files (HDF5) and zarr chunks by contents"""
    from petakit5d import io
    from petakit5d.io.matfile import read_mat

    seen = 0
    for dirpath, dirs, names in os.walk(a):
        rel = os.path.relpath(dirpath, a)
        if dirpath.endswith(".zarr"):
            np.testing.assert_array_equal(
                io.read_zarr(dirpath), io.read_zarr(os.path.join(b, rel)), err_msg=rel
            )
            dirs[:] = []
            seen += 1
            continue
        for name in names:
            p = os.path.join(dirpath, name)
            q = os.path.join(b, rel, name)
            assert os.path.exists(q), os.path.join(rel, name)
            if name.endswith(".mat"):
                ma, mb = read_mat(p), read_mat(q)
                assert sorted(ma) == sorted(mb)
                for k in ma:
                    np.testing.assert_array_equal(np.asarray(ma[k]), np.asarray(mb[k]))
            else:
                with open(p, "rb") as f, open(q, "rb") as g:
                    assert f.read() == g.read(), os.path.join(rel, name)
            seen += 1
    return seen


@pytest.mark.gpu
@pytest.mark.parametrize("config", list(_CONFIGS))
def test_decon_file_off_and_required_give_the_same_files(gpu, tmp_path, monkeypatch, config):
    from petakit5d.decon import rl_gpu
    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    kw, n = _CONFIGS[config]
    kw = dict(kw)
    if kw.get("save_zarr"):
        ok, why, _ = gzarr.write_usable()
        if not ok:
            # (required writes zarr results from GPU memory: cpp-zarr's GPU write needs nvCOMP)
            pytest.skip(f"zarr results can't be written from GPU memory here: {why}")
    zero = kw.pop("_zero", False)
    no_room = kw.pop("_no_room", False)
    no_fit = kw.pop("_no_fit", False)
    use_mex = kw.pop("_use_mex", False)
    cls = kw.pop("_cls", None)
    shape = kw.pop("_shape", (40, 96, 88))
    data = (lambda k: np.zeros(shape, np.uint16)) if zero else (lambda k: frame(k, shape))
    if cls is not None:
        # (single and double tiles: the frame with a fraction, a NaN-free real class)
        data = lambda k: (frame(k, shape) + np.float64(0.25)).astype(cls)  # noqa: E731
    fns = make(tmp_path, n, data)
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
    reads = _gpu_reads(monkeypatch)
    if kw.get("deskew"):
        kw.update(skew_angle=32.45)
    out = {}
    for m in ("off", "required"):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", m)
        rl.clear_otf_cache()
        before = reads[0]
        _decon_file(fns, str(tmp_path / m), str(tmp_path), gpu_job=True, **kw)
        out[m] = reads[0] - before
    assert out["off"] == 0
    # every file's tile read on the GPU (a file that doesn't fit: its first read only)
    assert out["required"] == n, out
    assert _compare_trees(str(tmp_path / "off"), str(tmp_path / "required")) >= n


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_rl_decon_file_with_a_box_off_and_required(gpu, tmp_path, monkeypatch, method):
    """decon_bbox (decon_file doesn't pass one): rl_decon_file's files the same either way"""
    (fn,) = make(tmp_path, 1, lambda k: frame(k, (40, 96, 88)))
    reads = _gpu_reads(monkeypatch)
    for m in ("off", "required"):
        monkeypatch.setenv("PETAKIT5D_GPU_IO", m)
        rl.clear_otf_cache()
        _rl_decon_file(
            fn,
            str(tmp_path / m / "t.tif"),
            tmp_path,
            rl_method=method,
            use_gpu=True,
            decon_bbox=(2, 3, 4, 20, 35, 30),
        )
    assert reads[0] == 1
    _compare_trees(str(tmp_path / "off"), str(tmp_path / "required"))


@pytest.mark.gpu
def test_read_ahead_runs_on_its_stream_while_the_gpu_computes(gpu, tmp_path, monkeypatch):
    cp = gpu
    fns = make(tmp_path, 2, lambda k: frame(k, (64, 256, 256)))
    state = {}
    real = tiff.read_tile

    def spy(path, *, ahead=False, **kw):
        if ahead:
            state["busy"] = not cp.cuda.get_current_stream().done
        t = real(path, ahead=ahead, **kw)
        if ahead:
            state["tile"] = t
            state["stream"] = gio._streams.get((cp.cuda.Device().id, "cpptiff", "ahead"))
        return t

    monkeypatch.setattr(tiff, "read_tile", spy)
    _decon_file(fns, str(tmp_path / "o"), str(tmp_path), gpu_job=True, decon_iter=10)
    assert state["tile"] is not None and state["tile"].ahead and state["tile"].taken
    assert state["stream"] is not None and state["stream"].ptr != 0
    assert state["busy"], "the read-ahead ran after the GPU had finished"


@pytest.mark.gpu
def test_memory_back_after_a_task(gpu, tmp_path):
    cp = gpu
    from petakit5d.gpu import memory

    fns = make(tmp_path, 2, lambda k: frame(k, (64, 256, 256)))
    memory.release_cached()
    tiff.release()
    free0, _ = cp.cuda.runtime.memGetInfo()
    with memory.task_scope():
        _decon_file(fns, str(tmp_path / "o"), str(tmp_path), gpu_job=True)
    free1, _ = cp.cuda.runtime.memGetInfo()
    # (the cached FFT plans and OTFs stay, as before)
    from petakit5d.decon import rl_gpu
    from petakit5d.gpu import fft

    kept = fft.cached_plan_bytes() + rl_gpu._cached_otf_bytes("omw")
    assert free0 - free1 <= kept + (64 << 20), (free0 - free1, kept)


@pytest.mark.gpu
def test_memory_check_counts_the_tile_and_releases_cpptiff(gpu, tmp_path, monkeypatch):
    from petakit5d.decon import rl_gpu

    need = rl_gpu.memory_need("omw", (40, 96, 92))
    seen = []
    real = rl_gpu._check_memory

    def check(n, cached):
        seen.append(cached)
        return real(n, cached)

    monkeypatch.setattr(rl_gpu, "_check_memory", check)
    (fn,) = make(tmp_path, 1, lambda k: frame(k, (40, 96, 92)))
    rl.clear_otf_cache()
    rl_gpu.clear_otf_cache()
    # (the tile is the data of the call, held already; with the FFT domain padded the padded
    # copy is new and the tile, retired after the pad, is still counted as held: the second call)
    # (full spectra: the figures below are the complex plan's)
    kw = {"rl_method": "omw", "use_gpu": True, "gpu_spectra": "full"}
    _rl_decon_file(fn, str(tmp_path / "o" / "t.tif"), tmp_path, fft_padding="none", **kw)
    assert seen and seen[-1] >= 40 * 96 * 92 * 2
    from petakit5d.gpu import fft

    seen.clear()
    rl_gpu.clear_otf_cache()
    fft.clear_plan_cache()
    _rl_decon_file(fn, str(tmp_path / "o2" / "t.tif"), tmp_path, **kw)
    # (cached: the padded FFT plan's work area, made just before the check, and the tile)
    plan = rl_gpu._complex_plan(rl_gpu._geom((40, 96, 96)), True).work_bytes
    assert seen == [plan + 40 * 96 * 92 * 2]
    released = []
    import cpptiff

    real_release = cpptiff.gpu_release_buffers
    monkeypatch.setattr(
        cpptiff, "gpu_release_buffers", lambda: released.append(1) or real_release()
    )
    monkeypatch.setattr(rl_gpu, "_check_memory", real)
    from petakit5d.gpu import memory

    monkeypatch.setattr(memory, "available_bytes", lambda: need.total // 2)
    with pytest.raises(MemoryError):
        rl_gpu._check_memory(need, 0)
    assert released


@pytest.mark.gpu
def test_two_gpus_keep_to_the_selected_one(gpu, tmp_path):
    """device 1 selected: the tile and cpp-tiff's buffers are there, device 0's free memory is
    unchanged (a fresh process with CUDA_VISIBLE_DEVICES listing two GPUs, the second first)"""
    cp = gpu
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("needs two GPUs")
    (fn,) = make(tmp_path, 1, lambda k: frame(k, (64, 256, 256)))
    code = textwrap.dedent(
        f"""
        import cupy as cp
        from petakit5d.gpu import device, tiff
        cp.cuda.Device(0).use()
        cp.zeros(1)
        cp.cuda.Device(1).use()
        cp.zeros(1)
        f0 = cp.cuda.Device(0).mem_info[0]
        f1 = cp.cuda.Device(1).mem_info[0]
        device.select_device(1)
        orig = tiff._select
        tiff._select = lambda: True   # (the decon's choice: GPU 1)
        t = tiff.read_tile({fn!r})
        a = t.take()
        print(a.device.id, cp.cuda.Device(0).mem_info[0] == f0, f1 - cp.cuda.Device(1).mem_info[0])
        """
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    dev, same0, used1 = p.stdout.split()[-3:]
    # (the tile and cpp-tiff's buffers, which are sized to the file's parts)
    assert dev == "1" and same0 == "True" and int(used1) > 64 * 256 * 256 * 2


@pytest.mark.gpu
def test_timed_out_read_keeps_its_out_out_of_the_pool(gpu, tmp_path, monkeypatch):
    """a read whose own GPU work can't finish within CPPTIFF_GPU_TIMEOUT (every multiprocessor
    held by other work on another stream): its out is kept, the next allocation of that size gets
    other memory, and cpp-tiff's late writes land in no one else's array. Depends on the cpp-tiff
    build timing out here; skipped where the read finishes in time."""
    cp = gpu
    import cpptiff

    shape = (64, 1024, 1024)
    a = np.random.default_rng(1).integers(1, 3000, shape, dtype=np.uint16)
    fn = str(tmp_path / "big.tif")
    cpptiff.write_tiff(fn, a, compression="lzw")
    w = tiff.read_tile(fn)  # (cpp-tiff's module and buffers ready, the pool's block made)
    del w
    cp.cuda.Device().synchronize()
    ptrs = []
    real = cpptiff.read_tiff

    def spy(*args, **kw):
        o = kw.get("out")
        if o is not None and not isinstance(o, np.ndarray):
            ptrs.append(o.data.ptr)
        return real(*args, **kw)

    monkeypatch.setattr(cpptiff, "read_tiff", spy)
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
    monkeypatch.setenv("CPPTIFF_GPU_TIMEOUT", "1")
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    t = tiff.read_tile(fn)
    if t is not None:
        cp.cuda.Device().synchronize()
        pytest.skip("this cpp-tiff build finished the read within the timeout")
    assert len(gio._lost) == 1 and gio._lost[0].data.ptr == ptrs[-1]
    b = cp.empty(shape, dtype=cp.uint16)
    assert b.data.ptr != ptrs[-1]
    b.fill(0)
    cp.cuda.Device().synchronize()  # (every stream: cpp-tiff's late work too)
    assert int(cp.count_nonzero(b)) == 0
    from petakit5d.gpu import memory

    memory.release_cached()  # (the task's end: the kept out is not freed under the late work)
    assert cp.get_default_memory_pool().used_bytes() >= gio._lost[0].nbytes


_GPU_FORK = """
import os, sys
import numpy as np
import cpptiff
from petakit5d.gpu import device, tiff
from petakit5d.gpu import io as gio
device.select_device()
p = sys.argv[1]
cpptiff.write_tiff(p, (np.arange(16 * 128 * 128) % 4000).astype(np.uint16).reshape(16, 128, 128))
t = tiff.read_tile(p, ahead=True)
g = t.take()
tiff.retire(g)
del g, t
sys.stdout.flush(); sys.stderr.flush()
pid = os.fork()
if pid == 0:
    os.write(1, b"child ran\\n")
    os._exit(0)
_, st = os.waitpid(pid, 0)
print("status", st, len(gio._streams), len(gio._fences), flush=True)
os._exit(0)
"""


@pytest.mark.gpu
def test_forked_child_after_a_read_ahead_prints_nothing(gpu, tmp_path):
    """after a read-ahead (its stream) and a retire (its event), a forked child makes no CUDA call
    for them: nothing on stderr"""
    env = dict(os.environ, PETAKIT5D_GPU_IO_MIN_BYTES="0")
    p = subprocess.run(
        # (Python's warning of a fork in a process with threads is not the CUDA calls looked for)
        [
            sys.executable,
            "-W",
            "ignore::DeprecationWarning",
            "-c",
            _GPU_FORK,
            str(tmp_path / "s.tif"),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert p.returncode == 0, p.stderr[-3000:]
    assert p.stderr == "", p.stderr[-3000:]
    assert "child ran" in p.stdout and "status 0 1 2" in p.stdout


@pytest.mark.gpu
def test_selftest_reports_the_tiff_read(gpu):
    from petakit5d.gpu import selftest

    r = selftest.run((24, 32, 40))
    assert r["tiff"]["usable"] and r["tiff"]["roundtrip_ok"], r["tiff"]
    assert r["tiff"]["cpp-tiff"] is not None
    assert math.isfinite(r["times"]["tiff"])
