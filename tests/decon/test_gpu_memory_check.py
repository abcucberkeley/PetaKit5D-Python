"""The GPU decon's memory check with FFT plans of other data sizes cached (petakit5d.decon.rl_gpu),
without a GPU: the plan cache and the check are the package's, the plans, the GPU and its free
memory stand-ins (a plan's work area is taken from the free memory while it is cached).

A call's memory need holds the work area of its own plan only. The check took every cached plan as
held for the call, so after a call of another size it asked for that plan's work area too little.
"""

from __future__ import annotations

import math
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from petakit5d.decon import rl, rl_gpu
from petakit5d.decon import rl_file as F
from petakit5d.decon import spectra as SP
from petakit5d.gpu import fft, memory
from petakit5d.gpu import io as gio
from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

FIRST, SECOND = (48, 40, 36), (60, 40, 36)  # (z, y, x): a block task's unequal batches
OTFS = 1000  # bytes of the OTFs kept from the first call
KW = {"decon_offset": 0, "edge_erosion": 0, "fft_padding": "none"}


class Passed(Exception):
    """the check let the call go on"""


class Plan:
    closed = False

    def __init__(self, shape, inverse=True):
        self.shape, self.work_bytes = tuple(shape), 8 * math.prod(shape)


@pytest.fixture
def gpu(monkeypatch):
    """a GPU of ``total`` bytes, with the calls' plans made and kept as on a real one"""
    g = SimpleNamespace(total=1 << 40)
    cp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)))
    monkeypatch.setattr(fft, "import_cupy", lambda: cp)
    monkeypatch.setattr(rl_gpu, "_cp", lambda: cp)
    monkeypatch.setattr(fft, "_plans", type(fft._plans)())
    monkeypatch.setattr(fft, "ComplexFFTPlan", Plan)
    monkeypatch.setattr(fft, "RealFFTPlan", Plan)
    entry = SimpleNamespace(otfs=(SimpleNamespace(nbytes=OTFS),))
    monkeypatch.setattr(rl_gpu, "_CACHE", {"omw": entry, "simplified": entry})
    g.free = lambda: g.total - OTFS - fft.cached_plan_bytes()
    monkeypatch.setattr(memory, "available_bytes", lambda: g.free())
    monkeypatch.setattr(gio, "release", lambda call_end=False: False)

    def after_the_check(*a, **k):
        raise Passed

    g.otfs, g.kept_otfs = rl_gpu._otfs, rl_gpu._kept_otfs
    monkeypatch.setattr(rl_gpu, "_kept_otfs", after_the_check)
    monkeypatch.setattr(rl_gpu, "_otfs", after_the_check)
    monkeypatch.setattr(rl_gpu, "_to_gpu", after_the_check)
    return g


def call(shape, method, use, **kw):
    psf = np.ones((3, 3, 3), np.float32)
    data = np.zeros(shape, np.uint16)
    psfs = (psf, psf) if method == "omw" else (psf,)
    rl_gpu._gpu_body(method, data, psfs, 2, True, 100.0, use, "matlab", {**KW, **kw}, False)


def plan_of(shape, method, use):
    """the work area of a call's plan"""
    fft.clear_plan_cache()
    with pytest.raises(Passed):
        call(shape, method, use)
    return fft.cached_plan_bytes()


@pytest.mark.parametrize("use", [False, True], ids=["loop", "half spectra"])
@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("room", ["for both plans", "for its own plan", "too little"])
def test_a_plan_of_another_size_is_not_held_for_the_call(gpu, method, use, room):
    first, own = plan_of(FIRST, method, use), plan_of(SECOND, method, use)
    need = rl_gpu.memory_need(method, SECOND, np.uint16, use_mex=use, plan_bytes=own).total
    fft.clear_plan_cache()
    with pytest.raises(Passed):
        call(FIRST, method, use)
    # (what fits the call, its OTFs and its plan, with the first call's plan beside them or not)
    gpu.total = (
        need
        + rl_gpu._SLACK
        + {"for both plans": first, "for its own plan": first // 2}.get(room, -1)
    )
    if room == "too little":
        with pytest.raises(GPUOutOfMemoryError) as e:
            call(SECOND, method, use)
        assert e.value.identifier == "parallel:gpu:array:OOM"
        return
    with pytest.raises(Passed):
        call(SECOND, method, use)
    # the memory the call still takes, beside what it holds, is there
    assert need - OTFS - own + rl_gpu._SLACK <= gpu.free()
    # (the other plan is given up only when the call needs its memory)
    assert fft.cached_plan_bytes() == own + (first if room == "for both plans" else 0)


@pytest.mark.parametrize("use", [False, True], ids=["loop", "half spectra"])
def test_the_error_of_a_padded_call_knows_the_unpadded_plan(gpu, use):
    """(it is a plan of another size: given up before the check fails for good)"""
    shape = (48, 40, 37)
    with pytest.raises(Passed):
        call(shape, "omw", use)
    own = fft.cached_plan_bytes()
    need = rl_gpu.memory_need("omw", shape, np.uint16, use_mex=use, plan_bytes=own).total
    gpu.total = OTFS + own + 1000
    with pytest.raises(GPUOutOfMemoryError) as e:
        call(shape, "omw", use, fft_padding="mirror")
    assert fft.cached_plan_bytes() != own
    assert f"the data's own size {shape} needs {need / 2**30:.3g} GiB" in str(e.value)


@pytest.mark.parametrize("use", [False, True], ids=["loop", "half spectra"])
@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("size", ["another size", "the same size"])
def test_the_otfs_of_another_size_are_gone_before_the_call_allocates(
    gpu, monkeypatch, method, use, size
):
    """the check counts their memory as the call's: a reference to them kept while the new ones
    are made (as one in ``_otfs`` was) let calls run out of memory after a passed check"""
    psf = np.ones((3, 3, 3), np.float32)
    psfs = (psf,) * (2 if method == "omw" else 1)

    class Otf:
        nbytes = OTFS

    otf = Otf()
    old = weakref.ref(otf)
    shape = SECOND if size == "another size" else FIRST
    key = (rl_gpu._geom(FIRST).shape, use, "matlab", 0)
    rl_gpu._CACHE[method] = rl_gpu._Entry(key, psfs, (otf,))
    del otf
    seen = []

    def first_allocation(*a, **k):
        seen.append(old() is not None)
        raise Passed

    monkeypatch.setattr(rl_gpu, "_kept_otfs", gpu.kept_otfs)
    monkeypatch.setattr(rl_gpu, "_otfs", gpu.otfs)
    monkeypatch.setattr(rl_gpu, "_normalized", first_allocation)
    monkeypatch.setattr(rl_gpu, "_to_gpu", first_allocation)
    with pytest.raises(Passed):
        call(shape, method, use)
    assert seen == [size == "the same size"]


# ---------------------------------------------------------------------------------------------
# the layout of half spectra by the size (spectra.layout_by_size, parity row DC4)
# ---------------------------------------------------------------------------------------------


def of_a_file(monkeypatch, data, method="omw", **kw):
    """rl_file's decon call of ``data``: the kind and the shape of the FFT plan it made (its last
    axis is the halved one of a 'real' plan)"""
    monkeypatch.setattr(rl, "_gpu_device", lambda use_gpu: object())
    monkeypatch.setattr(rl_gpu, "_run", lambda fn, *a: fn(*a))
    psf = np.ones((3, 3, 3)[-data.ndim :], np.float32)
    call = {
        "background": 100.0, "use_gpu": True, "save_16bit": True, "damp_factor": 1,
        "scale_factor": 1, "decon_offset": 0, "decon_bbox": None, "edge_erosion": 0,
        "debug": False, "debug_folder": "", "save_step": 1, "overlap_fcn": None,
        "fft_padding": "none", "edge_fill": None, "edge_reach": None, "edge_zeros": None,
        "edge_ends": None, "gpu_spectra": None, **kw,
    }  # fmt: skip
    fft.clear_plan_cache()
    with pytest.raises(Passed):
        F._decon_call(data, psf, psf, 2, method, call, 1)
    ((_, kind, shape, *_),) = fft._plans
    return kind, shape


@pytest.mark.parametrize(
    ("shape", "kw", "want"),
    [
        ((48, 45, 36), {}, (48, 45, 36)),  # y odd, x even: halved along x
        ((45, 36), {}, (45, 36)),
        ((48, 44, 36), {}, (48, 36, 44)),  # else along y, as the mex
        ((48, 44, 35), {}, (48, 35, 44)),
        ((48, 45, 35), {}, (48, 35, 45)),
        ((45, 35), {}, (35, 45)),
        # the padded lengths count, not the data's
        ((48, 34, 36), {"fft_padding": "mirror"}, (48, 35, 36)),
        ((48, 51, 36), {"fft_padding": "mirror"}, (48, 36, 54)),
        ((48, 45, 17), {"fft_padding": "mirror"}, (48, 45, 18)),
        ((48, 34, 36), {"fft_padding": "none"}, (48, 36, 34)),
        # OMW only
        ((48, 45, 36), {"method": "simplified", "gpu_spectra": "half"}, (48, 36, 45)),
    ],
)
def test_a_files_half_spectra_are_halved_by_the_size(gpu, monkeypatch, shape, kw, want):
    data = np.zeros(shape, np.uint16)
    assert of_a_file(monkeypatch, data, **kw) == ("real", want)


@pytest.mark.parametrize("fill", ["mean", "lines"])
def test_the_pads_of_edge_fill_count_too(gpu, monkeypatch, fill):
    data = np.ones((48, 45, 35), np.uint16)
    data[..., :6] = 0
    kind, plan = of_a_file(monkeypatch, data, edge_fill=fill, edge_reach=(4, 4, 6))
    zyx = plan if SP.layout_by_size("omw", (plan[0], plan[1], plan[2])) == "native" else None
    assert kind == "real" and zyx is not None and zyx[2] > 35


@pytest.mark.parametrize("shape", [(48, 45, 36), (45, 36)])
def test_full_spectra_and_direct_calls_stay_in_matlabs_layout(gpu, monkeypatch, shape):
    data = np.zeros(shape, np.uint16)
    matlab = (*shape[:-2], shape[-1], shape[-2])
    assert of_a_file(monkeypatch, data, gpu_spectra="full") == ("complex", matlab)
    psf = np.ones((3, 3, 3)[-len(shape) :], np.float32)
    for f in (rl_gpu.decon_lucy_omw, rl.decon_lucy_omw):
        fft.clear_plan_cache()
        with pytest.raises(Passed):
            f(data, psf, psf, 2, background=100.0, use_gpu=True, use_mex=True, fft_padding="none")
        assert [k[1:3] for k in fft._plans] == [("real", matlab)]


def half(n: int) -> int:
    return 8 * (n // 2 + 1)  # bytes of a half spectrum's line of n voxels


@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_the_need_of_each_layout(method):
    nz, ny, nx = 48, 45, 36
    n, arrays, spectra = nz * ny * nx, *((10, 3) if method == "omw" else (22, 2))
    along_y, along_x = nz * nx * half(ny), nz * ny * half(nx)

    def need(layout, **kw):
        return rl_gpu.memory_need(method, (nz, ny, nx), use_mex=True, layout=layout, **kw)

    assert need("matlab", plan_bytes=7).total == arrays * n + spectra * along_y + 7
    assert need("native", plan_bytes=7).total == arrays * n + spectra * along_x + 7
    # the FFT's work area where the plan is not made: one half spectrum, at an odd length four
    # (cuFFT's take 16 bytes per voxel there)
    assert need("native").plan == along_x and need("matlab").plan == 4 * along_y >= 16 * n
    even = rl_gpu.memory_need(method, (nz, nx, ny), use_mex=True)
    assert even.plan == along_x and even.total == need("native").total
    # full spectra have no layout
    full = [rl_gpu.memory_need(method, (nz, ny, nx), layout=v) for v in ("matlab", "native")]
    assert full[0] == full[1]


@pytest.mark.parametrize("shape", [(48, 45, 36), (45, 36), (48, 44, 36), (48, 45, 35)])
def test_the_check_asks_for_the_layout_that_runs(gpu, monkeypatch, shape):
    data = np.zeros(shape, np.uint16)
    of_a_file(monkeypatch, data)
    plan = fft.cached_plan_bytes()
    layout = SP.layout_by_size("omw", shape)
    need = rl_gpu.memory_need("omw", shape, use_mex=True, plan_bytes=plan, layout=layout).total
    gpu.total = need + rl_gpu._SLACK
    of_a_file(monkeypatch, data)
    gpu.total -= 1
    with pytest.raises(GPUOutOfMemoryError):
        of_a_file(monkeypatch, data)


@pytest.mark.parametrize(
    ("shape", "own", "most"),
    [
        ((48, 34, 36), "matlab", "one spectrum"),  # (padded: y 35, the other layout)
        ((48, 45, 34), "native", "one spectrum"),  # (padded: x 35, the other layout)
        ((48, 45, 17), "matlab", "four half spectra"),
    ],
)
@pytest.mark.parametrize("kept", [False, True])
def test_the_error_of_a_padded_call_names_the_need_of_the_datas_own_layout(
    gpu, monkeypatch, shape, own, most, kept
):
    data = np.zeros(shape, np.uint16)
    assert SP.layout_by_size("omw", shape) == own

    def gib(plan):
        n = rl_gpu.memory_need("omw", shape, use_mex=True, plan_bytes=plan, layout=own)
        return f"{n.total / 2**30:.3g}"

    if kept:
        of_a_file(monkeypatch, data)
        plan = fft.cached_plan_bytes()
        monkeypatch.setattr(fft, "clear_plan_cache", lambda: None)
        want = f"the data's own size {shape} needs {gib(plan)} GiB"
    else:
        want = f"needs between {gib(0)} and {gib(None)} GiB (its FFT plan's work area, between none"
        want += f" and {most}, is not known here)"
    gpu.total = OTFS
    with pytest.raises(GPUOutOfMemoryError) as e:
        of_a_file(monkeypatch, data, fft_padding="mirror")
    assert want in str(e.value)
