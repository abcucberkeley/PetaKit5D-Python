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

from petakit5d.decon import rl_gpu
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
