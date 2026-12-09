"""Temporary Windows probe (trial branch only): why test_damaged_array_leaves_the_gpu_read_on
turns the GPU read off on Windows"""

import os
import sys
import traceback

import pytest

from petakit5d.gpu import io as gio
from petakit5d.gpu import zarr as gzarr

from . import gpu_io_helpers as H
from .test_gpu_zarr import _GpuError, _array, _gpu_read_stand_ins


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    H.fresh_state(monkeypatch)


def test_windebug(tmp_path, monkeypatch):
    import cppzarr

    from petakit5d import io

    print("\nDBG cppzarr", getattr(cppzarr, "__version__", "?"), cppzarr.__file__)
    print("DBG sys.modules cppzarr is test's:", sys.modules.get("cppzarr") is cppzarr)
    monkeypatch.setattr(cppzarr, "GpuError", _GpuError, raising=False)
    fns = [_array(tmp_path, f"a{k}.zarr") for k in range(2)]
    print("DBG fns", [repr(f) for f in fns])
    _gpu_read_stand_ins(monkeypatch, fail=RuntimeError("bad chunk"), damaged={fns[0]})
    print("DBG read_zarr is stand-in:", cppzarr.read_zarr.__qualname__, "platform", sys.platform)
    print("DBG classify", gio.classify(sys.modules.get("cppzarr"), RuntimeError("bad chunk")))
    try:
        io.read_zarr(fns[0], num_threads=1)
        print("DBG io.read_zarr(damaged): no error")
    except Exception as e:  # noqa: BLE001
        print("DBG io.read_zarr(damaged) raised", type(e).__name__, e)
        traceback.print_exc()
    print("DBG _cpu_reads(damaged)", gzarr._cpu_reads(fns[0], 1, None))
    print("DBG _cpu_reads(good)", gzarr._cpu_reads(fns[1], 1, None))
    real_off = gzarr.read_off

    def off(why):
        print("DBG read_off called:", why, "lost_count", gio.lost_count())
        traceback.print_stack(limit=8)
        real_off(why)

    monkeypatch.setattr(gzarr, "read_off", off)
    real_lost = gzarr.lost

    def lost(why):
        print("DBG lost called:", why)
        traceback.print_stack(limit=8)
        real_lost(why)

    monkeypatch.setattr(gzarr, "lost", lost)
    real_cpu = gzarr._cpu_reads

    def cpu(*a):
        r = real_cpu(*a)
        print("DBG _cpu_reads in loop", a, "->", r)
        return r

    monkeypatch.setattr(gzarr, "_cpu_reads", cpu)
    for k in range(gio._MAX_LOST + 1):
        r = gzarr.read_tile(fns[0])
        print("DBG iter", k, "tile", r, "off", repr(gzarr._off), "lost", gio.lost_count())
