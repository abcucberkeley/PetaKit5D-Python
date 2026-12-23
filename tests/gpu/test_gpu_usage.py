"""The other processes on a GPU (``gpu.usage``), by a stand-in for the driver's library: no GPU is
needed."""

from __future__ import annotations

import ctypes
import os
import types

import pytest

from petakit5d.gpu import device, usage

MIB = 2**20


def driver(processes, load=0, unlisted=0):
    """the library with these (pid, bytes), and bytes of processes that it does not list"""

    def running(dev, n, found):
        n._obj.value = len(processes)
        for k, (pid, used) in enumerate(processes):
            found[k].pid, found[k].used = pid, used
        return 0

    def memory(dev, out):
        out._obj.used = unlisted + sum(used for _, used in processes)
        return 0

    def rates(dev, out):
        out._obj.gpu = load
        return 0

    return types.SimpleNamespace(
        nvmlInit_v2=lambda: 0,
        nvmlShutdown=lambda: 0,
        nvmlDeviceGetHandleByPciBusId_v2=lambda bus, dev: 0,
        nvmlDeviceGetComputeRunningProcesses_v3=running,
        nvmlDeviceGetMemoryInfo=memory,
        nvmlDeviceGetUtilizationRates=rates,
    )


@pytest.mark.parametrize(
    ("others", "want"),
    [
        ([], (0, 0)),
        ([(1, 5 * MIB), (2, 6 * MIB)], (2, 11 * MIB)),
        ([(1, usage._NO_VALUE)], (1, None)),
    ],
)
def test_the_others_are_all_but_this_process(monkeypatch, others, want):
    pid = os.getpid()  # (Windows gives numbers as small as 8, so the others count from it)
    lib = driver([(pid, 100 * MIB), *((pid + k, held) for k, held in others)], 60)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: lib)
    assert usage.of_others("0000:01:00.0") == usage.Usage(*want, 60)


def test_what_nobody_listed_holds_is_the_others(monkeypatch):
    """as in a container, where the driver lists only this process"""
    lib = driver([(os.getpid(), 100 * MIB)], 60, unlisted=70 * MIB)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: lib)
    assert usage.of_others("0000:01:00.0") == usage.Usage(0, 70 * MIB, 60)


def test_no_library(monkeypatch):
    def none(name):
        raise OSError(name)

    monkeypatch.setattr(ctypes, "CDLL", none)
    assert usage.of_others("0000:01:00.0") is None


def test_whether_cuda_is_started(monkeypatch):
    for count, want in ((None, False), ((0, 1, "no"), False), ((1, 1, ""), True)):
        monkeypatch.setattr(device, "_count", count and device.GPUCount(*count))
        assert device.started() is want
