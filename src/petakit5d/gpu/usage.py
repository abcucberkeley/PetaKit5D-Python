"""What other processes do on a GPU, from the driver's management library (NVML), without a
program started: used by the choices that leave a busy GPU alone."""

from __future__ import annotations

import ctypes
import os
import sys
from typing import NamedTuple

__all__ = ["Usage", "of_others"]

_MANY = 256  # (processes asked for)
_NO_VALUE = 2**64 - 1


class Usage(NamedTuple):
    """The other processes that compute on a GPU."""

    processes: int  # those the driver lists
    memory: int | None  # bytes they hold (None: the driver doesn't say)
    load: int  # the GPU's load in the last moment (%), whoever makes it


class _Process(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("used", ctypes.c_ulonglong),
        ("instance", ctypes.c_uint),
        ("compute_instance", ctypes.c_uint),
    ]


class _Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class _Load(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def of_others(pci_bus_id: str) -> Usage | None:
    """The other processes on the GPU with this PCI id; None where the driver doesn't tell. In a
    container with process ids of its own it lists only this process: what is in use beside its
    memory is counted as the others' too."""
    try:
        lib = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            return None
    except (OSError, AttributeError):
        return None
    try:
        dev = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id.encode(), ctypes.byref(dev)) != 0:
            return None
        n, found = ctypes.c_uint(_MANY), (_Process * _MANY)()
        # (_v2 and _v3 have this record; the first form another one)
        ask = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None) or getattr(
            lib, "nvmlDeviceGetComputeRunningProcesses_v2", None
        )
        if ask is None or ask(dev, ctypes.byref(n), found) != 0:
            return None
        load = _Load()
        if lib.nvmlDeviceGetUtilizationRates(dev, ctypes.byref(load)) != 0:
            load.gpu = 0
        if any(p.used == _NO_VALUE for p in found[: n.value]):
            held = None
        else:
            own = sum(p.used for p in found[: n.value] if p.pid == os.getpid())
            held = sum(p.used for p in found[: n.value]) - own
            whole = _Memory()
            if lib.nvmlDeviceGetMemoryInfo(dev, ctypes.byref(whole)) == 0:
                held = max(held, whole.used - own)
        others = sum(p.pid != os.getpid() for p in found[: n.value])
        return Usage(others, held, int(load.gpu))
    except AttributeError:  # (a driver without one of these)
        return None
    finally:
        lib.nvmlShutdown()
