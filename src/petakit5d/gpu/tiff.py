"""Tiff files read straight into GPU memory by cpp-tiff, for the GPU deconvolution of tiff files.

Private: the decon of one file (``decon.rl_file``) and its read-ahead of the next file
(``decon.file``) use it; nothing else does, and no parameter changes. The tile on the GPU has the
bytes ``io.read_tiff`` gives (cpp-tiff's GPU read equals its CPU read), so results are the same
either way.

**When.** A tile is read on the GPU when all hold: the switch is not off; Linux; ``cpptiff`` has
the GPU API (1.8.2 and later: ``gpu_available``, ``gpu_release_buffers``, ``read_tiff(out=,
stream=)``); the file is a grayscale tiff of class uint16, single or double, not an ImageJ
stack, 2D or 3D, of at least ``_MIN_BYTES`` decoded (below that the upload is one copy); a
usable GPU is selected (``gpu.device.select_device``, as the decon selects it); and
``cpptiff.gpu_available()`` is true (asked once per process, after the device is selected: it
starts CUDA). The caller decides the rest (the method, the iterations, no flip in z).

**Writes.** A uint16 result of the GPU decon written as an LZW tiff (the port's and MATLAB's
default) may be written from GPU memory (``write_result``) when the switch is ``auto``, ``on``
or ``required`` and cpp-tiff has ``write_tiff(stream=)`` (1.8.2 and later; under ``auto`` when
``gpu.io.plan_write`` expects a gain): cpp-tiff copies the
strips back a part at a time and encodes them with the CPU writer's encoder, so the file is the
CPU writer's byte for byte; no nvCOMP is needed. Other compressions keep the CPU writer. The
caller decides the rest (see ``decon.rl_file``).

**Switch, device, streams and memory**: ``gpu.io`` (shared with ``gpu.zarr``): the switch
``PETAKIT5D_GPU_IO`` (``auto``, ``on``, ``read``, ``off``, ``required``: a tile the rule takes
must be read on the GPU, else ``GPUTiffReadError``) and its size bound, ``out=`` on the selected
device, the read-ahead's stream and fence, the kept buffers of both libraries and their release,
and the read guard (``gpu.io.read_timed``: every GPU read is timed).

**Fallbacks** (``auto``): CuPy's out-of-memory error for the tile, or cpp-tiff's "could not
allocate", reads on the CPU (not sticky). The other errors follow ``gpu.io.classify``: work that
may still run (cpp-tiff's "its work may still write into out", 1.9's
``GpuError.work_may_still_run``, or with 1.8.x any other error) keeps ``out`` and turns
cpp-tiff's GPU reads and writes off for the process at once (no release of its buffers from
then on); a plain error with 1.9 is decided by the CPU read of the same file (a damaged file
leaves the GPU read on); another error type with 1.9 turns the path off with a warning. After
``gpu.io._MAX_LOST`` kept arrays the GPU reads and writes are off. ``gpu_available()`` false
prints its reason once and reads on the CPU. A forked child never reads on the GPU, and makes no
CUDA call for this module (the parent's streams and events are left as they are).

**Threads.** One decon per GPU per process: the staged tile and the read-ahead's fence are per
process and per device, not per thread.

Imports nothing heavy: cpp-tiff and CuPy are imported by the calls that need them.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

from petakit5d.core.forks import renew_in_child
from petakit5d.gpu import io as _io
from petakit5d.gpu.io import (
    DeviceTile,
    GPUIORequiredError,
    any_nonzero,
    is_tile,
    mode,
    release,
    releases_after,
    retire,
)
from petakit5d.gpu.io import GPUIOSettingWarning as GPUTiffSettingWarning
from petakit5d.gpu.io import cupy as _cupy
from petakit5d.gpu.io import select as _select

__all__ = [
    "DeviceTile",
    "GPUTiffReadError",
    "GPUTiffSettingWarning",
    "any_nonzero",
    "is_tile",
    "mode",
    "read_tile",
    "release",
    "releases_after",
    "retire",
    "usable",
    "write_usable",
]

_ENV = _io._ENV
_MIN_BYTES = _io._MIN_BYTES
_CLASSES = {"uint16": "uint16", "single": "float32", "double": "float64"}
_SAME = "the results are the same"
_MAX_LOST = _io._MAX_LOST

_lock = threading.Lock()
_available: tuple[bool, str] | None = None  # cpptiff.gpu_available(), once per process
_off = ""  # why the GPU read is off for the rest of the process ('' while it is on)
_write_off = ""  # why the GPU write is off for the rest of the process
_printed = False

renew_in_child(globals(), _lock=threading.Lock)


class GPUTiffReadError(GPUIORequiredError):
    """A tile the rule takes could not be read on the GPU and ``PETAKIT5D_GPU_IO=required``
    (identifier ``petakit5d:gpu:tiffReadRequired``)."""

    identifier = "petakit5d:gpu:tiffReadRequired"


def _min_bytes() -> int:
    return _io.min_bytes(_MIN_BYTES)


def _api(ct: Any) -> bool:
    return all(hasattr(ct, n) for n in ("gpu_available", "gpu_release_buffers", "read_tiff"))


def _precheck() -> str:
    """why the GPU read can't run, from what needs no CUDA ('' if it may)"""
    if mode() == "off":
        return f"GPU tiff reads are switched off ({_ENV}=off)"
    if _io._forked:
        return "GPU tiff reads don't run in a forked child (CUDA doesn't)"
    if not sys.platform.startswith("linux"):
        return "GPU tiff reads run on Linux only"
    if _off:
        return _off
    try:
        import cpptiff
    except Exception as e:  # noqa: BLE001 (a broken install reads on the CPU too)
        return f"cpp-tiff failed to import: {type(e).__name__}: {e}"
    if not _api(cpptiff):
        return "this cpp-tiff has no GPU read (cpp-tiff 1.8.2 or newer has)"
    return ""


def usable() -> tuple[bool, str]:
    """(True, '') when tiles can be read on the GPU here, else (False, why). Call it after the
    device is selected: cpp-tiff's ``gpu_available()`` (asked once per process) starts CUDA."""
    global _available
    why = _precheck()
    if why:
        return False, why
    import cpptiff

    with _lock:
        if _available is None:
            try:
                ok, reason = cpptiff.gpu_available()
                _available = (bool(ok), str(reason))
            except Exception as e:  # noqa: BLE001
                _available = (False, f"{type(e).__name__}: {e}")
        ok, reason = _available
    if ok:
        # (the libraries' GPU paths need compute capability 7.0 or more)
        try:
            cp = _cupy()
        except Exception:  # noqa: BLE001 (no CuPy: the decon doesn't run on a GPU either)
            cp = None
        ok2, why2 = _io.cc_usable(cp) if cp is not None else (True, "")
        if not ok2:
            return False, why2
    return (True, "") if ok else (False, f"cpp-tiff's GPU read can't run here: {reason}")


def _say(text: str) -> None:
    global _printed
    with _lock:
        if _printed:
            return
        _printed = True
    print(f"Tiff files are read on the CPU ({text}); {_SAME}.", flush=True)


def _file_rule(path: str) -> tuple[tuple[int, ...], str] | None:
    """(shape as io.read_tiff returns it, NumPy class) of a file the rule takes, else None"""
    ext = os.path.splitext(path.rstrip("/\\"))[1].lower()
    if ext not in (".tif", ".tiff") or not os.path.isfile(path):
        return None
    from petakit5d.io.imagesize import _imagej_images, _tiff_class, _tiff_header

    try:
        h = _tiff_header(path)
        cls = _tiff_class(h)
    except Exception:  # noqa: BLE001 (the CPU read reports a damaged file)
        return None
    if h.samples != 1 or cls not in _CLASSES or _imagej_images(h.description):
        return None
    import cpptiff

    try:
        shape = tuple(int(v) for v in cpptiff.get_image_shape(path))
    except Exception:  # noqa: BLE001
        return None
    if len(shape) != 3:
        return None
    nz, ny, nx = shape
    itemsize = {"uint16": 2, "float32": 4, "float64": 8}[_CLASSES[cls]]
    if nz * ny * nx * itemsize < _min_bytes():
        return None
    return ((ny, nx) if nz == 1 else (nz, ny, nx)), _CLASSES[cls]


def _required(text: str) -> GPUTiffReadError:
    return GPUTiffReadError(f"{text} ({_ENV}=required)")


def _cpu_reads(path: str, threads: int) -> bool:
    """whether the CPU reads the file (False: the file is damaged, not the GPU path)"""
    import cpptiff

    try:
        cpptiff.read_tiff(path, num_threads=threads)
    except Exception:  # noqa: BLE001
        return False
    return True


def read_tile(
    path: str, *, ahead: bool = False, num_threads: int | None = None
) -> DeviceTile | None:
    """The file as a tile in GPU memory on the current (selected) device, or None to read it on
    the CPU (see the module). ``ahead``: the read-ahead's stream and pool; ``num_threads``: the
    host threads of the read (None: the CPUs this process may use, as ``io.read_tiff``)."""
    global _off
    m = mode()
    if m == "off":
        return None
    path = os.fspath(path)
    pre = _precheck()
    if pre and m != "required":
        return None
    rule = _file_rule(path)
    if rule is None:
        return None
    if pre:
        raise _required(f"{path} is not read on the GPU: {pre}")
    if _io.lost_count() >= _MAX_LOST:
        if m != "required":
            return None  # (each failure keeps an array: the bound)
        # (each failure keeps a tile: the bound of auto mode, without a read)
        raise _required(
            f"{path} is not read on the GPU: the GPU read is off after {_io.lost_count()} failed "
            "reads in this process"
        )
    shape, dtype = rule
    if not _select():
        return None  # (no usable GPU: the decon doesn't run on one either)
    ok, why = usable()
    if not ok:
        if m == "required":
            raise _required(f"{path} is not read on the GPU: {why}")
        _say(why)
        return None
    import cpptiff

    cp = _cupy()
    full = (1, *shape) if len(shape) == 2 else shape
    try:
        stream, out = _io.read_stream(cp, "cpptiff", ahead, full, dtype)
    except cp.cuda.memory.OutOfMemoryError as e:
        if m == "required":
            raise _required(f"no GPU memory for the tile of {path}: {e}") from e
        return None
    from petakit5d.io.imagesize import threads

    n = threads(num_threads)
    try:
        t0 = time.perf_counter()
        cpptiff.read_tiff(path, out=out, stream=stream, num_threads=n)
    except Exception as e:  # noqa: BLE001 (any GPU-path error: the CPU read)
        _io.read_failed(sys.modules[__name__], "cpptiff", e, out, lambda: _cpu_reads(path, n))
        return None
    _io.read_timed(sys.modules[__name__], "cpptiff", int(out.nbytes), time.perf_counter() - t0, n)
    _io.read_done(cp, stream, ahead)
    _io.counted()
    if len(shape) == 2:
        out = out.reshape(shape)
    return DeviceTile(out, path, ahead)


# ---------------------------------------------------------------------------------------------
# results written from GPU memory (LZW: the CPU writer's encoder and bytes, cpp-tiff 1.8.2 on)
# ---------------------------------------------------------------------------------------------


def _write_api(ct: Any) -> bool:
    import inspect

    try:
        return "stream" in inspect.signature(ct.write_tiff).parameters
    except (TypeError, ValueError):
        return False


def write_usable(compression: str = "lzw") -> tuple[bool, str, bool]:
    """(ok, why, failure) for writing an LZW tiff result from GPU memory here: ok True to write
    it there; else ``failure`` True when the GPU write should run but can't (``required``
    raises then), False when the rule doesn't take it (the switch, another compression)"""
    m = mode()
    if m not in ("auto", "on", "required"):
        return False, f"GPU writes are switched off (PETAKIT5D_GPU_IO={m})", False
    if compression != "lzw":
        return False, "only LZW tiff results are written from GPU memory", False
    if _write_off:
        return False, _write_off, True
    why = _precheck()
    if why and why != _off:
        return False, why.replace("reads", "writes"), True
    import cpptiff

    if not _write_api(cpptiff):
        return False, "this cpp-tiff has no GPU write (cpp-tiff 1.8.2 or newer has)", True
    if not _select():
        return False, "no usable GPU", False
    ok, why = usable() if not _off else (True, "")
    return ok, why, not ok


def write_result(result: Any, path: str, num_threads: int) -> None:
    """write the ``DeviceResult`` as an LZW tiff, as ``io.write_tiff`` does (cpp-tiff's GPU write
    on CuPy's current stream; then group-writable)"""
    import cpptiff

    from petakit5d.io.tiff import group_writable

    cp = _cupy()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # (on cpp-tiff's writer stream, after the result's kernel: never on the decon's stream)
    ws = _io.stream(cp, "cpptiff", "write")
    if result.done is not None:
        ws.wait_event(result.done)
    cpptiff.write_tiff(path, result.array, compression="lzw", num_threads=num_threads, stream=ws)
    group_writable(path)


def read_off(why: str) -> None:
    """GPU reads are off for the rest of the process"""
    global _off
    with _lock:
        _off = _off or why


def lost(why: str) -> None:
    """a GPU read or write failed with work that may still run: GPU reads and writes are off
    for the rest of the process"""
    global _off, _write_off
    with _lock:
        _off = _off or why
        _write_off = _write_off or why


def write_failed(why: str) -> None:
    """GPU writes of tiff results are off for the rest of the process"""
    global _write_off
    with _lock:
        _write_off = why
