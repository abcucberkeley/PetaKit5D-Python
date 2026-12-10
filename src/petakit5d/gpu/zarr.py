"""Zarr arrays read straight into GPU memory, and zarr results written from it, by cpp-zarr, for
the GPU deconvolution of a file.

Private: the decon of one file (``decon.rl_file``) and its read-ahead of the next file
(``decon.file``) use it; nothing else does, and no parameter changes. The tile on the GPU has
the values ``io.read_zarr`` gives (cpp-zarr's GPU read equals its CPU read); a result written
from GPU memory has the CPU writer's ``.zarray``, chunk-file set and decoded voxels, its chunks
compressed by nvCOMP (other bytes; ``PETAKIT5D_GPU_IO=read`` keeps the CPU writer's).

**Reads.** A tile is read on the GPU when all hold: the switch is not off (``gpu.io``); not a
forked child; Linux; ``cppzarr`` has the GPU API (``gpu_available``, ``gpu_release_buffers``,
``read_zarr(out=, stream=)``); the array is in the port's native layout (``zyx``), 3D (an image
stored ``[1, ny, nx]`` comes back ``(ny, nx)``), of class uint16, single or double, of at least
``_MIN_BYTES`` decoded; a usable GPU is selected; ``cppzarr.gpu_available()`` is true (asked once
per process, after the selection); and nvCOMP is there (``gpu_nvcomp_version()``, cpp-zarr 1.9;
1.8's ``gpu_available()`` says so already), or the array is uncompressed. Without nvCOMP the
port's own CPU read is faster than cpp-zarr's host route, so the file is read on the CPU, with
one printed line. The caller decides the rest (the method, the iterations, no flip in z).

**Writes.** A uint16 result of the GPU decon may be written from GPU memory (``write_result``)
when the switch is ``auto`` (and ``gpu.io.plan_write`` expects a gain), ``on`` or ``required``,
the GPU reads' conditions hold, cpp-zarr has
``write_zarr(stream=)`` and nvCOMP is there, on every GPU ``gpu_available()`` accepts (one
place, ``_gpu_rule``, for a rule by GPU if the benchmarks call for one); the caller decides the
rest (see ``decon.rl_file``). The array is made as ``io.write_zarr`` makes it.

**Fallbacks** (``auto``): CuPy's out-of-memory error for the tile reads on the CPU (nothing
else is given back: the decon's memory check does that); cpp-zarr's allocation errors ("could
not allocate", "Not enough GPU memory") give back both libraries' buffers and read on the CPU
(not sticky). The other errors follow ``gpu.io.classify``: work that may still run (1.9's
``GpuError.work_may_still_run``, a timeout's text, or with 1.8 any other error) keeps ``out`` and
turns cpp-zarr's GPU reads and writes off for the process at once (no release of its buffers
from then on); a plain error with 1.9 is decided by the CPU read of the same box (a damaged array
leaves the GPU read on); another error type with 1.9 turns the path off with a warning. After
``gpu.io._MAX_LOST`` kept arrays the GPU reads and writes are off. A failed write is the
caller's (``decon.rl_file``: the host copy and the CPU writer). ``gpu_available()`` false prints
its reason once and reads on the CPU.

Imports nothing heavy: cpp-zarr and CuPy are imported by the calls that need them.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

from petakit5d.core.forks import renew_in_child
from petakit5d.gpu import io as _io
from petakit5d.gpu.io import DeviceTile, GPUIORequiredError, mode
from petakit5d.gpu.io import cupy as _cupy
from petakit5d.gpu.io import select as _select

__all__ = [
    "GPUZarrReadError",
    "read_box",
    "read_tile",
    "usable",
    "write_region",
    "write_result",
    "write_usable",
]

_MIN_BYTES = _io._MIN_BYTES
_CLASSES = {"uint16": "uint16", "float32": "float32", "float64": "float64"}
_SAME = "the results are the same"
_MAX_LOST = _io._MAX_LOST

_lock = threading.Lock()
_available: tuple[bool, str] | None = None  # cppzarr.gpu_available(), once per process
_nvcomp: tuple[Any, str] | None = None  # cppzarr.gpu_nvcomp_version(), once per process
_off = ""  # why the GPU read is off for the rest of the process ('' while it is on)
_write_off = ""  # why the GPU write is off for the rest of the process
_printed = False

renew_in_child(globals(), _lock=threading.Lock)


class GPUZarrReadError(GPUIORequiredError):
    """A zarr tile the rule takes could not be read on the GPU and ``PETAKIT5D_GPU_IO=required``
    (identifier ``petakit5d:gpu:zarrReadRequired``)."""

    identifier = "petakit5d:gpu:zarrReadRequired"


def _min_bytes() -> int:
    return _io.min_bytes(_MIN_BYTES)


def _api(cz: Any) -> bool:
    return all(hasattr(cz, n) for n in ("gpu_available", "gpu_release_buffers", "read_zarr"))


def _precheck(what: str = "reads") -> str:
    """why the GPU reads (or writes) can't run, from what needs no CUDA ('' if they may)"""
    if mode() == "off":
        return f"GPU zarr {what} are switched off (PETAKIT5D_GPU_IO=off)"
    if _io._forked:
        return f"GPU zarr {what} don't run in a forked child (CUDA doesn't)"
    if not sys.platform.startswith("linux"):
        return f"GPU zarr {what} run on Linux only"
    if _off and what == "reads":
        return _off
    try:
        import cppzarr
    except Exception as e:  # noqa: BLE001 (a broken install reads on the CPU too)
        return f"cpp-zarr failed to import: {type(e).__name__}: {e}"
    if not _api(cppzarr):
        return "this cpp-zarr has no GPU read (cpp-zarr 1.8.4 or newer has)"
    return ""


def usable() -> tuple[bool, str]:
    """(True, '') when arrays can be read on the GPU here, else (False, why). Call it after the
    device is selected: cpp-zarr's ``gpu_available()`` (asked once per process) starts CUDA."""
    global _available
    why = _precheck()
    if why:
        return False, why
    import cppzarr

    with _lock:
        if _available is None:
            try:
                ok, reason = cppzarr.gpu_available()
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
    return (True, "") if ok else (False, f"cpp-zarr's GPU read can't run here: {reason}")


def nvcomp() -> tuple[Any, str]:
    """(nvCOMP's version, '') when cpp-zarr has it, (None, why) when not (cpp-zarr 1.9's
    ``gpu_nvcomp_version``, asked once per process); 1.8 has no such call and needs nvCOMP for
    ``gpu_available()``: ('', '') then"""
    global _nvcomp
    import cppzarr

    f = getattr(cppzarr, "gpu_nvcomp_version", None)
    if f is None:
        return "", ""
    with _lock:
        if _nvcomp is None:
            try:
                v, why = f()
                _nvcomp = (v, str(why))
            except Exception as e:  # noqa: BLE001
                _nvcomp = (None, f"{type(e).__name__}: {e}")
        return _nvcomp


def _say(text: str) -> None:
    global _printed
    with _lock:
        if _printed:
            return
        _printed = True
    print(f"Zarr files are read on the CPU ({text}); {_SAME}.", flush=True)


def _compressed(meta: dict) -> bool:
    """whether the chunks are compressed (anything but raw bytes: nvCOMP or cpp-zarr's host
    route decodes them)"""
    if int(meta.get("zarr_format", 2)) == 2:
        return meta.get("compressor") is not None or bool(meta.get("filters"))
    for c in meta.get("codecs") or []:
        name = c if isinstance(c, str) else c.get("name")
        if name not in ("bytes", "transpose"):
            return True
    return False


def _file_rule(path: str, box: Any = None) -> tuple[tuple[int, ...], str, bool] | None:
    """(shape as io.read_zarr returns it, NumPy class, compressed) of an array (or of its box
    ``(z0, y0, x0, z1, y1, x1)``) the rule takes, else None"""
    p = path.rstrip("/\\")
    if os.path.splitext(p)[1].lower() != ".zarr" or not os.path.isdir(p):
        return None
    import numpy as np

    from petakit5d.io.imagesize import zarr_layout, zarr_meta

    try:
        meta = zarr_meta(p)
        if zarr_layout(meta) != "zyx":
            return None  # (MATLAB's layout: the CPU read's transpose)
        dt = np.dtype(meta["dtype"] if "dtype" in meta else meta["data_type"])
        shape = tuple(int(v) for v in meta["shape"])
    except Exception:  # noqa: BLE001 (the CPU read reports a damaged array)
        return None
    cls = _CLASSES.get(dt.newbyteorder("=").name)
    if cls is None or len(shape) != 3:
        return None
    if box is not None:
        b = [int(v) for v in box]
        if len(b) != 6 or any(not 0 <= b[q] < b[q + 3] <= shape[q] for q in range(3)):
            return None  # (the CPU read reports a box outside the array)
        shape = tuple(b[q + 3] - b[q] for q in range(3))
    nz, ny, nx = shape
    if nz * ny * nx * dt.itemsize < _min_bytes():
        return None
    return ((ny, nx) if nz == 1 else shape), cls, _compressed(meta)


def _required(text: str) -> GPUZarrReadError:
    return GPUZarrReadError(f"{text} (PETAKIT5D_GPU_IO=required)")


def _cpu_reads(path: str, threads: int, box: Any = None) -> bool:
    """whether the CPU reads the array or its box (False: the array is damaged, not the GPU
    path)"""
    from petakit5d import io

    try:
        io.read_zarr(path, input_bbox=box, num_threads=threads)
    except Exception:  # noqa: BLE001
        return False
    return True


def read_tile(
    path: str, *, ahead: bool = False, num_threads: int | None = None
) -> DeviceTile | None:
    """The array as a tile in GPU memory on the current (selected) device, or None to read it on
    the CPU (see the module). ``ahead``: the read-ahead's stream and pool; ``num_threads``: the
    host threads of the read (None: the CPUs this process may use, as ``io.read_zarr``)."""
    return _read(path, None, ahead, num_threads)


def read_box(
    path: str, box: Any, *, ahead: bool = False, num_threads: int | None = None
) -> DeviceTile | None:
    """The box ``(z0, y0, x0, z1, y1, x1)`` of the array (a batch of the in-place large-file
    decon, with its border) as a tile in GPU memory, as ``read_tile`` (the size bound on the
    box), or None to read it on the CPU; one plane comes back as an image, as
    ``io.read_zarr(input_bbox=)`` returns it. Called on another thread than the decon's, the
    decon's device must be made current there first."""
    return _read(path, box, ahead, num_threads)


def _read(path: str, box: Any, ahead: bool, num_threads: int | None) -> DeviceTile | None:
    global _off
    m = mode()
    if m == "off":
        return None
    path = os.fspath(path)
    pre = _precheck()
    if pre and m != "required":
        return None
    rule = _file_rule(path, box)
    if rule is None:
        return None
    if pre:
        raise _required(f"{path} is not read on the GPU: {pre}")
    if _io.lost_count() >= _MAX_LOST:
        if m != "required":
            return None  # (each failure keeps an array: the bound)
        raise _required(
            f"{path} is not read on the GPU: the GPU read is off after {_io.lost_count()} failed "
            "reads and writes in this process"
        )
    shape, dtype, compressed = rule
    if box is None and not _select():
        return None  # (no usable GPU: the decon doesn't run on one either)
    ok, why = usable()
    if ok and compressed:
        v, nwhy = nvcomp()
        if v is None:
            ok, why = False, f"cpp-zarr has no nvCOMP: {nwhy}"
    if not ok:
        if m == "required":
            raise _required(f"{path} is not read on the GPU: {why}")
        _say(why)
        return None
    import cppzarr

    cp = _cupy()
    full = (1, *shape) if len(shape) == 2 else shape
    try:
        stream, out = _io.read_stream(cp, "cppzarr", ahead, full, dtype)
    except cp.cuda.memory.OutOfMemoryError as e:
        if m == "required":
            raise _required(f"no GPU memory for the tile of {path}: {e}") from e
        return None
    from petakit5d.io.imagesize import threads

    n = threads(num_threads)
    _io.zarr_used()
    try:
        start = [0, 0, 0] if box is None else [int(v) for v in box[:3]]
        stop = [a + b for a, b in zip(start, full, strict=True)]
        t0 = time.perf_counter()
        cppzarr.read_zarr(path, start, stop, order="C", num_threads=n, out=out, stream=stream)
    except Exception as e:  # noqa: BLE001 (any GPU-path error: the CPU read)
        _io.read_failed(sys.modules[__name__], "cppzarr", e, out, lambda: _cpu_reads(path, n, box))
        return None
    _io.read_timed(sys.modules[__name__], "cppzarr", int(out.nbytes), time.perf_counter() - t0, n)
    _io.read_done(cp, stream, ahead)
    _io.counted()
    if len(shape) == 2:
        out = out.reshape(shape)
    return DeviceTile(out, path, ahead)


# ---------------------------------------------------------------------------------------------
# results written from GPU memory
# ---------------------------------------------------------------------------------------------


def _write_api(cz: Any) -> bool:
    import inspect

    if not _api(cz):
        return False
    try:
        return "stream" in inspect.signature(cz.write_zarr).parameters
    except (TypeError, ValueError):
        return False


def _gpu_rule() -> tuple[bool, str]:
    """the one place for a fixed rule by GPU (its model or compute capability) for writes from
    GPU memory: none, every GPU cpp-zarr's gpu_available() accepts (1.9 refuses below 7.0
    itself). Whether ``auto`` writes a result from GPU memory is ``gpu.io.plan_write``'s (the
    write rule of ``gpu.io_rule``, from timings, asked by the callers before the decon); a rule
    here applies to every mode but ``required``'s errors and must not depend on timings"""
    return True, ""


def write_usable() -> tuple[bool, str, bool]:
    """(ok, why, failure) for writing a zarr result from GPU memory here: ok True to write it
    there; else ``failure`` True when the GPU write should run but can't (``required`` raises
    then), False when the rule doesn't take it (the switch, ``_gpu_rule``, no usable GPU)"""
    m = mode()
    if m not in ("auto", "on", "required"):
        return False, f"GPU writes are switched off (PETAKIT5D_GPU_IO={m})", False
    if _write_off:
        return False, _write_off, True
    why = _precheck("writes")
    if why:
        return False, why, True
    import cppzarr

    if not _write_api(cppzarr):
        return False, "this cpp-zarr has no GPU write (cpp-zarr 1.8.4 or newer has)", True
    if not _select():
        return False, "no usable GPU", False
    ok, why = usable() if not _off else (True, "")
    if not ok:
        return False, why, True
    v, nwhy = nvcomp()
    if v is None:
        return False, f"cpp-zarr has no nvCOMP: {nwhy}", True
    ok, why = _gpu_rule()
    if not ok:
        return False, why, False
    return True, "", False


def write_result(result: Any, path: str, block_size: Any, num_threads: int) -> None:
    """write the ``DeviceResult`` as a new native zarr array, as ``io.write_zarr`` writes it
    (cpp-zarr's GPU write on CuPy's current stream)"""
    from petakit5d.io.zarr import _write_zarr_gpu

    cp = _cupy()
    _io.zarr_used()
    # (on cpp-zarr's writer stream, after the result's kernel: never on the decon's stream)
    ws = _io.stream(cp, "cppzarr", "write")
    if result.done is not None:
        ws.wait_event(result.done)
    _write_zarr_gpu(result.array, path, block_size=block_size, num_threads=num_threads, stream=ws)


def write_region(result: Any, path: str, box: Any, *, stream: Any, num_threads: int) -> None:
    """write the ``DeviceResult`` into the box ``(z0, y0, x0, z1, y1, x1)`` of an existing native
    zarr array of its class, as ``io.write_zarr(bbox=, create=False)`` writes it (cpp-zarr's GPU
    write with its GPU work on ``stream``, after ``result.done``; cpp-zarr waits for the whole
    stream before it returns)"""
    from petakit5d.io.zarr import _write_zarr_region_gpu

    _io.zarr_used()
    if result.done is not None:
        stream.wait_event(result.done)
    _write_zarr_region_gpu(result.array, path, box, num_threads=num_threads, stream=stream)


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
    """GPU writes of zarr results are off for the rest of the process"""
    global _write_off
    with _lock:
        _write_off = why
