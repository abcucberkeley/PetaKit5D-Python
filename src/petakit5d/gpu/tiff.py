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

**Switch.** ``PETAKIT5D_GPU_IO``: ``auto`` (default), ``off`` (``0``, ``false``), ``required``
(tests and benchmarks: a tile the rule takes must be read on the GPU, else
``GPUTiffReadError``). ``PETAKIT5D_GPU_IO_MIN_BYTES`` (testing): another size bound, so that the
GPU tests' small files are read on the GPU too. An unknown value of either never stops a call:
it warns once (``GPUTiffSettingWarning``) and the default is used (``auto``, 64 MiB).

**Device and streams.** The read always goes into a CuPy array allocated here on the current
device (``out=``), never cpp-tiff's own allocation, so it follows the port's choice of GPU. The
read at a file's start runs on CuPy's current stream; the read-ahead on a non-blocking stream of
its own (one per device), which runs beside the decon's queued work. Both return when the tile is
complete. A read-ahead tile comes from that stream's part of CuPy's pool: the decon that uses it
hands it back with ``retire`` once its kernels are queued, and the next read-ahead waits on the
GPU (not the host) for them before it reuses the memory.

**Memory.** cpp-tiff keeps buffers of two parts per context outside CuPy's pool (about 0.6 to
3 GB for a 0.9 GB tile) and pinned host memory; ``release`` gives them back (the decon's memory
check, the end of a task, out-of-memory errors, and the end of the outermost decon call that read
on the GPU, ``releases_after``: not between the files of one call).

**Fallbacks** (``auto``): a CuPy out-of-memory error or cpp-tiff's "could not allocate" reads on
the CPU. After any other error the read's ``out`` is kept for the rest of the process, never
handed back to CuPy's pool (cpp-tiff's work may still write into it, as after a timeout: cpp-tiff
keeps such parts too), the buffers are released, and, unless the CPU can't read the file either
(a damaged file, which the caller's CPU read then reports), the GPU read is off for the rest of
the process; after ``_MAX_LOST`` failed reads it is off in any case. ``gpu_available()`` false
prints its reason once and reads on the CPU. A forked child never reads on the GPU, and makes no
CUDA call for this module (the parent's stream and events are left as they are).

**Threads.** One decon per GPU per process: the staged tile and the read-ahead's fence are per
process and per device, not per thread.

Imports nothing heavy: cpp-tiff and CuPy are imported by the calls that need them.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any

from petakit5d.core.forks import renew_in_child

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
]

_ENV = "PETAKIT5D_GPU_IO"
_ENV_MIN = "PETAKIT5D_GPU_IO_MIN_BYTES"
_MIN_BYTES = 64 << 20  # (decon.rl_gpu._CHUNK: below it the upload is one cp.asarray)
_CLASSES = {"uint16": "uint16", "single": "float32", "double": "float64"}
_SAME = "the results are the same"
_MAX_LOST = 4  # failed reads whose out is kept, before the GPU read is off for the process

_lock = threading.Lock()
_available: tuple[bool, str] | None = None  # cpptiff.gpu_available(), once per process
_off = ""  # why the GPU read is off for the rest of the process ('' while it is on)
_printed = False
_streams: dict[int, Any] = {}  # device id -> the read-ahead's stream
_fences: dict[int, Any] = {}  # device id -> event after the last retired tile's kernels
_forked = False
_lost: list[Any] = []  # outs of failed reads: cpp-tiff's work may still write into them
_warned: set[str] = set()
_depth = 0  # nesting of the decon calls that release cpp-tiff's buffers at their end
_reads = 0  # GPU reads of this process


def _in_child() -> None:
    global _forked
    _forked = True


# (only the lock: the parent's CUDA stream and events stay referenced in a child, where
# destroying them would be CUDA calls)
renew_in_child(globals(), _lock=threading.Lock)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_in_child)  # (CUDA doesn't work in a forked child)


class GPUTiffSettingWarning(UserWarning):
    """An unknown value of PETAKIT5D_GPU_IO or PETAKIT5D_GPU_IO_MIN_BYTES: the default is used."""


def _warn_once(key: str, text: str) -> None:
    import warnings

    with _lock:
        if key in _warned:
            return
        _warned.add(key)
    warnings.warn(text, GPUTiffSettingWarning, stacklevel=3)


class GPUTiffReadError(RuntimeError):
    """A tile the rule takes could not be read on the GPU and ``PETAKIT5D_GPU_IO=required``
    (identifier ``petakit5d:gpu:tiffReadRequired``)."""

    identifier = "petakit5d:gpu:tiffReadRequired"


class DeviceTile:
    """A tile in GPU memory, handed down to the decon without the arrays' callers keeping it
    (``take`` hands the array over once). ``shape``, ``dtype``, ``ndim``, ``size`` and
    ``nbytes`` are the array's; ``ahead``: read by the read-ahead (its stream's pool)."""

    _pk5d_device_tile = True
    __slots__ = ("_a", "ahead", "dtype", "nbytes", "path", "shape")

    def __init__(self, a: Any, path: str, ahead: bool):
        import numpy as np

        self._a = a
        self.path = path
        self.ahead = ahead
        self.shape = tuple(int(v) for v in a.shape)
        self.dtype = np.dtype(a.dtype)
        self.nbytes = int(a.nbytes)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        n = 1
        for v in self.shape:
            n *= v
        return n

    @property
    def taken(self) -> bool:
        return self._a is None

    def take(self) -> Any:
        """the CuPy array; the tile no longer holds it"""
        a = self._a
        if a is None:
            raise RuntimeError(f"the GPU tile of {self.path} was already used")
        self._a = None
        return a

    def to_host(self) -> Any:
        """the tile as a NumPy array (the tile no longer holds the GPU array)"""
        return self.take().get()

    def stand_in(self) -> Any:
        """a NumPy array of the tile's shape and class (one element, broadcast) for checks that
        read only those"""
        import numpy as np

        return np.broadcast_to(np.zeros((), dtype=self.dtype), self.shape)

    def drop(self) -> None:
        self._a = None

    def __repr__(self) -> str:
        state = "used" if self._a is None else "on the GPU"
        return f"DeviceTile({self.path!r}, {self.shape}, {self.dtype}, {state})"


def is_tile(x: Any) -> bool:
    return getattr(x, "_pk5d_device_tile", False) is True


def mode() -> str:
    """'auto', 'off' or 'required' from PETAKIT5D_GPU_IO; another value warns once and is
    'auto'"""
    v = os.environ.get(_ENV, "").strip().lower()
    if v in ("", "auto"):
        return "auto"
    if v in ("off", "0", "false"):
        return "off"
    if v == "required":
        return "required"
    _warn_once(
        f"mode={v}",
        f"{_ENV}={v!r} is not 'auto', 'off' (or 0, false) or 'required': 'auto' is used",
    )
    return "auto"


def _min_bytes() -> int:
    v = os.environ.get(_ENV_MIN, "").strip()
    if not v:
        return _MIN_BYTES
    try:
        return max(0, int(v))
    except ValueError:
        _warn_once(f"min={v}", f"{_ENV_MIN}={v!r} is not a number of bytes: {_MIN_BYTES} is used")
        return _MIN_BYTES


def _api(ct: Any) -> bool:
    return all(hasattr(ct, n) for n in ("gpu_available", "gpu_release_buffers", "read_tiff"))


def _precheck() -> str:
    """why the GPU read can't run, from what needs no CUDA ('' if it may)"""
    if mode() == "off":
        return f"GPU tiff reads are switched off ({_ENV}=off)"
    if _forked:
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


_STILL = "may still write into out"  # (cpp-tiff 1.8.2: its wait after an error timed out)


def _is_alloc_error(e: BaseException) -> bool:
    """an allocation error after which cpp-tiff's work is done, so ``out`` may be freed: not when
    cpp-tiff says its work may still write into ``out``, whatever the first error was (the text
    may only keep more, never free more)"""
    s = str(e).lower()
    if _STILL in s:
        return False
    return "out of memory" in s or "could not allocate" in s


def _stream(cp: Any) -> Any:
    dev = cp.cuda.Device().id
    with _lock:
        s = _streams.get(dev)
        if s is None:
            s = _streams[dev] = cp.cuda.Stream(non_blocking=True)
    return s


def _select() -> bool:
    """select the GPU the decon would (the first usable one); False without one"""
    from petakit5d.gpu.device import GPUUnavailableError, select_device

    try:
        select_device()
    except GPUUnavailableError:
        return False
    return True


def _cupy() -> Any:
    from petakit5d.gpu._cupy import import_cupy

    return import_cupy()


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
    global _off, _reads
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
    if m == "required" and len(_lost) >= _MAX_LOST:
        # (each failure keeps a tile: the bound of auto mode, without a read)
        raise _required(
            f"{path} is not read on the GPU: the GPU read is off after {len(_lost)} failed reads "
            "in this process"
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
    stream = _stream(cp) if ahead else cp.cuda.get_current_stream()
    full = (1, *shape) if len(shape) == 2 else shape
    try:
        if ahead:
            with stream:
                out = cp.empty(full, dtype=dtype)
            fence = _fences.pop(cp.cuda.Device().id, None)
            if fence is not None:
                stream.wait_event(fence)
        else:
            out = cp.empty(full, dtype=dtype)
    except cp.cuda.memory.OutOfMemoryError as e:
        if m == "required":
            raise _required(f"no GPU memory for the tile of {path}: {e}") from e
        return None
    from petakit5d.io.imagesize import threads

    n = threads(num_threads)
    try:
        cpptiff.read_tiff(path, out=out, stream=stream, num_threads=n)
    except Exception as e:  # noqa: BLE001 (any GPU-path error: the CPU read)
        alloc = _is_alloc_error(e)
        if not alloc:
            # (cpp-tiff's work may still write into out, as after a timeout: never reused)
            with _lock:
                _lost.append(out)
        del out
        release()
        if m == "required":
            raise _required(f"cpp-tiff's GPU read of {path} failed: {e}") from e
        if not alloc:
            why = f"a GPU read failed ({type(e).__name__}: {' '.join(str(e).split())})"
            # (a file the CPU can't read either is damaged: the GPU path stays on, unless too
            # many reads failed)
            if len(_lost) >= _MAX_LOST or _cpu_reads(path, n):
                with _lock:
                    _off = why
                _say(why)
        return None
    with _lock:
        _reads += 1
    if len(shape) == 2:
        out = out.reshape(shape)
    return DeviceTile(out, path, ahead)


def retire(a: Any) -> None:
    """The decon is done queueing work on the tile ``a`` (its kernels may still run): the next
    read-ahead on this device waits for them on the GPU before it reuses the memory."""
    if a is None:
        return
    cp = sys.modules.get("cupy")
    if cp is None:
        return
    ev = cp.cuda.Event(block=False, disable_timing=True)
    ev.record(cp.cuda.get_current_stream())
    with _lock:
        _fences[cp.cuda.Device().id] = ev


def any_nonzero(a: Any) -> bool:
    """MATLAB's ``any(a, 'all')`` of a GPU array (NaN and subnormals count, -0 doesn't): on the
    bits, as CuPy's kernels flush subnormals to zero"""
    import cupy as cp

    if a.size == 0:
        return False
    if a.dtype.kind == "f":
        bits = a.view(cp.uint32 if a.dtype.itemsize == 4 else cp.uint64)
        mask = (1 << (8 * a.dtype.itemsize - 1)) - 1
        return bool(cp.any((bits & bits.dtype.type(mask)) != 0))
    return bool(cp.any(a != 0))


def releases_after(fn: Any) -> Any:
    """``fn`` (a decon call) gives back cpp-tiff's kept buffers at its end when it, or a call
    inside it, read on the GPU, unless it runs inside another such call (the files of one call
    keep them)"""
    import functools

    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        global _depth
        with _lock:
            _depth += 1
            start = _reads
        try:
            return fn(*args, **kwargs)
        finally:
            with _lock:
                _depth -= 1
                outer, read = _depth == 0, _reads != start
            if outer and read:
                release()

    return call


def release() -> bool:
    """Give back cpp-tiff's kept GPU and pinned memory (when cpp-tiff is loaded and has the GPU
    API); True if it was asked to. Starts nothing (no CUDA without a GPU read before)."""
    ct = sys.modules.get("cpptiff")
    if ct is None or not hasattr(ct, "gpu_release_buffers"):
        return False
    try:
        ct.gpu_release_buffers()
    except Exception:  # noqa: BLE001 (nothing to give back)
        return False
    return True
