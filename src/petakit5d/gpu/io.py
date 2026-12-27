"""What the GPU reads and writes of tiff and zarr files share (``gpu.tiff``, ``gpu.zarr``).

Private: the decon of one file (``decon.rl_file``), its read-ahead (``decon.file``) and their
memory checks use it; nothing else does, and no parameter changes.

**Switch.** ``PETAKIT5D_GPU_IO``:

- ``auto`` (default): tiles read into GPU memory where the rules of ``gpu.tiff`` and
  ``gpu.zarr`` hold; results written from it where those rules hold and ``gpu.io_rule``'s write
  rule expects it to save time (from this process's own timings of its writes, priors before
  them; one printed line per library at its first decision and at each change);
- ``on``: reads as ``auto``, results written from GPU memory wherever the rules hold (no write
  rule; fallbacks instead of ``required``'s errors);
- ``read``: the reads as ``auto``, the results written by the CPU writers (every file the CPU
  path's, byte for byte);
- ``off`` (``0``, ``false``): CPU reads and writes;
- ``required`` (tests and benchmarks): a file or result the rules take must go through the GPU,
  else an error (``GPUTiffReadError``, ``GPUZarrReadError``, ``GPUWriteError``; all
  ``GPUIORequiredError``).

While cpp-zarr reads through GPUDirect Storage (``gpu.io_rule.gds_in_use``), its GPU reads are
timed in every mode but ``required`` (``gpu.io_rule``'s read guard, so also under ``read`` and
``on``): two in a row far slower than a CPU read would be send its reads to the CPU for the
process.

``PETAKIT5D_GPU_IO_MIN_BYTES`` (testing): another size bound for reads and writes, so that the
GPU tests' small files go through the GPU too. An unknown value of either never stops a call: it
warns once (``GPUIOSettingWarning``) and the default is used (``auto``, 64 MiB).

**Device and streams.** Reads always go into a CuPy array allocated on the current (selected)
device (``out=``). No library call runs on the decon's stream (CuPy's current one): each library
has non-blocking streams of its own per device (``stream``): one for the read at a file's start,
which waits for the decon's queued work first and which the decon's stream then waits for (an
event), one for the read-ahead, which runs beside the decon's queued work, and one for the
writes, which wait for the result's kernel (an event). A tile comes from its stream's part of
CuPy's pool: the decon that uses a read-ahead tile hands it back with ``retire`` once its
kernels are queued, and the next read-ahead waits on the GPU for them before it reuses the
memory. So work a library lost (below) never sits in front of the decon's own kernels.

**Results on the GPU.** Inside ``result_sink``, the GPU decon's post-processing hands its uint16
result over as a ``DeviceResult`` (instead of copying it to the host) when ``sink_takes`` says
the caller will write it from GPU memory.

**Memory.** cpp-tiff and cpp-zarr keep buffers outside CuPy's pool between calls (GiB for a
large tile) and pinned host memory; ``release`` gives back both libraries' (the decon's memory
check, the end of a task, out-of-memory errors, and the end of the outermost decon call that read
or wrote on the GPU, ``releases_after``: not between the files of one call). Never in a forked
child.

**Failures** (``classify``). An allocation error (CuPy's, cpp-tiff's and cpp-zarr's "could not
allocate", "out of memory", "Not enough GPU memory") frees the array and is not sticky (writes
free the pool's cached blocks and retry once). After an error whose work may still run (the
library's ``GpuError.work_may_still_run``, a matching text, or, without ``GpuError`` (1.8), any
other error) the array is kept for the rest of the process (the library's work may still write
into it, or read it), and the library is **lost**: its GPU reads and writes are off for the
process at once (in every mode, whatever a CPU read of the file gives), its streams are retired,
and ``release`` no longer calls into it (a buffer free can wait for the whole device). At most
``_MAX_LOST`` arrays are kept; reads and writes stop then. With ``GpuError``, another error type
than ``RuntimeError`` means the GPU path itself is broken: off for the process, with a warning.

**What can't be contained.** After GPU work that truly hangs (nvCOMP on a damaged chunk), any
wait for the whole device still waits for it, without a limit: CuPy's pool flushes
(``free_all_blocks``, also inside CuPy when an allocation fails), the other library's buffer
frees, a task's end (``gpu.memory.release_cached``), the decon's own out-of-memory handling and
cuFFT's plans. The port adds no wait of its own behind lost work, but such a process's GPU is
not usable any more. Not timed by the libraries either (cpp-tiff 1.8.2's notes): CUDA's own
setup at a process's first GPU call, and the freeing of buffers a call outgrows; both can wait
while other work fills the GPU. After a timeout, cpp-tiff 1.8.2 refuses every later GPU call at
once ("still running the work of an earlier call that timed out"): a broken GPU path, never
damaged data; the library stays lost.

Imports nothing heavy: CuPy and the libraries are imported by the calls that need them.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any

from petakit5d.core.forks import renew_in_child

__all__ = [
    "DeviceResult",
    "DeviceTile",
    "GPUIORequiredError",
    "GPUIOSettingWarning",
    "GPUWriteError",
    "any_nonzero",
    "discard_results",
    "is_result",
    "is_tile",
    "mode",
    "plan_write",
    "release",
    "releases_after",
    "result_sink",
    "results_left",
    "retire",
    "write_region",
    "write_result",
    "writes_on",
]

_ENV = "PETAKIT5D_GPU_IO"
_ENV_MIN = "PETAKIT5D_GPU_IO_MIN_BYTES"
_MIN_BYTES = 64 << 20  # (decon.rl_gpu._CHUNK: below it the upload is one cp.asarray)
_MAX_LOST = 4  # failed reads and writes whose arrays are kept, before the GPU I/O is off

_lock = threading.Lock()
_streams: dict[tuple, Any] = {}  # (device id, library, kind) -> its stream
_dead: list[Any] = []  # streams retired after lost work (kept: their work may still run)
_fences: dict[tuple, Any] = {}  # (device id, library) -> event after the last retired tile
_forked = False
_lost: list[Any] = []  # arrays of failed reads and writes: the libraries' work may still use them
_warned: set[str] = set()
_depth = 0  # nesting of the decon calls that release the libraries' buffers at their end
_reads = 0  # GPU reads and writes of this process
_zarr_used = False  # cpp-zarr's GPU path was entered in this process (its buffers to release)
_lost_libs: set[str] = set()  # libraries whose GPU work may still run after a failure
_local = threading.local()  # the result sink and the discard flag of this thread


def _in_child() -> None:
    global _forked
    _forked = True


# (only the lock: the parent's CUDA stream and events stay referenced in a child, where
# destroying them would be CUDA calls)
renew_in_child(globals(), _lock=threading.Lock)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_in_child)  # (CUDA doesn't work in a forked child)


class GPUIOSettingWarning(UserWarning):
    """An unknown value of PETAKIT5D_GPU_IO or PETAKIT5D_GPU_IO_MIN_BYTES: the default is used."""


class GPUIOPathWarning(UserWarning):
    """A library's GPU path fails in a way no data explains: it is off for the process."""


class GPUIORequiredError(RuntimeError):
    """A file or result the rules take could not go through the GPU and
    ``PETAKIT5D_GPU_IO=required``."""

    identifier = "petakit5d:gpu:ioRequired"


class GPUWriteError(GPUIORequiredError):
    """A result the rule takes could not be written from GPU memory and
    ``PETAKIT5D_GPU_IO=required`` (identifier ``petakit5d:gpu:writeRequired``)."""

    identifier = "petakit5d:gpu:writeRequired"


def warn_once(key: str, text: str) -> None:
    import warnings

    with _lock:
        if key in _warned:
            return
        _warned.add(key)
    warnings.warn(text, GPUIOSettingWarning, stacklevel=3)


def mode() -> str:
    """'auto', 'on', 'read', 'off' or 'required' from PETAKIT5D_GPU_IO; another value warns
    once and is 'auto'"""
    v = os.environ.get(_ENV, "").strip().lower()
    if v in ("", "auto"):
        return "auto"
    if v in ("off", "0", "false"):
        return "off"
    if v in ("required", "read", "on"):
        return v
    warn_once(
        f"mode={v}",
        f"{_ENV}={v!r} is not 'auto', 'on', 'read', 'off' (or 0, false) or 'required': 'auto' is "
        "used",
    )
    return "auto"


def writes_on() -> bool:
    """whether results may be written from GPU memory (``auto``, ``on`` and ``required``;
    ``auto`` asks ``plan_write`` for each result)"""
    return mode() in ("auto", "on", "required")


def min_bytes(default: int = _MIN_BYTES) -> int:
    """the size bound of reads and writes: ``default``, or PETAKIT5D_GPU_IO_MIN_BYTES"""
    v = os.environ.get(_ENV_MIN, "").strip()
    if not v:
        return default
    try:
        return max(0, int(v))
    except ValueError:
        warn_once(f"min={v}", f"{_ENV_MIN}={v!r} is not a number of bytes: {default} is used")
        return default


def forked() -> bool:
    return _forked


def lost_count() -> int:
    return len(_lost)


def keep(a: Any) -> None:
    """keep ``a`` (a failed read's out, a failed write's data) for the rest of the process"""
    if a is None:
        return
    with _lock:
        _lost.append(a)


def zarr_used() -> None:
    """cpp-zarr's GPU path is entered (``release`` gives back its buffers from now on)"""
    global _zarr_used
    _zarr_used = True


def counted() -> None:
    """a GPU read or write happened (``releases_after`` releases the buffers then)"""
    global _reads
    with _lock:
        _reads += 1


# the texts after which a library's GPU work may still use the array (cpp-tiff 1.8.2's own; any
# timeout, as cpp-zarr's, whose text has no such marker): matched only to keep more, never to free
# more
_STILL = (
    "may still write into out",
    "may still read the data",
    "did not finish",
    "timed out",
    "timeout",
)


def _still(e: BaseException) -> bool:
    s = str(e).lower()
    return any(t in s for t in _STILL)


def classify(lib: Any, e: BaseException) -> tuple[bool, bool | None, bool]:
    """(keep, damaged, broken) for an error of a GPU read or write of ``lib`` (cpptiff,
    cppzarr): ``keep`` whether its work may still run (the array kept, the library lost);
    ``damaged`` whether the data is at fault rather than the GPU path (None: unknown, the
    caller's CPU read decides); ``broken`` whether the GPU path itself fails (a programming or
    version mismatch). With the libraries' ``GpuError`` (1.9 on): a ``GpuError``'s
    ``work_may_still_run`` decides the keep and the GPU path is at fault; a plain
    ``RuntimeError`` (damaged or unsupported data) goes to the CPU read; another type
    (``TypeError``, ``ValueError``, ...) is a broken GPU path. Without it (1.8): every error but
    an allocation error keeps. The texts may only add keeps."""
    if earlier_timeout(e):
        # (cpp-tiff 1.8.2 fails every call at once while an earlier call's lost work runs: the
        # GPU path, never the data; this call queued nothing, so its array may be freed)
        return False, False, True
    cls = getattr(lib, "GpuError", None)
    if isinstance(cls, type):
        if isinstance(e, cls):
            return bool(getattr(e, "work_may_still_run", False)) or _still(e), False, False
        if isinstance(e, (RuntimeError, MemoryError)):
            return _still(e), None, False
        return _still(e), False, True
    return not is_alloc_error(e), None, False


_EARLIER = "still running the work of an earlier call that timed out"


def earlier_timeout(e: BaseException) -> bool:
    """cpp-tiff 1.8.2's refusal while an earlier call's timed-out work still runs on the GPU"""
    return _EARLIER in str(e).lower()


def cc_usable(cp: Any) -> tuple[bool, str]:
    """(True, '') when the current device's compute capability is 7.0 or more (the libraries'
    GPU paths need it; cpp-tiff 1.8.2's gpu_available doesn't check it), else (False, why)"""
    try:
        cc = int(cp.cuda.Device().compute_capability)
    except Exception:  # noqa: BLE001 (stand-ins, or no answer: the library's own check)
        return True, ""
    if cc < 70:
        return (
            False,
            f"the GPU's compute capability is {cc // 10}.{cc % 10}; GPU I/O needs 7.0 or more",
        )
    return True, ""


def mark_lost(libname: str) -> None:
    """``libname``'s GPU work may still run: ``release`` no longer calls into it (a free can
    wait for the whole device) and its streams are retired"""
    with _lock:
        _lost_libs.add(libname)
        for k in [k for k in _streams if k[1] == libname]:
            _dead.append(_streams.pop(k))


def is_lost(libname: str) -> bool:
    return libname in _lost_libs


_wpath: set[str] = set()


def warn_broken(libname: str, why: str) -> None:
    """a library's GPU path fails in a way no data explains: one warning per library"""
    import warnings

    with _lock:
        if libname in _wpath:
            return
        _wpath.add(libname)
    warnings.warn(
        f"{libname}'s GPU path is off for this process: {why}; files are read and written on "
        "the CPU (the results are the same)",
        GPUIOPathWarning,
        stacklevel=3,
    )


def is_alloc_error(e: BaseException) -> bool:
    """an allocation error after which the library's work is done, so the array may be freed:
    not when the text says the work may still use it or that a wait timed out, whatever the first
    error was"""
    if _still(e):
        return False
    if isinstance(e, MemoryError):
        return True
    s = str(e).lower()
    return "out of memory" in s or "could not allocate" in s or "not enough gpu memory" in s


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

    @property
    def array(self) -> Any:
        """the CuPy array, to look at: the tile keeps it (None once it was taken)"""
        return self._a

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


class DeviceResult:
    """A decon result in GPU memory (C-contiguous, its final class), kept until it is written:
    ``array`` the CuPy array; ``done`` an event recorded on the stream after the kernel that made
    it; ``shape``, ``dtype``, ``ndim``, ``size`` and ``nbytes`` the array's. ``host()`` copies it
    to the host (the result keeps the GPU array); ``drop()`` lets the GPU array go."""

    _pk5d_device_result = True
    __slots__ = ("_a", "_h", "done", "dtype", "nbytes", "shape")

    def __init__(self, a: Any, done: Any = None):
        import numpy as np

        self._a = a
        self._h = None
        self.done = done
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
    def array(self) -> Any:
        if self._a is None:
            raise RuntimeError("the GPU result was already dropped")
        return self._a

    def reshape(self, shape: Any) -> DeviceResult:
        return DeviceResult(self.array.reshape(shape), self.done)

    def host(self) -> Any:
        """the result as a NumPy array (through the decon's pinned buffers), on a new stream of
        its own after the result's kernel (never behind a library's lost work); made once"""
        if self._h is not None:
            return self._h
        from petakit5d.decon import rl_gpu

        a = self.array
        cp = sys.modules.get("cupy")
        if cp is None or not isinstance(a, cp.ndarray):
            self._h = rl_gpu._to_host(a)  # (stand-ins of the tests)
            return self._h
        s = cp.cuda.Stream(non_blocking=True)
        if self.done is not None:
            s.wait_event(self.done)
        with s:
            self._h = rl_gpu._to_host(a)
        return self._h

    def drop(self) -> None:
        self._a = None
        self._h = None
        self.done = None

    def __repr__(self) -> str:
        state = "dropped" if self._a is None else "on the GPU"
        return f"DeviceResult({self.shape}, {self.dtype}, {state})"


def is_result(x: Any) -> bool:
    return getattr(x, "_pk5d_device_result", False) is True


@contextmanager
def result_sink(kind: str, takes: Any = None):
    """The GPU decon of this thread hands its result over as a ``DeviceResult`` (see
    ``sink_takes``) inside this block. ``kind``: 'file' (``rl_decon_file`` writes it), 'batch'
    (a block task's writer gets it); ``takes(shape, dtype, nbytes)``: the caller's own rule (None:
    any)."""
    old = getattr(_local, "sink", None)
    _local.sink = (kind, takes)
    try:
        yield
    finally:
        _local.sink = old


def sink_takes(a: Any) -> bool:
    """whether the open sink of this thread takes the GPU result ``a`` (uint16, 3D, the size
    bound, the caller's rule)"""
    sink = getattr(_local, "sink", None)
    if sink is None or _forked:
        return False
    if str(a.dtype) != "uint16" or len(a.shape) != 3:
        return False
    if int(a.nbytes) < min_bytes():
        return False
    takes = sink[1]
    return takes is None or bool(takes(tuple(int(v) for v in a.shape), a.dtype, int(a.nbytes)))


def device_result(a: Any) -> DeviceResult:
    """``a`` as a ``DeviceResult``, its event recorded on the current stream"""
    import cupy as cp

    ev = cp.cuda.Event(block=False, disable_timing=True)
    ev.record(cp.cuda.get_current_stream())
    return DeviceResult(a, ev)


@contextmanager
def discard_results():
    """the decon calls of this thread inside this block return no host copy of a result they
    wrote from GPU memory (``decon_file`` discards them)"""
    old = getattr(_local, "discard", False)
    _local.discard = True
    try:
        yield
    finally:
        _local.discard = old


def results_discarded() -> bool:
    return bool(getattr(_local, "discard", False))


def stream(cp: Any, lib: str = "cpptiff", kind: str = "ahead") -> Any:
    """the non-blocking stream of ``lib`` (cpptiff, cppzarr) for ``kind`` (ahead: the
    read-ahead; read: the read at a file's start; write) on the current device"""
    key = (cp.cuda.Device().id, lib, kind)
    with _lock:
        st = _streams.get(key)
        if st is None:
            st = _streams[key] = cp.cuda.Stream(non_blocking=True)
    return st


def take_fence(cp: Any, lib: str = "cpptiff") -> Any:
    """the event after the last retired tile's kernels on the current device (None if none),
    for ``lib``'s next read-ahead"""
    with _lock:
        return _fences.pop((cp.cuda.Device().id, lib), None)


def after_current(cp: Any, st: Any) -> None:
    """``st`` waits for the work queued on the current stream so far (an event)"""
    ev = cp.cuda.Event(block=False, disable_timing=True)
    ev.record(cp.cuda.get_current_stream())
    st.wait_event(ev)


def current_after(cp: Any, st: Any) -> None:
    """the current stream waits for the work queued on ``st`` so far (an event)"""
    ev = cp.cuda.Event(block=False, disable_timing=True)
    ev.record(st)
    cp.cuda.get_current_stream().wait_event(ev)


def select() -> bool:
    """select the GPU the decon would (the first usable one); False without one"""
    from petakit5d.gpu.device import GPUUnavailableError, select_device

    try:
        select_device()
    except GPUUnavailableError:
        return False
    return True


def cupy() -> Any:
    from petakit5d.gpu._cupy import import_cupy

    return import_cupy()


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
    dev = cp.cuda.Device().id
    with _lock:
        for lib in ("cpptiff", "cppzarr"):
            _fences[(dev, lib)] = ev


# The all-zero check of a tile in GPU memory (``any_nonzero``): a kernel over a grid of blocks,
# each thread looking at the elements' bits (viewed as unsigned integers of their size, the sign
# bit masked for floating-point classes) along a grid-stride loop and setting a 4-byte flag. An
# element counts when its masked bits are not 0 and not above those of Inf (a NaN's are, since
# 2026-12-17: MATLAB's ``any`` ignores NaN). A complex element is a pair of parts (``P`` 2): it
# counts when a part is nonzero and neither part is NaN, as MATLAB's. It was a
# cp.ReductionKernel to one value, which CuPy runs in a single block: 0.45 s for the demo tile
# (500 x 1800 x 512 uint16) on an A100, against 1.5 ms over a grid (2026-12-09).
# Compiled by gpu.kernels as the decon's kernels are (no CuPy-generated kernel). Contiguous
# arrays (C or F order) go through ``pk5d_any_bits`` as one run of elements; other views through
# ``pk5d_any_bits3``, by their strides (up to 3 axes a launch; more axes loop on the host), so no
# view is copied.
_ANY_SOURCE = r"""
template <typename U, int P>
__device__ __forceinline__ bool pk5d_any_counts(const U* e, U m, U lim) {
    U a = e[0] & m;
    if (P == 1) return a != 0 && a <= lim;
    U b = e[1] & m;
    return (a != 0 || b != 0) && a <= lim && b <= lim;
}

template <typename U, int P>
__global__ void pk5d_any_bits(const U* x, long long n, U m, U lim, int* flag) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (pk5d_any_counts<U, P>(x + P * i, m, lim)) {
            *flag = 1;
            return;
        }
    }
}

template <typename U, int P>
__global__ void pk5d_any_bits3(const U* x, long long n1, long long n2, long long n,
                               long long s0, long long s1, long long s2, U m, U lim, int* flag) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        long long i2 = i % n2;
        long long t = i / n2;
        long long i1 = t % n1;
        long long i0 = t / n1;
        if (pk5d_any_counts<U, P>(x + P * (i0 * s0 + i1 * s1 + i2 * s2), m, lim)) {
            *flag = 1;
            return;
        }
    }
}
"""
_ANY_TYPES = {1: "unsigned char", 2: "unsigned short", 4: "unsigned int", 8: "unsigned long long"}
_ANY_NAMES = tuple(
    f"{k}<{t}, {p}>"
    for k in ("pk5d_any_bits", "pk5d_any_bits3")
    for t in _ANY_TYPES.values()
    for p in (1, 2)
)
_ANY_THREADS = 256
_ANY_MAX_BLOCKS = 8192  # (2 M threads: every SM of the largest GPUs busy; grid-stride beyond)
_ANY_HEAD = 1 << 16  # the first elements, checked first (a usual tile answers at once)
_ANY_INF = {2: 0x7C00, 4: 0x7F800000, 8: 0x7FF0000000000000}  # (Inf's bits, by part size)
_any_modules: dict[int, Any] = {}


def _any_grid(n: int) -> int:
    """the blocks of a check of ``n`` elements (``_ANY_THREADS`` threads each)"""
    return int(max(1, min(-(-int(n) // _ANY_THREADS), _ANY_MAX_BLOCKS)))


def _any_part(dtype: Any) -> tuple[int, bool]:
    """(the bytes of one part of an element, floating point): a complex class has two parts"""
    k = int(dtype.itemsize)
    return (k // 2, True) if dtype.kind == "c" else (k, dtype.kind == "f")


def _any_mask(dtype: Any) -> int:
    """the bits that make a part of an element of ``dtype`` nonzero: all of them, but a
    floating-point class's sign bit (-0 is zero; NaN, Inf and subnormals are not)"""
    k, fp = _any_part(dtype)
    full = (1 << (8 * k)) - 1
    return full >> 1 if fp else full


def _any_lim(dtype: Any) -> int:
    """the largest masked part that counts: Inf's bits for a floating-point class (above them,
    NaN, which MATLAB's ``any`` ignores), all bits for the others"""
    k, fp = _any_part(dtype)
    return _ANY_INF[k] if fp else _any_mask(dtype)


def _any_module() -> Any:
    from petakit5d.gpu import kernels

    cp = cupy()
    dev = cp.cuda.Device().id
    with _lock:
        m = _any_modules.get(dev)
    if m is None:
        m = kernels.load_source(_ANY_SOURCE, name="any_bits.cu", name_expressions=_ANY_NAMES)
        with _lock:
            _any_modules[dev] = m
    return m


def _any_bits(a: Any) -> bool:
    """the check on the GPU (see ``_ANY_SOURCE``): the first ``_ANY_HEAD`` elements of a
    contiguous array first, then all of them; CuPy's out-of-memory error raised to the caller"""
    import numpy as np

    cp = cupy()
    k, _ = _any_part(a.dtype)
    if k not in _ANY_TYPES:
        raise TypeError(f"no all-zero check for GPU arrays of class {a.dtype}")
    pairs = 2 if a.dtype.kind == "c" else 1
    ut = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[k]
    mask, lim = ut(_any_mask(a.dtype)), ut(_any_lim(a.dtype))
    m = _any_module()
    flag = cp.zeros(1, dtype=cp.int32)
    n = int(a.size)
    if a.flags.c_contiguous or a.flags.f_contiguous:
        fn = m[f"pk5d_any_bits<{_ANY_TYPES[k]}, {pairs}>"]
        head = min(n, _ANY_HEAD)
        if head < n:
            fn(_any_grid(head), _ANY_THREADS, (a, np.int64(head), mask, lim, flag))
            if int(flag[0]):
                return True
        fn(_any_grid(n), _ANY_THREADS, (a, np.int64(n), mask, lim, flag))
        return bool(int(flag[0]))
    fn = m[f"pk5d_any_bits3<{_ANY_TYPES[k]}, {pairs}>"]
    k = int(a.dtype.itemsize)  # (strides in whole elements; a complex element is 2 parts)
    if any(s % k for s in a.strides):
        # (strides that aren't whole elements: a view this check can't walk; a copy)
        return _any_bits(cp.ascontiguousarray(a))
    for sub in _any_views3(a):
        shape = (1,) * (3 - sub.ndim) + tuple(int(v) for v in sub.shape)
        st = (0,) * (3 - sub.ndim) + tuple(int(s) // k for s in sub.strides)
        nn = shape[0] * shape[1] * shape[2]
        args = (sub, np.int64(shape[1]), np.int64(shape[2]), np.int64(nn))
        fn(_any_grid(nn), _ANY_THREADS, (*args, *(np.int64(s) for s in st), mask, lim, flag))
        if int(flag[0]):
            return True
    return False


def _any_views3(a: Any) -> Any:
    """views of ``a`` with at most 3 axes that together hold its elements (its leading axes
    looped over)"""
    if a.ndim <= 3:
        yield a
        return
    for i in range(a.shape[0]):
        yield from _any_views3(a[i])


def _any_host_bits(h: Any) -> bool:
    """MATLAB's ``any(h, 'all')`` of a host piece: nonzero and not NaN (a complex element with a
    NaN part is NaN)"""
    import numpy as np

    if h.dtype.kind in "fc":
        with np.errstate(invalid="ignore"):  # (NumPy warns on complex NaN compared)
            return bool(np.logical_and(h != 0, h == h).any())
    return bool(np.any(h != 0))


def _any_host(a: Any) -> bool:
    """any_nonzero by pieces copied to the host (no GPU memory but the copies' own): slabs of
    the first axis of about 16 M elements, so a view is never copied whole"""
    if a.ndim == 0:
        return _any_host_bits(a.get())
    if a.ndim == 1:
        step = 1 << 24
        return any(_any_host_bits(a[k : k + step].get()) for k in range(0, a.shape[0], step))
    per = max(1, int(a.size) // max(1, int(a.shape[0])))
    if per > (1 << 24):
        return any(_any_host(a[i]) for i in range(a.shape[0]))
    step = max(1, (1 << 24) // per)
    return any(_any_host_bits(a[k : k + step].get()) for k in range(0, a.shape[0], step))


def any_nonzero(a: Any) -> bool:
    """MATLAB's ``any(a, 'all')`` of a GPU array (subnormals and Inf count; -0 and NaN, which
    MATLAB's ``any`` ignores, don't; a complex element with a NaN part is NaN): on the bits
    (CuPy's kernels flush subnormals to zero), by a kernel over a grid of blocks with no
    full-size temporary (a 4-byte flag). Out of GPU memory, the libraries' buffers and the
    pool's cached blocks are given back and it is tried once more, then it is done by pieces on
    the host: never a failed task."""
    import cupy as cp

    if a.size == 0:
        return False
    for attempt in (0, 1):
        try:
            return _any_bits(a)
        except cp.cuda.memory.OutOfMemoryError:
            if attempt == 0:
                release()
                _free_pool()
    return _any_host(a)


def axis_max(a: Any, axis: int) -> Any:
    """``tools.mip.axis_max`` of a uint16 GPU array (the axis kept with size 1), on the host"""
    import cupy as cp

    return cp.max(a, axis=axis, keepdims=True).get()


def releases_after(fn: Any) -> Any:
    """``fn`` (a decon call) gives back the libraries' kept buffers at its end when it, or a call
    inside it, read or wrote on the GPU, unless it runs inside another such call (the files of one
    call keep them)"""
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
                release(call_end=True)
            elif outer and not _forked:
                # (no GPU read or write: nothing to give back, but the write rule counts the call)
                from petakit5d.gpu import io_rule

                io_rule.call_ended()

    return call


def release(call_end: bool = False) -> bool:
    """Give back the GPU and pinned memory cpp-tiff and cpp-zarr keep for GPU reads and writes
    (cpp-tiff's when it is loaded and has the call, cpp-zarr's when its GPU path was entered in
    this process; never in a forked child); True if one was asked to. Starts nothing (no CUDA
    without a GPU read or write before). ``call_end``: the release at an outermost decon call's
    end, the one the write rule times and counts (``gpu.io_rule``)."""
    if _forked:
        return False
    from petakit5d.gpu import io_rule

    asked = False
    for name in ("cpptiff", "cppzarr"):
        if (name == "cppzarr" and not _zarr_used) or name in _lost_libs:
            continue
        lib = sys.modules.get(name)
        if lib is None or not hasattr(lib, "gpu_release_buffers"):
            continue
        t0 = time.perf_counter()
        try:
            lib.gpu_release_buffers()
        except Exception:  # noqa: BLE001 (nothing to give back)
            continue
        # (the write rule: the next GPU write pays the library's set-up again; the release's
        # time is part of the one-time cost of a call that wrote from GPU memory)
        io_rule.released(name, time.perf_counter() - t0, call_end)
        asked = True
    return asked


_wprinted = False


def _say_write(text: str) -> None:
    global _wprinted
    with _lock:
        if _wprinted:
            return
        _wprinted = True
    print(f"Results are written from host memory ({text}); the results are the same.", flush=True)


def _remove(path: str) -> None:
    from petakit5d.jobs.publish import remove_path

    if os.path.lexists(path):
        remove_path(path)


def _free_pool() -> None:
    cp = sys.modules.get("cupy")
    if cp is None:
        return
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:  # noqa: BLE001
        pass


def write_result(
    result: DeviceResult, path: str, zarr: bool, block_size: Any, threads: int
) -> bool:
    """Write ``result`` (a ``DeviceResult``) from GPU memory to ``path`` (a new zarr array as
    ``io.write_zarr`` makes it, or an LZW tiff); True when it was written there. False: nothing
    is left at ``path`` and the caller writes a host copy with the CPU writer (the same voxels).

    An allocation error gives back both libraries' buffers and the pool's cached blocks and tries
    once more (then the CPU writer, not sticky). After another error the result's array is kept
    for the rest of the process (the library's work may still read it), the buffers are
    released and GPU writes of the format are off for the process. ``required`` raises
    ``GPUWriteError`` instead of returning False."""
    from petakit5d.gpu import tiff as gpu_tiff
    from petakit5d.gpu import zarr as gpu_zarr

    def call() -> None:
        if zarr:
            gpu_zarr.write_result(result, path, block_size, threads)
        else:
            gpu_tiff.write_result(result, path, threads)

    lib = "cppzarr" if zarr else "cpptiff"
    return _gpu_write(result, call, path, gpu_zarr if zarr else gpu_tiff, lib)


def write_region(
    result: DeviceResult,
    path: str,
    box: Any,
    threads: int,
    stream: Any,
    timed: bool = True,
    sparse: bool = False,
) -> bool:
    """Write ``result`` from GPU memory into the box of the existing zarr array ``path``
    (``gpu.zarr.write_region``, its GPU work on ``stream``); True when it was written there.
    False: the caller writes a host copy with the CPU writer (the same region, all of it). The
    errors as ``write_result``'s. ``timed`` False: not timed for ``auto``'s write rule (a block
    task's batches on a GPU with a measured rate). ``sparse``: all-zero chunks left out."""
    from petakit5d.gpu import zarr as gpu_zarr

    kw = {"sparse": True} if sparse else {}

    def call() -> None:
        gpu_zarr.write_region(result, path, box, stream=stream, num_threads=threads, **kw)

    return _gpu_write(result, call, None, gpu_zarr, "cppzarr", timed)


# ---------------------------------------------------------------------------------------------
# the write rule of ``auto`` and the read guard (``gpu.io_rule``): what the decon calls ask and
# tell it
# ---------------------------------------------------------------------------------------------


@contextmanager
def results_left(n: int):
    """the decon calls of this thread inside this block have ``n`` results left to write, the
    next one included (``decon_file``: the files from this one on; a direct ``rl_decon_file``
    call: 1)"""
    old = getattr(_local, "left", None)
    _local.left = max(1, int(n))
    try:
        yield
    finally:
        _local.left = old


def left() -> int:
    return int(getattr(_local, "left", None) or 1)


def _cc() -> int | None:
    """the current device's compute capability (major * 10 + minor), None without CuPy's
    answer"""
    cp = sys.modules.get("cupy")
    if cp is None:
        return None
    try:
        return int(cp.cuda.Device().compute_capability)
    except Exception:  # noqa: BLE001 (stand-ins, or no answer)
        return None


_said_det = False


def beside_by_prior(libname: str, batches: int) -> bool:
    """whether ``auto`` writes the batches of a block task of ``batches`` batches of ``libname``
    from GPU memory untimed: ``gpu.io_rule.BLOCK_BY_PRIOR``, cpp-zarr, ``BLOCK_MIN_BATCHES`` or
    more batches, and this GPU's compute capability in ``BLOCK_BY_PRIOR_CC``"""
    from petakit5d.gpu import io_rule

    return (
        io_rule.BLOCK_BY_PRIOR
        and libname == "cppzarr"
        and int(batches) >= io_rule.BLOCK_MIN_BATCHES
        and _cc() in io_rule.BLOCK_BY_PRIOR_CC
    )


def plan_write(
    libname: str,
    nbytes: int,
    threads: int,
    n_left: int | None = None,
    beside: bool = False,
    batches: int = 0,
) -> bool:
    """whether the next result (``nbytes``, written with ``threads`` threads; ``n_left``
    results left, this one included, default ``left()``) of ``libname`` (cppzarr, cpptiff) is
    written from GPU memory: ``on`` and ``required`` always (where the rules hold), ``read``
    and ``off`` never, ``auto`` by ``gpu.io_rule``'s write rule, with one printed line at its
    first decision and at each change. ``beside``: a batch of a block task of ``batches``
    batches, whose write runs beside the next batch's decon: from GPU memory where
    ``beside_by_prior``, else the rule"""
    global _said_det
    from petakit5d.gpu import io_rule

    m = mode()
    if m in ("on", "required"):
        return True
    if m != "auto":
        return False
    what = io_rule.NAMES[libname]
    if libname == "cppzarr" and not io_rule.zarr_by_rule():
        # (U2: zarr results by the CPU writer in auto, so their bytes never depend on timings)
        with _lock:
            said, _said_det = _said_det, True
        if not said:
            print(
                f"GPU I/O: {what} are written by the CPU writer (auto keeps their bytes the "
                f"same from run to run); {_ENV}=on writes them from GPU memory.",
                flush=True,
            )
        return False
    r = io_rule.rule(libname)
    if beside and beside_by_prior(libname, batches):
        if r.changed(True):
            cc = _cc() or 0
            print(
                f"GPU I/O: {what} are written from GPU memory (a block task of {batches} batches "
                f"on a GPU of compute capability {cc // 10}.{cc % 10}, where block tasks were "
                f"timed: its writes run beside the next batch's decon); {_ENV}=on, read or off "
                "overrides.",
                flush=True,
            )
        return True
    p = r.plan(nbytes, threads, left() if n_left is None else n_left, _cc())
    if r.changed(p.gpu):
        where = "from GPU memory" if p.gpu else "by the CPU writer"
        print(
            f"GPU I/O: {what} are written {where} ({p.why}); {_ENV}=on, read or off overrides.",
            flush=True,
        )
    return p.gpu


def note_cpu_write(libname: str, data: Any, seconds: float, threads: int) -> None:
    """the CPU writer wrote the host array ``data`` (a result of ``libname``'s kind) in
    ``seconds`` with ``threads`` threads: a timing for ``auto``'s write rule (uint16 volumes of
    the size bound or more; not in a forked child)"""
    if _forked or mode() != "auto":
        return
    if str(getattr(data, "dtype", "")) != "uint16" or getattr(data, "ndim", 0) != 3:
        return
    nb = int(data.nbytes)
    if nb < min_bytes():
        return
    from petakit5d.gpu import io_rule

    io_rule.rule(libname).note_cpu(nb, seconds, threads)


def read_timed(mod: Any, libname: str, nbytes: int, seconds: float, threads: int) -> None:
    """a GPU read of ``libname`` (``mod``: gpu.tiff or gpu.zarr) of ``nbytes`` took
    ``seconds`` with ``threads`` host threads: the read guard's timing; when it trips, the
    library's GPU reads are off for the process (one printed line). Only cpp-zarr's reads while
    GPUDirect Storage is in use (``gpu.io_rule.gds_in_use``: the guard's purpose; slow storage
    slows a CPU read as much); not under ``required``."""
    if mode() == "required" or libname != "cppzarr":
        return
    from petakit5d.gpu import io_rule

    if not io_rule.gds_in_use():
        return

    why = io_rule.guard(libname).note_gpu(nbytes, seconds, threads)
    if why and not mod._off:
        mod.read_off(why)
        mod._say(why)


# GPU memory a write from GPU memory takes beyond its data, per library: min(a * nbytes + b,
# cap). Measured (2026-12-09): the device memory a
# library keeps after one write of a uint16 result from a fresh process (its buffers, sized to
# the write's parts, and its resident code), five sizes from 32 MiB to 1.76 GiB, A100, B200 and
# Titan V. cpp-zarr kept 8.5-14.3 times the result up to 256 MiB, then levelled off at 3.3-5.1 GiB
# (its parts have a size limit); cpp-tiff 2-6 MiB at every size (LZW strips go to the host a
# part at a time). The constants bound every measurement from 64 MiB up, with a margin.
WRITE_NEED = {"cppzarr": (14.0, 512 << 20, 6 << 30), "cpptiff": (0.25, 256 << 20, 2 << 30)}


def write_need(libname: str, nbytes: int) -> int:
    a, b, cap = WRITE_NEED[libname]
    return int(min(a * nbytes + b, cap))


def _write_fits(libname: str, nbytes: int) -> bool:
    """whether the device has the write's memory free, counting what CuPy's pool can give back
    (then given back first)"""
    cp = sys.modules.get("cupy")
    if cp is None or not hasattr(cp, "get_default_memory_pool"):
        return True  # (stand-ins)
    need = write_need(libname, nbytes)
    try:
        free, _ = cp.cuda.runtime.memGetInfo()
    except Exception:  # noqa: BLE001 (no device: the write itself reports it)
        return True
    if free >= need:
        return True
    pool = cp.get_default_memory_pool()
    if free + int(pool.free_bytes()) < need:
        return False
    _free_pool()
    free, _ = cp.cuda.runtime.memGetInfo()
    return free >= need


_NOT_READY = 600  # cudaErrorNotReady: the event's work still runs


def _wait_done(ev: Any) -> None:
    """the host waits for a result's kernel (the event ``ev``) before the write rule times its
    write: by polling with short sleeps, so the waiting thread neither spins a CPU nor holds one
    in a driver call. A CUDA error (a failed kernel, a GPU fault) is raised, as a blocking wait
    raises it"""
    cp = sys.modules.get("cupy")
    ptr = getattr(ev, "ptr", None)
    while not ev.done:
        # (CuPy's Event.done is ``eventQuery(ptr) == 0``, and eventQuery returns an error's status
        # without raising, so ``done`` stays False after an error: ``synchronize`` raises it)
        if cp is not None and ptr is not None:
            if cp.cuda.runtime.eventQuery(ptr) not in (0, _NOT_READY):
                ev.synchronize()
                return
        time.sleep(0.0005)


def _gpu_write(
    result: DeviceResult,
    call: Any,
    path: str | None,
    mod: Any,
    libname: str,
    timed: bool = True,
) -> bool:
    """``call()`` (a GPU write of ``result``) with the fallbacks of ``write_result``; ``path``:
    the file or folder to remove after a failure (None for a region of an existing array);
    ``timed``: timed for ``auto``'s write rule (under ``auto`` only)"""
    m = mode()
    where = path if path is not None else "a region"
    pre = ""
    if mod._write_off:
        pre = mod._write_off
    elif lost_count() >= _MAX_LOST:
        pre = f"GPU writes are off after {lost_count()} failed reads and writes in this process"
    elif not _write_fits(libname, result.nbytes):
        pre = (
            f"not enough GPU memory for the write ({write_need(libname, result.nbytes) / 2**30:.2f}"
            " GiB with its buffers)"
        )
    if pre:
        if m == "required":
            raise GPUWriteError(f"{where} is not written from GPU memory: {pre} ({_ENV}=required)")
        _say_write(pre)
        return False
    timed = timed and m == "auto"
    if timed and result.done is not None and hasattr(result.done, "done"):
        # (the write rule times the write alone: the result's kernel is done first; the write
        # would wait for it anyway)
        _wait_done(result.done)
    for attempt in (0, 1):
        try:
            t0 = time.perf_counter()
            call()
            if timed:
                from petakit5d.gpu import io_rule

                io_rule.rule(libname).note_gpu(result.nbytes, time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001 (any GPU-path error: the CPU writer)
            lib = sys.modules.get(libname)
            kept, _, broken = classify(lib, e)
            alloc = is_alloc_error(e) and not kept and not broken
            if path is not None:
                _remove(path)
            why = f"a GPU write failed ({type(e).__name__}: {' '.join(str(e).split())})"
            if kept:
                # (its work may still run: the array kept, the library's GPU reads and writes off
                # at once, its buffers no longer released)
                keep(result.array)
                mark_lost(libname)
                mod.lost(why)
            elif broken:
                mod.lost(why)
                warn_broken(libname, why)
                if earlier_timeout(e):
                    mark_lost(libname)
            else:
                release()
            if alloc and attempt == 0:
                _free_pool()
                continue
            if m == "required":
                raise GPUWriteError(
                    f"the GPU write of {where} failed: {e} ({_ENV}=required)"
                ) from e
            if not alloc:
                mod.write_failed(why)
            _say_write(why)
            return False
        counted()
        return True
    return False  # (not reached)


def block_mips(a: Any, box: Any, mip_batch_size: Any, stream: Any = None) -> list[Any]:
    """``tools.mip.block_mips`` of a uint16 volume in GPU memory (the max over each part of the
    block within one MIP batch along each axis), taken on ``stream``; host arrays"""
    import cupy as cp

    b = [int(v) for v in box]
    bs = [int(v) for v in mip_batch_size]
    out = []
    with stream if stream is not None else cp.cuda.get_current_stream():
        for p in range(3):
            b0, b1, k = b[p], b[p + 3], bs[p]
            starts = [s - b0 for s in [b0, *range((b0 // k) * k + k, b1, k)]]
            ends = [*starts[1:], b1 - b0]
            parts = []
            for s0, s1 in zip(starts, ends, strict=True):
                sl = [slice(None)] * 3
                sl[p] = slice(s0, s1)
                parts.append(cp.max(a[tuple(sl)], axis=p, keepdims=True))
            out.append(cp.concatenate(parts, axis=p))
        return [m.get() for m in out]


def read_stream(cp: Any, lib: str, ahead: bool, shape: Any, dtype: Any) -> tuple[Any, Any]:
    """(stream, out) of a read of ``lib`` into GPU memory: the read-ahead's stream, waiting for
    the last retired tile's kernels (the fence), or the read stream, waiting for the decon's
    queued work; ``out`` from that stream's part of CuPy's pool (CuPy's out-of-memory error
    raised to the caller)"""
    st = stream(cp, lib, "ahead" if ahead else "read")
    if not ahead:
        after_current(cp, st)
    return st, stream_empty(cp, st, lib if ahead else None, shape, dtype)


def stream_empty(cp: Any, st: Any, fenced: str | None, shape: Any, dtype: Any) -> Any:
    """an array from the stream ``st``'s part of CuPy's pool. ``fenced``: the library whose
    read-ahead ``st`` is (None: not a read-ahead's), for which ``st`` waits for the last retired
    tile's kernels before its next work. For every array of a read-ahead, not only its first: the
    decon may retire a tile while the read runs, and the next array is that tile's memory, which
    its kernels may still read. The fence is taken after the allocation, as a tile is retired
    before its memory is given back."""
    with st:
        out = cp.empty(shape, dtype=dtype)
    if fenced is not None:
        fence = take_fence(cp, fenced)
        if fence is not None:
            st.wait_event(fence)
    return out


def read_done(cp: Any, st: Any, ahead: bool) -> None:
    """after a read at a file's start: the decon's stream waits for it (an event)"""
    if not ahead:
        current_after(cp, st)


def read_failed(mod: Any, libname: str, e: BaseException, out: Any, cpu_reads: Any) -> None:
    """after a failed GPU read of ``libname`` (``mod``: gpu.tiff or gpu.zarr) into ``out``: the
    rules of ``classify``; raises ``mod``'s required error in ``required``. ``cpu_reads()``:
    whether the CPU reads the file (asked only when the error doesn't say who is at fault)"""
    m = mode()
    kept, damaged, broken = classify(sys.modules.get(libname), e)
    alloc = is_alloc_error(e) and not kept and not broken
    why = f"a GPU read failed ({type(e).__name__}: {' '.join(str(e).split())})"
    if kept:
        # (its work may still write into out: never reused; the library is lost, whatever the
        # CPU read of the file would give, and nothing waits behind its work)
        keep(out)
        mark_lost(libname)
        mod.lost(why)
        mod._say(why)
    elif broken:
        mod.lost(why)
        warn_broken(libname, why)
        if earlier_timeout(e):
            mark_lost(libname)  # (lost work still runs: no buffer frees behind it)
        else:
            release()
    else:
        release()
    if m == "required":
        raise mod._required(f"{libname}'s GPU read failed: {e}") from e
    if kept or broken or alloc:
        return
    # (a file the CPU can't read either is damaged: the GPU read stays on, unless too many reads
    # failed)
    if damaged is None:
        damaged = not cpu_reads()
    if lost_count() >= _MAX_LOST or not damaged:
        mod.read_off(why)
        mod._say(why)
