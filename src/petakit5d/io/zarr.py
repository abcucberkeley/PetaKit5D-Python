"""Zarr reading, writing and creation through cpp-zarr (ports readzarr, writezarr,
createzarr and writeZarrBlock).

The port's arrays are native: Zarr v2, shape ``[nz, ny, nx]``, ``"order": "C"``, chunks
``(cz, cy, cx)``, chunk files named by ``(z, y, x)`` chunk index, blosc zstd level 1, ``.``
separator; an image is stored as ``[1, ny, nx]``. Data is ``(z, y, x)`` C order and goes to and
from cpp-zarr without a copy. Boxes are ``(z0, y0, x0, z1, y1, x1)``, 0-based, end-exclusive.

Arrays in MATLAB's layout (shape ``[ny, nx, nz]``: ``"order": "F"`` in Zarr v2, as MATLAB's
writezarr writes them, also with shardSize; in Zarr v3, as cpp-zarr writes order F there or
MATLAB's convertZarrToV3 converts such an array, a ``transpose`` codec reversing the axes, at the
top of the codecs or inside ``sharding_indexed``) are still read: they come back as
``(z, y, x)`` through one threaded transpose of each z plane, done in place in the buffer
cpp-zarr reads into (one volume in memory). A v3 array of another axis order is refused
(``imagesize.ZarrLayoutError``). ``axes`` overrides the detection. Region writes into such
arrays are refused (they would mix the layouts).

As in MATLAB, a new array is created first (``create_zarr``: the ``.zarray`` text, written to
a temporary name and renamed, as the mex does) and the data is then written into it as a
region. Around cpp-zarr (decision 0004):

- region writes into an array of another type convert as MATLAB's mex does
  (``core.dtypes.cast``: rounding half away from zero, saturating, NaN to 0) before cpp-zarr
  sees the data;
- ``sparse_data`` is passed on as cpp-zarr's ``sparse`` (cpp-zarr 1.8 and newer take it; the
  required 1.8.4 does): by default, as MATLAB's ``writezarr``, all-zero chunks are written
  too. With cpp-zarr 1.7.3, which had no ``sparse`` option, they were left out;
- ``uuid=False`` is passed on as cpp-zarr's ``uuid`` (chunks written in place); by default
  each chunk is written to a temporary name and renamed.

Sharded arrays (``shard_size``, stitching's ``shardSize``) are written as standard Zarr v3 with
the ``sharding_indexed`` codec (the user's decision), not as MATLAB's v2 ``.zarray`` with that
codec; MATLAB's v2-sharded files are still read through cpp-zarr.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import threading
import uuid as _uuid
import warnings
from collections.abc import Callable, Sequence
from functools import cache

import numpy as np

from petakit5d.core.axes import from_yxz
from petakit5d.core.forks import renew_in_child
from petakit5d.io.imagesize import image_to_matlab, path_str, threads, zarr_layout, zarr_meta
from petakit5d.params import Param, register

__all__ = [
    "create_zarr",
    "read_zarr",
    "write_zarr",
    "write_zarr_block",
    "zarr_json_text",
    "zarray_text",
]

# createzarr's types: MATLAB class -> .zarray dtype
_ZARR_DTYPES = {"double": "<f8", "single": "<f4", "uint16": "<u2", "uint8": "|u1"}
_BLOSC = ("lz4", "blosclz", "lz4hc", "zlib", "zstd")
# MATLAB's defaults dataSize and blockSize [500, 500, 500] ([y x z]) in (z, y, x)
_SIZE = tuple(from_yxz((500, 500, 500)))
_BLOCK = tuple(from_yxz((500, 500, 500)))
# a read without out= allocates its output with np.empty and reads into it, rather than letting
# cpp-zarr allocate: as fast where both get huge pages (IO3's probe, 1 to 24 threads), and
# NumPy's memory keeps huge pages on nodes short of 2 MB blocks, where cpp-zarr's calloc falls
# back to 4 KB pages (reads 6-14% slower and frees of 0.08-0.32 s, the cpp-zarr session's study)
_ALLOC_EMPTY = True


class ZarrDecodeStateWarning(UserWarning):
    """A zarr array was read, to its end, while another thread's cpp-zarr read was failing: it may
    be wrong. ``identifier`` is the port's own."""

    identifier = "petakit5d:io:zarrDecodeState"


class ZarrDecodeStateError(RuntimeError):
    """After a decode error, a zarr read inside another read of the same thread (a signal handler, a
    finalizer) that can't wait until it is right again (``identifier`` as
    ``ZarrDecodeStateWarning``'s)."""

    identifier = "petakit5d:io:zarrDecodeState"


# cpp-zarr 1.7.0 to 1.9.0: a blosc chunk with a damaged header, or in blosc2's own format, leaves
# the decoder that met it damaged. The decoders are kept in a pool of the process, so later reads
# of any blosc array, by any thread, can be wrong without an error, until cppzarr.release_buffers()
# is called while no read runs (a running read gives its decoders back at its end). Mended in
# 1.10.0. Only reads into host memory use that pool: a write decodes the chunks it covers in part,
# and a GPU read those the CPU decodes, each with a new decoder that is freed after it, so writes
# and GPU reads neither leave the damage nor meet it. After such an error (parity row J8):
# - the state is mended as soon as none of the package's reads runs, and no read starts before
#   that: one that would waits for the running ones;
# - a read that ran at the moment of the error is done again, with no other read beside it;
# - a read that ended while the failing one still ran can't be called back: a warning.
# A read without an error before or beside it takes no lock and never waits.
_DECODE_MENDED = (1, 10)
# the texts of the errors after which the decoders may be damaged: cpp-zarr's decode errors, and
# its errors of a chunk that can't be read, since a read with several threads tells only its last
# error, and that can hide a decode error of another thread (the second: a read without ``out``,
# which doesn't say why it failed). Errors before any chunk (a missing array, a wrong argument)
# leave the decoders as they are
_DECODE_ERRORS = (
    "Decompression error",
    "Failed to read the zarr file",
    " could not be opened (",
    " could not be read (",
    "(it may be damaged",
    "Read error: ",
)
_running: dict[object, int] = {}  # the package's cpp-zarr reads that run now -> their threads
_ended = 0  # reads that ended (only compared, so a count lost between threads doesn't matter)
_errors: list[RuntimeError] = []  # errors not looked at yet (_settle)
_damage = 0  # decode errors so far: other than at a read's start, one came up beside it
_suspect = False  # the state may be damaged
_alone: int | None = None  # the thread that does a read again and lets no other start
_decode_failed = False  # a decode error came up in this process (never taken back)
# (an RLock, so that a signal handler that reads a zarr can't block its own thread)
_STATE = threading.Condition(threading.RLock())
renew_in_child(
    globals(),
    # (first: another thread's read that ran at the fork may have given a damaged decoder back
    # already, though its error never comes here)
    _suspect=lambda: _suspect or bool(_running),
    _running=dict,
    _alone=lambda: None,
    _STATE=lambda: threading.Condition(threading.RLock()),
)


def decode_error_seen() -> bool:
    """whether a cpp-zarr error that can make later reads wrong came up in this process: a job's
    or pool's process then runs no other task"""
    if _errors:
        with _STATE:
            _settle()
    return _decode_failed


@cache
def _decode_mended() -> bool:
    """whether the cpp-zarr in use has the fix, by the name of its .dist-info folder (not through
    importlib.metadata: its import, at the first error, would block a child forked meanwhile)"""
    import cppzarr

    try:
        names = os.listdir(os.path.dirname(os.path.dirname(os.path.abspath(cppzarr.__file__))))
    except (OSError, TypeError):
        return False
    found = [re.fullmatch(r"cpp_zarr-(\d+)\.(\d+).*\.dist-info", n) for n in names]
    versions = [(int(m[1]), int(m[2])) for m in found if m]
    return bool(versions) and min(versions) >= _DECODE_MENDED


# The blosc2 in cpp-zarr below 1.10.0 chooses its unshuffle function at a process's first use of it,
# and on Apple silicon another thread can see that it is chosen before the function is there: a
# process whose first decode runs in several threads can crash (39 of 29,976 first reads with 8
# threads). So the first decode is a small one in one thread (then none of 30,177), of an array
# made for it. (A write alone doesn't choose the function; one that covers chunks in part decodes.)
_first_done = not (sys.platform == "darwin" and platform.machine() == "arm64")
# (an RLock, as _STATE's: a signal handler or a finalizer that reads a zarr in the middle of it does
# its own)
_FIRST = threading.RLock()
renew_in_child(globals(), _FIRST=threading.RLock)


def _first_decode(kw: dict) -> dict:
    """before the process's first read or write (``_first_done``): the call's keywords ``kw``. Where
    the small array can't be made or read (no room in the temporary folder), the call itself takes
    one thread, and the next one tries again."""
    global _first_done
    with _FIRST:
        if _first_done:
            return kw
        if not _decode_mended():
            import cppzarr

            # (never an error of the call's own)
            failed: object = True
            with contextlib.suppress(Exception), tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "first.zarr")
                a = np.arange(4096, dtype=np.uint16).reshape(1, 64, 64)
                cppzarr.write_zarr(path, a, chunks=a.shape, order="C", num_threads=1)
                # (_call: an error of it doesn't leave the decoders damaged)
                failed = _call(cppzarr.read_zarr, (path,), {"num_threads": 1})[1]
            if failed is not None:
                return {**kw, "num_threads": 1}
        _first_done = True
    return kw


def _spoils(err: RuntimeError) -> bool:
    return any(t in str(err) for t in _DECODE_ERRORS) and not _decode_mended()


def _settle() -> None:
    """takes the new errors into the state (under ``_STATE``; an error is dropped last, so that
    Ctrl-C loses none)"""
    global _damage, _suspect, _decode_failed
    while _errors:
        if _spoils(_errors[0]):
            _suspect = _decode_failed = True
            _damage += 1
        del _errors[0]


def _mend() -> None:
    """under ``_STATE``, while no read runs"""
    global _suspect
    import cppzarr

    cppzarr.release_buffers()
    _suspect = False


def _beside(me: object) -> tuple[bool, bool]:
    """(whether another read runs, whether this thread is inside another read)"""
    others = [thread for call, thread in list(_running.items()) if call is not me]
    return bool(others), threading.get_ident() in others


def _enter(me: object) -> int:
    """after an error: returns ``_damage`` when the read ``me`` can start, the state mended. It
    doesn't count as running while it waits, so two that wait never wait for each other."""
    thread = threading.get_ident()
    with _STATE:
        while True:
            _settle()
            others, nested = _beside(me)
            if nested:
                # (a signal handler or a finalizer inside a read: its own thread can't wait)
                if _suspect:
                    raise ZarrDecodeStateError(
                        "a zarr array can't be read now: another cpp-zarr read of this process "
                        "failed, and this thread is inside a read itself"
                    )
                return _damage
            if _alone in (None, thread) and not (others and (_suspect or _alone == thread)):
                if _suspect:
                    _mend()
                    _STATE.notify_all()
                return _damage
            _running.pop(me, None)
            try:
                _STATE.wait(1.0)  # (looks again by itself too, so no lost notify can block it)
            finally:
                _running[me] = thread


def _call(func: Callable, args: tuple, kw: dict) -> tuple:
    """(result, error, whether another read failed beside it, whether reads ended meanwhile)"""
    global _ended
    me = object()
    res = failed = None
    # (before it counts as running: an error noted from here on is one beside it)
    damage, ended = _damage, _ended
    try:
        try:
            _running[me] = threading.get_ident()
            if _errors or _suspect or _alone is not None:
                damage, ended = _enter(me), _ended
            try:
                res = func(*args, **kw)
            except RuntimeError as err:
                _errors.append(err)
                ended = _ended != ended
                failed = err
        finally:
            _running.pop(me, None)
            _ended += 1
        if failed is None and not (_errors or _suspect or _damage != damage or _alone is not None):
            return res, None, False, False
        with _STATE:
            _settle()
            if _suspect and not _running:
                # (a failure to mend is the next read's error, not this one's)
                with contextlib.suppress(Exception):
                    _mend()
            _STATE.notify_all()
            own = failed is not None and _spoils(failed)
            return res, failed, _damage - damage > own, own and ended
    finally:
        failed = None  # (else the error and this frame keep each other, and the arrays)


def _call_alone(func: Callable, args: tuple, kw: dict) -> tuple:
    """``_call`` once no other read runs, and none starts before it ends"""
    global _alone
    thread, mine = threading.get_ident(), False
    try:
        with _STATE:
            if _beside(None)[1]:
                raise ZarrDecodeStateError(
                    "a zarr read ran beside a cpp-zarr error of another thread, and can't be done "
                    "again inside another read"
                )
            while _alone not in (None, thread):
                _STATE.wait(1.0)
            mine = _alone is None
            _alone = thread
        return _call(func, args, kw)
    finally:
        if mine:
            _alone = None
        with _STATE:
            _STATE.notify_all()


def _warn_ended(err: RuntimeError) -> None:
    # (never an error, also where warnings are errors: the caller gets cpp-zarr's)
    with contextlib.suppress(Warning):
        warnings.warn(
            ZarrDecodeStateWarning(
                f"cpp-zarr failed ({' '.join(str(err).split())}), and other threads read zarr "
                "arrays while that read ran: what ended just before the error can be wrong "
                "without an error of its own. Read it again."
            ),
            stacklevel=4,
        )


def _czarr_read(*args, **kw):
    """``cppzarr.read_zarr`` into host memory, whose errors don't make other reads wrong"""
    import cppzarr

    if not _first_done:
        kw = _first_decode(kw)
    res, failed, beside, ended = _call(cppzarr.read_zarr, args, kw)
    try:
        if ended:
            _warn_ended(failed)
        if beside:
            failed = None
            res, failed, *_ = _call_alone(cppzarr.read_zarr, args, kw)
        if failed is not None:
            raise failed
        return res
    finally:
        failed = None  # (as in _call)


@cache
def _write_options() -> frozenset:
    import cppzarr

    try:
        return frozenset(inspect.signature(cppzarr.write_zarr).parameters)
    except (TypeError, ValueError):
        return frozenset()


@cache
def _inplace_kernel():
    """The in-place plane transpose of petakit5d._ext.io, or None (core.arrays.from_matlab)."""
    from petakit5d import _ext

    if _ext.available("io"):
        return _ext.load("io").transpose_pages_inplace
    warnings.warn(
        "petakit5d._ext.io is not built: MATLAB-layout zarr reads use a slower NumPy copy",
        RuntimeWarning,
        stacklevel=3,
    )
    return None


def _is_array(path: str) -> bool:
    return os.path.isfile(os.path.join(path, ".zarray")) or os.path.isfile(
        os.path.join(path, "zarr.json")
    )


def _ints(v, what: str) -> list[int]:
    out = []
    for x in np.asarray(v, dtype=np.float64).ravel():
        if not np.isfinite(x) or x != int(x):
            raise ValueError(f"{what} must hold whole numbers, not {v!r}")
        out.append(int(x))
    return out


def _region(box, shape: Sequence[int]) -> tuple[list[int], list[int]]:
    """A box ``(z0, y0, x0, z1, y1, x1)`` (or ``(y0, x0, y1, x1)``; ends may be None) as the
    start and stop in an array of ``shape`` (``(z, y, x)`` or ``(y, x)``). A 2D box on a volume
    of one slice takes that slice."""
    from petakit5d.core.bbox import check_box

    b = list(check_box(box))
    h = len(b) // 2
    shape = [int(s) for s in shape]
    if h == 2 and len(shape) == 3:
        if shape[0] != 1:
            raise ValueError(f"a 2D box {b} on an array of {shape[0]} slices; give z0 and z1")
        b = [0, *b[:2], 1, *b[2:]]
        h = 3
    elif h == 3 and len(shape) == 2 and b[0] == 0 and b[3] in (1, None):
        # a box of one slice on an image stored [ny, nx] (createzarr without expand2dDim)
        b = [b[1], b[2], b[4], b[5]]
        h = 2
    if h != len(shape):
        raise ValueError(f"box {b} does not fit an array of shape {shape}")
    start = b[:h]
    stop = [shape[i] if b[h + i] is None else b[h + i] for i in range(h)]
    if any(s < 0 or e <= s or e > n for s, e, n in zip(start, stop, shape, strict=True)):
        raise ValueError(f"box {b} is empty or outside the array of shape {shape}")
    return start, stop


def _squeeze_z(a: np.ndarray) -> np.ndarray:
    # an image (one slice) comes back as (y, x), as MATLAB's size has it (a view)
    return a[0] if a.ndim == 3 and a.shape[0] == 1 else a


def _matlab_true(flag) -> bool:
    """MATLAB's ``if flag``: true when the flag, or every element of an array of flags (as the
    MATLAB-name layer gives writezarr's ``create``, declared ``logical`` of any size), is true,
    and the array is not empty"""
    if isinstance(flag, bool):
        return flag
    a = np.asarray(flag)
    return bool(a.size) and bool(np.all(a))


def _strided_to_float(data: np.ndarray, want: np.dtype, n: int) -> np.ndarray:
    """``cast`` of a strided view to single or double, which is NumPy's conversion: parts of the
    first axis in ``n`` threads, straight into the result (the kernel would copy the view first)"""
    from concurrent.futures import ThreadPoolExecutor

    out = np.empty(data.shape, dtype=want)

    def part(k: int) -> None:
        with np.errstate(over="ignore", invalid="ignore"):
            out[edges[k] : edges[k + 1]] = data[edges[k] : edges[k + 1]]

    n = max(1, min(n, data.shape[0]))
    edges = np.linspace(0, data.shape[0], n + 1).astype(int)
    with ThreadPoolExecutor(max_workers=n) as ex:
        list(ex.map(part, range(n)))
    return out


def _convert(data: np.ndarray, want: np.dtype, n: int) -> np.ndarray:
    """``data`` in the array's type, as MATLAB's mex converts (``cast``: integers rounded half
    away from zero and saturated, NaN to 0); cpp-zarr itself would use NumPy's ``astype`` (Z3).
    MATLAB's classes in ``n`` threads; any other type (float16, big-endian data) by ``cast``."""
    from petakit5d.core.arrays import CLASS_DTYPES, matlab_class
    from petakit5d.core.dtypes import cast
    from petakit5d.kernels.ops import convert

    classes = list(CLASS_DTYPES.values())
    if data.dtype in classes and want in classes and want.kind != "b":
        if want.kind == "f" and not (data.flags.c_contiguous or data.flags.f_contiguous):
            return _strided_to_float(data, want, n)
        return convert(data, want, mode="cast", num_threads=n, bind=False)
    return np.asarray(cast(data, matlab_class(want)))


# --- createzarr ----------------------------------------------------------------------------


def _class_name(dtype) -> str:
    from petakit5d.core.arrays import matlab_class

    if isinstance(dtype, str) and dtype in _ZARR_DTYPES:
        return dtype
    try:
        return matlab_class(np.dtype(dtype))
    except TypeError:
        return str(dtype)


def zarray_text(
    data_size: Sequence[int],
    block_size: Sequence[int],
    dtype: str = "uint16",
    order: str = "C",
    compressor: str = "zstd",
    clevel: int = 1,
    dim_separator: str = ".",
    zarr_sub_size: Sequence[int] | None = None,
) -> str:
    """The ``.zarray`` the mex's ``createZarrFile`` writes for these values, byte for byte
    (nlohmann's ``setw(4)`` dump: sorted keys, 4 spaces, a newline at the end). The sizes are
    the file's (``[nz, ny, nx]`` for the port's arrays)."""
    cls = _class_name(dtype)
    if cls not in _ZARR_DTYPES:
        raise ValueError(f"Unsupported data type {cls}")
    if order not in ("F", "C"):
        raise ValueError(f"order must be 'F' or 'C', not {order!r}")
    if dim_separator not in (".", "/"):
        raise ValueError("dimension_separator must be a . or /")
    level = int(clevel)
    meta: dict = {"chunks": [int(c) for c in block_size]}
    if compressor in _BLOSC:
        meta["compressor"] = {
            "blocksize": 0,
            "clevel": level,
            "cname": compressor,
            "id": "blosc",
            "shuffle": 1,
        }
    elif compressor == "gzip":
        meta["compressor"] = {"id": "gzip", "level": level}
    elif compressor == "none":
        meta["compressor"] = None
    else:
        raise ValueError(f'Compressor: "{compressor}" is not currently supported')
    if dim_separator == "/":
        meta["dimension_separator"] = "/"
    meta["dtype"] = _ZARR_DTYPES[cls]
    meta["fill_value"] = 0
    meta["filters"] = None
    meta["order"] = order
    meta["shape"] = [int(s) for s in data_size]
    meta["zarr_format"] = 2
    if zarr_sub_size is not None and len(zarr_sub_size) and any(int(s) for s in zarr_sub_size):
        meta["subfolders"] = [int(s) for s in zarr_sub_size]
    return json.dumps(meta, indent=4, sort_keys=True) + "\n"


_V3_TYPES = {"double": "float64", "single": "float32", "uint16": "uint16", "uint8": "uint8"}


def zarr_json_text(
    data_size: Sequence[int],
    block_size: Sequence[int],
    shard_size: Sequence[int],
    dtype: str = "uint16",
    compressor: str = "zstd",
    clevel: int = 1,
    dim_separator: str = ".",
) -> str:
    """The ``zarr.json`` cpp-zarr writes for a Zarr v3 array with sharding: shards of
    ``block_size`` (MATLAB's blockSize) holding chunks of ``shard_size`` (MATLAB's shardSize), C
    order, the ``default`` chunk keys (``c.iz.iy.ix``, or ``c/iz/iy/ix``)."""
    cls = _class_name(dtype)
    if cls not in _V3_TYPES:
        raise ValueError(f"Unsupported data type {cls}")
    if dim_separator not in (".", "/"):
        raise ValueError("dimension_separator must be a . or /")
    level = int(clevel)
    # (one-byte values have no byte order: cpp-zarr's bytes codec then has no configuration)
    one_byte = np.dtype(_V3_TYPES[cls]).itemsize == 1
    codecs: list = [
        {"name": "bytes"} if one_byte else {"configuration": {"endian": "little"}, "name": "bytes"}
    ]
    if compressor in _BLOSC:
        codecs.append(
            {
                "configuration": {
                    "blocksize": 0,
                    "clevel": level,
                    "cname": compressor,
                    "shuffle": "shuffle",
                    "typesize": np.dtype(_V3_TYPES[cls]).itemsize,
                },
                "name": "blosc",
            }
        )
    elif compressor == "gzip":
        codecs.append({"configuration": {"level": level}, "name": "gzip"})
    elif compressor != "none":
        raise ValueError(f'Compressor: "{compressor}" is not currently supported')
    meta = {
        "attributes": {},
        "chunk_grid": {
            "configuration": {"chunk_shape": [int(b) for b in block_size]},
            "name": "regular",
        },
        "chunk_key_encoding": {"configuration": {"separator": dim_separator}, "name": "default"},
        "codecs": [
            {
                "configuration": {
                    "chunk_shape": [int(c) for c in shard_size],
                    "codecs": codecs,
                    "index_codecs": [
                        {"configuration": {"endian": "little"}, "name": "bytes"},
                        {"name": "crc32c"},
                    ],
                    "index_location": "end",
                },
                "name": "sharding_indexed",
            }
        ],
        "data_type": _V3_TYPES[cls],
        "fill_value": 0.0 if cls in ("single", "double") else 0,
        "node_type": "array",
        "shape": [int(v) for v in data_size],
        "zarr_format": 3,
    }
    return json.dumps(meta, indent=4, sort_keys=True) + "\n"


def _fit_axes(v: Sequence[int], n: int) -> list[int]:
    # the mex's mexFitAxes: extra trailing values dropped, missing ones as 1
    v = list(v)
    return v[:n] if len(v) >= n else v + [1] * (n - len(v))


def _fit2d(block: list[int], size: list[int], expand: bool) -> tuple[list[int], list[int]]:
    # an image (y, x): stored [1, ny, nx] with chunks (1, cy, cx), or as it is without expand
    yx = block[-2:] if len(block) >= 2 else block * 2
    return ([1, *size], [1, *yx]) if expand else (size, yx)


_NUMERIC = "(1, :) {mustBeNumeric}"
_LOGICAL = "(1, 1) logical"


@register(
    "createzarr",
    Param("filepath", "char", "Zarr array to create (an existing folder is replaced)."),
    Param("overwrite", _LOGICAL, "Accepted; the folder is always replaced, as in MATLAB."),
    Param("dataSize", _NUMERIC, "Size (z, y, x), or (y, x) of an image.", convert="size_yxz"),
    Param("blockSize", _NUMERIC, "Chunk size (z, y, x).", convert="size_yxz"),
    Param(
        "shardSize",
        _NUMERIC,
        "Inner chunk size (z, y, x) of a sharded Zarr v3 array (empty: no sharding).",
        convert="size_yxz",
    ),
    Param(
        "dtype",
        "char",
        "Class: 'uint8', 'uint16', 'single' or 'double' (or its NumPy type).",
        convert="class_name",
    ),
    Param(
        "order",
        "char",
        "MATLAB's order flag; the array is native (z, y, x) in C order either way.",
        convert="same",
        differs="the port writes native (z, y, x) arrays in C order (decision 0004); MATLAB's "
        "'F' is taken and gives the same array",
    ),
    Param("expand2dDim", _LOGICAL, "Store an image (y, x) as (1, y, x)."),
    Param("groupWrite", _LOGICAL, "Make the folder group-writable (not on Windows)."),
    Param("compressor", "char", "Blosc compressor ('zstd', 'lz4', ...), 'gzip' or 'none'."),
    Param("clevel", "(1, 1) {mustBeNumeric}", "Compression level."),
    Param(
        "zarrSubSize",
        _NUMERIC,
        "Subfolders (z, y, x) of the chunk files (empty: none).",
        convert="size_yxz",
    ),
    Param("dimSeparator", "char", "Chunk key separator: '.' or '/'."),
    task="IO2",
)
def create_zarr(
    filepath,
    *,
    overwrite: bool = False,
    data_size: Sequence[int] = _SIZE,
    block_size: Sequence[int] = _BLOCK,
    shard_size: Sequence[int] | None = None,
    dtype="uint16",
    order: str = "C",
    expand_2d_dim: bool = True,
    group_write: bool = True,
    compressor: str = "zstd",
    clevel: int = 1,
    zarr_sub_size: Sequence[int] | None = None,
    dim_separator: str = ".",
) -> None:
    """Create an empty native zarr array (MATLAB ``createzarr``): an existing folder of that
    name is removed, then the ``.zarray`` is written (to a temporary name, then renamed).

    ``data_size``, ``block_size``, ``shard_size`` and ``zarr_sub_size`` are in ``(z, y, x)``;
    an image size ``(ny, nx)`` is stored as ``[1, ny, nx]`` (as ``[ny, nx]`` without
    ``expand_2d_dim``). Types: ``'uint8'``, ``'uint16'``, ``'single'``, ``'double'``, or their
    NumPy types (``np.uint16``, ``np.dtype('float32')``), taken as those class names.
    ``order``: ``'C'`` or MATLAB's ``'F'``; both give the native array (C order). With
    ``shard_size`` the array is Zarr v3: shards of ``block_size`` holding chunks of
    ``shard_size`` (``zarr.json``).
    """
    del overwrite  # (MATLAB's createzarr always replaces the folder)
    if order not in ("F", "C"):
        raise ValueError(f"order must be 'F' or 'C', not {order!r}")
    path = path_str(filepath)
    size = _ints(data_size, "dataSize")
    block = _ints(block_size, "blockSize")
    if len(size) == 2:
        size, block = _fit2d(block, size, expand_2d_dim)
    if len(block) != len(size):
        raise ValueError(f"blockSize {block} does not fit dataSize {size}")
    block = [min(s, b) for s, b in zip(size, block, strict=True)]
    shard = None
    if shard_size is not None and len(shard_size):
        sh = _ints(shard_size, "shardSize")
        if len(size) == 3 and len(sh) == 2:
            sh = [1, *sh]
        shard = [min(b, s) for b, s in zip(block, sh, strict=False)]
        bad = [b % s != 0 for b, s in zip(block, shard, strict=False)]
        if any(bad):
            warnings.warn(
                "The shard size needs to be divisors of the block size, setthe size "
                "of the axis that is not divisor to be the block size.",
                stacklevel=2,
            )
            shard = [b if k else s for b, s, k in zip(block, shard, bad, strict=False)]
        shard = _fit_axes(shard, len(size))
    sub = None
    if zarr_sub_size is not None and len(zarr_sub_size):
        sub = _ints(zarr_sub_size, "zarrSubSize")
        nchunks = int(np.prod([-(-s // b) for s, b in zip(size, block, strict=True)]))
        sub = None if nchunks < int(np.prod(sub)) else _fit_axes(sub, len(size))
    if shard is not None:
        # sharded arrays are standard Zarr v3 (the user's decision; MATLAB writes a v2 .zarray
        # with a sharding_indexed codec, which is still read)
        if sub is not None:
            raise ValueError("zarrSubSize (subfolders) and shardSize cannot be combined in Zarr v3")
        name = "zarr.json"
        text = zarr_json_text(size, block, shard, dtype, compressor, clevel, dim_separator)
    else:
        name = ".zarray"
        text = zarray_text(size, block, dtype, "C", compressor, clevel, dim_separator, sub)
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    final = os.path.join(path, name)
    tmp = final + _uuid.uuid4().hex
    try:
        with open(tmp, "w", newline="\n") as f:
            f.write(text)
        os.replace(tmp, final)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    if group_write:
        from petakit5d.io.tiff import group_writable

        group_writable(path)


# --- readzarr ------------------------------------------------------------------------------


def _array_dtype(meta: dict) -> np.dtype:
    return np.dtype(meta["dtype"] if "dtype" in meta else meta["data_type"]).newbyteorder("=")


@register(
    "readzarr",
    Param("filepath", "char", "Zarr array."),
    Param(
        "inputBbox",
        "(1, :) {mustBeNumeric, mustBeFinite}",
        "Box (z0, y0, x0, z1, y1, x1) to read (None ends: open; empty: all).",
        convert="bbox",
    ),
    Param("sparseData", "(1, :) {mustBeNumericOrLogical}", "Accepted; results are the same."),
    Param(
        "axes",
        None,
        "Layout of the array: 'auto' (MATLAB's when its chunks are in order F), 'zyx' or 'yxz'.",
        python_only=True,
    ),
    Param("numThreads", None, "Threads (None: the CPUs available).", python_only=True),
    Param("out", None, "Array or ReadBuffer to read into (reused over reads).", python_only=True),
    task="IO2",
    matlab_out=image_to_matlab,
)
def read_zarr(
    filepath,
    *,
    input_bbox: Sequence[int] | None = None,
    sparse_data: bool = True,
    axes: str = "auto",
    num_threads: int | None = None,
    out=None,
) -> np.ndarray:
    """Read a zarr array, or its box ``input_bbox`` (``(z0, y0, x0, z1, y1, x1)``, 0-based,
    end-exclusive; ``None`` ends are open, NaN and infinite values are refused with MATLAB's
    ``MATLAB:validators:mustBeFinite``), as a ``(z, y, x)`` C-ordered array (MATLAB
    ``readzarr``); one slice comes back as an image ``(y, x)``.

    ``axes``: ``'auto'`` reads an array whose chunks are in order F (Zarr v2's ``"order":
    "F"``, or a v3 ``transpose`` codec reversing the axes, also inside ``sharding_indexed``) as
    MATLAB's ``[ny, nx, nz]`` (one threaded transposing pass) and others as native ``[nz, ny,
    nx]`` (no copy); a v3 array of another axis order raises ``ZarrLayoutError``
    (``petakit5d:io:unsupportedLayout``); ``'zyx'`` or ``'yxz'`` say which it is.
    ``sparse_data`` only speeds up the mex's reads of all-zero chunks; results are the same, so
    it is not used.

    ``out``: read into this array (the read's shape, or ``(ny, nx)`` for one slice, the
    array's class, writeable and C-contiguous; it is returned) or into a view of a
    ``ReadBuffer`` reused over a loop of reads, whose memory is already touched. Arrays in
    MATLAB's layout are read into it too (its planes turned around in place).
    """

    del sparse_data
    path = path_str(filepath)
    if not _is_array(path):
        raise FileNotFoundError(f"zarr file {path} does not exist!")
    meta = zarr_meta(path)
    layout = zarr_layout(meta, axes)
    n = threads(num_threads)
    fshape = [int(v) for v in meta["shape"]]
    whole = input_bbox is None or len(input_bbox) == 0
    if not whole:
        from petakit5d.core.bbox import refuse_not_finite

        refuse_not_finite(input_bbox, "inputBbox")
    if layout == "zyx":
        if whole:
            start, stop = [0] * len(fshape), fshape
        else:
            start, stop = _region(input_bbox, fshape)
        if out is None and not _ALLOC_EMPTY:
            return _squeeze_z(_czarr_read(path, start, stop, order="C", num_threads=n))
        shape = [e - s for s, e in zip(start, stop, strict=True)]
        fill, res = _target(out, shape, _array_dtype(meta))
        _czarr_read(path, start, stop, order="C", num_threads=n, out=fill)
        return res
    # MATLAB's layout: [ny, nx] or [ny, nx, nz] (y fastest)
    if len(fshape) not in (2, 3):
        raise ValueError(f"MATLAB-layout zarr arrays have 2 or 3 dimensions, not {fshape}")
    if whole:
        start, stop = [0] * len(fshape), fshape
    else:
        start, stop = _region(input_bbox, fshape[2:] + fshape[:2])
        if len(fshape) == 3:
            # (z, y, x) -> the file's (y, x, z)
            start, stop = start[1:] + start[:1], stop[1:] + stop[:1]
    if out is None and not _ALLOC_EMPTY:
        a = _czarr_read(path, start, stop, order="F", num_threads=n)
        return _squeeze_z(_planes_from_matlab(a, n))
    fshape_r = [e - s for s, e in zip(start, stop, strict=True)]  # (ny, nx[, nz])
    zshape = fshape_r[2:] + fshape_r[:2]
    fill, res = _target(out, zshape, _array_dtype(meta))
    if _inplace_kernel() is None:
        a = _czarr_read(path, start, stop, order="F", num_threads=n)
        np.copyto(fill, _planes_from_matlab(a, n).reshape(fill.shape))
        return res
    # the file's (y, x, z) Fortran array in the out's bytes, then its planes turned around
    flat = fill.reshape(-1)
    _czarr_read(path, start, stop, order="F", num_threads=n, out=flat.reshape(fshape_r, order="F"))
    ny, nx = fshape_r[:2]
    nz = fshape_r[2] if len(fshape_r) == 3 else 1
    _inplace_kernel()(flat, ny, nx, nz, n)
    return res


def read_zarr_matlab_layout(
    filepath,
    *,
    input_bbox: Sequence[int] | None = None,
    num_threads: int | None = None,
    out=None,
    rows: Sequence[int] | None = None,
) -> np.ndarray:
    """Read a zarr array, or its box ``input_bbox`` (``(z0, y0, x0, z1, y1, x1)``, as for
    ``read_zarr``), in MATLAB's layout: a C-ordered ``(nz, nx, ny)`` array, MATLAB's ``(y, x,
    z)`` array in memory, for the kernels that run on that layout (the deskew/rotation's
    ``*_matlab_layout`` functions). Not part of the MATLAB-name API.

    An array MATLAB wrote (chunks in order F, Zarr v2 or v3) is read as it is stored, without
    ``read_zarr``'s transposing pass and without the pass back; a native array's chunks are turned
    around as they are read (``_read_turned``). The bytes are those of ``read_zarr`` with the
    last two axes swapped. ``out``: a ``ReadBuffer`` or a writeable C-contiguous ``(nz, nx, ny)``
    array of the file's class; it is returned (always 3D). ``rows``: ``(y0, y1)`` within the box of
    a 3D array: only these rows are read, to their place; the others keep what the memory held."""

    from petakit5d.io.imagesize import ReadBuffer

    path = path_str(filepath)
    if not _is_array(path):
        raise FileNotFoundError(f"zarr file {path} does not exist!")
    meta = zarr_meta(path)
    n = threads(num_threads)
    fshape = [int(v) for v in meta["shape"]]
    dtype = np.dtype(_array_dtype(meta)).newbyteorder("=")
    whole = input_bbox is None or len(input_bbox) == 0
    native = zarr_layout(meta) == "zyx"
    if native:
        start, stop = ([0] * len(fshape), fshape) if whole else _region(input_bbox, fshape)
        if len(fshape) == 2:
            start, stop = [0, *start], [1, *stop]
        nz, ny, nx = (e - s for s, e in zip(start, stop, strict=True))
    else:
        if len(fshape) not in (2, 3):
            raise ValueError(f"MATLAB-layout zarr arrays have 2 or 3 dimensions, not {fshape}")
        if whole:
            start, stop = [0] * len(fshape), fshape
        else:
            start, stop = _region(input_bbox, fshape[2:] + fshape[:2])
            if len(fshape) == 3:
                start, stop = start[1:] + start[:1], stop[1:] + stop[:1]
        ny, nx = stop[0] - start[0], stop[1] - start[1]
        nz = stop[2] - start[2] if len(fshape) == 3 else 1
    if out is None:
        res = np.empty((nz, nx, ny), dtype=dtype)
    elif isinstance(out, ReadBuffer):
        res = out.view((nz, nx, ny), dtype)
    else:
        if not isinstance(out, np.ndarray) or out.dtype != dtype:
            raise TypeError(f"read_zarr_matlab_layout: out must be a {dtype} NumPy array")
        if not out.flags.writeable or not out.flags.c_contiguous or out.shape != (nz, nx, ny):
            raise ValueError(
                f"read_zarr_matlab_layout: out must be writeable, C-contiguous, of shape "
                f"{(nz, nx, ny)}"
            )
        res = out
    if rows is not None:
        y0, y1 = (int(v) for v in rows)
        if len(fshape) != 3 or not 0 <= y0 < y1 <= ny:
            raise ValueError(f"rows {(y0, y1)} are not within the {ny} of a box of a 3D array")
        # (cpp-zarr places the chunks in a view of the rows, its axes in the file's order)
        lo, hi, y = list(start), list(stop), 1 if native else 0
        lo[y], hi[y] = start[y] + y0, start[y] + y1
        view = res[:, :, y0:y1].transpose((0, 2, 1) if native else (2, 1, 0))
        if view.size:
            _czarr_read(path, lo, hi, num_threads=n, out=view)
        return res
    flat = res.reshape(-1)
    if not native:
        # the file's (y, x[, z]) Fortran array: MATLAB's layout as it is
        fr = [e - s for s, e in zip(start, stop, strict=True)]
        fill = flat.reshape(fr, order="F")
        _czarr_read(path, start, stop, order="F", num_threads=n, out=fill)
        return res
    zs = start if len(fshape) == 3 else start[1:]
    ze = stop if len(fshape) == 3 else stop[1:]
    if len(fshape) == 3 and min(res.shape) > 0:
        _read_turned(path, zs, ze, res, n)
        return res
    view = flat.reshape((nz, ny, nx) if len(fshape) == 3 else (ny, nx))
    _czarr_read(path, zs, ze, order="C", num_threads=n, out=view)
    kernel = _inplace_kernel()
    if kernel is not None:
        kernel(flat, nx, ny, nz, n)
    else:
        res[...] = np.swapaxes(view.reshape(nz, ny, nx).copy(), 1, 2)
    return res


def _read_turned(path: str, start, stop, out: np.ndarray, n: int) -> None:
    """The region ``start`` to ``stop`` (``(z, y, x)``) of a native 3D array into ``out``, an array
    or a view of any positive strides in MATLAB's layout, ``(nz, nx, ny)``, of the file's class:
    cpp-zarr places each decompressed chunk turned, so no pass over the volume follows."""
    _czarr_read(path, list(start), list(stop), num_threads=n, out=out.transpose(0, 2, 1))


def _target(out, shape, dtype) -> tuple[np.ndarray, np.ndarray]:
    """The array to read into and the one to return: ``out``'s, or a new ``np.empty`` one"""
    from petakit5d.io.imagesize import out_array

    if out is None:
        a = np.empty(shape, dtype=dtype)
        return a, _squeeze_z(a)
    return out_array(out, shape, dtype, "read_zarr")


def _planes_from_matlab(a: np.ndarray, n: int) -> np.ndarray:
    """A Fortran ``(ny, nx[, nz])`` array as ``(nz, ny, nx)`` C order: each plane transposed in
    the array's own buffer when it can be (no second volume), else ``core.arrays.from_matlab``."""
    if a.ndim == 2:
        a = a[:, :, np.newaxis]
    ny, nx, nz = a.shape
    kernel = _inplace_kernel()
    if kernel is not None and a.flags.f_contiguous and a.flags.writeable:
        # each plane is nx rows of ny values (y fastest); turned into ny rows of nx
        flat = a.reshape(-1, order="F")
        kernel(flat, ny, nx, nz, n)
        return flat.reshape((nz, ny, nx))
    from petakit5d.core.arrays import from_matlab

    return from_matlab(a, num_threads=n)


# --- writezarr -----------------------------------------------------------------------------


def _refuse_matlab_layout(path: str, meta: dict) -> None:
    # region writes go into the port's own (z, y, x) arrays only
    if zarr_layout(meta) == "yxz":
        raise ValueError(
            f"{path} is in MATLAB's layout ([ny, nx, nz], order F): the port writes native "
            "(z, y, x) arrays only; write a new array instead"
        )


def _region_write(path: str, data: np.ndarray, box, sparse_data: bool, uuid: bool, n: int) -> None:
    import cppzarr

    meta = zarr_meta(path)
    _refuse_matlab_layout(path, meta)
    shape = [int(v) for v in meta["shape"]]
    start, stop = _region(box, shape)
    region = [e - s for s, e in zip(start, stop, strict=True)]
    dshape = [1] * max(0, len(region) - data.ndim) + list(data.shape)
    if dshape != region:
        raise ValueError(f"The box {list(box)} does not match the data size {list(data.shape)}")
    data = data.reshape(region)
    want = np.dtype(meta["dtype"] if "dtype" in meta else meta["data_type"]).newbyteorder("=")
    if data.dtype.newbyteorder("=") != want:
        data = _convert(data, want, n)
    kw = {}
    opts = _write_options()
    if "sparse" in opts:
        kw["sparse"] = bool(sparse_data)
    if "uuid" in opts and not uuid:
        kw["uuid"] = False
    kw["num_threads"] = n
    if not _first_done:
        kw = _first_decode(kw)
    cppzarr.write_zarr(path, data, start, stop, **kw)


def _write_zarr_region_gpu(
    data, filepath, box, *, num_threads, stream, sparse_data: bool = False
) -> None:
    """``write_zarr(data, filepath, bbox=box, create=False, sparse_data=sparse_data)`` with the
    data in GPU memory (a C-contiguous CuPy array of the array's class): cpp-zarr writes the
    region from GPU memory with its GPU work on ``stream`` (other chunk bytes than the CPU
    writer's, the same voxels). Private: the block tasks of the in-place large-file decon
    (``decon.block``) and of the large-file deskew/rotation (``deskew_rotate.gpu``)."""
    import cppzarr

    path = path_str(filepath)
    meta = zarr_meta(path)
    _refuse_matlab_layout(path, meta)
    shape = [int(v) for v in meta["shape"]]
    start, stop = _region(box, shape)
    region = [e - s for s, e in zip(start, stop, strict=True)]
    dshape = [1] * max(0, len(region) - data.ndim) + list(data.shape)
    if dshape != region:
        raise ValueError(f"The box {list(box)} does not match the data size {list(data.shape)}")
    want = np.dtype(meta["dtype"] if "dtype" in meta else meta["data_type"]).newbyteorder("=")
    if np.dtype(data.dtype) != want:
        raise ValueError(f"{path} holds {want}, the GPU data is {data.dtype}")
    kw = {}
    if "sparse" in _write_options():
        kw["sparse"] = bool(sparse_data)
    cppzarr.write_zarr(
        path, data.reshape(region), start, stop, num_threads=num_threads, stream=stream, **kw
    )


@register(
    "writezarr",
    Param("data", "{mustBeNumeric}", "Image (y, x) or volume (z, y, x).", convert="volume"),
    Param("filepath", "char", "Zarr array."),
    Param("overwrite", _LOGICAL, "Replace an existing array (without bbox)."),
    Param("blockSize", _NUMERIC, "Chunk size (z, y, x) of a new array.", convert="size_yxz"),
    Param(
        "shardSize",
        _NUMERIC,
        "Inner chunk size (z, y, x) of a new sharded array (empty: no sharding).",
        convert="size_yxz",
    ),
    Param(
        "zarrSubSize",
        _NUMERIC,
        "Subfolders (z, y, x) of the chunk files of a new array.",
        convert="size_yxz",
    ),
    Param("expand2dDim", _LOGICAL, "Accepted; an image is stored as (1, y, x), as in MATLAB."),
    Param("groupWrite", _LOGICAL, "Make a new array group-writable (not on Windows)."),
    Param("bbox", _NUMERIC, "Box (z0, y0, x0, z1, y1, x1) of the array to write.", convert="bbox"),
    Param("sparseData", "(1, :) logical", "Leave out chunks that are all zero."),
    Param("dimSeparator", "char", "Chunk key separator of a new array: '.' or '/'."),
    Param(
        "create",
        "logical",
        "Create a missing array (else an error); flags of an array as MATLAB's if: all true.",
    ),
    Param("uuid", _LOGICAL, "Write chunks to temporary names, then rename them."),
    Param("numThreads", None, "Threads (None: the CPUs available).", python_only=True),
    task="IO2",
)
def write_zarr(
    data,
    filepath,
    *,
    overwrite: bool = False,
    block_size: Sequence[int] = _BLOCK,
    shard_size: Sequence[int] | None = None,
    zarr_sub_size: Sequence[int] | None = None,
    expand_2d_dim: bool = True,
    group_write: bool = True,
    bbox: Sequence[int] | None = None,
    sparse_data: bool = False,
    dim_separator: str = ".",
    create: bool = True,
    uuid: bool = True,
    num_threads: int | None = None,
) -> None:
    """Write a volume ``(z, y, x)`` or an image ``(y, x)`` as a native zarr array (MATLAB
    ``writezarr``).

    A missing array is created (``create_zarr`` with ``block_size``, in ``(z, y, x)``, capped at
    the size; an image is stored as ``[1, ny, nx]``, as MATLAB's createzarr does also when
    ``expand_2d_dim`` is false); the data is then written into the array (an existing one keeps
    its metadata and type, the data converted as MATLAB converts), or into its box ``bbox``
    (``(z0, y0, x0, z1, y1, x1)``, 0-based, end-exclusive). ``overwrite`` replaces an existing
    array (without ``bbox``). Arrays in MATLAB's layout are not written into.
    """
    del expand_2d_dim  # (MATLAB: createzarr expands a 2D size either way)
    a = np.asarray(data)
    if a.dtype.kind not in "iuf":
        raise TypeError(f"writezarr writes numeric data, not {a.dtype}")
    if a.ndim not in (2, 3):
        raise ValueError(f"writezarr writes an image (y, x) or a volume (z, y, x), not {a.ndim}D")
    if a.ndim == 3 and a.flags.f_contiguous and not a.flags.c_contiguous:
        raise ValueError(
            "writezarr takes (z, y, x) data; this array is Fortran-ordered (MATLAB's layout? "
            "use core.arrays.from_matlab)"
        )
    path, bbox, new_file = _prepare_write(
        a.shape,
        a.dtype,
        filepath,
        overwrite=overwrite,
        block_size=block_size,
        shard_size=shard_size,
        zarr_sub_size=zarr_sub_size,
        bbox=bbox,
        dim_separator=dim_separator,
        create=create,
    )
    _region_write(path, a, bbox, sparse_data, uuid, threads(num_threads))
    if group_write and new_file and os.name != "nt":
        from petakit5d.io.tiff import group_writable

        group_writable(path)


def _prepare_write(
    shape,
    dtype,
    filepath,
    *,
    overwrite,
    block_size,
    shard_size,
    zarr_sub_size,
    bbox,
    dim_separator,
    create,
) -> tuple[str, Sequence[int], bool]:
    """write_zarr's steps before the data: the array made where it is missing (or replaced with
    ``overwrite``); (path, box, whether it is new)"""
    path = path_str(filepath)
    sz = [int(v) for v in shape]
    block = _ints(block_size, "blockSize")
    if len(sz) == 2:
        sz, block = _fit2d(block, sz, True)
    if len(block) != len(sz):
        raise ValueError(f"blockSize {block} does not fit the data size {sz}")
    block = [min(s, b) for s, b in zip(sz, block, strict=True)]
    if overwrite and os.path.isdir(path) and (bbox is None or len(bbox) == 0):
        shutil.rmtree(path)
    if bbox is None or len(bbox) == 0:
        bbox = (0, 0, 0, *sz)
    new_file = False
    if not os.path.isdir(path):
        if not _matlab_true(create):
            raise FileNotFoundError(f"The zarr file {path} does not exist!")
        from petakit5d.core.arrays import matlab_class

        create_zarr(
            path,
            data_size=sz,
            block_size=block,
            shard_size=shard_size,
            dtype=matlab_class(np.dtype(dtype)),
            zarr_sub_size=zarr_sub_size,
            dim_separator=dim_separator,
            group_write=False,
        )
        new_file = True
    return path, bbox, new_file


def _write_zarr_gpu(
    data, filepath, *, block_size, num_threads, stream, sparse_data: bool = False
) -> None:
    """``write_zarr(data, filepath, block_size=block_size)`` of a new native array, the data in
    GPU memory (a C-contiguous CuPy uint16, single or double volume ``(z, y, x)``): the array is
    made as write_zarr makes it, then cpp-zarr writes the data from GPU memory with its GPU work
    on ``stream`` (chunks compressed by nvCOMP: other bytes than the CPU writer's, the same
    voxels). Private: the GPU decon's results (``gpu.zarr``)."""
    import cppzarr

    if data.ndim != 3:
        raise ValueError(f"GPU zarr writes take a volume (z, y, x), not {data.ndim}D data")
    path, bbox, new_file = _prepare_write(
        data.shape,
        data.dtype,
        filepath,
        overwrite=False,
        block_size=block_size,
        shard_size=None,
        zarr_sub_size=None,
        bbox=None,
        dim_separator=".",
        create=True,
    )
    meta = zarr_meta(path)
    want = np.dtype(meta["dtype"] if "dtype" in meta else meta["data_type"]).newbyteorder("=")
    if np.dtype(data.dtype) != want:
        raise ValueError(f"{path} holds {want}, the GPU data is {data.dtype}")
    start, stop = _region(bbox, [int(v) for v in meta["shape"]])
    kw = {}
    opts = _write_options()
    if "sparse" in opts:
        kw["sparse"] = bool(sparse_data)
    cppzarr.write_zarr(path, data, start, stop, num_threads=num_threads, stream=stream, **kw)
    if new_file and os.name != "nt":
        from petakit5d.io.tiff import group_writable

        group_writable(path)


@register(
    "writeZarrBlock",
    Param("bim", None, "Zarr array (its path, in place of MATLAB's blockedImage).", py="file_path"),
    Param("blockSub", None, "Chunk index (z, y, x), 0-based.", convert="point1_yxz"),
    Param("data", None, "The chunk's data (z, y, x).", convert="volume"),
    Param("level", None, "Accepted; zarr arrays have one level."),
    Param("Mode", None, "Accepted; both of MATLAB's modes write the chunk cut to the array."),
    Param("numThreads", None, "Threads (None: the CPUs available).", python_only=True),
    task="IO2",
)
def write_zarr_block(
    file_path,
    block_sub: Sequence[int],
    data,
    level: int = 1,
    mode: str = "w",
    *,
    num_threads: int | None = None,
) -> None:
    """Write one chunk of a native zarr array by its chunk index ``(iz, iy, ix)``, 0-based
    (MATLAB ``writeZarrBlock``, on the array's path instead of a ``blockedImage``); data past
    the array's edge is cut off. ``level`` and ``mode`` are accepted for compatibility. A
    sharded Zarr v3 array's chunk index counts its shards; arrays in MATLAB's layout are not
    written into."""
    del level, mode
    path = path_str(file_path)
    meta = zarr_meta(path)
    _refuse_matlab_layout(path, meta)
    # the chunk grid: v2's chunks, v3's chunk grid (the shards of a sharded array, as the blocks
    # of MATLAB's blockedImage of its sharded .zarray)
    grid = (
        meta["chunks"] if "chunks" in meta else meta["chunk_grid"]["configuration"]["chunk_shape"]
    )
    shape, chunks = [int(v) for v in meta["shape"]], [int(v) for v in grid]
    sub = _ints(block_sub, "blockSub")
    sub = [0] * (len(shape) - len(sub)) + sub if len(sub) < len(shape) else sub[: len(shape)]
    a = np.asarray(data)
    dshape = [1] * max(0, len(shape) - a.ndim) + list(a.shape)
    start = [s * c for s, c in zip(sub, chunks, strict=True)]
    stop = [min(st + d, n) for st, d, n in zip(start, dshape, shape, strict=True)]
    if any(e <= st for st, e in zip(start, stop, strict=True)):
        raise ValueError(f"block {sub} is outside the array of shape {shape}")
    keep = tuple(slice(0, e - st) for st, e in zip(start, stop, strict=True))
    _region_write(path, a.reshape(dshape)[keep], (*start, *stop), False, True, threads(num_threads))
