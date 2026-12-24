"""Deconvolution of one file or an array (``RLdecon``), with the deskew and rotation after the
decon.

``rl_decon_file`` is RLdecon.m at the oracle commit, step by step:

- **Results and the skip rule.** The result is ``output_fn`` (a tiff, or a zarr with
  ``save_zarr``); with ``deskew`` (and ``dsr_combined`` False) also ``<result folder>/DS/<name>``,
  with ``rotate`` ``DSR/<name>`` (``Rotated/<name>`` for objective scans). ``save_3d_stack``
  ``(decon, DS, DSR)`` says which to write; nothing is computed when every one to write exists
  (or, without the decon, the DS and DSR ones). ``rotate`` without ``deskew`` (the decon
  wrapper's deconRotate) is the combined deskew and rotation for sample scans.
- **The method** is one of 'original', 'simplified', 'omw' and 'cudagen' (case-sensitive), checked
  with the arguments (``MATLAB:InputParser:ArgumentFailedValidation``) before anything is read
  or written.
- **The PSF** (a tiff; a ``.mat`` file's variable ``psf``; another suffix gives an empty PSF, as
  MATLAB's dummy): with ``psf_gen`` the generated PSF ``<result folder>/psfgen/<psf>_<method>.tif``
  of an earlier call is read (``read_tiff_cached``), else ``psf_gen`` (``'masked'``, medFactor
  1.5, the data's z step ``dz sind(angle)``; ``dz`` for objective scans), for methods other than
  OMW cropped to its support (``crop_psf_support``); a PSF larger than the data is cropped to it
  (``crop_psf_to_data``, with MATLAB's warning) and, for file inputs, written as that psfgen
  file if it is missing. (The decon tasks, ``decon_file`` and its large-file paths, read the
  decon wrapper's file ``psfgen/<psf>_<RLMethod as given>.tif`` instead, and first make it as the
  wrapper does where RLdecon would make its own: ``task_psf``, ``make_task_psf``; parity row
  DC1.) Errors in these steps are
  printed and the PSF kept as far as it got, as MATLAB's ``try``/``catch``. OMW's back
  projector comes from ``omw_backprojector_files`` (R02's ``decon.backprojector``), cropped to
  the data likewise. Data in memory without an output file has no result folder: the PSF and
  the back projector are made without their files (``generate_backprojector``), and nothing is
  written.
- **The data**: ``rawdata`` or the file, flipped in z (``flip_zstack``); for methods other than
  'simplified' and 'omw' ``max(single(data) - background, 0)``.
- **The decon**, for at least one iteration and data with a nonzero voxel: the PSF normalized by
  its fixed-order double sum, then 'simplified' (``decon.rl.decon_lucy``) or 'omw'
  (``decon_lucy_omw``) with ``use_gpu`` (R04's GPU path where it runs), the options passed on
  (``edge_erosion`` 0 where an eroded mask file is named: the result is then multiplied by ``mask
  > 0`` of that zarr; one that isn't there is waited for, then an error, where MATLAB erodes the
  file by its own edges: parity row DC12); otherwise the data itself, cropped to
  ``decon_bbox``. With the decon result on disk and DS or DSR to make, the result is read instead.
- **After the decon**: the separate deskew (``deskew_volume`` of the single result, the DS MIP,
  the DS file) and rotation (``rotate_volume``), the combined deskew and rotation
  (``deskew_rotate_volume`` with ``resample``, ``interp_method``, ``x_step_thresh``,
  ``save_16bit``) or the objective-scan rotation; DSR in uint16 (``save_16bit``) or single, its
  MIP, the DSR file.
- **Info files** ('simplified' after a decon): ``decon_info/<name>_info.mat`` (v7.3: err_mat,
  nIter, fixIter, errThresh, debug) and ``decon_info/<name>_actual_iterations_<k>.txt``. Then the
  result in uint16 (``save_16bit``), its MIP ``MIPs/<input name>_MIP_z.tif`` (``mip_axis``) and
  the result file. Every file is written under a temporary name (``<name>_<uuid>``) and renamed
  into place after its MIPs and info files (the publish order). A tiff result replaces one that
  is there, as MATLAB's movefile does (with the same voxels: the decon result read back, or the
  same computation); a zarr result that is there is kept (MATLAB's movefile would move the new
  folder into it).

Returns the decon result, DS (None after the rotation), DSR and the output of ``overlap_fcn``.

Data in memory (no ``input_fn``) with an output file names its results after the output file
(its MIP ``MIPs/<output name>_MIP_z.tif``, its DS and DSR files and their MIPs); without an
output file, the deskew and rotation and ``debug`` raise MATLAB's undefined ``outFsn`` and
``fsname`` before anything is written (there is nowhere to write).

MATLAB's behaviour is kept where it is odd (see the report of task R05): without an output file
the result is returned as the decon gave it; without any 3D stack to save nothing else is
written; ``deskew`` without ``rotate`` under the default ``dsr_combined`` writes nothing; the
separate path ignores ``resample``; ``n_tapering`` (MATLAB's ``edgetaper``) is not ported
(``NotImplementedError``); 'original' is MATLAB's ``deconvlucy`` (``decon.other_methods``, on the
CPU whatever ``use_gpu`` says, as MATLAB); 'cudagen' raises MATLAB's error for the missing
``decon_lucy_cuda_function``.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from petakit5d.core.forks import renew_in_child
from petakit5d.decon.defaults import ITERATIONS_DIFFERS
from petakit5d.decon.defaults import resolve as resolve_method
from petakit5d.decon.edges import (
    EDGE_ENDS_PARAM,
    EDGE_FILL_PARAM,
    EDGE_REACH_PARAM,
    EDGE_ZEROS_PARAM,
)
from petakit5d.decon.padding import FFT_PADDING_PARAM
from petakit5d.decon.spectra import GPU_SPECTRA_PARAM
from petakit5d.gpu.io import is_result, is_tile, releases_after
from petakit5d.jobs.resume import own_write, whole_temporary
from petakit5d.params import Param, register

__all__ = ["RLDeconResult", "rl_decon_file"]

_UNDEFINED = "MATLAB:UndefinedFunction"
_METHODS = ("original", "simplified", "omw", "cudagen")
_METHOD_VALIDATOR = "@(x) any(strcmp(x, {'original', 'simplified', 'omw', 'cudagen'}))"


class RLDeconResult(NamedTuple):
    """RLdecon's outputs: the decon result, the deskewed result (None after the rotation), the
    deskewed and rotated result, and the output of ``overlap_fcn`` (None where it didn't run)."""

    decon: np.ndarray | None
    ds: np.ndarray | None
    dsr: np.ndarray | None
    overlap_out: Any = None


def _undefined(name: str) -> Exception:
    from petakit5d.decon.rl import DeconError

    return DeconError(_UNDEFINED, f"Unrecognized function or variable '{name}'.")


def _defined(value: Any, name: str) -> Any:
    """a variable MATLAB reads: its undefined-variable error where it was never set"""
    if value is None:
        raise _undefined(name)
    return value


def _threads() -> int:
    from petakit5d.core.threads import resolve_threads

    return resolve_threads(None)


def _exist(path: str) -> bool:
    from petakit5d.jobs.files import exist

    return exist(path)


def _mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _mkdir_group(path: str) -> None:
    """mkdir and, off Windows, ``fileattrib(path, '+w', 'g')``"""
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)
        if os.name != "nt":
            from petakit5d.io.tiff import group_writable

            group_writable(path)


def _scalar(v: Any, default: float) -> float:
    a = np.asarray(v if v is not None else default, dtype=np.float64).reshape(-1)
    return float(a[0]) if a.size else default


def _flags3(v: Any) -> tuple[bool, bool, bool]:
    """save3Dstack: one flag or three"""
    a = [bool(x) for x in np.asarray(v).reshape(-1)]
    return (a[0],) * 3 if len(a) == 1 else (a[0], a[1], a[2])


def _read(path: str, threads: int) -> np.ndarray:
    """readtiff or readzarr by the extension; None for another one (MATLAB's data stays [])"""
    from petakit5d import io

    ext = os.path.splitext(path.rstrip("/\\"))[1]
    if ext in (".tif", ".tiff"):
        return io.read_tiff(path, num_threads=threads)
    if ext == ".zarr":
        return io.read_zarr(path, num_threads=threads)
    return None


# the read-ahead's tile in GPU memory for the next file (decon.file): one slot, taken once by
# that file's decon, dropped by the task loop otherwise
_staged: tuple[str, Any] | None = None
_staged_lock = threading.Lock()
renew_in_child(globals(), _staged_lock=threading.Lock)


def stage_tile(path: str, tile: Any) -> None:
    """keep ``tile`` (``gpu.tiff.DeviceTile``) for the decon of ``path`` (replaces another)"""
    global _staged
    with _staged_lock:
        old, _staged = _staged, (path, tile)
    if old is not None:
        old[1].drop()


def take_staged(path: str) -> Any:
    """the tile staged for ``path``, or None; the slot is empty afterwards either way"""
    global _staged
    with _staged_lock:
        st, _staged = _staged, None
    if st is None:
        return None
    if st[0] != path:
        st[1].drop()
        return None
    return st[1]


def drop_staged(keep: str | None = None) -> None:
    """drop the staged tile (unless it is for ``keep``)"""
    global _staged
    with _staged_lock:
        st = _staged
        if st is None or st[0] == keep:
            return
        _staged = None
    st[1].drop()


def _gpu_reader(path: str) -> Callable[..., Any] | None:
    """the GPU read of the file's format (``gpu.tiff.read_tile``, ``gpu.zarr.read_tile``), or
    None for another format"""
    ext = os.path.splitext(os.fspath(path).rstrip("/\\"))[1].lower()
    if ext in (".tif", ".tiff"):
        from petakit5d.gpu import tiff

        return tiff.read_tile
    if ext == ".zarr":
        from petakit5d.gpu import zarr

        return zarr.read_tile
    return None


def _gpu_tile(path: str, threads: int) -> Any:
    """the file as a tile in GPU memory (the read-ahead's, or read now), or None for the CPU read
    (``petakit5d.gpu.tiff``, ``petakit5d.gpu.zarr``; never in a forked child, where a staged tile
    is the parent's)"""
    from petakit5d.gpu import io as gpu_io

    if gpu_io._forked:
        return None
    tile = take_staged(path)
    if tile is not None and not tile.taken:
        return tile
    reader = _gpu_reader(path)
    return reader(path, num_threads=threads) if reader is not None else None


def _flip_z(a: np.ndarray, own: bool) -> np.ndarray:
    """MATLAB's ``flip(a, 3)``: z planes reversed (an image as it is); in place for an array of
    our own"""
    if a.ndim < 3 or a.shape[0] < 2:
        return a
    if not own or not a.flags.writeable or not a.flags.c_contiguous:
        return np.ascontiguousarray(a[::-1])
    n = a.shape[0]
    tmp = np.empty(a.shape[1:], dtype=a.dtype)
    for k in range(n // 2):
        tmp[...] = a[k]
        a[k] = a[n - 1 - k]
        a[n - 1 - k] = tmp
    return a


_ANY_HEAD = 1 << 16  # the host check's first piece (a usual tile answers at once)
_ANY_STEP = 1 << 20  # its later pieces, at most (in the CPU's caches; few calls per GB)


def _any_piece(p: np.ndarray) -> bool:
    """MATLAB's ``any`` of a piece: nonzero and not NaN (MATLAB's ``any`` ignores NaN; a complex
    element with a NaN part is NaN); temporaries of the piece's size only"""
    if p.dtype.kind in "fc":
        with np.errstate(invalid="ignore"):  # (NumPy warns on complex NaN compared)
            return bool(np.logical_and(p != 0, p == p).any())
    return bool(p.any())


def _any_nonzero(a: np.ndarray) -> bool:
    """MATLAB's ``any(a, 'all')``: subnormals and Inf count; -0 and NaN don't (MATLAB ignores
    NaN, so data of zeros and NaN are not deconvolved, as in MATLAB). On the GPU for a tile there;
    on the host by pieces in memory order, the first 65536 elements first and then growing
    pieces, returning at the first nonzero piece, with no full-size temporary"""
    if is_tile(a):
        from petakit5d.gpu import io as gpu_io

        return gpu_io.any_nonzero(a._a)
    if a.size == 0:
        return False
    if not (a.flags.c_contiguous or a.flags.f_contiguous):
        # (a view: slabs of its first axis of about _ANY_STEP elements, never a copy of the whole)
        step = max(1, _ANY_STEP // max(1, a.size // a.shape[0]))
        return any(_any_piece(a[k : k + step]) for k in range(0, a.shape[0], step))
    flat = a.ravel(order="K")  # (a view: its elements in memory order)
    n = flat.size
    k, step = 0, _ANY_HEAD
    while k < n:
        if _any_piece(flat[k : k + step]):
            return True
        k += step
        step = min(2 * step, _ANY_STEP)
    return False


def _single(a: np.ndarray, threads: int) -> np.ndarray:
    from petakit5d.kernels import ops

    if a.dtype == np.float32:
        return a
    return ops.convert(a, "single", num_threads=threads)


def _uint16(a: np.ndarray, threads: int) -> np.ndarray:
    from petakit5d.kernels import ops

    if a.dtype == np.uint16:
        return a
    return ops.convert(a, "uint16", num_threads=threads)


def _psf_dims(psf: np.ndarray) -> tuple[int, int, int]:
    """MATLAB's ``size(psf, 1 : 3)`` in (z, y, x)"""
    s = psf.shape
    if psf.ndim == 3:
        return s
    if psf.ndim == 2:
        return (1, *s)
    return (1, 1, max(1, psf.size)) if psf.ndim == 1 else (1, 1, 1)


def _image_size(input_fn: str, rawdata: np.ndarray | None) -> tuple[int, int, int]:
    """getImageSize of the file, or ``size(rawdata, 1 : 3)``, in (z, y, x)"""
    if input_fn:
        from petakit5d.io import get_image_size

        s = tuple(int(v) for v in get_image_size(input_fn))
        return s[:3]
    return _psf_dims(np.asarray(rawdata))


def _normalized(psf: np.ndarray, threads: int) -> np.ndarray:
    """``psf ./ decon_sum_double(psf)`` in the PSF's class (single, or double for a resampled or
    loaded double PSF)"""
    from petakit5d.core import dtypes
    from petakit5d.kernels import decon as K

    s = K.sum_double(psf, threads=threads)
    return np.ascontiguousarray(dtypes.rdivide(psf, s))


def _tmp_tiff(final: str, tag: str) -> str:
    return f"{final[:-4]}_{tag}.tif"


def _move(tmp: str, final: str) -> bool:
    """``movefile(tmp, final)`` of a result: a tiff replaces the file there (MATLAB's movefile);
    a zarr folder is renamed only where none is (MATLAB's movefile would move it into the
    existing folder): False if another one was there (ours is then removed)"""
    from petakit5d.jobs.publish import remove_path, rename_no_replace

    if not os.path.isdir(tmp):
        os.replace(tmp, final)
        return True
    if rename_no_replace(tmp, final):
        return True
    print(f"The result {final} exists, keep it.", flush=True)
    remove_path(tmp)
    return False


def _publish(write: Callable[[str], None], tmp: str, final: str, zarr: bool) -> None:
    """write the result to tmp and move it to final (``_move``); an existing zarr result is kept
    without writing it again"""
    if zarr and _exist(final):
        print(f"The result {final} exists, keep it.", flush=True)
        return
    if zarr:
        tmp = whole_temporary(tmp)
        with own_write(tmp):
            write(tmp)
    else:
        write(tmp)
    _move(tmp, final)


def _write(
    data: np.ndarray, path: str, zarr: bool, block_size, threads: int, timed: bool = True
) -> None:
    """the result as a zarr or an LZW tiff; a result in GPU memory (``gpu.io.DeviceResult``)
    written from there, or, where that fails, from a host copy by the CPU writer"""
    from petakit5d import io
    from petakit5d.gpu import io as gpu_io

    if is_result(data):
        if gpu_io.write_result(data, path, zarr, block_size, threads):
            return
        data = data.host()
    t0 = time.perf_counter()
    if zarr:
        io.write_zarr(data, path, block_size=block_size, num_threads=threads)
    else:
        io.write_tiff(data, path, num_threads=threads)
    # (the CPU writer's time: a timing for auto's write rule; not of a result that was never
    # deconvolved, an all-zero tile, say, which writes faster than data)
    if timed:
        gpu_io.note_cpu_write(
            "cppzarr" if zarr else "cpptiff", data, time.perf_counter() - t0, threads
        )


def _result_bytes(im_size, decon_bbox) -> int | None:
    """the bytes of a uint16 volume result of data of ``im_size`` cropped to ``decon_bbox``
    (None for an image, or a box this can't read: the decon decides)"""
    try:
        size = [int(v) for v in im_size]
        if len(size) != 3 or size[0] < 2:
            return None
        if decon_bbox is not None and len(decon_bbox) > 0:
            b = list(decon_bbox)
            lo = [0 if b[q] is None else int(b[q]) for q in range(3)]
            hi = [size[q] if b[q + 3] is None else int(b[q + 3]) for q in range(3)]
            size = [max(0, h - lo_) for lo_, h in zip(lo, hi, strict=True)]
        n = 2
        for v in size:
            n *= v
        return n
    except (TypeError, ValueError, IndexError):
        return None


def _write_sink(zarr: bool, output_fn: str, im_size=None, decon_bbox=None) -> Any:
    """``gpu.io.result_sink`` for a result this call writes (uint16, nothing after the decon
    needs it on the host) when the GPU write of its format can run here, else None (with one
    printed line when it should run but can't). Under ``PETAKIT5D_GPU_IO=required`` a write
    that should run but can't raises ``GPUWriteError``: before the decon when the result's size
    is known to be taken, else as the GPU decon hands its result over."""
    from petakit5d.gpu import io as gpu_io

    if not gpu_io.writes_on():
        return None
    if zarr:
        from petakit5d.gpu import zarr as gpu_zarr

        ok, why, failure = gpu_zarr.write_usable()
    else:
        from petakit5d.gpu import tiff as gpu_tiff

        ok, why, failure = gpu_tiff.write_usable("lzw")
    if ok:
        if gpu_io.mode() == "auto":
            # (auto's write rule, before the decon: the result stays in GPU memory only when it
            # is to be written from there; a result whose size isn't known here is written by
            # the CPU writer)
            nbytes = _result_bytes(im_size, decon_bbox)
            if nbytes is None or nbytes < gpu_io.min_bytes():
                return None
            if not gpu_io.plan_write("cppzarr" if zarr else "cpptiff", nbytes, _threads()):
                return None
        return gpu_io.result_sink("file")
    if not failure:
        return None
    text = f"{output_fn} is not written from GPU memory: {why} (PETAKIT5D_GPU_IO=required)"
    if gpu_io.mode() != "required":
        gpu_io._say_write(why)
        return None
    nbytes = _result_bytes(im_size, decon_bbox)
    if nbytes is not None and nbytes > 0 and nbytes >= gpu_io.min_bytes():
        raise gpu_io.GPUWriteError(text)

    def refuse(shape, dtype, nbytes):
        raise gpu_io.GPUWriteError(text)

    return gpu_io.result_sink("file", refuse)


def _save_mip(im: np.ndarray, mip_fn: str, mip_axis) -> None:
    from petakit5d.tools.mip import save_mip_frame

    save_mip_frame(im, mip_fn, axis=mip_axis)


def _prepare_psf(
    psf_fn: Any,
    *,
    psf_gen: bool,
    input_fn: str,
    psfgen_path: str | None,
    method: str,
    dz_psf: float,
    dz_data: float,
    im_size: tuple[int, int, int],
    loc_uuid: str,
    threads: int,
    task_dz: float | None = None,
    task_method: str | None = None,
) -> tuple[Any, str | None, np.ndarray | None]:
    """RLdecon's PSF block: (psf, psf file name without extension, the PSF before its crop to
    the data); psf None where MATLAB's stays undefined (not a file name). ``task_dz``
    (the decon tasks' ``task_psf``): the generated PSF is the decon wrapper's,
    ``<psf>_<task_method>.tif`` (the wrapper's RLMethod as given, in any case), made as the
    wrapper makes it at this z step if it is missing, and read instead of RLdecon's own (DC1);
    if it can't be made, RLdecon's own path runs, as MATLAB's."""
    from petakit5d import io
    from petakit5d.core.paths import fileparts
    from petakit5d.decon import psf as P

    if not isinstance(psf_fn, (str, os.PathLike)):
        return None, None, None
    psf_fn = os.fspath(psf_fn)
    _, psf_fsn, suffix = fileparts(psf_fn)
    if suffix == ".mat":
        from petakit5d.core.arrays import from_matlab
        from petakit5d.io.matfile import read_mat

        v = read_mat(psf_fn, "psf")
        if "psf" not in v:
            raise _undefined("psf")
        return from_matlab(np.asarray(v["psf"])), psf_fsn, None
    if suffix != ".tif":
        return np.zeros((0, 0), np.float64), psf_fsn, None  # MATLAB's dummy PSF []

    # (the tasks' generated PSF is the wrapper's file, named with its RLMethod as given; MATLAB's
    # RLdecon looks for the lower-case name, which is another file on a case-sensitive file
    # system. Without psf_gen the raw PSF is saved under MATLAB's lower-case name: not DC1's)
    name = method
    if task_dz is not None and task_method is not None and psf_gen:
        name = str(task_method)
    psfgen_fn = None
    if (psf_gen or input_fn) and psfgen_path:
        psfgen_fn = f"{psfgen_path}/{psf_fsn}_{name}.tif"
    psf = None
    there = psf_gen and psfgen_fn is not None and _exist(psfgen_fn)
    if psf_gen and psfgen_fn is not None and not there and task_dz is not None:
        # (a PSF the generation fails on, e.g. all zero: the error printed as MATLAB's catch
        # does, and RLdecon's own path below; a failed write or rename raises)
        _write_wrapper_psf(
            psf_fn, psfgen_path, psf_fsn, name, dz_psf, task_dz, threads, lenient=True
        )
        there = _exist(psfgen_fn)
    if there and task_dz is not None and task_method is not None and psf_gen:
        # (the tasks' default: a file that is not the wrapper's PSF, e.g. MATLAB's cropped 'OMW'
        # or a lone MATLAB task's own, is made again; DC1)
        _renew_task_psf(psf_fn, psfgen_path, psf_fsn, name, dz_psf, task_dz, threads)
    if there:
        print(f"Load existing generated PSF {psfgen_fn} for {psf_fn} ...", flush=True)
        if task_dz is not None and task_method is not None and psf_gen:
            # (the tasks' default: the wrapper's PSF or an error, never RLdecon's own; DC1)
            psf = _single(np.asarray(P.read_tiff_retrying(psfgen_fn)), threads)
            psf_gen = False
        else:
            try:
                psf = _single(np.asarray(P.read_tiff_cached(psfgen_fn)), threads)
                psf_gen = False
            except Exception as e:  # noqa: BLE001 (MATLAB's catch: disp(ME), read the raw PSF)
                print(e, flush=True)
    if psf is None:
        print(f"Load PSF {psf_fn} ...", flush=True)
        psf = _single(io.read_tiff(psf_fn, num_threads=threads), threads)
    full = None
    try:
        if psf_gen:
            print(f"PSF generation for {psf_fn} ...", flush=True)
            psf = P.generate_psf(psf, dz_psf, dz_data, 1.5, "masked", threads=threads)
            if method != "omw":
                psf = P.crop_psf_support(psf)
        if psf.ndim in (2, 3):
            full = psf
            psf = P.crop_psf_to_data(psf, im_size)
        if input_fn and not _exist(psfgen_fn):
            from petakit5d.jobs.publish import remove_path, rename_no_replace

            tmp = f"{psfgen_path}/{psf_fsn}_{loc_uuid}.tif"
            io.write_tiff(psf, tmp, num_threads=threads)
            if not rename_no_replace(tmp, psfgen_fn):
                remove_path(tmp)
    except Exception as e:  # noqa: BLE001 (MATLAB's catch: disp(ME), the PSF as far as it got)
        print(e, flush=True)
    return psf, psf_fsn, full


def wrapper_psf(
    raw: Any, dz_psf: float, dz: float, method: str, *, threads=None, matlab_quirks: bool = False
) -> np.ndarray:
    """XR_decon_data_wrapper's generated PSF: ``psf_gen_new(single(raw), dz_psf, dz, 1.5,
    'masked')``, the data's z step ``dz`` as it is (whatever ``skewed``, the deskew and the
    rotation), cropped to its support for methods other than OMW, whatever the name's case
    (parity row DC1); ``matlab_quirks``: MATLAB's case-sensitive test, which crops 'OMW' too"""
    from petakit5d.core import dtypes
    from petakit5d.decon import psf as P

    raw = np.ascontiguousarray(dtypes.single(raw))
    psf = P.generate_psf(raw, float(dz_psf), float(dz), 1.5, "masked", threads=threads)
    if (method if matlab_quirks else str(method).lower()) != "omw":
        psf = P.crop_psf_support(psf)
    return psf


# the decon tasks' check of an existing PSF or OMW back projector file (default mode, DC1): the
# file is the one this task would make if its relative L2 difference from it is at most this.
# Measured: the same PSF made by MATLAB (the exact backend's bits) and on the permissive backend
# differs by at most 5.4e-8 (the PSF) and 2.3e-7 (the back projector); PSFs that differ only in
# a 5% noise by at least 0.011 (the PSF) and 0.044 (the back projector), other widths by 0.3; see
# decon.md, DC1
FILE_CHECK_REL_L2 = 1e-4

# (file, its mtime and size, what it is checked against) -> the file passed the check
_CHECKED: dict[tuple, bool] = {}
_CHECKED_LOCK = threading.Lock()
renew_in_child(globals(), _CHECKED_LOCK=threading.Lock)


def _vol3(a: Any) -> np.ndarray:
    """a 2D or 3D array as (z, y, x) (a one-plane volume reads back from its tiff as (y, x))"""
    a = np.asarray(a)
    return a.reshape(_psf_dims(a))


def same_content(a: Any, b: Any, rel_l2: float = FILE_CHECK_REL_L2) -> bool:
    """whether ``a`` is ``b`` within a relative L2 difference (shapes compared on three axes)"""
    a3, b3 = _vol3(a), _vol3(b)
    if a3.shape != b3.shape:
        return False
    a64 = a3.astype(np.float64).ravel()
    b64 = b3.astype(np.float64).ravel()
    if not (np.all(np.isfinite(a64)) and np.all(np.isfinite(b64))):
        return False
    nb = float(np.sqrt(np.dot(b64, b64)))
    d = a64 - b64
    nd = float(np.sqrt(np.dot(d, d)))
    return nd <= rel_l2 * nb if nb > 0 else nd == 0


def _file_key(path: str, what: tuple) -> tuple | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size, what)


def _checked(key: tuple | None, test: Callable[[], bool]) -> bool:
    """``test()``, once per process for an unchanged file"""
    if key is not None:
        with _CHECKED_LOCK:
            if key in _CHECKED:
                return _CHECKED[key]
    ok = bool(test())
    if key is not None:
        with _CHECKED_LOCK:
            if len(_CHECKED) > 256:
                _CHECKED.clear()
            _CHECKED[key] = ok
    return ok


def _warn_stale(message: str, identifier: str) -> None:
    w = UserWarning(message)
    w.identifier = identifier
    warnings.warn(w, stacklevel=3)


def _renew_task_psf(psf_fn, folder, psf_fsn, name, dz_psf, dz, threads) -> None:
    """the decon tasks' default mode (DC1): an existing ``<folder>/<psf_fsn>_<name>.tif`` that
    is not the wrapper's PSF (``wrapper_psf``, the default crop rule) within
    ``FILE_CHECK_REL_L2`` is made again under a temporary name and replaces it (warning
    ``petakit5d:decon:stalePsf``). A PSF the generation fails on leaves the file as it is."""
    from petakit5d import io
    from petakit5d.core.ids import get_uuid
    from petakit5d.decon import psf as P
    from petakit5d.jobs.publish import remove_path

    final = f"{folder}/{psf_fsn}_{name}.tif"
    want: list[np.ndarray] = []

    def test() -> bool:
        try:
            raw = io.read_tiff(psf_fn, num_threads=threads)
            want.append(wrapper_psf(raw, dz_psf, dz, name, threads=threads))
        except Exception as e:  # noqa: BLE001 (MATLAB's catch: the file is read as it is)
            print(e, flush=True)
            return True
        return same_content(P.read_tiff_retrying(final), want[0])

    try:
        st = os.stat(psf_fn)
        raw_id: tuple = (os.path.abspath(psf_fn), st.st_mtime_ns, st.st_size)
    except OSError:
        raw_id = (psf_fn,)
    if _checked(_file_key(final, ("psf", raw_id, float(dz_psf), float(dz), name)), test):
        return
    _warn_stale(
        f"The generated PSF {final} is not the decon wrapper's PSF of {psf_fn}; it is made again.",
        "petakit5d:decon:stalePsf",
    )
    tmp = f"{folder}/{psf_fsn}_{get_uuid()}.tif"
    try:
        io.write_tiff(want[0], tmp, num_threads=threads)
    except BaseException:
        remove_path(tmp)
        raise
    os.replace(tmp, final)


def bp_shapes(psf_full: Any, data_shapes) -> set[tuple[int, int, int]]:
    """the shapes a back projector of this PSF has in a file whose frames or batches have these
    (z, y, x) shapes: the PSF's own, and the PSF cropped to each (``crop_psf_to_data``)"""
    full = _psf_dims(np.asarray(psf_full))
    out = {tuple(full)}
    for s in data_shapes:
        d = tuple(int(v) for v in s)
        d = (1,) * (3 - len(d)) + d
        out.add(tuple(min(p, n) for p, n in zip(full, d, strict=True)))
    return out


def _bp_check(
    psf_full: np.ndarray, kw: dict, bp_path: str, shapes: set[tuple[int, int, int]]
) -> Callable[[np.ndarray], bool]:
    """the decon tasks' default mode (DC1): whether a back projector read from the folder is
    the one of this PSF for this file: one of ``shapes`` (``bp_shapes``: the PSF as it is or
    cropped to a frame or batch of the file, which MATLAB's batches and frames reuse from the
    first one) and, within ``FILE_CHECK_REL_L2``, the back projector of the PSF cropped to it"""
    from petakit5d.decon import backprojector as B
    from petakit5d.decon import psf as P

    full = _vol3(psf_full)
    what = (
        "bp",
        hashlib.sha256(np.ascontiguousarray(full, dtype=np.float32).tobytes()).hexdigest(),
        full.shape,
        kw["wiener_alpha"],
        kw["otf_cum_thresh"],
        kw["skewed"],
        kw["hann_win_bounds"],
        tuple(sorted(shapes)),
    )

    def check(b: np.ndarray) -> bool:
        b3 = _vol3(b)

        def test() -> bool:
            if tuple(b3.shape) not in shapes:
                return False
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cut = P.crop_psf_to_data(full, b3.shape)
            want = B.generate_backprojector(
                cut,
                kw["wiener_alpha"],
                kw["skewed"],
                kw["otf_cum_thresh"],
                hann_win_bounds=kw["hann_win_bounds"],
            ).b_omw
            return same_content(b3, want)

        return _checked(_file_key(bp_path, what), test)

    return check


def make_task_psf(psf_fn: Any, decon_path: str, method: str, dz_psf, dz, *, threads=None) -> bool:
    """The decon tasks' generated PSF ``<decon_path>/psfgen/<psf>_<method>.tif`` (the name the
    wrapper writes and their RLdecon reads: ``method`` is the wrapper's RLMethod as given), made
    as XR_decon_data_wrapper makes it (``wrapper_psf``) if it is missing.
    ``rl_decon_file`` with ``task_psf`` calls this where RLdecon would generate its own PSF
    (parity row DC1). For a tiff PSF and a result folder only. Written under a temporary name and
    renamed into place unless another writer was first. Returns whether it wrote it."""
    from petakit5d.core.paths import fileparts

    if not isinstance(psf_fn, (str, os.PathLike)) or not decon_path:
        return False
    psf_fn = os.fspath(psf_fn)
    _, psf_fsn, suffix = fileparts(psf_fn)
    if suffix != ".tif":
        return False
    folder = f"{os.fspath(decon_path)}/psfgen/"
    return _write_wrapper_psf(psf_fn, folder, psf_fsn, method, dz_psf, dz, threads)


def _write_wrapper_psf(psf_fn, folder, psf_fsn, method, dz_psf, dz, threads, lenient=False) -> bool:
    """``<folder>/<psf_fsn>_<method>.tif`` as the wrapper writes it, unless it is there (a
    temporary name, removed if the write fails or another writer was first). ``lenient``: an
    error of the generation is printed (MATLAB's catch) and nothing is written; errors of the
    read, the write and the rename always raise."""
    from petakit5d import io
    from petakit5d.core.ids import get_uuid
    from petakit5d.jobs.publish import remove_path, rename_no_replace

    final = f"{folder}/{psf_fsn}_{method}.tif"
    if _exist(final):
        return False
    print(f"PSF generation for {psf_fn} ...", flush=True)
    raw = io.read_tiff(psf_fn, num_threads=threads)
    try:
        psf = wrapper_psf(raw, dz_psf, dz, method, threads=threads)
    except Exception as e:
        if not lenient:
            raise
        print(e, flush=True)
        return False
    _mkdir(folder)
    tmp = f"{folder}/{psf_fsn}_{get_uuid()}.tif"
    try:
        io.write_tiff(psf, tmp, num_threads=threads)
    except BaseException:
        remove_path(tmp)
        raise
    if not rename_no_replace(tmp, final):
        remove_path(tmp)
        return False
    return True


def _backprojector(
    psf, psfgen_path, psf_fsn, psf_fn, im_size, kw, psf_full=None, shapes=None
) -> np.ndarray:
    """the OMW back projector, from (or into) the psfgen folder; made without its files where
    there is no folder (data in memory without an output file). ``psf_full`` (the decon tasks'
    default mode, DC1: the PSF before its crop to the data): a back projector in the folder that
    is not one of this PSF (``_bp_check``) is made again"""
    from petakit5d.decon import backprojector as B
    from petakit5d.decon import psf as P

    if psf is None:
        raise _undefined("psf")
    bp_name = ""
    if psfgen_path and psf_full is not None:
        bp_name = B.backprojector_file_names(
            psfgen_path,
            _defined(psf_fsn, "psfFsn"),
            kw["wiener_alpha"],
            kw["otf_cum_thresh"],
            kw["hann_win_bounds"],
        )["bp"]
    if not psfgen_path:
        b = B.generate_backprojector(
            psf,
            kw["wiener_alpha"],
            kw["skewed"],
            kw["otf_cum_thresh"],
            hann_win_bounds=kw["hann_win_bounds"],
        ).b_omw
    else:
        b = B.omw_backprojector_files(
            psf,
            psfgen_path,
            _defined(psf_fsn, "psfFsn"),
            kw["wiener_alpha"],
            kw["otf_cum_thresh"],
            kw["skewed"],
            kw["hann_win_bounds"],
            os.fspath(psf_fn),
            check=None if psf_full is None else _bp_check(psf_full, kw, bp_name, shapes),
        ).b_omw
    return P.crop_psf_to_data(np.asarray(b), im_size)


def _decon_call(rawdata, psf, psf_b, n_iter, method, kw, threads):
    """the switch of RLdecon's methods: (result, err_mat or None, iterations, overlap output)"""
    from petakit5d.decon import rl
    from petakit5d.decon.spectra import by_size, half_on_gpu

    common = {
        "background": kw["background"],
        "use_gpu": kw["use_gpu"],
        "save_16bit": kw["save_16bit"],
        "damp_factor": kw["damp_factor"],
        "scale_factor": kw["scale_factor"],
        "decon_offset": kw["decon_offset"],
        "bbox": kw["decon_bbox"],
        "edge_erosion": kw["edge_erosion"],
        "debug": kw["debug"],
        "debug_folder": kw["debug_folder"],
        "save_step": kw["save_step"],
        "overlap_fcn": kw["overlap_fcn"],
        "fft_padding": kw["fft_padding"],
        "edge_fill": kw["edge_fill"],
        "edge_reach": kw["edge_reach"],
        "edge_zeros": kw["edge_zeros"],
        "edge_ends": kw["edge_ends"],
    }
    if kw["use_gpu"] is not False and half_on_gpu(
        kw["gpu_spectra"], method, rawdata, kw["debug"], kw["background"]
    ):
        common["use_mex"] = True
    if method == "simplified":
        r = _registered(rl.decon_lucy, (rawdata, psf, n_iter), common)
        return r.decon, r.err_mat, r.iterations, r.overlap_out
    if method == "omw":
        fn = common["overlap_fcn"]
        if callable(fn):  # (a decon that the caller's function makes keeps its own layout)

            def outside() -> Any:
                with by_size(False):
                    return fn()

            common["overlap_fcn"] = outside
        with by_size():  # (which axis half spectra on a GPU are halved along)
            r = _registered(rl.decon_lucy_omw, (rawdata, psf, psf_b, n_iter), common)
        return r.decon, r.err_mat, None, r.overlap_out
    if method == "original":
        from petakit5d.decon.other_methods import rl_decon_original

        dec = rl_decon_original(rawdata, psf, n_iter, decon_bbox=kw["decon_bbox"], threads=threads)
        return dec, None, None, None
    # 'cudagen', the only other method the arguments let through
    from petakit5d.decon.rl import DeconError

    raise DeconError(
        _UNDEFINED,
        "Undefined function 'decon_lucy_cuda_function' for input arguments of type 'single'.",
    )


def _registered(fn: Callable[..., Any], args: tuple, kw: dict) -> Any:
    """``fn(*args, **kw)`` of a registered decon function; a tile in GPU memory as the data goes
    past the registry's checks (which take NumPy arrays): they check a stand-in of its shape and
    class, and the function gets the tile"""
    if not is_tile(args[0]):
        return fn(*args, **kw)
    spec = fn.__pk5d_spec__
    bound = spec.bind_python((args[0].stand_in(), *args[1:]), kw)
    bound["i"] = args[0]
    return spec.func(**bound)


def _scale(dec: np.ndarray, scale: float) -> np.ndarray:
    from petakit5d.core import dtypes

    return np.asarray(dtypes.times(dec, scale))


def _apply_mask_file(dec: np.ndarray, mask_fn: str, threads: int, file: str = "") -> np.ndarray:
    """``deconvolved .* cast(mask > 0, class(deconvolved))`` of the eroded-mask zarr (``file``: the
    deconvolved file, for the error when the mask is gone)"""
    from petakit5d import io
    from petakit5d.decon.erosion import read_mask

    m = read_mask(mask_fn, file, lambda fn: io.read_zarr(fn, num_threads=threads))
    if m.shape != dec.shape and m.squeeze().shape != dec.squeeze().shape:
        from petakit5d.decon.rl import DeconError

        raise DeconError(
            "MATLAB:sizeDimensionsMustMatch", "Arrays have incompatible sizes for this operation."
        )
    keep = (m > 0).reshape(dec.shape)
    out = dec if dec.flags.writeable else dec.copy()
    np.multiply(out, keep.astype(out.dtype), out=out)
    return out


def _subtract_background(raw: np.ndarray, background: Any, threads: int) -> np.ndarray:
    """``max(single(rawdata) - Background, 0)`` (Background [] errors as MATLAB's empty operand)"""
    from petakit5d.decon import rl

    b = np.asarray(background) if background is not None else np.zeros((0, 0))
    if b.size == 0:
        from petakit5d.decon.rl import DeconError

        raise DeconError(
            "MATLAB:sizeDimensionsMustMatch", "Arrays have incompatible sizes for this operation."
        )
    x = _single(raw, threads)
    scalar, bg = rl._background(background)
    return rl._subtract_background(x, scalar, bg, threads, inplace=x is not raw)


def _crop(a: np.ndarray, box) -> np.ndarray:
    from petakit5d.decon.rl import _crop as crop

    return crop(a, box)


def _info_files(info_path: str, out_fsn: str, err_mat, n_iter, fix_iter, err_thresh, debug, k):
    from petakit5d.io.matfile import save_ascii, write_mat

    _mkdir(info_path)
    info_fn = f"{info_path}/{out_fsn}_info.mat"
    write_mat(
        info_fn,
        {
            "err_mat": np.asarray(err_mat, np.float64),
            "nIter": float(n_iter),
            "fixIter": bool(fix_iter),
            "errThresh": np.asarray(
                np.zeros((0, 0)) if err_thresh is None else err_thresh, np.float64
            ),
            "debug": bool(debug),
        },
    )
    save_ascii(f"{info_fn[:-8]}actual_iterations_{int(k)}.txt", float(k))


def _volume_out(v):
    from petakit5d.core.arrays import to_matlab

    return np.zeros((0, 0)) if v is None else to_matlab(v)


def _matlab_out(r: RLDeconResult):
    return (_volume_out(r.decon), _volume_out(r.ds), _volume_out(r.dsr), r.overlap_out)


@register(
    "RLdecon",
    Param("inputFn", None, "Input file (tiff or zarr); '' for data in rawdata."),
    Param("outputFn", None, "Result file; '' to only return the result."),
    Param("PSFfn", None, "PSF file (tiff, or a .mat file with the variable psf).", py="psf_fn"),
    Param("xyPixelSize", "@isnumeric", "Pixel size (um)."),
    Param("dz", "@isnumeric", "Scan step (um)."),
    Param("dzPSF", "@isnumeric", "z step of the PSF (um)."),
    Param(
        "rawdata", "@isnumeric", "Data (z, y, x) used instead of reading inputFn.", convert="volume"
    ),
    Param("nTapering", "@isnumeric", "Edge tapering in x-y (edgetaper; not ported)."),
    Param("save16bit", "@islogical", "Results in uint16 (else single).", convert="same"),
    Param("objectiveScan", "@islogical", "Objective scan data (rotation without deskew)."),
    Param("Deskew", "@islogical", "Deskew the result."),
    Param("Rotate", "@islogical", "Rotate the result (with the deskew for sample scans)."),
    Param("DSRCombined", "@islogical", "Deskew and rotate in one step."),
    Param("Reverse", "@islogical", "Reverse scan direction."),
    Param("SkewAngle", "@isnumeric", "Skew angle (degrees)."),
    Param("flipZstack", "@islogical", "Flip the data in z first."),
    Param("interpMethod", "@(x) any(strcmpi(x, {'cubic', 'linear'}))", "Interpolation."),
    Param("Crop", "@islogical", "Crop of the separate deskew."),
    Param("xStepThresh", "@isnumeric", "x step above which the combined path interpolates."),
    Param(
        "Background", "@isnumeric", "Background ([]: 0 for 'simplified' and 'omw').", convert="same"
    ),
    Param(
        "Resample",
        "@isnumeric",
        "Resample factor of the combined deskew and rotation (z, y, x).",
        convert="resample_xyz",
    ),
    Param(
        "DeconIter",
        "@isnumeric",
        "Number of iterations (None: 2 for OMW, 15 for the other methods).",
        matlab_default="15",
        differs=ITERATIONS_DIFFERS,
    ),
    Param("RLMethod", _METHOD_VALIDATOR, "'omw', 'simplified', 'original' or 'cudagen'."),
    Param("wienerAlpha", "@isnumeric", "Wiener alpha of the OMW back projector."),
    Param("OTFCumThresh", "@isnumeric", "OTF cumulative sum threshold (OMW)."),
    Param("hannWinBounds", "@isnumeric", "Apodization range of the distance matrix (OMW)."),
    Param("skewed", "@(x) isempty(x) || islogical(x)", "Decon in skewed space (None: automatic)."),
    Param("fixIter", "@islogical", "Fixed number of iterations (saved in the info file)."),
    Param("errThresh", "@isnumeric", "Error threshold (saved in the info file)."),
    Param("saveZarr", "@islogical", "Save results as zarr."),
    Param("blockSize", "@isnumeric", "Block size (z, y, x) of zarr results.", convert="size_yxz"),
    Param("dampFactor", "@isnumeric", "Damp factor of the result."),
    Param("scaleFactor", "@isnumeric", "Scale factor of the result ([]: 1)."),
    Param("deconOffset", "@isnumeric", "Offset of the result.", convert="same"),
    Param("EdgeErosion", "@isnumeric", "Erosion of the edges of the mask of nonzero data."),
    Param("ErodeMaskfile", "@ischar", "Eroded mask zarr used instead of the erosion."),
    Param("deconBbox", "@isnumeric", "Box (z0, y0, x0, z1, y1, x1) of the result.", convert="bbox"),
    Param("debug", "@islogical", "Save the iterations' estimates."),
    Param("saveStep", "@isnumeric", "Save an estimate every saveStep iterations (debug)."),
    Param(
        "useGPU",
        "@(x) isempty(x) || islogical(x)",
        "True: on a GPU (an error if none is usable); False: the CPU; None: a GPU if one is "
        "usable.",
    ),
    Param(
        "save3Dstack",
        "@(x) islogical(x) && (numel(x) == 1 || numel(x) == 3)",
        "Save the (decon, DS, DSR) stacks.",
        convert="same",
        py="save_3d_stack",
    ),
    Param(
        "mipAxis", "@(x) isnumeric(x) && numel(x) == 3", "MIP axes (z, y, x).", convert="flags_yxz"
    ),
    Param("psfGen", "@islogical", "Generate the PSF (psf_gen) or use it as it is."),
    Param("uuid", "@ischar", "uuid of the temporary names."),
    Param(
        "overlapFcn",
        "@(x) isempty(x) || isa(x, 'function_handle')",
        "Function run on the CPU while the GPU deconvolves; its output is returned.",
    ),
    Param(
        "task_psf",
        None,
        "Read the decon wrapper's generated PSF psfgen/<psf>_<RLMethod>.tif, made as the "
        "wrapper does (at dz; cropped unless the method is OMW, in any case) if it is missing, "
        "instead of RLdecon's own at dz sind(SkewAngle); "
        "True, or the wrapper's RLMethod as given (its file's name, in any case). The decon "
        "tasks set it (decon.md DC1).",
        python_only=True,
    ),
    Param(
        "file_shapes",
        None,
        "With task_psf: the (z, y, x) shapes of the other frames or batches of the file (the "
        "large-file functions set them); an OMW back projector in psfgen/ is reused only for the "
        "PSF as it is or cropped to the data or one of them (decon.md DC1).",
        python_only=True,
    ),
    FFT_PADDING_PARAM,
    GPU_SPECTRA_PARAM,
    EDGE_FILL_PARAM,
    EDGE_REACH_PARAM,
    EDGE_ZEROS_PARAM,
    EDGE_ENDS_PARAM,
    task="R05",
    matlab_out=_matlab_out,
)
@releases_after  # (cpp-tiff's GPU read buffers given back at the end of an outermost call)
def rl_decon_file(
    input_fn,
    output_fn,
    psf_fn,
    xy_pixel_size,
    dz,
    dz_psf,
    *,
    rawdata=None,
    n_tapering=0,
    save_16bit=True,
    objective_scan=False,
    deskew=False,
    rotate=False,
    dsr_combined=True,
    reverse=False,
    skew_angle=32.45,
    flip_zstack=False,
    interp_method="linear",
    crop=False,
    x_step_thresh=2,
    background=None,
    resample=None,
    decon_iter=None,
    rl_method="omw",
    wiener_alpha=0.005,
    otf_cum_thresh=0.9,
    hann_win_bounds=(0.8, 1),
    skewed=None,
    fix_iter=True,
    err_thresh=None,
    save_zarr=False,
    block_size=(256, 256, 256),
    damp_factor=1,
    scale_factor=None,
    decon_offset=0,
    edge_erosion=0,
    erode_maskfile="",
    decon_bbox=None,
    debug=False,
    save_step=5,
    use_gpu=None,
    save_3d_stack=(True, True, True),
    mip_axis=(1, 0, 0),
    psf_gen=True,
    uuid="",
    overlap_fcn=None,
    task_psf: bool | str = False,
    file_shapes=None,
    fft_padding: str | None = None,
    gpu_spectra: str | None = None,
    edge_fill: str | None = None,
    edge_reach: Any = None,
    edge_zeros: str | None = None,
    edge_ends: Any = None,
) -> RLDeconResult:
    """Deconvolve a file (or ``rawdata``) and deskew and rotate the result (RLdecon): see the
    module. Arrays are (z, y, x); boxes, sizes and MIP axes in (z, y, x)."""
    # (the method's iterations, DC3: 2 for OMW, MATLAB's default method here)
    rl_method, decon_iter = resolve_method(rl_method, decon_iter)
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.paths import fileparts
    from petakit5d.decon.padding import check_fft_padding
    from petakit5d.decon.spectra import check_gpu_spectra
    from petakit5d.matlabcompat.elementary import sind

    t = _threads()
    input_fn = os.fspath(input_fn) if input_fn else ""
    output_fn = os.fspath(output_fn) if output_fn else ""
    fft_padding = check_fft_padding(fft_padding)
    # (inputParser's check of RLMethod: before anything is read or written)
    if not (isinstance(rl_method, str) and rl_method in _METHODS):
        from petakit5d.params.spec import MatlabArgumentError

        raise MatlabArgumentError(
            "The value of 'RLMethod' is invalid. It must satisfy the function: "
            "@(x)any(strcmp(x,{'original','simplified','omw','cudagen'})).",
            "MATLAB:InputParser:ArgumentFailedValidation",
        )
    method = str(rl_method)
    from petakit5d.decon.edges import check_edge_fill

    gpu_spectra = check_gpu_spectra(gpu_spectra, method)
    edge_fill = check_edge_fill(edge_fill, method)
    if n_tapering is not None and _scalar(n_tapering, 0) > 0:
        raise NotImplementedError(
            "nTapering (MATLAB's fspecial and edgetaper) is not ported; no caller of RLdecon "
            "sets it"
        )

    angle = abs(float(skew_angle))
    dz = float(dz)
    xy = float(xy_pixel_size)
    dz_ratio = float(sind(angle)) if not objective_scan else 1.0
    z_aniso = dz_ratio * dz / xy
    if not uuid:
        uuid = get_uuid()
    loc_uuid = get_uuid()

    fsname = None
    if input_fn:
        data_path, fsname, _ = fileparts(input_fn)
    out_fsn = None
    if output_fn:
        decon_path, out_fsn, _ = fileparts(output_fn)
        # in memory (rawdata), the results are named after the output file
        if not input_fn:
            fsname = out_fsn
    elif input_fn:
        decon_path = f"{data_path}/matlab_decon/"
    else:
        # in memory without an output file: no folder (nothing is saved)
        decon_path = ""
    ext = ".zarr" if save_zarr else ".tif"

    save3 = list(_flags3(save_3d_stack))
    exists = [False, False, False]
    deskew, rotate, dsr_combined = bool(deskew), bool(rotate), bool(dsr_combined)
    # rotation without deskew (the decon wrapper's deconRotate) is the combined deskew and
    # rotation for sample scans
    if not deskew and rotate and not objective_scan:
        deskew = dsr_combined = True
    ds_path = ds_fn = dsr_path = dsr_fn = None
    if deskew:
        if not dsr_combined:
            ds_path = f"{decon_path}/DS/"
            ds_fn = f"{ds_path}/{_defined(out_fsn, 'outFsn')}{ext}"
        if rotate:
            dsr_path = f"{decon_path}/DSR/"
            dsr_fn = f"{dsr_path}/{_defined(out_fsn, 'outFsn')}{ext}"
    if objective_scan:
        deskew = False
        if rotate:
            dsr_path = f"{decon_path}/Rotated/"
            dsr_fn = f"{dsr_path}/{_defined(out_fsn, 'outFsn')}{ext}"
    if not deskew or dsr_combined:
        save3[1] = False
        exists[1] = True
    if not rotate:
        save3[2] = False
        exists[2] = True
    if save3[0] and _exist(output_fn):
        exists[0] = True
    if save3[1] and _exist(ds_fn):
        exists[1] = True
    if save3[2] and _exist(dsr_fn):
        exists[2] = True
    if all(exists) or (not save3[0] and (deskew or rotate) and all(exists[1:])):
        print(
            f"The output file(s) {output_fn} and related files already exist, skip the processing!",
            flush=True,
        )
        return RLDeconResult(None, None, None, None)

    if input_fn:
        im_size = _image_size(input_fn, None)
    else:
        if rawdata is None:
            raise ValueError("RLdecon needs an input file or rawdata")
        im_size = _image_size("", rawdata.stand_in() if is_tile(rawdata) else rawdata)

    # (without a folder, the PSF and the back projector are made without their files)
    psfgen_path = ""
    if (psf_gen or input_fn or method == "omw") and decon_path:
        psfgen_path = f"{decon_path}/psfgen/"
        _mkdir(psfgen_path)

    psf, psf_fsn, psf_full = _prepare_psf(
        psf_fn,
        psf_gen=bool(psf_gen),
        input_fn=input_fn,
        psfgen_path=psfgen_path,
        method=method,
        dz_psf=float(dz_psf),
        dz_data=dz * dz_ratio,
        im_size=im_size,
        loc_uuid=loc_uuid,
        threads=t,
        task_dz=dz if task_psf else None,
        task_method=task_psf if isinstance(task_psf, str) else None,
    )
    opts = {
        "wiener_alpha": float(wiener_alpha),
        "otf_cum_thresh": float(otf_cum_thresh),
        "skewed": skewed,
        "hann_win_bounds": tuple(float(v) for v in np.asarray(hann_win_bounds).reshape(-1)),
    }
    psf_b = None
    if method == "omw":
        # (the tasks' default mode: a back projector of another PSF, left by a run with another
        # PSF, e.g. MATLAB's on Linux with 'OMW', is made again; DC1)
        full = psf_full if task_psf and psf is not None else None
        shapes = None
        if full is not None:
            shapes = bp_shapes(full, [im_size, *(file_shapes or ())])
        psf_b = _backprojector(psf, psfgen_path, psf_fsn, psf_fn, im_size, opts, full, shapes)

    n_iter = _scalar(decon_iter, 15)
    own = False
    raw = None
    if rawdata is None:
        # a tiff or zarr read into GPU memory for a decon on the GPU (petakit5d.gpu.tiff and
        # petakit5d.gpu.zarr: when they can)
        if (
            use_gpu is not False
            and method in ("omw", "simplified")
            and not flip_zstack
            and n_iter >= 1
            and not exists[0]
        ):
            raw = _gpu_tile(input_fn, t)
        if raw is None:
            raw = _read(input_fn, t)
        if raw is None:
            raise ValueError(f"RLdecon reads tiff and zarr files, not {input_fn}")
        own = True
    else:
        # (a batch read into GPU memory, gpu.zarr.read_box, by the block tasks: as it is)
        raw = rawdata if is_tile(rawdata) else np.asarray(rawdata)
    if flip_zstack:
        raw = _flip_z(raw, own)
    if method not in ("omw", "simplified"):
        raw = _subtract_background(raw, background, t)

    # (a mask that is named but gone is waited for, then an error; DC12)
    use_mask_file = _scalar(edge_erosion, 0) > 0 and bool(erode_maskfile)
    decon = ds = dsr = None
    err_mat = None
    iterations = None
    overlap_out = None
    deconvolved = True  # (False: the result is the raw data, not timed for the write rule)
    if not exists[0]:
        if n_iter > 0 and _any_nonzero(raw):
            if use_mask_file:
                from petakit5d.decon.erosion import wait_for_mask

                wait_for_mask(str(erode_maskfile), input_fn or output_fn)
            print(f"Deconvolution for frame {input_fn} with {method} Method ...", flush=True)
            sf = 1.0 if scale_factor is None or np.size(scale_factor) == 0 else scale_factor
            if psf is None:
                raise _undefined("psf")
            psf = _normalized(psf, t)
            n_save = save_step
            if debug:
                if fsname is None:
                    raise _undefined("fsname")
                debug_folder = f"{decon_path}/{fsname}_debug/"
                _mkdir(debug_folder)
                n_save = min(_scalar(save_step, 5), n_iter)
            else:
                debug_folder = "/tmp/"
            kw = {
                "background": background,
                "use_gpu": use_gpu,
                "save_16bit": bool(save_16bit),
                "damp_factor": damp_factor,
                "scale_factor": sf,
                "decon_offset": decon_offset,
                "decon_bbox": decon_bbox,
                "edge_erosion": 0 if use_mask_file else edge_erosion,
                "debug": bool(debug),
                "debug_folder": debug_folder,
                "save_step": n_save,
                "overlap_fcn": overlap_fcn,
                "fft_padding": fft_padding,
                "gpu_spectra": gpu_spectra,
                "edge_fill": edge_fill,
                "edge_reach": edge_reach,
                "edge_zeros": edge_zeros,
                "edge_ends": edge_ends,
            }
            # the result written from GPU memory where nothing after the decon needs it on the
            # host (gpu.io's result sink; petakit5d.gpu.zarr and petakit5d.gpu.tiff decide)
            sink = None
            if (
                use_gpu is not False
                and method in ("omw", "simplified")
                and bool(save_16bit)
                and save3[0]
                and output_fn
                and not deskew
                and not rotate
                and not use_mask_file
            ):
                sink = _write_sink(bool(save_zarr), output_fn, im_size, decon_bbox)
            if sink is None:
                decon, err_mat, iterations, overlap_out = _decon_call(
                    raw, psf, psf_b, decon_iter, method, kw, t
                )
            else:
                with sink:
                    decon, err_mat, iterations, overlap_out = _decon_call(
                        raw, psf, psf_b, decon_iter, method, kw, t
                    )
            raw = None
            if method not in ("simplified", "omw") and _scalar(sf, 1) != 1:
                decon = _scale(decon, sf)
            if use_mask_file:
                decon = _apply_mask_file(decon, str(erode_maskfile), t, input_fn or output_fn)
        else:
            deconvolved = False
            decon = raw.to_host() if is_tile(raw) else raw
            if decon_bbox is not None and len(decon_bbox) > 0:
                decon = _crop(decon, decon_bbox)
    elif deskew or rotate:
        decon = _read(output_fn, t)
    raw = None

    if deskew and (not rotate or not dsr_combined):
        from petakit5d.deskew_rotate import deskew_volume, rotate_volume

        if not exists[1]:
            if fsname is None:
                raise _undefined("fsname")
            print(f"Deskew deconvolved frame {fsname}...", flush=True)
            _mkdir_group(ds_path)
            ds = deskew_volume(
                _single(decon, t),
                angle,
                dz,
                xy,
                bool(reverse),
                crop=bool(crop),
                interp=interp_method,
            )
            _save_mip(ds, f"{ds_path}/MIPs/{fsname}_MIP_z.tif", mip_axis)
            if save3[1]:
                tmp = f"{ds_path}{fsname}_{uuid}{ext}"
                data = _uint16(ds, t) if save_16bit else ds
                _publish(lambda p: _write(data, p, save_zarr, block_size, t), tmp, ds_fn, save_zarr)
        elif rotate and not exists[2]:
            ds = _single(_read(ds_fn, t), t)
        if rotate:
            if fsname is None:
                raise _undefined("fsname")
            print(f"Rotate deskewed deconvolved frame {fsname}...", flush=True)
            dsr = rotate_volume(
                ds,
                angle,
                z_aniso,
                bool(reverse),
                crop=True,
                objective_scan=bool(objective_scan),
                interp=interp_method,
            )
            ds = None
    elif deskew and rotate and dsr_combined:
        from petakit5d.deskew_rotate import deskew_rotate_volume

        if fsname is None:
            raise _undefined("fsname")
        print(f"Deskew, rotate and resample for deconvolved frame {fsname}...", flush=True)
        dsr = deskew_rotate_volume(
            decon,
            angle,
            dz,
            xy,
            reverse=bool(reverse),
            crop=True,
            objective_scan=bool(objective_scan),
            resample_factor=resample,
            interp_method=interp_method,
            x_step_thresh=float(x_step_thresh),
            save_16bit=bool(save_16bit),
        )
    if objective_scan and rotate:
        from petakit5d.deskew_rotate import rotate_volume

        if fsname is None:
            raise _undefined("fsname")
        print(f"Rotate deconvolved frame {fsname}...", flush=True)
        dsr = rotate_volume(
            _single(decon, t),
            angle,
            z_aniso,
            bool(reverse),
            crop=True,
            objective_scan=True,
            interp=interp_method,
        )

    if rotate:
        dsr = _uint16(dsr, t) if save_16bit else _single(dsr, t)
        _save_mip(dsr, f"{dsr_path}/MIPs/{fsname}_MIP_z.tif", mip_axis)
        if save3[2]:
            tmp = f"{dsr_path}{fsname}_{uuid}{ext}"
            _publish(lambda p: _write(dsr, p, save_zarr, block_size, t), tmp, dsr_fn, save_zarr)

    if not output_fn or not any(save3):
        return RLDeconResult(decon, ds, dsr, overlap_out)

    if n_iter > 0 and method == "simplified" and err_mat is not None:
        _info_files(
            f"{decon_path}/decon_info/",
            out_fsn,
            err_mat,
            n_iter,
            fix_iter,
            err_thresh,
            debug,
            iterations,
        )
    if save_16bit and not is_result(decon):
        decon = _uint16(decon, t)
    if any(bool(v) for v in np.asarray(mip_axis).reshape(-1)):
        if fsname is None:
            raise _undefined("fsname")
        _save_mip(decon, f"{decon_path}/MIPs/{fsname}_MIP_z.tif", mip_axis)
    if save3[0]:
        tmp = f"{output_fn[:-4]}_{uuid}{ext}"
        _publish(
            lambda p: _write(decon, p, save_zarr, block_size, t, deconvolved),
            tmp,
            output_fn,
            save_zarr,
        )
    if is_result(decon):
        # (a direct caller gets the host copy, made after the write; decon_file none)
        from petakit5d.gpu import io as gpu_io

        host = None if gpu_io.results_discarded() else decon.host()
        decon.drop()
        decon = host
    return RLDeconResult(decon, ds, dsr, overlap_out)
