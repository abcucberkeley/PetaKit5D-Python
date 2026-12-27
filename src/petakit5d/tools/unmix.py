"""Channel unmixing (MATLAB's ``microscopeDataProcessing/unmix``): the weighted channel sum
(``unmix_channels_sum`` and its mex), frames (``XR_unmix_channels_frame``), large zarr files in
blocks (``XR_unmix_channels_zarr``, ``unmix_channels_block``, ``unmix_channels_gaussian_block``)
and datasets (``XR_unmix_channels_data_wrapper``).

The unmixed image of channels ``x_c`` with factors ``f_c``::

    out = cast(max(0, sum_c (single(x_c) - background_c) * f_c) + offset, class)

in ``unmix_channels_sum_mex``'s arithmetic (``petakit5d._ext.unmix``): each single-double
operation in double and rounded to single once, the sum in single in channel order,
``max(0, NaN)`` and ``max(0, -0)`` are +0, the offset added only when it is not 0, and MATLAB's
``cast`` (round half away from zero, saturate, NaN to 0) for uint8 and uint16. In 'gaussian'
mode a channel with a nonzero sigma is filtered first (``imgaussfilt3`` in single, after its
background); with flat-field correction each channel is corrected first
(``XR_LSFlatFieldCorrection`` with offset 0). The sum is per element, so it runs on the port's
``(z, y, x)`` arrays as they are.

As MATLAB, the channels are summed in one pass where the channels as read and the result take
at most 8 bytes per voxel (for frames and gaussian blocks; linear blocks: at most 4 bytes more
than the largest), otherwise one at a time into a single partial sum (here in place, so no more
memory than the partial sum and one channel). Both give the same values.

Arrays are ``(z, y, x)`` C order; boxes ``(z0, y0, x0, z1, y1, x1)``, 0-based, end-exclusive;
batch, block and border sizes ``(z, y, x)``; ``channel_ind`` and batch numbers 0-based; the
sigmas one entry per channel, a scalar or ``(z, y, x)``. The MATLAB-name layer converts
MATLAB's values (``[y x z]`` sizes and sigma rows, 1-based numbers and boxes).

Files keep MATLAB's names and contents: ``<data>/<result_dir_name>/<name>.tif`` or ``.zarr``
(the channel ``channel_ind``'s name), the flags ``zarr_flag/<name>_<id>/blocks_<i>_<j>.mat`` of the
block tasks (``<id>``: the ``uuid`` and a digest of the settings, ``jobs.resume``). Zarr results are
native arrays. Results are published by one rename of a temporary result (``<name>_<uuid>.tif`` /
``.zarr``); a result another writer published is kept (MATLAB's movefile replaced a tiff).

Values that MATLAB passes to its tasks as text keep MATLAB's rounding: the dataset's factors
with ``%0.10f``, its sigmas with 10 significant digits (``mat2str``), its backgrounds and offset
with 15; the zarr function's factors and sigmas with 15.

The blocks of large files give the voxels of the frame in memory (parity row UM1). MATLAB's
``XR_unmix_channels_data_wrapper`` with ``largeFile`` passes neither the backgrounds, the offset,
the flat-field correction nor ``save16bit`` to the zarr tasks, without a word; its blocks have no
border unless one is given, so that a gaussian filter ends at each batch's side; and they read the
channels of factor 0. Here:

- the blocks get every option of ``unmix_channels_file``;
- ``border_size`` None is the reach of the filter, ``ceil(2 sigma)`` voxels; a smaller one that is
  given is taken, with a warning;
- channels of factor 0 are left out;
- the results are zarr, also without ``save_zarr``, in the class of the channel that is unmixed,
  as MATLAB's; ``save_16bit`` true or false, where it is given, makes them uint16 or single (files
  that are read whole are uint16 without it).

The dataset function pairs the channels' files by the time point in their names; MATLAB's rule, the
longest common start plus end of two names, can pair files of different ones (parity row UM2).

Differences: integer-class factors, backgrounds or offsets are taken as doubles (MATLAB's code
would compute in that integer class).
"""

from __future__ import annotations

import functools
import math
import os
import time
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from petakit5d.jobs.resume import own_write, whole_temporary
from petakit5d.params import Param, register

__all__ = [
    "UnmixError",
    "UnmixWarning",
    "extension_available",
    "unmix_channels_block",
    "unmix_channels_dataset",
    "unmix_channels_file",
    "unmix_channels_gaussian_block",
    "unmix_channels_sum",
    "unmix_channels_sum_ref",
    "unmix_channels_zarr",
]

# the classes of the kernel (unmix_channels_sum_mex's)
_KERNEL = ("uint8", "uint16", "single", "double")
_F32 = np.dtype(np.float32)


class UnmixError(RuntimeError):
    """An error MATLAB raises here; ``identifier`` is its error id (empty for ``error(msg)``)."""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


class UnmixWarning(UserWarning):
    """A warning of the port's; ``identifier`` is its id (``petakit5d:unmix:<name>``)."""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


@functools.cache
def _ext():
    """the extension module, or None (not built: the NumPy reference runs)"""
    from petakit5d import _ext as ext

    try:
        return ext.load("unmix")
    except ImportError:
        return None


def extension_available() -> bool:
    """Whether the C++ kernel is built (otherwise the NumPy reference runs)."""
    return _ext() is not None


def _threads(num_threads: int | None) -> int:
    from petakit5d.core.threads import resolve_threads

    return resolve_threads(num_threads)


def _class(a: np.ndarray) -> str:
    from petakit5d.core.arrays import matlab_class

    return matlab_class(a)


def _dtype(cls: str) -> np.dtype:
    from petakit5d.core.arrays import numpy_dtype

    return numpy_dtype(cls)


def _bytes(cls: str) -> int:
    from petakit5d.core.arrays import data_type_to_byte_number

    return data_type_to_byte_number(cls)


def _numbers(v: Any) -> np.ndarray:
    """a MATLAB numeric value as a flat float64 array in MATLAB's order (None and [] empty)"""
    if v is None:
        return np.zeros(0)
    a = np.asarray(v)
    if a.dtype.kind == "b":
        a = a.astype(np.float64)
    return np.asarray(a, dtype=np.float64).reshape(-1, order="F")


def _empty(v: Any) -> bool:
    """MATLAB's isempty of a value (None, '', an empty array or sequence)"""
    if v is None:
        return True
    if isinstance(v, str):
        return v == ""
    if isinstance(v, np.ndarray):
        return v.size == 0
    if isinstance(v, list | tuple):
        return len(v) == 0
    return False


def _flat(a: np.ndarray) -> np.ndarray:
    """a C-contiguous 1-D view (a copy only for other layouts)"""
    return np.ascontiguousarray(a).reshape(-1)


def _toc(t0: float) -> None:
    print(f"Elapsed time is {time.perf_counter() - t0:f} seconds.", flush=True)


# ---------------------------------------------------------------------------------------------
# the sum (unmix_channels_sum, unmix_channels_sum_mex)
# ---------------------------------------------------------------------------------------------


def _cast_ref(v: np.ndarray, cls: str) -> np.ndarray:
    """the mex's cast of single values"""
    if cls == "single":
        return v.copy()
    if cls == "double":
        return v.astype(np.float64)
    hi = 65535.0 if cls == "uint16" else 255.0
    with np.errstate(invalid="ignore"):
        d = v.astype(np.float64) + 0.5
        r = np.where(v >= np.float32(0.5), np.where(v >= np.float32(hi), hi, np.floor(d)), 0.0)
    return r.astype(_dtype(cls))


def unmix_channels_sum_ref(
    ims: Sequence[np.ndarray],
    factors: Sequence[float],
    backgrounds: Sequence[float],
    offset: float,
    dtype: str,
    im: np.ndarray | None = None,
) -> np.ndarray:
    """The kernel's arithmetic in NumPy (the reference of the tests, and the path without the
    extension): ``ims`` of the kernel's classes and one shape, one double factor and
    background per channel, ``dtype`` ``''`` for the partial sum."""
    shape = ims[0].shape if len(ims) else im.shape
    with np.errstate(all="ignore"):
        acc = np.zeros(shape, _F32) if im is None else np.array(im, dtype=_F32)
        for x, f, b in zip(ims, factors, backgrounds, strict=True):
            v = np.asarray(x).astype(_F32)
            if b != 0:
                v = (v.astype(np.float64) - float(b)).astype(_F32)
            acc = acc + (v.astype(np.float64) * float(f)).astype(_F32)
        if not dtype:
            return acc
        v = np.where(acc > 0, acc, np.float32(0))
        if offset != 0:
            v = (v.astype(np.float64) + float(offset)).astype(_F32)
        return _cast_ref(v, dtype)


def _sum(
    ims: Sequence[np.ndarray],
    factors: Sequence[float],
    backgrounds: Sequence[float],
    offset: float,
    dtype: str,
    im: np.ndarray | None,
    out: np.ndarray | None,
    num_threads: int | None,
) -> np.ndarray:
    """the kernel on arrays of its classes (one shape); ``out`` may be ``im``"""
    shape = ims[0].shape if len(ims) else im.shape
    odt = _F32 if not dtype else _dtype(dtype)
    if out is None:
        out = np.empty(shape, dtype=odt)
    elif out.dtype != odt or out.shape != tuple(shape) or not out.flags.c_contiguous:
        raise ValueError(f"out must be a C-contiguous {odt} array of shape {tuple(shape)}")
    ext = _ext()
    if ext is None:
        out[...] = unmix_channels_sum_ref(ims, factors, backgrounds, offset, dtype, im)
        return out
    ext.unmix_sum(
        [_flat(x) for x in ims],
        np.ascontiguousarray(factors, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(backgrounds, dtype=np.float64).reshape(-1),
        float(offset),
        bool(dtype),
        None if im is None else _flat(im),
        out.reshape(-1),
        _threads(num_threads),
    )
    return out


def _subtract(x: np.ndarray, b: float, num_threads: int | None) -> np.ndarray:
    """``x - b`` of a single array and a double, in place (MATLAB's single minus double)"""
    ext = _ext()
    if ext is None or not x.flags.c_contiguous:
        with np.errstate(all="ignore"):
            x[...] = (x.astype(np.float64) - float(b)).astype(_F32)
        return x
    f = x.reshape(-1)
    ext.subtract(f, float(b), f, _threads(num_threads))
    return x


def _single(x: np.ndarray, num_threads: int | None = None) -> np.ndarray:
    """``single(x)``: x itself for single data"""
    if x.dtype == _F32:
        return x
    from petakit5d.kernels.ops import convert

    return convert(x, "single", num_threads=num_threads, bind=False)


def unmix_channels_sum(
    ims: Sequence[np.ndarray],
    unmix_factors: Any,
    const_background: Any = None,
    const_offset: Any = None,
    dtype: str = "",
    im: np.ndarray | None = None,
    *,
    out: np.ndarray | None = None,
    num_threads: int | None = None,
) -> np.ndarray:
    """``unmix_channels_sum``: the unmixed image of the channel images ``ims`` (one shape)::

        cast(max(0, im + sum_c (single(ims[c]) - const_background[c]) * unmix_factors[c])
             + const_offset, dtype)

    ``const_background`` None or one value per channel; ``const_offset`` None or a scalar, added
    when it is not 0; ``dtype`` a MATLAB class, or ``''`` for the partial sum (single, not
    clipped and without the offset); ``im`` None (0) or a single partial sum to add the channels
    to. uint8, uint16, single and double channels and results in the mex's arithmetic; other
    channel classes are made single first and other results cast from the single result, as
    MATLAB's code computes them (the same values). ``out``: an array of the result's class and
    shape to write into (it may be ``im``: the channels are added in place).
    """
    from petakit5d.core import dtypes
    from petakit5d.kernels.ops import convert

    arrs = [np.asarray(x) for x in ims]
    nc = len(arrs)
    if nc == 0 and im is None:
        raise UnmixError(
            "The channel images must be a non-empty cell array (or empty with a partial sum)",
            "unmix_channels:inputError",
        )
    shape = arrs[0].shape if nc else np.shape(im)
    for c, x in enumerate(arrs):
        if x.shape != shape:
            raise UnmixError(
                f"Channel {c + 1} has a different size than channel 1", "unmix_channels:inputError"
            )
        if np.iscomplexobj(x):
            raise UnmixError(
                f"Channel {c + 1}: data type not supported (uint8, uint16, single or double)",
                "unmix_channels:dataTypeError",
            )
    if im is not None:
        im = np.asarray(im)
        if im.dtype != _F32 or im.shape != shape:
            raise UnmixError(
                "The partial sum must be a real single array of the channels' size",
                "unmix_channels:dataTypeError",
            )
    f = _numbers(unmix_factors)
    if f.size < nc:
        raise UnmixError(
            f"Index exceeds the number of array elements. Index must not exceed {f.size}.",
            "MATLAB:badsubscript",
        )
    bg = np.zeros(nc)
    if not _empty(const_background):
        b = _numbers(const_background)
        if b.size < nc:
            raise UnmixError(
                f"Index exceeds the number of array elements. Index must not exceed {b.size}.",
                "MATLAB:badsubscript",
            )
        bg = b[:nc]
    offset = 0.0
    if not _empty(const_offset):
        o = _numbers(const_offset)
        if o.size != 1:
            raise UnmixError("The offset must be a scalar", "unmix_channels:inputError")
        offset = float(o[0])
    dtype = "" if dtype is None else str(dtype)
    # other channel classes: single() first, as MATLAB's code does
    arrs = [x if _class(x) in _KERNEL else _single(x, num_threads) for x in arrs]
    if not dtype or dtype in _KERNEL:
        return _sum(arrs, f[:nc], bg, offset, dtype, im, out, num_threads)
    r = _sum(arrs, f[:nc], bg, offset, "single", im, None, num_threads)
    if dtype in dtypes.INT_CLASSES:
        r = convert(r, dtype, mode="cast", num_threads=num_threads, bind=False)
    else:
        r = np.asarray(dtypes.cast(r, dtype))
    if out is None:
        return r
    out[...] = r
    return out


# ---------------------------------------------------------------------------------------------
# sigmas, factors and texts
# ---------------------------------------------------------------------------------------------


def _sigma_rows(unmix_sigmas: Any) -> list[np.ndarray]:
    """one entry per channel: a scalar (isotropic) or (z, y, x)"""
    if _empty(unmix_sigmas):
        return []
    a = np.asarray(unmix_sigmas, dtype=object)
    if a.ndim == 0:
        return [np.asarray([float(a)])]
    rows = []
    for r in unmix_sigmas:
        v = np.atleast_1d(np.asarray(r, dtype=np.float64)).reshape(-1)
        rows.append(v)
    return rows


def _sigma(rows: list[np.ndarray], c: int) -> np.ndarray:
    if c >= len(rows):
        raise UnmixError(
            f"Index in position 1 exceeds array bounds. Index must not exceed {len(rows)}.",
            "MATLAB:badsubscript",
        )
    return rows[c]


def _filtered(rows: list[np.ndarray], c: int) -> bool:
    """``~all(unmixSigmas(c, :) == 0)``"""
    return not bool(np.all(_sigma(rows, c) == 0))


def _sigmas_in(v: Any) -> Any:
    """MATLAB's sigmas (one row per channel, [sy sx sz] or one value) as the Python form; a
    vector is a column (one value per channel), a NumPy matrix keeps its rows"""
    if _empty(v):
        return None
    a = np.asarray(v, dtype=np.float64)
    if a.ndim == 0:
        return (float(a),)
    if a.ndim == 1 or (a.ndim == 2 and a.shape[1] == 1 and type(v).__module__ != "numpy"):
        return tuple(float(x) for x in a.reshape(-1))
    if a.ndim == 2 and a.shape[1] == 1:
        return tuple(float(x) for x in a[:, 0])
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"unmixSigmas: one value or [y x z] per channel, got shape {a.shape}")
    return tuple((float(r[2]), float(r[0]), float(r[1])) for r in a)


def _sigmas_out(v: Any) -> Any:
    """the Python sigmas as MATLAB's matrix (a column, or rows [sy sx sz])"""
    if _empty(v):
        return None
    rows = _sigma_rows(v)
    if all(r.size == 1 for r in rows):
        return tuple(float(r[0]) for r in rows)
    out = []
    for r in rows:
        z, y, x = (float(r[0]),) * 3 if r.size == 1 else (float(r[0]), float(r[1]), float(r[2]))
        out.append((y, x, z))
    return tuple(out)


def _gauss_sigma(row: np.ndarray) -> Any:
    """the sigma of imgaussfilt3 (a scalar or (z, y, x))"""
    return float(row[0]) if row.size == 1 else tuple(float(v) for v in row)


def _through_text(v: Any, fmt: str) -> Any:
    """values after ``sprintf(fmt, ...)`` and MATLAB's parser (NaN is MATLAB's NaN)"""
    from petakit5d.core.text import through_text

    if _empty(v):
        return v
    a = np.asarray(v, dtype=np.float64)
    r = np.asarray(through_text(a.reshape(-1), fmt), dtype=np.float64).reshape(a.shape)
    return _like(v, r)


def _through_mat2str(v: Any, precision: int) -> Any:
    """values after ``mat2str(v, precision)`` and MATLAB's parser (NaN is MATLAB's NaN)"""
    from petakit5d.core.text import through_mat2str

    if _empty(v):
        return v
    a = np.asarray(v, dtype=np.float64)
    r = np.asarray(through_mat2str(a.reshape(-1), precision), dtype=np.float64)
    return _like(v, r.reshape(a.shape))


def _like(v: Any, r: np.ndarray) -> Any:
    """``r`` in the form of ``v`` (a number, nested tuples or an array)"""
    if type(v).__module__ == "numpy":
        return r
    if np.ndim(v) == 0:
        return float(r)
    return tuple(_like(e, re) for e, re in zip(v, r, strict=True))


def _sigmas_text(v: Any, precision: int) -> Any:
    """sigmas after ``mat2str(unmixSigmas, precision)``"""
    if _empty(v):
        return v
    return tuple(_through_mat2str(r, precision) for r in v)


# ---------------------------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------------------------


class _Channels:
    """What a channel gets before it is summed, for a whole frame or a box of it: the flat-field
    correction, its background subtracted, the gaussian filter.

    ``used``: the channels with a factor other than 0; ``processed``: those that are corrected or
    filtered (in single, one at a time)."""

    def __init__(
        self,
        paths: Sequence[str],
        factors: np.ndarray,
        plane: Sequence[int],
        *,
        sigmas: Any = None,
        gaussian: bool = False,
        const_background: Any = None,
        ff_correction: Any = False,
        lower_limit: Any = 0.4,
        ff_image_paths: Sequence[str] = (),
        background_paths: Sequence[str] = (),
    ):
        nc = len(paths)
        self.paths = paths
        self.plane = (int(plane[0]), int(plane[1]))
        self.rows = _sigma_rows(sigmas)
        self.used = [bool(factors[c] != 0) for c in range(nc)]
        self.filtered = [self.used[c] and gaussian and _filtered(self.rows, c) for c in range(nc)]
        self.ff_correction = bool(ff_correction)
        self.processed = [
            self.used[c] and (self.ff_correction or self.filtered[c]) for c in range(nc)
        ]
        self.backgrounds = None if _empty(const_background) else _numbers(const_background)
        self.lower_limit = lower_limit
        self.ff_image_paths, self.background_paths = ff_image_paths, background_paths
        self.fields: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def background(self, c: int) -> float:
        n = self.backgrounds.size
        if c >= n:
            raise UnmixError(
                f"Index exceeds the number of array elements. Index must not exceed {n}.",
                "MATLAB:badsubscript",
            )
        return float(self.backgrounds[c])

    def field(self, c: int) -> tuple[np.ndarray, np.ndarray]:
        """the flat field and the background image of a channel for the frame's whole plane (the
        flat field is divided by its maximum there), read once"""
        if c not in self.fields:
            from petakit5d.flatfield import prepare_flat_field
            from petakit5d.io import read_tiff

            ff_image, bk_image = self.ff_image_paths[c], self.background_paths[c]
            print(
                f"Flat-field correction for frame {self.paths[c]}...\n"
                f"  Flat-field image: {ff_image}\n  Background image: {bk_image}",
                flush=True,
            )
            self.fields[c] = prepare_flat_field(
                read_tiff(ff_image), read_tiff(bk_image), self.plane, lower_limit=self.lower_limit
            )
        return self.fields[c]

    def corrected(
        self, im: np.ndarray, c: int, box: Sequence[int] | None = None
    ) -> tuple[np.ndarray, float]:
        """the channel ``c`` as it is summed, and the background that the sum subtracts (0 where it
        is subtracted here). ``im``: the frame, or its ``box`` (written into if it is single)"""
        if not (self.processed[c] or im.dtype == _F32):
            return im, 0.0 if self.backgrounds is None else self.background(c)
        im = _single(im)
        if self.ff_correction:
            from petakit5d.flatfield import flatfield_correct_volume

            ff, bk = self.field(c)
            if box is not None:
                part = (slice(box[1], box[4]), slice(box[2], box[5]))
                ff, bk = ff[part], bk[part]
            # (the images are ready: raising the flat field to the limit again changes nothing)
            im = flatfield_correct_volume(
                im,
                np.ascontiguousarray(ff),
                np.ascontiguousarray(bk),
                lower_limit=self.lower_limit,
                const_offset=0,
                remove_ff_im_background=False,
                ls_rescale=False,
            )
        if self.backgrounds is not None:
            im = _subtract(np.ascontiguousarray(im), self.background(c), None)
        if self.filtered[c]:
            from petakit5d.matlabcompat.filters import imgaussfilt3, imgaussfilt3_box

            sigma = _gauss_sigma(_sigma(self.rows, c))
            if box is None:
                im = imgaussfilt3(im, sigma)
            else:
                im = imgaussfilt3_box(im, sigma, box[1], self.plane[0])
        return im, 0.0


def _read(path: str, zarr_file: bool) -> np.ndarray:
    from petakit5d.io import read_tiff, read_zarr

    return read_zarr(path) if zarr_file else read_tiff(path)


@register(
    "XR_unmix_channels_frame",
    Param("frameFullpaths", "@(x) ischar(x) || iscell(x)", "Files of the channels (tiff or zarr)."),
    Param("unmixFactors", "@(x) isnumeric(x)", "Unmixing factor of each channel."),
    Param("mode", "@ischar", "'linear', or 'gaussian' (each channel filtered with its sigma)."),
    Param(
        "unmixSigmas",
        "@isnumeric",
        "Sigmas of the gaussian mode, one per channel: a scalar or (z, y, x).",
        convert=(_sigmas_in, _sigmas_out),
    ),
    Param("resultDirName", "@ischar", "Result folder under the data path."),
    Param("channelInd", "@isnumeric", "The channel to unmix (0-based).", convert="index1"),
    Param("FFCorrection", "@islogical", "Flat-field correct the channels first."),
    Param("lowerLimit", "@isnumeric", "Lowest value of the normalized flat fields."),
    Param("FFImagePaths", "@iscell", "Flat-field image of each channel."),
    Param("backgroundPaths", "@iscell", "Background image of each channel."),
    Param("constBackground", "@isnumeric", "Background of each channel, subtracted first."),
    Param("constOffset", "@(x) isnumeric(x)", "If set, added after the unmixing.", convert="same"),
    Param("save16bit", "@islogical", "Save uint16; otherwise single.", convert="same"),
    Param("zarrFile", "@islogical", "The channels are zarr."),
    Param("saveZarr", "@islogical", "Save the result as zarr."),
    Param("blockSize", "@isvector", "Chunk size (z, y, x) of a zarr result.", convert="size_yxz"),
    Param("uuid", "@ischar", "Id of the call (empty: a new one)."),
    Param("debug", "@islogical", "Not used."),
    task="B02",
)
def unmix_channels_file(
    frame_fullpaths: str | Sequence[str],
    unmix_factors: Any,
    *,
    mode: str = "linear",
    unmix_sigmas: Any = None,
    result_dir_name: str = "Unmixed",
    channel_ind: int = 0,
    ff_correction: bool = False,
    lower_limit: Any = 0.4,
    ff_image_paths: Sequence[str] = ("", "", ""),
    background_paths: Sequence[str] = ("", "", ""),
    const_background: Any = None,
    const_offset: Any = None,
    save_16bit: bool = True,
    zarr_file: bool = False,
    save_zarr: bool = False,
    block_size: Sequence[int] = (256, 256, 256),
    uuid: str = "",
    debug: bool = False,
) -> None:
    """Unmix one frame (``XR_unmix_channels_frame``): the channels' files (one per channel,
    tiff or zarr with ``zarr_file``) into ``<data path of channel channel_ind>/
    <result_dir_name>/<its name>.tif`` (or ``.zarr``, chunks ``block_size``), uint16 with
    ``save_16bit`` else single. Channels with factor 0 are not read. Nothing is done if the
    result exists."""
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.paths import fileparts, strip_trailing_sep
    from petakit5d.io import get_image_dtype, get_image_size, write_tiff, write_zarr
    from petakit5d.jobs.files import exist
    from petakit5d.jobs.publish import publish_result

    del debug
    if not uuid:
        uuid = get_uuid()
    paths = [frame_fullpaths] if isinstance(frame_fullpaths, str | os.PathLike) else frame_fullpaths
    paths = [strip_trailing_sep(os.fspath(p)) for p in paths]
    ci = int(channel_ind)
    data_path, fsname, _ext_name = fileparts(paths[ci])
    unmix_path = f"{data_path}/{result_dir_name}/"
    os.makedirs(unmix_path, exist_ok=True)
    if save_zarr:
        full = f"{unmix_path}/{fsname}.zarr"
        tmp = f"{unmix_path}/{fsname}_{uuid}.zarr"
    else:
        full = f"{unmix_path}/{fsname}.tif"
        tmp = f"{unmix_path}/{fsname}_{uuid}.tif"
    if exist(full):
        print("The output results exist, skip it!", flush=True)
        return
    print(f"Start channel unmixing for {fsname}...", flush=True)

    im_size = get_image_size(paths[ci])
    nc = len(paths)
    factors = _numbers(unmix_factors)
    if factors.size < nc:
        raise UnmixError(
            f"Index exceeds the number of array elements. Index must not exceed {factors.size}.",
            "MATLAB:badsubscript",
        )
    chans = _Channels(
        paths,
        factors,
        im_size[-2:],
        sigmas=unmix_sigmas if mode == "gaussian" else None,
        gaussian=mode == "gaussian",
        const_background=const_background,
        ff_correction=ff_correction,
        lower_limit=lower_limit,
        ff_image_paths=ff_image_paths,
        background_paths=background_paths,
    )
    used, processed = chans.used, chans.processed
    dtype = "uint16" if save_16bit else "single"

    # the channels as read and the result in one pass when they take at most 8 bytes per voxel
    # (MATLAB's rule); otherwise one at a time into the partial sum, in place
    at_once = any(used) and not any(processed) and sum(used) + _bytes(dtype) <= 8
    if at_once:
        dts = [get_image_dtype(paths[c], zarr_file) for c in range(nc) if used[c]]
        at_once = (
            all(d in _KERNEL for d in dts) and sum(_bytes(d) for d in dts) + _bytes(dtype) <= 8
        )

    ims: list[np.ndarray] = []
    fs: list[float] = []
    bgs: list[float] = []
    im: np.ndarray | None = None
    for c in range(nc):
        if not used[c]:
            continue
        im_c, bg_c = chans.corrected(_read(paths[c], zarr_file), c)
        if at_once:
            ims.append(im_c)
            fs.append(float(factors[c]))
            bgs.append(bg_c)
        else:
            im = _sum([im_c], [factors[c]], [bg_c], 0.0, "", im, im, None)
        del im_c

    if at_once:
        im = unmix_channels_sum(ims, fs, bgs, const_offset, dtype)
        del ims
    else:
        if im is None:
            # no channel contributes
            im = np.zeros(tuple(int(v) for v in im_size[:3]), dtype=_F32)
        im = unmix_channels_sum([], [], None, const_offset, dtype, im)

    if save_zarr:
        tmp = whole_temporary(tmp)
        with own_write(tmp):
            write_zarr(im, tmp, block_size=[int(v) for v in block_size], create=True)
    else:
        write_tiff(im, tmp)
    if exist(tmp):
        publish_result(tmp, full)


# ---------------------------------------------------------------------------------------------
# zarr blocks
# ---------------------------------------------------------------------------------------------


def _block_start(
    batch_inds: Sequence[int], flag_fullname: str, overwrite: bool, zarr_fullpaths: Sequence[str]
) -> list[int] | None:
    """the checks of the block functions: the batch numbers, or None if the flag exists"""
    from petakit5d.jobs.files import exist

    flag_path = os.path.dirname(flag_fullname)
    if not os.path.isdir(flag_path):
        raise UnmixError(f"The block directory {flag_path} does not exist, skip the processing!")
    inds = [int(v) for v in np.asarray(batch_inds).reshape(-1)]
    if exist(flag_fullname):
        if overwrite:
            os.remove(flag_fullname)
        else:
            print(
                f"The batch files ({inds[0] + 1} - {inds[-1] + 1}) already exist, skip them!",
                flush=True,
            )
            return None
    if not os.path.isdir(zarr_fullpaths[0]):
        raise UnmixError(f"The input zarr file {zarr_fullpaths[0]} doesnot exist!")
    return inds


def _check_outputs(factors: np.ndarray, nc: int, unmix_fullpath: str) -> str:
    from petakit5d.io import get_image_dtype

    if factors.size != nc:
        raise UnmixError("The number of unmix factors must equal to the number of channesl!")
    if not os.path.isdir(unmix_fullpath):
        raise UnmixError(f"The output zarr file {unmix_fullpath} does not exist!")
    return get_image_dtype(unmix_fullpath, True)


class _Buffers:
    """read buffers, one per channel, and one result buffer, reused over the batches"""

    def __init__(self, n: int):
        from petakit5d.io import ReadBuffer

        self.reads = [ReadBuffer() for _ in range(n)]
        self.result = ReadBuffer()

    def read(self, c: int, path: str, box: Sequence[int]) -> np.ndarray:
        from petakit5d.io import read_zarr

        a = read_zarr(path, input_bbox=list(box), out=self.reads[c])
        return a[np.newaxis] if a.ndim == 2 else a

    def out(self, shape: Sequence[int], dtype: str) -> np.ndarray:
        return self.result.view(shape, _dtype(dtype))


def _box_shape(box: Sequence[int]) -> tuple[int, int, int]:
    return (int(box[3] - box[0]), int(box[4] - box[1]), int(box[5] - box[2]))


def _unmixed_box(
    chans: _Channels,
    buf: _Buffers,
    box: Sequence[int],
    factors: np.ndarray,
    const_offset: Any,
    dtype: str,
    at_once: bool,
) -> np.ndarray:
    """the unmixed box of the channels (in ``buf``'s result), summed as ``unmix_channels_file``
    sums the frame"""
    out = buf.out(_box_shape(box), dtype)
    ims, fs, bgs = [], [], []
    acc: np.ndarray | None = None
    for c, path in enumerate(chans.paths):
        if not chans.used[c]:
            continue
        im_c, bg_c = chans.corrected(buf.read(c if at_once else 0, path, box), c, box)
        if at_once:
            ims.append(im_c)
            fs.append(float(factors[c]))
            bgs.append(bg_c)
        else:
            acc = _sum([im_c], [factors[c]], [bg_c], 0.0, "", acc, acc, None)
        del im_c
    if at_once:
        return unmix_channels_sum(ims, fs, bgs, const_offset, dtype, out=out)
    if acc is None:
        acc = np.zeros(_box_shape(box), dtype=_F32)
    return unmix_channels_sum([], [], None, const_offset, dtype, acc, out=out)


# the options of a channel's corrections, of the block functions and unmix_channels_zarr
_CORRECTIONS = (
    Param(
        "constBackground",
        None,
        "Background of each channel, subtracted first.",
        python_only=True,
    ),
    Param("constOffset", None, "If set, added after the unmixing.", python_only=True),
    Param("FFCorrection", None, "Flat-field correct the channels first.", python_only=True),
    Param("lowerLimit", None, "Lowest value of the normalized flat fields.", python_only=True),
    Param("FFImagePaths", None, "Flat-field image of each channel.", python_only=True),
    Param("backgroundPaths", None, "Background image of each channel.", python_only=True),
)


def _filter_reach(sigmas: Any, factors: np.ndarray) -> list[int]:
    """the voxels (z, y, x) on each side that a filtered voxel depends on: half of imgaussfilt3's
    filter, ``ceil(2 sigma)``, of the widest filter of the channels that are used"""
    reach = np.zeros(3)
    rows = _sigma_rows(sigmas)
    for c, f in enumerate(factors):
        if f != 0 and c < len(rows) and _filtered(rows, c):
            reach = np.fmax(reach, np.ceil(2 * np.broadcast_to(rows[c], 3)))
    # (a sigma that isn't a number: the filter's error)
    return [int(v) if np.isfinite(v) else 0 for v in reach]


@register(
    "unmix_channels_block",
    Param("batchInds", "@isnumeric", "Batch numbers (0-based).", convert="index1"),
    Param("zarrFullpaths", "@(x) iscell(x)", "Zarr files of the channels."),
    Param("unmixFullpath", "@(x) ischar(x)", "Result zarr (made before), written into."),
    Param("unmixFactors", "@(x) isnumeric(x)", "Unmixing factor of each channel."),
    Param("flagFullname", "@(x) ischar(x)", "Flag file written when all batches are done."),
    Param(
        "BatchBBoxes",
        "@isnumeric",
        "Box of each batch.",
        convert="bboxes",
        py="batch_bboxes",
    ),
    Param("Overwrite", "@islogical", "Redo batches whose flag exists."),
    Param("uuid", "@ischar", "Id of the call."),
    Param("debug", "@islogical", "Not used."),
    *_CORRECTIONS,
    task="B02",
)
def unmix_channels_block(
    batch_inds: Sequence[int],
    zarr_fullpaths: Sequence[str],
    unmix_fullpath: str,
    unmix_factors: Any,
    flag_fullname: str,
    batch_bboxes: Sequence[Sequence[int]],
    *,
    overwrite: bool = False,
    uuid: str = "",
    debug: bool = False,
    const_background: Any = None,
    const_offset: Any = None,
    ff_correction: bool = False,
    lower_limit: Any = 0.4,
    ff_image_paths: Sequence[str] = (),
    background_paths: Sequence[str] = (),
) -> list[bool] | None:
    """``unmix_channels_block``: the linear unmixing of each batch (``batch_bboxes``) of the
    channels' zarr files (corrected as ``unmix_channels_file`` corrects them), written into the same
    box of the result zarr ``unmix_fullpath`` in its class; then the flag. Nothing is done if the
    flag exists (unless ``overwrite``)."""
    from petakit5d.io import get_image_dtype, get_image_size, write_zarr

    del uuid, debug
    paths = [os.fspath(p) for p in zarr_fullpaths]
    inds = _block_start(batch_inds, flag_fullname, overwrite, paths)
    if inds is None:
        return None
    nc = len(paths)
    factors = _numbers(unmix_factors)
    dtype = _check_outputs(factors, nc, unmix_fullpath)
    chans = _Channels(
        paths,
        factors,
        get_image_size(paths[0])[-2:],
        const_background=const_background,
        ff_correction=ff_correction,
        lower_limit=lower_limit,
        ff_image_paths=ff_image_paths,
        background_paths=background_paths,
    )
    # the channels in one pass when they and the result take no more than the single sum and
    # the largest of them (MATLAB's rule); otherwise one at a time into the sum
    dts = [get_image_dtype(paths[c], True) for c in range(nc) if chans.used[c]]
    at_once = bool(dts) and not any(chans.processed) and all(d in _KERNEL for d in [*dts, dtype])
    if at_once:
        b = [_bytes(d) for d in [*dts, dtype]]
        at_once = sum(b) <= 4 + max(b)

    boxes = np.asarray(batch_bboxes, dtype=np.int64).reshape(-1, 6)
    buf = _Buffers(nc if at_once else 1)
    done = [False] * len(inds)
    for i, bi in enumerate(inds):
        print(f"Process Batch {bi + 1} ... ", end="", flush=True)
        t0 = time.perf_counter()
        box = [int(v) for v in boxes[i]]
        out = _unmixed_box(chans, buf, box, factors, const_offset, dtype, at_once)
        write_zarr(out, unmix_fullpath, bbox=box, create=False)
        done[i] = True
        _toc(t0)
    if all(done):
        open(flag_fullname, "w").close()
    return done


@register(
    "unmix_channels_gaussian_block",
    Param("batchInds", "@isnumeric", "Batch numbers (0-based).", convert="index1"),
    Param("zarrFullpaths", "@(x) iscell(x)", "Zarr files of the channels."),
    Param("unmixFullpath", "@(x) ischar(x)", "Result zarr (made before), written into."),
    Param("unmixFactors", "@(x) isnumeric(x)", "Unmixing factor of each channel."),
    Param(
        "unmixSigmas",
        "@(x) isnumeric(x)",
        "Sigma of each channel: a scalar or (z, y, x); 0 for no filter.",
        convert=(_sigmas_in, _sigmas_out),
    ),
    Param("flagFullname", "@(x) ischar(x)", "Flag file written when all batches are done."),
    Param(
        "BatchBBoxes",
        "@isnumeric",
        "Box of each batch with its border.",
        convert="bboxes",
        py="batch_bboxes",
    ),
    Param(
        "RegionBBoxes",
        "@isnumeric",
        "Box of each batch's region in the result.",
        convert="bboxes",
        py="region_bboxes",
    ),
    Param(
        "localBBoxes",
        "@isnumeric",
        "Box of each region inside its batch.",
        convert="bboxes",
        py="local_bboxes",
    ),
    Param("Overwrite", "@islogical", "Redo batches whose flag exists."),
    Param("uuid", "@ischar", "Id of the call."),
    Param("debug", "@islogical", "Not used."),
    *_CORRECTIONS,
    task="B02",
)
def unmix_channels_gaussian_block(
    batch_inds: Sequence[int],
    zarr_fullpaths: Sequence[str],
    unmix_fullpath: str,
    unmix_factors: Any,
    unmix_sigmas: Any,
    flag_fullname: str,
    batch_bboxes: Sequence[Sequence[int]],
    region_bboxes: Sequence[Sequence[int]],
    local_bboxes: Sequence[Sequence[int]],
    *,
    overwrite: bool = False,
    uuid: str = "",
    debug: bool = False,
    const_background: Any = None,
    const_offset: Any = None,
    ff_correction: bool = False,
    lower_limit: Any = 0.4,
    ff_image_paths: Sequence[str] = (),
    background_paths: Sequence[str] = (),
) -> list[bool] | None:
    """``unmix_channels_gaussian_block``: each batch with its border (``batch_bboxes``), each
    channel corrected as ``unmix_channels_file`` corrects it and with a nonzero sigma filtered
    (``imgaussfilt3`` in single), unmixed, its region (``local_bboxes``) written into
    ``region_bboxes`` of the result zarr in its class; then the flag. Nothing is done if the flag
    exists (unless ``overwrite``)."""
    from petakit5d.io import get_image_dtype, get_image_size, write_zarr
    from petakit5d.kernels.crop import crop_3d

    del uuid, debug
    paths = [os.fspath(p) for p in zarr_fullpaths]
    inds = _block_start(batch_inds, flag_fullname, overwrite, paths)
    if inds is None:
        return None
    nc = len(paths)
    factors = _numbers(unmix_factors)
    dtype = _check_outputs(factors, nc, unmix_fullpath)
    chans = _Channels(
        paths,
        factors,
        get_image_size(paths[0])[-2:],
        sigmas=unmix_sigmas,
        gaussian=True,
        const_background=const_background,
        ff_correction=ff_correction,
        lower_limit=lower_limit,
        ff_image_paths=ff_image_paths,
        background_paths=background_paths,
    )
    dts = [get_image_dtype(paths[c], True) for c in range(nc) if chans.used[c]]
    at_once = (
        bool(dts)
        and not any(chans.processed)
        and all(d in _KERNEL for d in [*dts, dtype])
        and sum(_bytes(d) for d in dts) + _bytes(dtype) <= 8
    )

    boxes = np.asarray(batch_bboxes, dtype=np.int64).reshape(-1, 6)
    regions = np.asarray(region_bboxes, dtype=np.int64).reshape(-1, 6)
    locals_ = np.asarray(local_bboxes, dtype=np.int64).reshape(-1, 6)
    buf = _Buffers(nc if at_once else 1)
    done = [False] * len(inds)
    for i, bi in enumerate(inds):
        print(f"Process Batch {bi + 1} ... ", end="", flush=True)
        t0 = time.perf_counter()
        box = [int(v) for v in boxes[i]]
        batch = _unmixed_box(chans, buf, box, factors, const_offset, dtype, at_once)
        out = crop_3d(batch, [int(v) for v in locals_[i]])
        write_zarr(out, unmix_fullpath, bbox=[int(v) for v in regions[i]])
        del out
        done[i] = True
        _toc(t0)
    if all(done):
        open(flag_fullname, "w").close()
    return done


# ---------------------------------------------------------------------------------------------
# large zarr files
# ---------------------------------------------------------------------------------------------


@register(
    "XR_unmix_channels_zarr",
    Param("zarrFullpaths", "@(x) ischar(x) || iscell(x)", "Zarr files of the channels."),
    Param("unmixFactors", "@(x) isnumeric(x)", "Unmixing factor of each channel."),
    Param("mode", "@ischar", "'linear', or 'gaussian' (each channel filtered with its sigma)."),
    Param(
        "unmixSigmas",
        "@isnumeric",
        "Sigmas of the gaussian mode, one per channel: a scalar or (z, y, x).",
        convert=(_sigmas_in, _sigmas_out),
    ),
    Param("resultDirName", "@ischar", "Result folder under the data path."),
    Param("channelInd", "@isnumeric", "The channel to unmix (0-based).", convert="index1"),
    Param(
        "save16bit",
        "@islogical",
        "Save uint16, or single if false (None: the class of the channel).",
        convert="same",
        matlab_default="true",
        differs="MATLAB does not use it: the result has the channel's class (parity row UM1)",
    ),
    Param("batchSize", "@isvector", "Batch size (z, y, x) of a block.", convert="size_yxz"),
    Param("blockSize", "@isvector", "Chunk size (z, y, x) of the result.", convert="size_yxz"),
    Param(
        "borderSize",
        "@isvector",
        "Border (z, y, x) of each batch in 'gaussian' mode (None: the reach of the filter).",
        convert="size_yxz",
        matlab_default="[0, 0, 0]",
        differs="MATLAB's default is no border, whatever the filter (parity row UM1)",
    ),
    Param("parseCluster", "@islogical", "Run the blocks as Slurm jobs."),
    Param("parseParfor", "@islogical", "Run the blocks on a local process pool."),
    Param("masterCompute", "@islogical", "This process computes blocks too."),
    Param("jobLogDir", "@ischar", "Folder of the job logs."),
    Param("cpusPerTask", "@isnumeric", "CPUs of a block's job."),
    Param("configFile", "@ischar", "Cluster configuration file."),
    Param(
        "mccMode", "@islogical", "MATLAB's compiled mode (MATLAB-only; batch jobs: at least one)."
    ),
    Param("uuid", "@ischar", "Id of the call (empty: a new one)."),
    Param("debug", "@islogical", "Not used."),
    *_CORRECTIONS,
    task="B02",
)
def unmix_channels_zarr(
    zarr_fullpaths: str | Sequence[str],
    unmix_factors: Any,
    *,
    mode: str = "linear",
    unmix_sigmas: Any = None,
    result_dir_name: str = "Unmixed",
    channel_ind: int = 0,
    save_16bit: bool | None = None,
    batch_size: Sequence[int] = (1024, 1024, 1024),
    block_size: Sequence[int] = (256, 256, 256),
    border_size: Sequence[int] | None = None,
    parse_cluster: bool = True,
    parse_parfor: bool = False,
    master_compute: bool = True,
    job_log_dir: str = "../job_logs",
    cpus_per_task: float = 3,
    config_file: str = "",
    mcc_mode: bool = False,
    uuid: str = "",
    debug: bool = False,
    const_background: Any = None,
    const_offset: Any = None,
    ff_correction: bool = False,
    lower_limit: Any = 0.4,
    ff_image_paths: Sequence[str] = (),
    background_paths: Sequence[str] = (),
) -> list[bool] | None:
    """Unmix large zarr files in blocks (``XR_unmix_channels_zarr``): the batches of the image
    (``batch_size``, whole chunks of ``block_size``, in 'gaussian' mode with ``border_size``, by
    default the reach of the filter) as ``unmix_channels_block`` or
    ``unmix_channels_gaussian_block`` tasks through the job framework into ``<data
    path>/<result_dir_name>/<name>_<id>.zarr``, then moved into place as ``<name>.zarr``, uint16 or
    single by ``save_16bit``, or in the class of the channel ``channel_ind`` (None). The channels
    are corrected as ``unmix_channels_file`` corrects them, and the voxels are the same as its
    (parity row UM1). Nothing is done if the result exists; a result another writer published is
    kept. Returns the tasks' done flags (None if nothing was done)."""
    given = dict(locals())
    from petakit5d.core.blocks import zarr_chunk_coordinates
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.paths import fileparts, mkdir_recursive, strip_trailing_sep
    from petakit5d.io import create_zarr, get_image_dtype, get_image_size
    from petakit5d.jobs import framework
    from petakit5d.jobs.files import exist
    from petakit5d.jobs.publish import keep_other_result, publish_result
    from petakit5d.jobs.resume import Resumable
    from petakit5d.jobs.slurm import check_slurm_cluster
    from petakit5d.jobs.tasks import Task

    if not uuid:
        uuid = get_uuid()
    paths = [zarr_fullpaths] if isinstance(zarr_fullpaths, str | os.PathLike) else zarr_fullpaths
    paths = [strip_trailing_sep(os.fspath(p)) for p in paths]
    ci = int(channel_ind)
    data_path, fsname, _ext_name = fileparts(paths[ci])
    unmix_path = f"{data_path}/{result_dir_name}/"
    os.makedirs(unmix_path, exist_ok=True)
    full = f"{unmix_path}/{fsname}.zarr"
    if exist(full):
        print("The output results exist, skip it!", flush=True)
        return None
    print(f"Start Large-file channel unmixing for {fsname}...", flush=True)
    if parse_cluster:
        parse_cluster = bool(check_slurm_cluster(data_path, job_log_dir).parse_cluster)

    # (MATLAB's task strings: mat2str of the factors and sigmas)
    factors = _through_mat2str(tuple(_numbers(unmix_factors).tolist()), 15)
    sigmas = _sigmas_text(unmix_sigmas, 15)
    border = [0, 0, 0]
    if mode == "gaussian":
        reach = _filter_reach(sigmas, _numbers(factors)[: len(paths)])
        border = reach if _empty(border_size) else [int(v) for v in border_size]
        if any(b < n for b, n in zip(border, reach, strict=True)):
            warnings.warn(
                f"unmix_channels_zarr: border_size {tuple(border)} (z, y, x) is smaller than the "
                f"reach of the gaussian filter, {tuple(reach)}: voxels near the sides of the "
                "batches are wrong. Leave border_size out to take the filter's.",
                stacklevel=2,
            )
    if not _empty(const_background) and _numbers(const_background).size < len(paths):
        raise UnmixError("The number of constBackground values does not match number of channels!")
    corrections: dict[str, Any] = {}
    if not _empty(const_background):
        corrections["const_background"] = _numbers(const_background).tolist()
    if not _empty(const_offset):
        corrections["const_offset"] = float(_numbers(const_offset)[0])
    if ff_correction:
        if min(len(ff_image_paths), len(background_paths)) < len(paths):
            raise UnmixError(
                "The number of flat field or background images does not match number of channels!"
            )
        corrections.update(
            ff_correction=True,
            lower_limit=lower_limit,
            ff_image_paths=[os.fspath(p) for p in ff_image_paths],
            background_paths=[os.fspath(p) for p in background_paths],
        )

    # (the temporary result and the flags are of these settings only)
    call = Resumable(
        uuid, "unmix_channels_zarr", given,
        inputs=[(p, get_image_size(p), get_image_dtype(p, True)) for p in paths],
        files=[*ff_image_paths, *background_paths] if ff_correction else (),
    )  # fmt: skip
    uuid = call.id
    tmp = f"{unmix_path}/{fsname}_{uuid}.zarr"
    flag_path = f"{unmix_path}/zarr_flag/{fsname}_{uuid}/"
    if not os.path.isdir(flag_path):
        mkdir_recursive(flag_path)
    im_size = [int(v) for v in get_image_size(paths[ci])[:3]]
    if _empty(save_16bit):
        dtype = get_image_dtype(paths[ci], True)
    else:
        dtype = "uint16" if save_16bit else "single"
    batch = [min(n, int(b)) for n, b in zip(im_size, batch_size, strict=True)]
    block = [min(b, int(k)) for b, k in zip(batch, block_size, strict=True)]
    batch_boxes, region_boxes, local_boxes = zarr_chunk_coordinates(
        im_size,
        batch_size=batch,
        block_size=block,
        same_batch_size=False,
        border_size=border,
    )
    n_chunks = math.prod(math.ceil(n / b) for n, b in zip(im_size, block, strict=True))
    call.start(
        tmp,
        flag_path,
        lambda path: create_zarr(
            path,
            data_size=im_size,
            block_size=block,
            dtype=dtype,
            dim_separator="/" if n_chunks > 10000 else ".",
        ),
    )

    num_batch = batch_boxes.shape[0]
    task_size = max(1, min(math.ceil(num_batch / 10000), 20))
    num_tasks = math.ceil(num_batch / task_size)
    tasks, outputs = [], []
    for t in range(num_tasks):
        inds = list(range(t * task_size, min((t + 1) * task_size, num_batch)))
        flag = f"{flag_path}/blocks_{inds[0] + 1}_{inds[-1] + 1}.mat"
        outputs.append(flag)
        if mode == "linear":
            tasks.append(
                Task.of(
                    unmix_channels_block,
                    inds,
                    paths,
                    tmp,
                    list(factors),
                    flag,
                    region_boxes[inds].tolist(),
                    uuid=uuid,
                    debug=bool(debug),
                    **corrections,
                )
            )
            mem_factor = (len(paths) + 1) * (1.5 if ff_correction else 1)
        elif mode == "gaussian":
            tasks.append(
                Task.of(
                    unmix_channels_gaussian_block,
                    inds,
                    paths,
                    tmp,
                    list(factors),
                    None if _empty(sigmas) else [list(np.atleast_1d(r)) for r in sigmas],
                    flag,
                    batch_boxes[inds].tolist(),
                    region_boxes[inds].tolist(),
                    local_boxes[inds].tolist(),
                    uuid=uuid,
                    debug=bool(debug),
                    **corrections,
                )
            )
            mem_factor = (len(paths) + 1) * 1.5
        else:
            raise UnmixError(
                "Unrecognized function or variable 'memFactor'.", "MATLAB:UndefinedFunction"
            )

    read = [min(n, b + 2 * k) for n, b, k in zip(im_size, batch, border, strict=True)]
    mem_allocate = float(np.prod(read, dtype=np.float64)) * 4 / 1024**3 * mem_factor
    inputs = [paths[ci]] * num_tasks
    done: list[bool] = []
    if parse_cluster or not parse_parfor:
        for _ in range(2):
            done = framework.run_tasks(
                inputs,
                outputs,
                tasks,
                final_out_fullpath=full,
                parse_cluster=parse_cluster,
                master_compute=master_compute,
                task_batch_num=1,
                cpus_per_task=cpus_per_task,
                mem_allocate=mem_allocate,
                job_log_dir=job_log_dir,
                mcc_mode=mcc_mode,
                config_file=config_file,
            )
            if all(done):
                break
    else:
        done = framework.run_tasks(
            inputs,
            outputs,
            tasks,
            cluster_type="parfor",
            task_batch_num=1,
            gpu_job=False,
            mem_allocate=mem_allocate,
            uuid=uuid,
        )
    if not all(done):
        raise UnmixError("Some blocks are not finished!")
    call.refuse_missing(inputs, outputs, full)

    # another copy of this task may have published the result: keep it (this copy's
    # temporary result can be incomplete then)
    if not keep_other_result(full, tmp, flag_path):
        publish_result(tmp, full, flag_path)
    return done


# ---------------------------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------------------------


def _warn_of_groups(
    folder: str, names: Sequence[str], groups: np.ndarray, unlike: Sequence[tuple[int, int]]
) -> None:
    """say which files are left out, and which may be unmixed with another time point's"""
    from petakit5d.core.callers import caller_level

    left = groups[np.any(groups < 0, axis=1)]
    if len(left):
        warnings.warn(
            "Some images do not have all channels and are excluded for unmixing! "
            f"{folder}: {len(left)} of {len(groups)} groups of files, the first with "
            f"{names[left[0].max()]}.",
            stacklevel=caller_level(),
        )
    if len(unlike):
        a, b = (names[i] for i in unlike[0])
        w = UnmixWarning(
            f"{folder}: the files of {len(unlike)} of {len(groups) - len(left)} groups may not "
            f"belong together: {a} and {b} are unmixed together, though the iteration, stack, tile "
            "and time numbers in their names differ. The numbers can't decide here (a file has "
            "none, two files of a channel have the same ones, or no time point is in all channels),"
            " so the files are paired by the likeness of their names, as in MATLAB. Give each "
            "folder the files of one series, with channel patterns that take one channel each, and "
            "move other files out. Then unmix into another result_dir_name: existing results are "
            "kept.",
            "petakit5d:unmix:unlikeFiles",
        )
        warnings.warn(w, stacklevel=caller_level())


@register(
    "XR_unmix_channels_data_wrapper",
    Param("dataPaths", "@(x) ischar(x) || iscell(x)", "Dataset folders (one or several)."),
    Param("unmixFactors", "@(x) isnumeric(x)", "Unmixing factor of each channel."),
    Param("mode", "@ischar", "'linear', or 'gaussian' (each channel filtered with its sigma)."),
    Param(
        "unmixSigmas",
        "@isnumeric",
        "Sigmas of the gaussian mode, one per channel: a scalar or (z, y, x).",
        convert=(_sigmas_in, _sigmas_out),
    ),
    Param("resultDirName", "@ischar", "Result folder under each data path."),
    Param("channelPatterns", "@iscell", "Channel identifiers of the files."),
    Param("channelInd", "@isnumeric", "The channel to unmix (0-based).", convert="index1"),
    Param("FFCorrection", "@islogical", "Flat-field correct the channels first."),
    Param("lowerLimit", "@isnumeric", "Lowest value of the normalized flat fields."),
    Param("FFImagePaths", "@iscell", "Flat-field image of each channel."),
    Param("backgroundPaths", "@iscell", "Background image of each channel."),
    Param(
        "constBackground", "@isnumeric", "Background (scalar, or one per channel) subtracted first."
    ),
    Param("constOffset", "@(x) isnumeric(x)", "If set, added after the unmixing.", convert="same"),
    Param(
        "zarrFile",
        "@islogical",
        "The files are zarr (None: the format that is there, tiff if both are).",
        matlab_default="false",
        differs="MATLAB takes tiff files only, unless it is told (parity row TL3)",
    ),
    Param("largeFile", "@islogical", "Large zarr files: unmix in blocks (unmix_channels_zarr)."),
    Param("saveZarr", "@islogical", "Save the results as zarr (large files: always)."),
    Param(
        "save16bit",
        "@islogical",
        "Save uint16, or single if false (None: uint16; large files: the class of the channel).",
        convert="same",
        matlab_default="true",
        differs="MATLAB's large files keep the class of the channel whatever it says (row UM1)",
    ),
    Param("batchSize", "@isvector", "Batch size (z, y, x) of large files.", convert="size_yxz"),
    Param("blockSize", "@isvector", "Chunk size (z, y, x) of zarr results.", convert="size_yxz"),
    Param(
        "borderSize",
        "@isvector",
        "Border (z, y, x) of the batches of large files in 'gaussian' mode (None: the reach of the "
        "filter).",
        convert="size_yxz",
        matlab_default="[0, 0, 0]",
        differs="MATLAB's default is no border, whatever the filter (parity row UM1)",
    ),
    Param("parseCluster", "@islogical", "Run the frames as Slurm jobs."),
    Param("masterCompute", "@islogical", "This process computes tasks too."),
    Param("jobLogDir", "@ischar", "Folder of the job logs."),
    Param("cpusPerTask", "@isnumeric", "CPUs of a task's job."),
    Param("configFile", "@ischar", "Cluster configuration file."),
    Param(
        "mccMode", "@islogical", "MATLAB's compiled mode (MATLAB-only; batch jobs: at least one)."
    ),
    Param("uuid", "@ischar", "Id of the call (empty: a new one)."),
    Param("debug", "@islogical", "Not used."),
    Param(
        "localWorkerNum",
        "@(x) isempty(x) || isnumeric(x)",
        "Files unmixed at once without the cluster (None: by the storage, data and CPUs).",
        python_only=True,
    ),
    task="B02",
)
def unmix_channels_dataset(
    data_paths: str | Sequence[str],
    *,
    unmix_factors: Any = None,
    mode: str = "linear",
    unmix_sigmas: Any = None,
    result_dir_name: str = "Unmixed",
    channel_patterns: Sequence[str] = ("CamA", "CamB"),
    channel_ind: int = 0,
    ff_correction: bool = False,
    lower_limit: Any = 0.4,
    ff_image_paths: Sequence[str] = ("", ""),
    background_paths: Sequence[str] = ("", ""),
    const_background: Any = None,
    const_offset: Any = None,
    zarr_file: bool | None = None,
    large_file: bool = False,
    save_zarr: bool = False,
    save_16bit: bool | None = None,
    batch_size: Sequence[int] = (1024, 1024, 1024),
    block_size: Sequence[int] = (256, 256, 256),
    border_size: Sequence[int] | None = None,
    parse_cluster: bool = True,
    master_compute: bool = True,
    job_log_dir: str = "../job_logs",
    cpus_per_task: float = 3,
    config_file: str = "",
    mcc_mode: bool = False,
    uuid: str = "",
    debug: bool = False,
    local_worker_num: float | None = None,
) -> None:
    """Unmix a channel of every time point of the datasets (``XR_unmix_channels_data_wrapper``): the
    files of a time point are grouped (the channels by ``channel_patterns``, in each folder, or
    over the folders when each holds one channel; the time points by the numbers in the names where
    they tell, else by MATLAB's rule: parity row UM2), groups without every channel are left out (a
    warning), and each group is one ``unmix_channels_file`` task (``unmix_channels_zarr`` with
    ``large_file``, with the same options and the same voxels) through the job framework, its result
    in ``<data path>/<result_dir_name>/``.
    Without the cluster ``local_worker_num`` files are done at once on a local pool of processes
    (None: ``io.convert.tool_workers``' number, 1 with ``large_file``; 1: one after another in
    this process), with the same results."""
    from petakit5d.core.arrays import data_type_to_byte_number
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.paths import simplify_path
    from petakit5d.io import get_image_dtype, get_image_size
    from petakit5d.io.convert import NETWORK_WORKER_MIN_CPUS, local_loop, tool_workers
    from petakit5d.io.tiff import group_writable
    from petakit5d.jobs import framework
    from petakit5d.jobs.files import exist
    from petakit5d.jobs.tasks import Task
    from petakit5d.pipeline import datasets
    from petakit5d.pipeline.filenames import (
        group_channels_by_time_point,
        parse_image_filenames,
    )

    del debug
    paths = [data_paths] if isinstance(data_paths, str | os.PathLike) else list(data_paths)
    paths = [os.fspath(p) for p in paths]
    zarr_file = datasets.input_format(
        "unmix_channels_dataset", UnmixError, paths, zarr_file, channel_patterns,
        default_patterns=("CamA", "CamB"), only_zarr=bool(large_file),
    )  # fmt: skip
    if large_file and not zarr_file:
        raise UnmixError(
            "large_file unmixes zarr files (zarr_file=True); tiff files are read whole: leave "
            "large_file out, or convert them first (tiff_to_zarr_dataset).",
            "petakit5d:unmix:largeFileNeedsZarr",
        )
    # (large files: None is the class of the channel, as in MATLAB)
    if _empty(save_16bit):
        save_16bit = None if large_file else True
    else:
        save_16bit = bool(save_16bit)
    nd = len(paths)
    result_paths = []
    for d in range(nd):
        p = paths[d]
        if not p.endswith(("/", os.sep)):
            p = p + "/"
        paths[d] = simplify_path(p) + "/"
        result_path = f"{paths[d]}/{result_dir_name}/"
        result_paths.append(result_path)
        os.makedirs(result_path, exist_ok=True)
        group_writable(result_path)
    if not uuid:
        uuid = get_uuid()

    parsed = parse_image_filenames(paths, zarr_file, channel_patterns)
    fnames, fsns = parsed.fnames, parsed.fsns
    fd_inds = [int(v) for v in parsed.fd_inds]
    ch_inds = [int(v) for v in parsed.ch_inds]
    nc = len(channel_patterns)
    factors = _numbers(unmix_factors)
    if len(set(ch_inds)) != nc:
        raise UnmixError(
            "Number of channels of the images does not match the number of channel patterns!"
        )
    if nc != factors.size:
        raise UnmixError("The number of images does not match that of the unmixing factors!")
    if ff_correction and (nc != len(ff_image_paths) or nc != len(background_paths)):
        raise UnmixError(
            "The number of flat field or background images does not match number of channels!"
        )
    bg = const_background
    if not _empty(bg):
        b = _numbers(bg)
        if b.size == 1:
            bg = tuple([float(b[0])] * nc)
        elif b.size != nc:
            raise UnmixError(
                "The number of constBackground values does not match number of channels!"
            )

    # group the files by channel: over the folders if each holds one channel, else per folder
    single_per_folder = (
        nd > 1
        and nc == nd
        and all(
            len({ch_inds[i] for i in range(len(fnames)) if fd_inds[i] == d}) == 1 for d in range(nd)
        )
    )
    if single_per_folder:
        sets = [(", ".join(paths), list(range(len(fnames))))]
    else:
        sets = [(paths[d], [i for i in range(len(fnames)) if fd_inds[i] == d]) for d in range(nd)]
    parts = [np.zeros((0, nc), np.int64)]
    for folder, idx in sets:
        names = [fnames[i] for i in idx]
        g, unlike = group_channels_by_time_point(names, channel_patterns, [ch_inds[i] for i in idx])
        _warn_of_groups(folder, names, g, unlike)
        # (-1: no file of the channel in the group)
        parts.append(np.asarray(idx, np.int64)[g[np.all(g >= 0, axis=1)]])
    groups = np.concatenate(parts, axis=0)

    ci = int(channel_ind)
    # (the large-file tasks, unmix_channels_zarr, always write zarr)
    ext = ".zarr" if save_zarr or large_file else ".tif"
    im_size = get_image_size(f"{paths[fd_inds[0]]}/{fnames[0]}")

    # (MATLAB's task strings: the factors with %0.10f, the sigmas with mat2str(..., 10), the
    # backgrounds and the offset with mat2str, lowerLimit with %.20d)
    factors_t = _through_text(tuple(factors.tolist()), "%0.10f")
    sigmas_t = _sigmas_text(unmix_sigmas, 10)
    bg_t = _through_mat2str(bg, 15)
    off_t = _through_mat2str(const_offset, 15)
    lower_t = _through_text(lower_limit, "%.20d")
    frame_fullpaths, result_fullpaths, tasks = [], [], []
    for row in groups:
        files = [f"{paths[fd_inds[x]]}/{fnames[x]}" for x in row]
        frame_fullpaths.append(files[ci])
        p = int(row[ci])
        result_fullpaths.append(f"{result_paths[fd_inds[p]]}/{fsns[p]}{ext}")
        sig = None if _empty(sigmas_t) else [list(np.atleast_1d(r)) for r in sigmas_t]
        # (what both ways take)
        common = {
            "mode": mode,
            "unmix_sigmas": sig,
            "result_dir_name": result_dir_name,
            "channel_ind": ci,
            "ff_correction": bool(ff_correction),
            "lower_limit": lower_t,
            "ff_image_paths": list(ff_image_paths),
            "background_paths": list(background_paths),
            "const_background": None if _empty(bg_t) else list(np.atleast_1d(bg_t)),
            "const_offset": None if _empty(off_t) else float(np.asarray(off_t).reshape(-1)[0]),
            "save_16bit": save_16bit,
            "block_size": [int(v) for v in block_size],
            "uuid": uuid,
        }
        if large_file:
            tasks.append(
                Task.of(
                    unmix_channels_zarr,
                    files,
                    list(factors_t),
                    batch_size=[int(v) for v in batch_size],
                    border_size=None if _empty(border_size) else [int(v) for v in border_size],
                    parse_cluster=bool(parse_cluster),
                    master_compute=bool(master_compute),
                    job_log_dir=job_log_dir,
                    cpus_per_task=int(cpus_per_task),
                    config_file=config_file,
                    mcc_mode=bool(mcc_mode),
                    **common,
                )
            )
        else:
            tasks.append(
                Task.of(
                    unmix_channels_file,
                    files,
                    list(factors_t),
                    zarr_file=bool(zarr_file),
                    save_zarr=bool(save_zarr),
                    **common,
                )
            )

    if large_file:
        size, factor = [float(v) for v in batch_size], 2.5
        if ff_correction or mode == "gaussian":
            # (a task that computes its blocks itself needs what unmix_channels_zarr asks for them)
            reach = _filter_reach(sigmas_t, factors) if mode == "gaussian" else [0, 0, 0]
            reach = reach if _empty(border_size) else [int(v) for v in border_size]
            size = [n + 2 * k for n, k in zip(size, reach, strict=True)]
            factor = max(factor, (nc + 1) * (1.5 if ff_correction else 1))
        mem_allocate = float(np.prod(size)) / 1024**3 * 4 * factor
    else:
        mem_allocate = float(np.prod([float(v) for v in im_size])) / 1024**3 * 4 * 2.5
    n_there = sum(map(exist, result_fullpaths))
    if n_there:
        print(
            f"unmix_channels_dataset: {n_there} of {len(result_fullpaths)} results exist and are "
            "kept, whatever settings they were made with (unmixing leaves no record of them).",
            flush=True,
        )
    of = get_image_dtype(frame_fullpaths[0], bool(zarr_file)) if frame_fullpaths else "uint16"
    cls = of if save_16bit is None else "uint16" if save_16bit else "single"
    if large_file and save_16bit and of in ("single", "double"):
        print(
            f"unmix_channels_dataset: the channel is {of}, its results are rounded to uint16: "
            "leave save_16bit out to keep its class.",
            flush=True,
        )
    datasets.warn_space(
        "unmix_channels_dataset",
        result_fullpaths,
        float(np.prod([float(v) for v in im_size])) * data_type_to_byte_number(cls),
    )
    byte = data_type_to_byte_number(of)
    done = framework.run_tasks(
        frame_fullpaths,
        result_fullpaths,
        tasks,
        **local_loop(
            parse_cluster,
            local_worker_num,
            frame_fullpaths,
            mem_allocate,
            # (what a worker takes at most: the measured bytes per voxel beside the channels, with
            # some room; MATLAB's estimate, the jobs', is 10 for any mode)
            0 if large_file else nc * byte + (14 if mode == "gaussian" else 9),
            lambda voxels: (
                1.0
                if large_file
                else tool_workers(
                    frame_fullpaths[0],
                    voxels * byte,
                    groups.size,
                    # (files of 117 MB: on 8 and 16 CPUs 0.87 to 1.01 of the time, on 24 0.71 to
                    # 0.85)
                    min_cpus=NETWORK_WORKER_MIN_CPUS,
                )
            ),
        ),
        job_log_dir=job_log_dir,
        master_compute=master_compute,
        cpus_per_task=cpus_per_task,
        mcc_mode=mcc_mode,
        config_file=config_file,
    )
    datasets.warn_failed(
        "unmix_channels_dataset",
        frame_fullpaths,
        result_fullpaths,
        done,
        parse_cluster=parse_cluster,
        data_path=paths[0],
        job_log_dir=job_log_dir,
        config_file=config_file,
    )
