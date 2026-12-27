"""The empty voxels beside the data (``edge_fill``, Python-only; parity row DC5).

A stitched volume has empty voxels (raw value 0: no tile there) beside its data. The iterations
take them for darkness and move light to the data's border, which comes out too bright, then too
dark, up to about the PSF's reach inside it; and the FFT's circular convolution joins the volume's
two x ends, which have nothing to do with each other. MATLAB's decon and the port's default do
both.

``'lines'``: before the iterations every empty voxel (0) within the PSF's reach of the data is
filled, at all edges, in gaps and holes, and the volume's ends are padded; see "The line fill".

``'mean'``, the simpler fill, for the x edges only: before the iterations

- **the fill**: in each row (one z, one y) the empty voxels outside its first and last nonzero
  voxel get the mean of the row's outermost ``N_MEAN`` data voxels of that side (background
  subtracted), up to ``reach`` voxels from the data. Zeros between a row's first and last nonzero
  voxel, and rows without data, stay;
- **the padding**: x is padded to the next 7-smooth size of at least ``reach`` voxels more, half
  at each end, each half with the mirror image of its own end (filled voxels included).
  ``fft_padding`` decides y and z as before.

``reach`` is the large-file decon's border along x (``decon.large.border_size``). What counts as
data stays the raw data's: the mask of ``edge_erosion`` and ``decon_offset`` comes from the raw
voxels, and filled voxels are 0 in the result, as without the fill.

**uint16 data are filled with whole counts** whose mean over any ``N_MEAN`` neighbouring filled
voxels is the row's mean (an ordered dither: exactly for a row with ``N_MEAN`` data voxels or more,
or 8, 4, 2 or 1; within 1/16 count for the narrow rows between), so that dim data are not biased
and no second copy of the data in single is needed. CPU and GPU fill the same values.

**The guard.** Where the camera's or an earlier step's values are clipped at 0, zeros are data, and
filling them is worse than leaving them. Zeros in runs shorter than ``GAP`` voxels between a row's
first and last nonzero voxel give such data away: when they are more than ``MAX_SCATTERED`` of the
rows' voxels, the data are padded and not filled, with a warning (``EdgeFillWarning``). Longer runs
are gaps between tiles and don't count. What it can't see: a solid band of real zeros at the edge of
data that have no scattered zeros looks like an empty edge, and is filled.

**Data without empty x edges are deconvolved as without the option** ('mean'): not padded, bit for
bit ``'none'``'s result (``has_empty_edges``).

**A large file is looked at once** (``file_zeros``: some of its chunks, spread over y and z, all of
x), before its batches: no empty edges (off for this file), empty edges (filled), or real zeros
(padded only). Every batch gets the answer (``edge_zeros``), so no batch decides by itself.

``'none'`` (None, the default everywhere, resolves to ``DEFAULT``): the data as they are,
MATLAB's way.

**The line fill** (``'lines'``; the kernels: ``kernels.decon.fill_lines`` and, with its bytes on a
GPU, ``kernels.decon_gpu.fill_lines``):

- **the pads** (``line_pads``), each to the next 7-smooth size, half at each end: z by at least a
  quarter of the reach (the large-file decon's border, per axis), y by all of it, x by half of it. A
  batch of a large file is padded along an axis only where it holds an end of the volume
  (``batch_ends``); along the others it gets ``fft_padding``'s size, and what that adds is filled in
  the same way;
- **the lines**: first along z, moved in x as the PSF is slanted (``psf_slope``), then y, then x. An
  empty voxel gets the mean of the 3 voxels where the data begin on each side, the sides weighted
  by 1 / distance, each up to the reach; a data voxel counts as the mean of the data in the 5 x 5
  (y, x) around it. A pad is one more gap, between the data's two ends; along y, where large files
  are cut into batches, each end's half is filled from that end alone;
- uint16 data are filled with whole counts, by rounding. Filled voxels are 0 in the result;
- **data without an empty voxel** are padded and their pads filled all the same: the volume's ends
  have the same error. That makes the FFTs larger;
- **the guard** is that of 'mean' (scattered zeros along x). Where zeros are real, only the pads are
  filled, with a warning. Two things are added to it here:

  - a call that subtracts no background (0, or none given to ``decon_lucy``, ``decon_lucy_omw`` and
    ``rl_decon_file``; the other functions take 100 then) says that its data begin at 0, so that a
    zero is a value, not a missing voxel (``no_offset``): its zeros are real, also in solid bands.
    With a background above 0 a solid band of zeros is taken for empty;
  - zeros at a (y, x) that is 0 in every plane looked at (``_defect_zeros``: a camera's dead pixels
    and columns) don't count as scattered, up to ``MAX_DEFECTS``;
- a large file's zeros are judged once, as for 'mean' (``file_zeros``).

**One x batch.** The large-file decon cuts x into batches of ``batch_size``; with the fill on it
takes the whole x axis as one batch when that has at most ``ONE_X_BATCH`` times the voxels of the
largest usual batch (``one_x_batch``), else the usual batches, each filled and padded. Without the
fill the batches are never merged: one batch then joins the volume's two ends.

**The result depends on the data and the call only**, not on the machine: neither the memory nor the
GPU, nor whether the CPU or a GPU runs it, changes the batches. A batch that does not fit is an
error, as without the fill.
"""

from __future__ import annotations

import math
import threading
import warnings
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from petakit5d.core.forks import renew_in_child
from petakit5d.params import Param

__all__ = [
    "DEFAULT",
    "EDGE_ENDS_PARAM",
    "EDGE_FILL_PARAM",
    "EDGE_REACH_PARAM",
    "EDGE_ZEROS_PARAM",
    "MODES",
    "ONE_X_BATCH",
    "EdgeFillError",
    "EdgeFillWarning",
    "FileZeros",
    "Lines",
    "Rows",
    "batch_ends",
    "batch_memory",
    "border_reach",
    "check_edge_fill",
    "file_zeros",
    "has_empty_edges",
    "line_pads",
    "no_offset",
    "one_piece_memory",
    "one_x_batch",
    "pad_filled",
    "pad_lines",
    "padded_and_filled",
    "psf_slope",
    "reach_of",
    "resolve",
    "scan",
    "x_pads",
]

MODES = ("lines", "mean", "none")
# THE DEFAULT (edge_fill None, in every function that takes it): 'none', MATLAB's result
DEFAULT = "none"
N_MEAN = 16  # data voxels of a row's side whose mean fills its empty voxels
GAP = 16  # zeros in a run of at least this many voxels inside a row: a gap, not real zeros
MAX_SCATTERED = 1e-3  # the share of scattered zeros above which nothing is filled
# 'lines': scattered zeros at the same (y, x) in all of at least DEFECT_PLANES planes are a camera's
# dead pixels, not real zeros, where all scattered zeros are at most this share
MAX_DEFECTS = 1e-2
DEFECT_PLANES = 16
# x is one batch where that has at most this many times the voxels of the largest usual batch (both
# as the FFTs take them): with half spectra (26 bytes a voxel, against 30 to 38 with full ones) it
# needs up to about what a usual batch needs with full ones (1.5 x 26 / 38 = 1.03); where the FFTs'
# y and x are both odd it takes 38 bytes a voxel too, up to about 2.2 times a usual batch's memory
ONE_X_BATCH = 1.5
# Host memory a filled batch's block task needs, for what its job asks: GB of the process, and bytes
# per voxel of the batch's FFTs (peaks measured with uint16 and single data, OMW and simplified: at
# most 33.6 on the CPU, 12.5 beside a GPU, there without the GPU I/O; double data on the CPU: 115)
PROCESS_GB = 1.0
CPU_BYTES_PER_VOXEL = 40
CPU_BYTES_PER_VOXEL_DOUBLE = 120
GPU_BYTES_PER_VOXEL = 16
# the same for a usual (not filled) in-place CPU batch, by the method (peaks measured with batches
# of 1.2 to 1.4 billion voxels, the default ones, of uint16 and single data: 27.2 and 31.2)
USUAL_BYTES = {"omw": 28, "simplified": 32}
# the same for a file in one piece on the CPU, by the method (peaks measured with uint16 and single
# data: 31.9 and 37.1), beside MATLAB's 40 per voxel of the data (one_piece_memory)
ONE_PIECE_BYTES = {"omw": 32, "simplified": 38}
SAMPLES = 16  # places (chunks along z and y, all of x) of a large file that file_zeros reads
SAMPLE_BYTES = 256 << 20  # at most, per place
_NO_BACKGROUND = 1e-30  # 'lines' in single or double data with background 0 (pad_lines)
_MAX_VOXELS = 2**31 - 1  # the FFTs' limit
SLOPE_FROM = 0.02  # the share of the PSF's peak from which a voxel counts for its slope
_BAD = "petakit5d:decon:edgeFill"
_REAL_ZEROS = "petakit5d:decon:edgeFillRealZeros"
# bit-reversed 0 .. 15: the thresholds of the ordered dither
_DITHER = np.array([0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15], dtype=np.int64)

EDGE_FILL_PARAM = Param(
    "edgeFill",
    None,
    "The empty voxels (raw value 0) beside the data ('omw' and 'simplified'), which make the "
    "data's borders too bright, then too dark. 'lines' fills them at all edges and in gaps, up to "
    "the PSF's reach, from the data at both ends of the lines through them (z along the PSF's "
    "slant, then y, then x) and pads the volume's ends, also of data without empty voxels (larger "
    "FFTs). 'mean', for the x edges only, fills "
    "them, up to the PSF's reach, with the mean of the row's last 16 data voxels and pads x with "
    "the data's mirror image at both ends, and leaves data without empty x edges as they are. "
    "With both the large-file decon takes x as one batch where that has at most 1.5 times the "
    "voxels of a usual batch, and data with real zeros are only padded, with a warning: those with "
    "scattered zeros and, with 'lines', those of a call that subtracts no background (parity row "
    "DC5). 'none' or None: MATLAB's, the data as they are.",
    python_only=True,
)
EDGE_REACH_PARAM = Param(
    "edgeReach",
    None,
    "With edge_fill 'mean': the voxels filled beside the data at most, and the least padding of "
    "x; with 'lines': the voxels filled along z, y and x, (z, y, x) or one number, which also "
    "decide the padding (None: the large-file decon's border, from the PSF; the large-file "
    "functions pass theirs).",
    convert="size_yxz",
    python_only=True,
)
EDGE_ENDS_PARAM = Param(
    "edgeEnds",
    None,
    "With edge_fill 'lines': whether the data hold an end of the volume along each axis (z, y, x), "
    "which is then padded (None: all; the large-file functions pass each batch's).",
    convert="flags_yxz",
    python_only=True,
)
EDGE_ZEROS_PARAM = Param(
    "edgeZeros",
    None,
    "With edge_fill on: what the data's zeros are ('mean': those at the x edges): 'empty' "
    "(filled), 'real' (padded only) or None (decided from these data, which 'mean' leaves as they "
    "are without empty edges, and with 'lines' from the background); the large-file functions "
    "decide once per file and pass it.",
    python_only=True,
)


class EdgeFillError(ValueError):
    def __init__(self, message: str, identifier: str = _BAD):
        super().__init__(message)
        self.identifier = identifier


class EdgeFillWarning(UserWarning):
    """The data have real zeros: padded, not filled."""

    identifier = _REAL_ZEROS


class Rows(NamedTuple):
    """The rows of (z, y, x) data: the ``first`` and ``last`` voxel with data of each (row z * ny
    + y; an empty row: 0 and -1; int32, on the host or the GPU), and whether to ``fill``."""

    first: Any
    last: Any
    fill: bool


class Lines(NamedTuple):
    """The reach of ``'lines'`` ('mean': a number): the voxels filled beside the data at most, the
    ``ends`` of the volume that the data hold, both per axis (z, y, x), and the ``slope`` of the z
    lines in x, voxels a plane"""

    reach: tuple[int, int, int]
    ends: tuple[bool, bool, bool] = (True, True, True)
    slope: float = 0.0


class FileZeros(NamedTuple):
    """What ``file_zeros`` found: ``zeros`` 'none' (no empty x edges; not with 'lines'), 'empty' or
    'real'; the ``share`` of scattered zeros; the rows with empty edges ('lines': the empty
    voxels, ``edge``) of the ``rows`` read ('lines': the voxels)"""

    zeros: str
    share: float
    edge: int
    rows: int


# ---------------------------------------------------------------------------------------------
# the option
# ---------------------------------------------------------------------------------------------


def check_edge_fill(v: Any, method: str | None = None) -> str | None:
    """the mode in lower case: 'lines', 'mean' or 'none' (any case), or None (the default); else
    EdgeFillError, also for a fill with a ``method`` that has no such decon ('original',
    'cudagen')"""
    if v is None:
        return None
    if not (isinstance(v, str) and v.lower() in MODES):
        raise EdgeFillError(f"edge_fill must be 'lines', 'mean', 'none' or None, not {v!r}")
    v = v.lower()
    if v != "none" and method is not None and str(method).lower() not in ("omw", "simplified"):
        raise EdgeFillError(
            f"edge_fill {v!r} is for the methods 'omw' and 'simplified', not {method!r}"
        )
    return v


def resolve(v: Any) -> str:
    v = check_edge_fill(v)
    return DEFAULT if v is None else v


def reach_of(
    edge_fill: Any, edge_reach: Any, psf: Any, edge_erosion: Any = 0, edge_ends: Any = None
) -> int | Lines | None:
    """the reach of a decon with ``edge_fill`` (None: off): ``edge_reach``, or the large-file
    decon's border for the PSF ((z, y, x) or (y, x)), from its support: along x for 'mean', a
    ``Lines`` for 'lines'"""
    mode = resolve(edge_fill)
    if mode == "none":
        return None
    if isinstance(edge_reach, Lines):  # (as an earlier call resolved it)
        return edge_reach
    given = edge_reach is not None and np.asarray(edge_reach, dtype=object).size > 0
    if given:
        try:
            v = np.asarray(edge_reach, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError):  # (text, a ragged list, a huge int)
            v = np.zeros(0)
        flags = np.asarray(edge_reach, dtype=object).reshape(-1).tolist()
        if (
            v.size not in (1, 3)
            or any(isinstance(r, bool | np.bool_) for r in flags)
            or not all(r >= 1 and r.is_integer() for r in v.tolist())
        ):
            raise EdgeFillError(
                f"edge_reach must be a positive integer, or three (z, y, x), not {edge_reach!r}"
            )
        border = tuple(int(r) for r in (v if v.size == 3 else np.repeat(v, 3)))
    else:
        border = _psf_border(psf, edge_erosion)
    if mode == "mean":
        return border[2]
    ends = [True] * 3 if edge_ends is None else np.asarray(edge_ends).reshape(-1).tolist()
    if len(ends) != 3:
        raise EdgeFillError(f"edge_ends must be three flags (z, y, x), not {edge_ends!r}")
    return Lines(border, tuple(bool(e) for e in ends), psf_slope(psf))


def border_reach(edge_fill: str, border: Sequence[int]) -> int | list[int]:
    """the ``edge_reach`` that a large file's batches get from its ``border`` (z, y, x)"""
    return [int(v) for v in border] if edge_fill == "lines" else int(border[2])


def psf_slope(psf: Any) -> float:
    """how far the PSF ((z, y, x), as the decon uses it) moves in x from a plane to the next, in
    voxels: the least-squares line through its centre, weighted by the squares. Only voxels above
    ``SLOPE_FROM`` of its peak count: the faint, far ones would weigh by their distance. 0 for
    an image or an upright PSF."""
    p = np.asarray(psf)
    if p.ndim != 3 or min(p.shape) < 1 or p.shape[0] == 1:
        return 0.0
    at = np.nonzero(p > SLOPE_FROM * p.max())
    w = p[at].astype(np.float64) ** 2
    z, x = at[0] - p.shape[0] // 2, at[2] - p.shape[2] // 2
    total = float((w * z * z).sum())
    return float((w * z * x).sum()) / total if total > 0 else 0.0


def _psf_border(psf: Any, edge_erosion: Any) -> tuple[int, int, int]:
    from petakit5d.decon.large import border_size
    from petakit5d.decon.psf import PSFError, crop_psf_support

    p = np.asarray(psf)
    try:
        p = crop_psf_support(p)
    except PSFError:  # (a PSF of zeros)
        pass
    e = float(np.asarray(edge_erosion, dtype=np.float64).reshape(-1)[0])
    return border_size((1, 1, *p.shape)[-3:], e)


def x_pads(shape: Sequence[int], pads: Any, reach: int) -> tuple[tuple[int, int], ...]:
    """``pads`` (of ``fft_padding``; None: none) of an array of ``shape`` with x's (the last
    axis) replaced: at least ``reach`` voxels to a 7-smooth size, half at each end"""
    from petakit5d.decon.padding import smooth_size

    n = int(shape[-1])
    k = smooth_size(n + int(reach)) - n
    base = tuple((0, 0) for _ in shape) if pads is None else tuple(pads)
    return (*base[:-1], (k // 2, k - k // 2))


def line_pads(shape: Sequence[int], pads: Any, lines: Lines) -> tuple[tuple[int, int], ...]:
    """The pads of an array of ``shape`` ((z, y, x) or (y, x)) with 'lines', half at each end: to
    a 7-smooth size at least a quarter (z), all (y) or half (x) of the reach larger where the data
    hold an end of the volume, else ``pads``' (of ``fft_padding``; None: none). A single plane has
    no neighbours along z and is not padded."""
    from petakit5d.decon.padding import smooth_size

    out = []
    for q, n in zip(range(3 - len(shape), 3), shape, strict=True):
        k = 0 if pads is None else sum(pads[q - 3])
        if lines.ends[q] and not (q == 0 and n == 1):
            k = smooth_size(int(n) - (-lines.reach[q] // (4, 1, 2)[q])) - int(n)
        out.append((k // 2, k - k // 2))
    return tuple(out)


def fill_pads(shape: Sequence[int], pads: Any, reach: int | Lines) -> tuple[tuple[int, int], ...]:
    """``x_pads`` or ``line_pads``, by the ``reach``"""
    return (line_pads if isinstance(reach, Lines) else x_pads)(shape, pads, reach)


def words(reach: int | Lines) -> str:
    """what pads the FFT domain, for messages"""
    return "edge_fill 'lines'" if isinstance(reach, Lines) else "x by edge_fill 'mean'"


# ---------------------------------------------------------------------------------------------
# the rows' data, and the guard
# ---------------------------------------------------------------------------------------------


def check_edge_zeros(v: Any) -> str | None:
    if v is None or (isinstance(v, str) and v in ("empty", "real")):
        return v
    raise EdgeFillError(f"edge_zeros must be 'empty', 'real' or None, not {v!r}")


def has_empty_edges(data: Any) -> bool:
    """whether a row of ``data`` ((z, y, x) or (y, x); NumPy, CuPy or a tile in GPU memory) with a
    nonzero voxel begins or ends with a zero"""
    a = getattr(data, "array", data) if getattr(data, "_pk5d_device_tile", False) else data
    v = a.reshape((-1, *a.shape[-2:]))
    if not isinstance(a, np.ndarray):
        return _scan_gpu(v)[4] > 0
    if v.shape[-1] == 0:
        return False
    for plane in v:
        y = np.flatnonzero((plane[:, 0] == 0) | (plane[:, -1] == 0))
        if y.size and plane[y].any():
            return True
    return False


def _warn_real(share: float, shape: Sequence[int], lines: bool = False) -> None:
    what = "they are not filled, only the volume's ends are" if lines else ""
    warnings.warn(
        EdgeFillWarning(
            f"{100 * share:.3g}% of the voxels between the first and last nonzero voxel of the "
            f"rows are single zeros or short runs of them (more than {100 * MAX_SCATTERED:g}%), so "
            f"zeros are real values in these data of size {tuple(shape)}: "
            + (what or "their x edges are padded, not filled")
            + " (edge_fill)"
        ),
        stacklevel=3,
    )


def no_offset(background: Any) -> bool:
    """whether a call says that its data begin at 0: no ``background`` is subtracted (0 or less;
    None: not known here). Then the data's zeros are values, not missing voxels"""
    return background is not None and np.size(background) == 1 and float(np.max(background)) <= 0


def _warn_no_offset(empty: int, voxels: int) -> None:
    warnings.warn(
        EdgeFillWarning(
            f"No background is subtracted, so the zeros in these data ({empty} of {voxels} voxels "
            "looked at) are taken for real values: they are not filled, only the volume's ends "
            "are. If they are voxels without data (no tile there), give the background that the "
            "data have, for example 1 for flat-field corrected data with constOffset 1 "
            "(edge_fill 'lines')"
        ),
        stacklevel=3,
    )


def sample_places(
    im_size: Sequence[int], chunk: Sequence[int], itemsize: int
) -> list[tuple[int, ...]]:
    """the boxes (all of x) that ``file_zeros`` reads of a file: ``SAMPLES`` of its chunks along z
    and y (all where there are fewer), evenly spaced along y, their z taking every chunk in turn
    (with more than ``SAMPLES`` chunks along z evenly spaced ones); chunks of fewer than 128
    planes or rows are taken together, larger ones than 256 in part, and a box has at most
    ``SAMPLE_BYTES``"""
    nz, ny, nx = (int(v) for v in im_size)
    step = [-(-128 // int(c)) * int(c) for c in chunk[:2]]
    zs, ys = range(0, nz, step[0]), range(0, ny, step[1])
    if len(zs) * len(ys) <= SAMPLES:
        cells = [(z, y) for y in ys for z in zs]
    else:

        def even(r: range, k: int) -> int:
            return r[(2 * k + 1) * len(r) // (2 * SAMPLES)]

        # (no cell twice: where a y comes n times in a row there are more than n chunks along z)
        cells = [
            (even(zs, k) if len(zs) > SAMPLES else zs[k % len(zs)], even(ys, k))
            for k in range(SAMPLES)
        ]
    hy = min(step[1], 256)
    hz = max(1, min(step[0], 256, SAMPLE_BYTES // max(1, hy * nx * int(itemsize))))
    return [(z, y, 0, min(nz, z + hz), min(ny, y + hy), nx) for z, y in cells]


def file_zeros(
    source: Any, threads: int | None = None, mode: str = "mean", background: Any = None
) -> FileZeros:
    """What the zeros at the x edges ('lines': all zeros) of a large file are, for all its batches,
    of which 'lines' fills any that is empty, also where none was found here. ``source`` is a
    (z, y, x) array, looked at as a whole, or the path of a zarr file, of which
    ``sample_places`` are read. The guard's share is that of all rows looked at together ('lines':
    without a camera's defects; with a ``background`` of 0 the zeros are real, ``no_offset``). Says
    it in the job log, or warns of real zeros."""
    if isinstance(source, np.ndarray):
        shape = source.shape
        parts: Any = (source,)
    else:
        from petakit5d.io import get_zarr_info, read_zarr

        info = get_zarr_info(source)
        shape = tuple(int(v) for v in info.size[:3])
        boxes = sample_places(shape, info.block_size, np.dtype(info.dtype).itemsize)
        parts = (read_zarr(source, input_bbox=b, num_threads=threads) for b in boxes)
    count = short = edge = rows = voxels = defects = 0
    for a in parts:
        v = a.reshape((-1, *a.shape[-2:]))
        _, _, c, s, e = _scan_host(v, threads)
        count, short, edge = count + c, short + s, edge + e
        rows += v.shape[0] * v.shape[1]
        voxels += v.size
        if mode == "lines" and s > MAX_SCATTERED * (c + s):  # (else its defects can't matter)
            defects += _defect_zeros(v, threads)
    share = short / max(1, count + short)
    if mode == "lines":
        guard, share = share, _without_defects(count, short, defects)
        _say_defects(guard, share, defects)
        zeros = "empty" if share <= MAX_SCATTERED else "real"
        if zeros == "real":
            _warn_real(share, shape, True)
        elif no_offset(background):
            zeros = "real"
            if voxels > count:
                _warn_no_offset(voxels - count, voxels)
            else:
                print(
                    "edge_fill 'lines': the volume's ends are padded; zeros would be real values "
                    f"(no background is subtracted; none in the {voxels} voxels looked at).",
                    flush=True,
                )
        else:
            print(
                f"edge_fill 'lines': empty voxels are filled ({voxels - count} of {voxels} voxels "
                "looked at), the volume's ends padded.",
                flush=True,
            )
        return FileZeros(zeros, share, voxels - count, voxels)
    zeros = "none" if edge == 0 else "empty" if share <= MAX_SCATTERED else "real"
    if zeros == "real":
        _warn_real(share, shape)
    else:
        what = (
            "no empty x edges: off for this file" if edge == 0 else "the empty x edges are filled"
        )
        print(f"edge_fill 'mean': {what} ({edge} of {rows} rows looked at have some).", flush=True)
    return FileZeros(zeros, share, edge, rows)


def scan(data: Any, threads: int | None = None, zeros: str | None = None) -> Rows:
    """The rows of the raw ``data`` ((z, y, x) or (y, x), a NumPy or CuPy array), and whether to
    fill them: as ``zeros`` says ('empty' or 'real', the file's), or for None by the guard; says in
    the job log what is filled, or warns that nothing is."""
    v = data.reshape((-1, *data.shape[-2:]))
    if isinstance(data, np.ndarray):
        first, last, count, short, edge = _scan_host(v, threads)
    else:
        first, last, count, short, edge = _scan_gpu(v)
    share = short / max(1, count + short)
    fill = edge > 0 and (share <= MAX_SCATTERED if zeros is None else zeros == "empty")
    if zeros is None and edge > 0 and not fill:
        _warn_real(share, data.shape)
    elif fill:
        n = v.shape[0] * v.shape[1]
        print(f"Empty x edges filled (edge_fill 'mean'): {edge} of {n} rows.", flush=True)
    return Rows(first, last, fill)


def _runs(zero: np.ndarray, first: np.ndarray, last: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """where the runs of ``zero`` (rows, x) between the ``first`` and ``last`` nonzero voxel of the
    rows begin and end, as indices of rows of nx + 1"""
    x = np.arange(zero.shape[1])
    z = zero & (x > first[:, None]) & (x < last[:, None])
    d = np.diff(np.pad(z, ((0, 0), (1, 1))).astype(np.int8), axis=1).reshape(-1)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _short_zeros(plane: np.ndarray, first: np.ndarray, last: np.ndarray) -> int:
    """the zeros in runs shorter than GAP between the first and last nonzero voxel of the rows"""
    start, end = _runs(plane == 0, first, last)
    n = end - start
    return int(n[n < GAP].sum())


def _without_defects(count: int, short: int, defects: int) -> float:
    """the share of scattered zeros among ``count`` nonzero voxels and ``short`` such zeros, without
    the ``defects`` among them, which are only believed up to ``MAX_DEFECTS``"""
    if short > MAX_DEFECTS * (count + short):
        defects = 0
    return (short - defects) / max(1, count + short)


def _say_defects(guard: float, share: float, defects: int) -> None:
    if guard > MAX_SCATTERED >= share:
        print(
            f"edge_fill 'lines': of the scattered zeros ({100 * guard:.3g}%) {defects} are at a "
            "(y, x) that is 0 in every plane: taken for a camera's dead pixels, not for real "
            "zeros. If they are from a mask that all planes share, leave the option off.",
            flush=True,
        )


def _defect_zeros(v: Any, threads: int | None = None) -> int:
    """how many of the scattered zeros of ``v`` ((z, y, x); NumPy or CuPy) are at a (y, x) that is 0
    in every plane, as a camera's dead pixels and columns are; 0 for fewer than
    ``DEFECT_PLANES`` planes, where real zeros can meet by chance"""
    nz, ny, nx = v.shape
    if nz < DEFECT_PLANES:
        return 0
    if not isinstance(v, np.ndarray):
        return _defects_gpu(v)
    from petakit5d.decon.padding import _slabs

    dead = np.ones((ny, nx), bool)
    for plane in v:
        dead &= plane == 0
    rows = np.flatnonzero(dead.any(axis=1))
    # (before each voxel of the rows, and at each one's end: the dead ones so far)
    before = np.pad(np.cumsum(np.pad(dead[rows], ((0, 0), (0, 1))).reshape(-1)), (1, 0))
    out = np.zeros(nz, np.int64)

    def planes(z0: int, z1: int) -> None:
        for z in range(z0, z1):
            lit = v[z][rows] != 0
            first, last = lit.argmax(axis=1), nx - 1 - lit[:, ::-1].argmax(axis=1)
            last[~lit.any(axis=1)] = -1  # (a row without data has none)
            start, end = _runs(~lit, first, last)
            s = end - start < GAP
            out[z] = (before[end[s]] - before[start[s]]).sum()

    if rows.size:
        _slabs(planes, nz, threads)
    return int(out.sum())


def _scan_host(v: np.ndarray, threads: int | None):
    from petakit5d.decon.padding import _slabs

    nz, ny, nx = v.shape
    first = np.zeros((nz, ny), np.int32)
    last = np.full((nz, ny), -1, np.int32)
    count = np.zeros((nz, 3), np.int64)

    def planes(z0: int, z1: int) -> None:
        for z in range(z0, z1):
            m = v[z] != 0
            n = np.count_nonzero(m, axis=1)
            has = n > 0
            a = m.argmax(axis=1)
            b = nx - 1 - m[:, ::-1].argmax(axis=1)
            first[z][has], last[z][has] = a[has], b[has]
            inside = has & (b - a + 1 != n)
            short = _short_zeros(v[z][inside], a[inside], b[inside]) if inside.any() else 0
            count[z] = n.sum(), short, np.count_nonzero(has & ((a > 0) | (b < nx - 1)))

    _slabs(planes, nz, threads)
    return first.reshape(-1), last.reshape(-1), *(int(k) for k in count.sum(axis=0))


# ---------------------------------------------------------------------------------------------
# the padded data
# ---------------------------------------------------------------------------------------------


def pad_filled(
    data: Any, pads: Any, rows: Rows, reach: int, background: float, threads: int | None = None
) -> Any:
    """A new array: ``data`` (uint16, single or double; (z, y, x) or (y, x), NumPy or CuPy) with
    its empty x edges filled (where ``rows.fill``) and padded by ``pads`` with the mirror image.
    ``background`` (a scalar) is the one that is subtracted later: the filled voxels are then
    the mean of the row's voxels as the iterations see them."""
    from petakit5d.decon.padding import pad

    if not rows.fill:
        return pad(data, pads, threads)
    bg = float(background)
    host = isinstance(data, np.ndarray)

    def fill(a: Any, z0: int, z1: int, x0: int) -> None:
        if host:
            _fill_host(a, z0, z1, x0, data.shape[-2:], rows, int(reach), bg)
        else:
            _fill_gpu(a, x0, data.shape[-2:], rows, int(reach), bg)

    return pad(data, pads, threads, fill)


def pad_lines(
    data: Any, pads: Any, lines: Lines, background: float, real: bool, threads: int | None = None
) -> tuple[Any, bool]:
    """(a new array: ``data`` (uint16, single or double; (z, y, x) or (y, x), NumPy or CuPy) padded
    by ``pads`` and filled along lines (only the pads where the data's zeros are ``real``);
    whether voxels of the data were filled). ``background``: as ``pad_filled``'s"""
    v = data.reshape((-1, *data.shape[-2:]))
    p = ((0, 0),) * (3 - len(pads)) + tuple(pads)
    shape = tuple(int(n) + lo + hi for n, (lo, hi) in zip(v.shape, p, strict=True))
    origin = [lo for lo, _ in p]
    z, y, x = (slice(lo, lo + int(n)) for n, (lo, _) in zip(v.shape, p, strict=True))
    bg = float(background)
    bg = float(_background_uint16(bg)) if data.dtype == np.uint16 else bg
    reach = (lines.reach[0] if shape[0] > 1 else 0, *lines.reach[1:])
    ring = [lo + hi > 0 for lo, hi in p]
    # (each y end's pad from that end alone: a batch with one of the ends then has the pad that the
    # whole volume has)
    ring[1] = ring[1] and not lines.ends[1]
    # (without a background a pad's value can be 0, which the lines after it would take for no value
    # yet, and fill from the bright voxels beside it: whole numbers are filled one higher, others
    # from a background too small to count)
    lift = bg == 0 and data.dtype == np.uint16
    if bg == 0:
        bg = 1.0 if lift else _NO_BACKGROUND
    args = (origin, reach, ring, lines.slope, bg, real)
    if isinstance(data, np.ndarray):
        from petakit5d.decon.padding import _slabs
        from petakit5d.kernels.decon import fill_lines

        v = np.ascontiguousarray(v)
        out = np.zeros(shape, data.dtype)

        raw = np.empty(v.shape, v.dtype) if lift else v

        def planes(z0: int, z1: int) -> None:
            if lift:
                raw[z0:z1] = _lifted(v[z0:z1])
            out[z0 + origin[0] : z1 + origin[0], y, x] = raw[z0:z1]

        def lower(z0: int, z1: int) -> None:
            out[z0:z1] -= out[z0:z1] != 0

        def data_again(z0: int, z1: int) -> None:
            q = out[z0 + origin[0] : z1 + origin[0], y, x]
            np.maximum(q, v[z0:z1], out=q)

        _slabs(planes, v.shape[0], threads)
        n = fill_lines(out, raw, *args, threads=threads)
        if lift:
            _slabs(lower, shape[0], threads)
            _slabs(data_again, v.shape[0], threads)
    else:
        from petakit5d.gpu._cupy import import_cupy
        from petakit5d.kernels.decon_gpu import fill_lines as fill_gpu

        cp = import_cupy()
        out = cp.zeros(shape, data.dtype)
        raw = _lifted(v) if lift else v
        out[z, y, x] = raw
        n = fill_gpu(out, raw, *args)
        del raw
        if lift:
            out -= out != 0
            out[z, y, x] = cp.maximum(out[z, y, x], v)
    return out.reshape(shape[3 - data.ndim :]) if data.ndim < 3 else out, n > 0


def _lifted(v: Any) -> Any:
    """uint16 ``v`` one higher where it is not 0 (65535 stays)"""
    return np.minimum(v, np.uint16(65534)) + (v != 0)


def padded_and_filled(
    data: Any,
    pads: Any,
    reach: int | Lines,
    background: float,
    threads: int | None = None,
    zeros: str | None = None,
) -> tuple[Any, bool]:
    """(the raw ``data`` padded and filled as ``reach`` says; whether voxels of the data were
    filled): ``zeros`` as ``scan``'s, for None with 'lines' also by the ``background``
    (``no_offset``)"""
    if not isinstance(reach, Lines):
        rows = scan(data, threads, zeros)
        return pad_filled(data, pads, rows, reach, background, threads), rows.fill
    if zeros is None:
        v = data.reshape((-1, *data.shape[-2:]))
        host = isinstance(data, np.ndarray)
        _, _, count, short, _ = _scan_host(v, threads) if host else _scan_gpu(v)
        share = short / max(1, count + short)
        if share > MAX_SCATTERED:
            defects = _defect_zeros(v, threads)
            guard, share = share, _without_defects(count, short, defects)
            _say_defects(guard, share, defects)
        zeros = "real" if share > MAX_SCATTERED or no_offset(background) else "empty"
        if share > MAX_SCATTERED:
            _warn_real(share, data.shape, True)
        elif zeros == "real":
            if v.size > count:
                _warn_no_offset(v.size - count, v.size)
        else:
            print(
                f"edge_fill 'lines': {v.size - count} of {v.size} voxels are empty: filled within "
                "the PSF's reach of the data, the ends padded.",
                flush=True,
            )
    return pad_lines(data, pads, reach, background, zeros == "real", threads)


def _background_uint16(bg: float) -> int:
    from petakit5d.kernels.decon_gpu import background_uint16

    return background_uint16(bg)


def _fill_host(a, z0: int, z1: int, x0: int, yx, rows: Rows, reach: int, bg: float) -> None:
    """fill the rows of the planes z0 .. z1 of ``a``, whose data begin at x0"""
    ny, nx = yx
    integer = a.dtype == np.uint16
    b16 = _background_uint16(bg) if integer else 0
    dist = np.arange(reach)
    for z in range(z0, z1):
        w = a[z, :ny, x0 : x0 + nx]
        first = rows.first[z * ny : (z + 1) * ny].astype(np.int64)
        last = rows.last[z * ny : (z + 1) * ny].astype(np.int64)
        for start, step, empty in ((first, 1, first), (last, -1, nx - 1 - last)):
            y = np.flatnonzero((last >= 0) & (empty > 0))
            if y.size == 0:
                continue
            s, e = start[y], empty[y]
            n = np.minimum(N_MEAN, last[y] - first[y] + 1)
            total = np.zeros(y.size, np.int64 if integer else np.float64)
            for k in range(N_MEAN):  # (in this order, as the GPU: double sums are not exact)
                q = k < n
                t = w[y[q], s[q] + step * k]
                if integer:
                    t = np.maximum(t.astype(np.int64) - b16, 0)
                else:
                    t = t.astype(np.float64) - bg
                    t = np.where(t > 0, t, 0.0)
                total[q] += t
            i, d = np.nonzero(dist < e[:, None])
            x = s[i] - step * (1 + d)
            if integer:
                r = (_DITHER[(d + 7 * y[i] + 3 * z) & 15] * n[i]) >> 4
                w[y[i], x] = b16 + (total[i] + r) // n[i]
            else:
                w[y[i], x] = (total / n + bg)[i]


_SOURCE = r"""
typedef long long idx_t;
typedef unsigned long long cnt_t;
#define LOOP(i, n) for (idx_t i = blockIdx.x * (idx_t)blockDim.x + threadIdx.x; i < (n); \
                        i += (idx_t)blockDim.x * gridDim.x)

// each row's first and last nonzero voxel; count: the nonzero voxels, the zeros between them in
// runs shorter than gap, the rows with empty voxels at an end
template <typename T>
__global__ void edge_scan(const T* __restrict__ in, const idx_t rows, const int nx, const int gap,
                          int* __restrict__ first, int* __restrict__ last,
                          cnt_t* __restrict__ count) {
    cnt_t n = 0, zeros = 0, edge = 0;
    LOOP(r, rows) {
        const T* p = in + r * nx;
        int a = -1, b = -1, run = 0;
        for (int x = 0; x < nx; x++) {
            if (p[x] != 0) {
                if (a < 0) a = x;
                else if (run < gap) zeros += run;
                b = x;
                run = 0;
                n++;
            } else run++;
        }
        first[r] = a < 0 ? 0 : a;
        last[r] = b;
        if (b >= 0 && (a > 0 || b < nx - 1)) edge++;
    }
    if (n) atomicAdd(count, n);
    if (zeros) atomicAdd(count + 1, zeros);
    if (edge) atomicAdd(count + 2, edge);
}

// the zeros that edge_scan counts at a (y, x) where no plane has light (lit: ny * nx)
template <typename T>
__global__ void edge_defects(const T* __restrict__ in, const bool* __restrict__ lit,
                             const idx_t rows, const int ny, const int nx, const int gap,
                             cnt_t* __restrict__ count) {
    cnt_t n = 0;
    LOOP(r, rows) {
        const T* p = in + r * nx;
        const bool* q = lit + (r % ny) * nx;
        bool data = false;
        int run = 0, dead = 0;
        for (int x = 0; x < nx; x++) {
            if (p[x] != 0) {
                if (data && run < gap) n += dead;
                data = true;
                run = dead = 0;
            } else {
                run++;
                dead += !q[x];
            }
        }
    }
    if (n) atomicAdd(count, n);
}

__device__ __forceinline__ int dither(const int k) {  // the low 4 bits reversed
    return ((k & 1) << 3) | ((k & 2) << 1) | ((k & 4) >> 1) | ((k & 8) >> 3);
}
template <typename T> struct Sum { typedef double type; };
template <> struct Sum<unsigned short> { typedef idx_t type; };
__device__ __forceinline__ idx_t above(const unsigned short v, const double bg, const int b16) {
    return v > b16 ? (idx_t)(v - b16) : (idx_t)0;
}
template <typename T>
__device__ __forceinline__ double above(const T v, const double bg, const int b16) {
    const double t = (double)v - bg;
    return t > 0.0 ? t : 0.0;
}
__device__ __forceinline__ void put(unsigned short* o, const idx_t s, const int n, const int k,
                                    const double bg, const int b16) {
    *o = (unsigned short)(b16 + (s + ((dither(k) * n) >> 4)) / n);
}
template <typename T>
__device__ __forceinline__ void put(T* o, const double s, const int n, const int k,
                                    const double bg, const int b16) {
    *o = (T)(s / (double)n + bg);
}
template <typename T>
__global__ void edge_fill(T* __restrict__ out, const int* __restrict__ first,
                          const int* __restrict__ last, const idx_t rows, const int ny,
                          const int nx, const int nyp, const int nxp, const int x0,
                          const int n_mean, const int reach, const double bg, const int b16) {
    LOOP(r, rows) {
        const int a = first[r], b = last[r];
        if (b < 0) continue;
        const int z = (int)(r / ny), y = (int)(r % ny);
        T* p = out + ((idx_t)z * nyp + y) * nxp + x0;
        const int n = b - a + 1 < n_mean ? b - a + 1 : n_mean, k0 = 7 * y + 3 * z;
        if (a > 0) {
            typename Sum<T>::type s = 0;
            for (int k = 0; k < n; k++) s += above(p[a + k], bg, b16);
            for (int d = 0; d < reach && d < a; d++) put(p + a - 1 - d, s, n, d + k0, bg, b16);
        }
        if (b < nx - 1) {
            typename Sum<T>::type s = 0;
            for (int k = 0; k < n; k++) s += above(p[b - k], bg, b16);
            for (int d = 0; d < reach && d < nx - 1 - b; d++)
                put(p + b + 1 + d, s, n, d + k0, bg, b16);
        }
    }
}
"""
_CT = {
    np.dtype(np.uint16): "unsigned short",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
}
_NAMES = ("edge_scan", "edge_defects", "edge_fill")
_modules: dict[int, Any] = {}
_modules_lock = threading.Lock()
renew_in_child(globals(), _modules_lock=threading.Lock)


def _kernel(name: str, dtype: Any) -> Any:
    from petakit5d.gpu._cupy import import_cupy

    dev = import_cupy().cuda.Device().id
    with _modules_lock:
        m = _modules.get(dev)
        if m is None:
            from petakit5d.gpu import kernels

            names = [f"{k}<{t}>" for k in _NAMES for t in _CT.values()]
            m = kernels.load_source(_SOURCE, name="edges.cu", name_expressions=names)
            _modules[dev] = m
    return m[f"{name}<{_CT[np.dtype(dtype)]}>"]


def _grid(rows: int) -> int:
    return max(1, min(-(-int(rows) // 256), 1 << 20))


def _scan_gpu(v: Any):
    from petakit5d.gpu._cupy import import_cupy

    cp = import_cupy()
    nz, ny, nx = v.shape
    rows = nz * ny
    first, last = cp.empty(rows, cp.int32), cp.empty(rows, cp.int32)
    count = cp.zeros(3, cp.uint64)
    _kernel("edge_scan", v.dtype)(
        _grid(rows), 256, (v, np.int64(rows), np.int32(nx), np.int32(GAP), first, last, count)
    )
    return first, last, *(int(k) for k in count.get())


def _defects_gpu(v: Any) -> int:
    from petakit5d.gpu._cupy import import_cupy

    cp = import_cupy()
    nz, ny, nx = v.shape
    rows = nz * ny
    count = cp.zeros(1, cp.uint64)
    ints = (np.int32(k) for k in (ny, nx, GAP))
    _kernel("edge_defects", v.dtype)(
        _grid(rows), 256, (v, v.any(axis=0), np.int64(rows), *ints, count)
    )
    return int(count.get()[0])


def _fill_gpu(a: Any, x0: int, yx, rows: Rows, reach: int, bg: float) -> None:
    ny, nx = yx
    nyp, nxp = a.shape[-2:]
    n = rows.first.size
    b16 = _background_uint16(bg) if a.dtype == np.uint16 else 0
    ints = (np.int32(k) for k in (ny, nx, nyp, nxp, x0, N_MEAN, reach))
    _kernel("edge_fill", a.dtype)(
        _grid(n), 256, (a, rows.first, rows.last, np.int64(n), *ints, np.float64(bg), np.int32(b16))
    )


# ---------------------------------------------------------------------------------------------
# one x batch
# ---------------------------------------------------------------------------------------------


def batch_ends(box: Sequence[int], im_size: Sequence[int]) -> list[bool]:
    """per axis, whether the batch ``box`` (z0, y0, x0, z1, y1, x1) holds an end of its volume"""
    return [int(box[q]) == 0 or int(box[q + 3]) >= int(im_size[q]) for q in range(3)]


def _batches(boxes: Any, im_size: Sequence[int]) -> list[tuple[list[int], list[bool]]]:
    """the sizes (z, y, x) of the input boxes ``boxes`` and the ends of the volume they hold, each
    pair once"""
    b = np.asarray(boxes, dtype=np.int64).reshape(-1, 6)
    ends = np.array([batch_ends(v, im_size) for v in b.tolist()], dtype=np.int64)
    both = np.unique(np.concatenate([b[:, 3:] - b[:, :3], ends], axis=1), axis=0).tolist()
    return [(v[:3], [bool(e) for e in v[3:]]) for v in both]


def fft_shape(
    shape: Sequence[int],
    method: str,
    fft_padding: str | None,
    reach: int | Sequence[int] | None,
    ends: Sequence[bool] = (True, True, True),
) -> tuple[int, ...]:
    """the size of a batch's FFTs; ``reach`` None: without the fill, else ``border_reach``'s"""
    from petakit5d.decon import padding as FP

    pads = FP.fft_pads(shape, FP.resolve(fft_padding, method))
    if reach is not None:
        lines = np.size(reach) == 3
        pads = fill_pads(shape, pads, Lines(tuple(reach), tuple(ends)) if lines else reach)
    return tuple(int(v) for v in FP.padded_shape(shape, pads))


def _voxels(*args: Any) -> int:
    """the voxels of a batch's FFTs (``fft_shape``)"""
    return math.prod(fft_shape(*args))


def one_x_batch(
    boxes: Any,
    im_size: Sequence[int],
    *,
    method: str,
    reach: int | Sequence[int],
    fft_padding: str | None = None,
) -> bool:
    """whether the batches ``boxes`` (their input boxes) of a volume are to be one along x with the
    fill on: x is cut, and the largest batch with all of x, filled and padded, has at most
    ``ONE_X_BATCH`` times the voxels of the largest usual batch as it runs without the fill, and
    the FFTs' 2^31 - 1 at most. Nothing about the machine goes into it."""
    sizes = _batches(boxes, im_size)
    if np.unique(np.asarray(boxes, dtype=np.int64).reshape(-1, 6)[:, 2]).size < 2:
        return False
    usual = max(_voxels(v, method, fft_padding, None) for v, _ in sizes)
    # (over all batches: a smaller one can be padded past the largest)
    nx = int(im_size[2])
    whole = max(
        _voxels((z, y, nx), method, fft_padding, reach, (*ends[:2], True))
        for (z, y, _), ends in sizes
    )
    return whole <= min(ONE_X_BATCH * usual, _MAX_VOXELS)


def say_batches(boxes: Any, mode: str = "mean") -> None:
    n = np.unique(np.asarray(boxes, dtype=np.int64).reshape(-1, 6)[:, 2]).size
    print(f"edge_fill '{mode}': x in {n} batch{'es' * (n > 1)}, filled and padded.", flush=True)


def batch_memory(
    boxes: Any,
    *,
    dtype: str,
    method: str,
    reach: int | Sequence[int] | None,
    gpu: bool,
    fft_padding: str | None = None,
) -> float:
    """GB of host memory a block task needs for the largest of the batches ``boxes`` of a volume of
    ``dtype`` (its MATLAB class) with the fill on (``reach`` None: without it)"""
    b = np.asarray(boxes, dtype=np.int64).reshape(-1, 6)
    # (all the batches of a volume: their boxes reach its end)
    sizes = _batches(b, b[:, 3:].max(axis=0))
    n = max(_voxels(v, method, fft_padding, reach, ends) for v, ends in sizes)
    cpu = CPU_BYTES_PER_VOXEL_DOUBLE if dtype == "double" else CPU_BYTES_PER_VOXEL
    if reach is None and dtype != "double":
        cpu = USUAL_BYTES.get(method.lower(), CPU_BYTES_PER_VOXEL)
    return PROCESS_GB + n * (GPU_BYTES_PER_VOXEL if gpu else cpu) / 2**30


def one_piece_memory(
    size: Sequence[int],
    *,
    dtype: str,
    method: str,
    reach: int | Sequence[int],
    fft_padding: str | None = None,
) -> float:
    """GB of host memory that the decon of a file of ``size`` (z, y, x) and ``dtype`` (its MATLAB
    class) in one piece takes on the CPU with the fill on (``reach``: ``border_reach``'s), whose
    pads MATLAB's rule, 40 bytes per voxel of the data, doesn't count"""
    n = _voxels(tuple(int(v) for v in size), method, fft_padding, reach)
    each = CPU_BYTES_PER_VOXEL_DOUBLE if dtype == "double" else ONE_PIECE_BYTES[method.lower()]
    return n * each / 2**30
