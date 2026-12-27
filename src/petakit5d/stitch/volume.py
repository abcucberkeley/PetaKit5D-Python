"""Stitching of one volume end to end (``XR_stitching_frame_zarr_dev_v1``): ``stitch_volume``.

The steps, in MATLAB's order:

1. **setup**: the tiles (or a tile information file), the result ``<data>/matlab_stitch/<name>
   .zarr`` (an existing result is kept), the axis order check, the stitching space's voxel sizes
   and its marker file ``px<xp>_py<yp>_pz<zp>``, the edge-erosion function file
   ``<result folder>/tmp/processFunction_<uuid>.mat``;
2. **tile preparation** (``stitch.tiles.process_tiles``, stitch_process_tiles): tiff tiles to
   zarr through T01's ``tiff_to_zarr_dataset``, zarr tiles that need processing through
   ``stitch.tiles.process_zarr_tile`` tasks (without the cluster on a local pool: the frame's
   ``local_worker_num`` when given, 1 one tile at a time, else, and for the stitching
   wrapper's own number (``local_worker_num_tiles`` false), ``io.convert.local_workers``'s
   default); zarr tiles whose processing works voxel by voxel, or is an edge erosion, are read
   where they are instead and processed on the way (``stitch.tile_source``;
   ``save_processed_tiles``, parity row ST9);
3. **geometry** (S03's ``geometry.prepare_layout``): coordinates in stitching space, overlaps;
4. **registration and assignment** of a primary channel (S05's ``assignment.shift_assignment``,
   whose registration tasks are S04's) into ``xcorr/<name>.mat``, or that file if it exists; a
   secondary channel takes the primary's shifts, overlaps and stitched size from its stitch
   information file, and makes its own block information when its tile sizes or its stitched
   size differ from the primary's (with the primary's tile positions);
5. **placement** (S03's ``geometry.place_tiles``): half-overlap regions, canvas, batches; the
   block information (S07's ``blockinfo.process_block_info``). A secondary channel that uses
   the primary's per-block information at another batch size, or whose per-block files are
   incomplete, is refused before its block information and stitched result are made (after the
   tile preparation; ``petakit5d:stitch:batchSizeMismatch``, ``blockInfoIncomplete``, parity
   row ST1), where MATLAB publishes an empty or wrong result; so is one whose primary's
   distance maps are gone (``distanceMapsMissing``, ST6). A primary stitched again with
   another layout organizes its per-block information again, and a blending task whose
   per-block file is missing fails the stitch (``petakit5d:stitch:perBlockInfoMissing``)
   instead of leaving its batches empty (parity row ST2);
6. **the temporary stitched zarr** ``<name>.zarr_<uuid>_<8 hex>`` (a digest of the settings, tiles
   and shifts, ``jobs.resume``), resumed when it exists (a master whose job ran out of time leaves
   it for the next one of the same call);
7. **feather distance maps** (S06's ``distance.compute_tile_distance_transform``) and the stitch
   information file ``stitchInfo/<name>.mat`` of a primary channel;
8. **blending** (S07's ``block.process_stitch_block``) as tasks of the job framework, flags in
   ``zarr_flags/<name>_<uuid>_<8 hex>/``, retried three times with twice the CPUs and time each;
   'separate' writes each tile on a canvas of its own instead (``block.process_separate_tiles``);
9. **the z MIP** (merged from the tasks' flags when the volume fits half the memory, else from
   the volume, or by the large-file MIPs), then the result is published by one rename. The
   large-file MIPs (``tools.mip.mip_zarr``: y, x and z, with their slabs) and the y and x MIPs
   that the Python-only ``mip_axis`` asks for (MATLAB has no such option) merge their slabs from
   the y, x and z MIPs the blending tasks saved per batch in their flags, the same files and
   values as ``mip_zarr`` of the result; flags without them (an earlier run's) make ``mip_zarr``
   read the result.

Conventions (``docs/conventions.md``; S03's for the geometry): arrays and tile sizes ``(z, y,
x)`` with ``data_order`` naming the tiles' axes (``'z,y,x'``; MATLAB's ``'y,x,z'``); boxes ``(z0,
y0, x0, z1, y1, x1)``, 0-based, end-exclusive (``None`` for MATLAB's ``Inf`` end); sizes and
per-axis vectors ``(z, y, x)`` (``batch_size``, ``block_size``, ``shard_size``, ``pool_size``,
``border_size``, ``stitch_pad_size``, ``xcorr_downsample``, ``axis_weight``, the
``resample_factor`` in the tiles' axis order, the ``stitch_mip`` flags); ``half_order`` axes of
``(z, y, x)`` (MATLAB's default ``[3, 2, 1]`` is ``(0, 1, 2)``). Stage coordinates
``coordinates`` (columns x, y, z, um), ``tile_idx`` (columns x, y, z, location) and
``flipped_tile`` keep MATLAB's values (exception 2).

Files keep MATLAB's names and values, so that MATLAB and the port read each other's (a
secondary channel of one stitched with the primary's information of the other):

- ``xcorr/<name>.mat`` (v7.3): ``xyz_shift``, ``dxyz_shift`` (``(n, 3)``, x, y, z, um, tiles in
  the stitching order);
- ``stitchInfo/<name>.mat`` (v7.3): ``ip``, ``flippedTile``, ``overlap_regions``,
  ``overlap_matrix``, ``dxyz_shift``, ``shiftMethod``, ``pImSz`` (``[ny nx nz]`` in the tiles'
  dimensions), ``pTileSizes``, ``xp``, ``yp``, ``zp``, ``data_order_mat``,
  ``PerBlockInfoFullpaths``, ``imdistFullpaths``, ``imdistFileIdx`` (1-based), ``xyz_orig``
  (``write_stitch_info``, ``read_stitch_info``). MATLAB saves its inputParser object as ``ip``;
  the port saves a struct of its ``Results`` (MATLAB's values) instead.

Not ported: ``saveMultires`` (the multi-resolution result through Python's zarr in MATLAB;
PLAN 4.3). Tile functions written as MATLAB code are read in their standard forms only
(``stitch.tile_functions``).
"""

from __future__ import annotations

import functools
import math
import os
import secrets
import shutil
import time
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from petakit5d.core.paths import slash_path
from petakit5d.params import Param, register

__all__ = [
    "StitchVolumeError",
    "StitchVolumeWarning",
    "blend_task_size",
    "pixel_info_name",
    "process_zarr_tile",
    "read_stitch_info",
    "read_xcorr_result",
    "stitch_volume",
    "write_stitch_info",
    "write_xcorr_result",
]

# the variables of the stitch information file, in MATLAB's save order
STITCH_INFO_VARS = (
    "ip",
    "flippedTile",
    "overlap_regions",
    "overlap_matrix",
    "dxyz_shift",
    "shiftMethod",
    "pImSz",
    "pTileSizes",
    "xp",
    "yp",
    "zp",
    "data_order_mat",
    "PerBlockInfoFullpaths",
    "imdistFullpaths",
    "imdistFileIdx",
    "xyz_orig",
)
# a volume of more input than this (bytes, as single) is big data (fewer CPUs per task)
BIG_DATA_BYTES = 100 * 2**30


class StitchVolumeError(RuntimeError):
    """An error of the stitching of a volume; ``identifier`` is MATLAB's error id where MATLAB
    raises it (empty for ``error(msg)``), else the port's own (``petakit5d:stitch:<name>``)."""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


class StitchVolumeWarning(UserWarning):
    """A warning MATLAB gives here; ``identifier`` is its warning id."""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


def _warn(message: str, identifier: str = "") -> None:
    warnings.warn(StitchVolumeWarning(message, identifier), stacklevel=3)


def _print(msg: str = "", end: str = "\n") -> None:
    print(msg, end=end, flush=True)


def _empty(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return v == ""
    return np.size(np.asarray(v, dtype=object)) == 0


def _mround(x: float) -> float:
    """MATLAB's round of a double"""
    from petakit5d.core.dtypes import mround

    return float(mround(np.float64(x)))


def _ints(v: Any) -> list[int]:
    return [int(x) for x in np.asarray(v, dtype=np.float64).ravel()]


def _half(v: Any) -> list[int] | None:
    """``round(v / 2)`` of a size (None for MATLAB's ``[]``)"""
    if _empty(v):
        return None
    return [int(_mround(float(x) / 2)) for x in np.asarray(v, dtype=np.float64).ravel()]


def _isdir(path: str) -> bool:
    """MATLAB's ``exist(path, 'dir')``"""
    return os.path.isdir(path)


def _default_result(first_tile: str) -> str:
    """the stitched volume of tiles where result_path isn't given"""
    from petakit5d.core.paths import fileparts

    data_path, name, _ = fileparts(first_tile)
    return f"{data_path}/matlab_stitch/{name[:-21]}.zarr"


def _one_job(func: Callable[..., None]) -> Callable[..., None]:
    """The volume's function where two jobs can have the same volume (Slurm took a job whose sbatch
    failed, so it was submitted again): the second waits for the first one's result, and makes it
    itself only if that job ended without one. (Both would share the temporary result, and one that
    failed removed it while the other put it in place.)"""

    @functools.wraps(func)
    def run(*args: Any, **kw: Any) -> None:
        from petakit5d.core.paths import fileparts
        from petakit5d.jobs.tasks import in_job_process
        from petakit5d.jobs.writers import one_job

        result, uuid = kw.get("result_path"), kw.get("uuid")
        tiles = args[0] if args else kw.get("tile_fullpaths")
        if not result and tiles is not None and len(tiles) and not kw.get("tile_info_fullpath"):
            result = _default_result(os.fspath(tiles[0]))
        if not result or not uuid or _isdir(result):
            return func(*args, **kw)
        folder, name, _ = fileparts(result)
        flag_root = f"{folder}/zarr_flags"
        if in_job_process() and not _isdir(flag_root):
            _mkdir_shared(flag_root)  # (made here first: the others of the group write there too)
        with one_job(result, uuid, f"{flag_root}/{name}_{uuid}_job/") as there:
            if there:
                _print(f"Stitched result {result} is finished by another job, skip it!")
                return None
            return func(*args, **kw)

    return run


def _rmtree(path: str) -> None:
    """MATLAB's ``rmdir(path, 's')`` (a missing folder is not an error here)"""
    if os.path.isdir(path):
        shutil.rmtree(path)


def _mkdir_shared(path: str) -> None:
    """MATLAB's ``mkdir`` and ``fileattrib(path, '+w', 'g')`` of a folder other jobs share"""
    from petakit5d.io.tiff import group_writable

    os.makedirs(path, exist_ok=True)
    group_writable(path)


def _msize(sz: Sequence[float]) -> list[float]:
    """a size (z, y, x) in MATLAB's order [d1 d2 d3]"""
    from petakit5d.core.axes import to_yxz

    return [float(v) for v in to_yxz([float(x) for x in sz])]


def _msizes(sizes: np.ndarray) -> np.ndarray:
    """rows of sizes (z, y, x) as MATLAB's rows [d1 d2 d3]"""
    s = np.asarray(sizes, dtype=np.float64).reshape(-1, 3)
    return np.ascontiguousarray(s[:, [1, 2, 0]])


def _psizes(msizes: Any) -> np.ndarray:
    """MATLAB's rows of sizes [d1 d2 d3] as (z, y, x) rows"""
    s = np.asarray(msizes, dtype=np.float64).reshape(-1, 3)
    return np.ascontiguousarray(s[:, [2, 0, 1]])


def _size_text(sz: Sequence[float]) -> str:
    """MATLAB's ``strjoin(arrayfun(@num2str, sz, 'unif', 0), 'x')`` of a size (z, y, x)"""
    from petakit5d.core.text import num2str

    return "x".join(num2str(v) for v in _msize(sz))


def _cell_list(v: Any) -> list:
    """a MATLAB cell (or one char) read from a .mat file, as a list (column-major)"""
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, np.ndarray):
        return list(v.ravel(order="F"))
    return list(v)


def _column_cell(items: Sequence[Any]) -> Any:
    """a list as MATLAB's column cell (``cell(n, 1)``); ``{}`` (0 x 0) when empty"""
    if not items:
        return []
    a = np.empty((len(items), 1), dtype=object)
    for i, v in enumerate(items):
        a[i, 0] = v
    return a


def _mat_has(path: str, name: str) -> bool:
    """``any(strcmp(who('-file', path), name))``"""
    from petakit5d.io import read_mat

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return name in read_mat(path, [name])


# A secondary channel, or a volume stitched with a reused stitch information, blends with the
# primary's per-block information, which is made for the primary's batches. With another batch
# size MATLAB blends with files that are missing (the job framework skips those tasks) or made
# for other batches, and publishes an empty or wrong result as done; the port refuses it before
# this volume's block information and stitched result are made (parity row ST1).
_BATCH_ADVICE = (
    "Stitch with the batch size the primary channel was stitched with, or stitch the primary "
    "channel again with this batch size. (Sizes here are in y, x, z order, as MATLAB's "
    "batchSize; batch_size takes (z, y, x).)"
)
_MISMATCH = "petakit5d:stitch:batchSizeMismatch"
_INCOMPLETE = "petakit5d:stitch:blockInfoIncomplete"
_PBI_MISSING = "petakit5d:stitch:perBlockInfoMissing"
_OTHER_COPY = "petakit5d:stitch:otherCopyFailed"
_MAPS_MISSING = "petakit5d:stitch:distanceMapsMissing"
_COPIES_NEEDED = "petakit5d:stitch:copiesNeeded"
_TILE_CHANGED = "petakit5d:stitch:tileChanged"


def _batch_text(batch_size: Sequence[int], bsz: Sequence[int]) -> str:
    """the batch size the caller gave, and the one in effect when it differs (``(z, y, x)``;
    a value that is not finite, as MATLAB takes ``Inf``: the one in effect)"""
    pairs = zip(batch_size, bsz, strict=False)
    given = [int(v) if math.isfinite(float(v)) else int(b) for v, b in pairs]
    if given == [int(v) for v in bsz]:
        return f"The batch size {_size_text(bsz)}"
    return (
        f"The batch size {_size_text(given)} (in effect {_size_text(bsz)}, after the stitched "
        f"size, the tile sizes and the block size)"
    )


def _check_distance_maps(stitch_info_fullpath: str) -> None:
    """The primary's distance maps, which a feather stitch of the same tile sizes blends with,
    must be there: the stitch information file has their absolute paths, so after the dataset's
    folder was moved every blending task would fail on them, each with its retries (MATLAB;
    parity row ST6)"""
    from petakit5d.jobs.files import batch_file_exist

    maps = read_stitch_info(stitch_info_fullpath, ["imdistFullpaths"])["imdistFullpaths"]
    there = batch_file_exist(maps) if maps else []
    missing = [p for p, t in zip(maps, there, strict=True) if not t]
    if missing:
        raise StitchVolumeError(
            f"{len(missing)} of the {len(maps)} distance maps of the primary channel, with which "
            f"this stitch blends, are not there, e.g. {missing[0]}. Their full paths are in the "
            f"stitch information file {stitch_info_fullpath}: the folder of the primary's "
            f"results was probably moved or renamed after it was stitched (or the maps in "
            f"imdist/ were deleted). Move the folder back or make a link to it at the old path, "
            f"or stitch the primary channel again where it is now (delete its stitched result "
            f"first; its registration in xcorr/ is used again), then this volume.",
            _MAPS_MISSING,
        )


def _tiles_share_a_batch(int_xyz_shift, im_sizes, nv_size, bsz, data_order, stitch_2d) -> bool:
    """whether two tiles are in one batch, where a feather stitch needs their distance maps (as
    ``blockinfo.organize_blocks`` gives the batches their tiles)"""
    from petakit5d.stitch import geometry as G

    boxes, _, valid = G.tile_canvas_boxes(int_xyz_shift, im_sizes, nv_size, data_order, stitch_2d)
    b = np.asarray(boxes, dtype=np.int64).reshape(-1, 6)[np.asarray(valid, dtype=bool)]
    bs = np.asarray(bsz, dtype=np.int64)
    first, last = b[:, :3] // bs, (b[:, 3:] - 1) // bs
    for i in range(len(b) - 1):
        if np.any(np.all((first[i + 1 :] <= last[i]) & (first[i] <= last[i + 1 :]), axis=1)):
            return True
    return False


def _check_primary_block_info(
    stitch_info_fullpath: str,
    task_size: int,
    batch_size: Sequence[int],
    bsz: Sequence[int],
    num_batches: int,
    max_file_num_per_folder: int,
    im_sizes: Any,
    nv_size: Sequence[int],
    border_size: Sequence[int],
) -> None:
    """Before this volume's block information is written (it may have the primary's name): the
    batch size of the primary's block information file (next to its stitch information) must
    be this stitch's ``bsz`` (``(z, y, x)``); every per-block information file of this stitch's
    tasks must be among the primary's; and without a readable block information file, or
    without the port's layout stamp in the primary's ``block_flags/`` (a folder of MATLAB or an
    earlier version, parity row ST2), the first and last task files must hold this stitch's
    batches: their number, and each entry's
    box in the stitched volume equal to its tile (at the entry's own position, the primary's,
    as the blending places it; ``im_sizes`` in the stitched volume's axes, clipped to
    ``nv_size``) cut to this stitch's batch with its border. A missing per-block folder is left
    to ``process_block_info`` (MATLAB's error)."""
    from petakit5d.core import axes as ax
    from petakit5d.core.paths import fileparts
    from petakit5d.io import read_mat
    from petakit5d.stitch.blockinfo import (
        _STAMP,
        _listdir,
        per_block_info_paths,
        read_per_block_info,
    )

    ts = int(task_size)
    pstr, fsn, _ = fileparts(stitch_info_fullpath)
    mat = f"{pstr}/{fsn}_block_info_task_size_{ts}.mat"
    p_bsz = None
    if os.path.isfile(mat):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a = read_mat(mat, ["blockSize"])
            v = np.asarray(a["blockSize"], dtype=np.float64).ravel()
            if v.size == 3:
                p_bsz = [int(x) for x in ax.from_yxz(v)]
        except (OSError, KeyError, ValueError):
            p_bsz = None  # (unreadable: the files decide)
    if p_bsz is not None and p_bsz != [int(x) for x in bsz]:
        raise StitchVolumeError(
            f"{_batch_text(batch_size, bsz)} differs from the primary channel's "
            f"{_size_text(p_bsz)}, for which its block information {mat} is made; blended "
            f"with it, the result would be empty or wrong. {_BATCH_ADVICE}",
            _MISMATCH,
        )

    pbi_path = f"{pstr}/{fsn}_task_size_{ts}/"
    if not os.path.isdir(pbi_path):
        return
    _, paths = per_block_info_paths(pbi_path, ts, int(num_batches), int(max_file_num_per_folder))
    listed: dict[str, set[str]] = {}
    missing = []
    for p in paths:
        d = os.path.normpath(os.path.dirname(p))
        if d not in listed:
            try:
                listed[d] = set(os.listdir(d))
            except OSError:
                listed[d] = set()
        if os.path.basename(p) not in listed[d]:
            missing.append(p)
    if missing:
        n = f"{len(missing)} of the {len(paths)} per-block information files"
        if p_bsz is not None:
            raise StitchVolumeError(
                f"{n} of this stitch's batches are missing among the primary channel's (of "
                f"{stitch_info_fullpath}), e.g. {missing[0]}, although its batch size is this "
                f"stitch's: its per-block information is incomplete or laid out in other "
                f"folders (another max_file_num_per_folder); blended without them, the result "
                f"would be empty. Stitch the primary channel again, or with the "
                f"max_file_num_per_folder it was stitched with.",
                _INCOMPLETE,
            )
        raise StitchVolumeError(
            f"{n} of this stitch's batches are not among the primary channel's (of "
            f"{stitch_info_fullpath}), e.g. {missing[0]}: its stitching had another batch size "
            f"(or its files are incomplete); blended without them, the result would be empty. "
            f"{_BATCH_ADVICE}",
            _MISMATCH,
        )
    # a folder without the port's layout stamp (made by MATLAB, 1.0.0rc2 or 41b36bb, which keep
    # per-block files of an earlier layout next to a new block information file; parity row
    # ST2) is not vouched for by the block information file: its files are checked too
    stamped = any(_STAMP.fullmatch(f) for f in _listdir(f"{pbi_path}/block_flags"))
    if (p_bsz is not None and stamped) or not paths:
        return
    # without the primary's batch size, or without a stamp: the first and last task files
    # against this stitch's batches (positions from the entries, the primary's)
    from petakit5d.stitch.block import _batch_sub

    nb = int(num_batches)
    nv = [int(v) for v in nv_size]
    bs = [int(v) for v in bsz]
    bd = [int(v) for v in border_size] if len(border_size) == 3 else [0, 0, 0]
    sizes = np.asarray(im_sizes, dtype=np.float64).reshape(-1, 3)
    b_sub = [-(-a // b) for a, b in zip(nv, bs, strict=True)]
    for t in sorted({0, len(paths) - 1}):
        first, last = t * ts, min((t + 1) * ts, nb) - 1
        got = read_per_block_info(paths[t])
        same = len(got) == last - first + 1
        for k, entries in enumerate(got if same else []):
            sub = _batch_sub(first + k, b_sub)
            for e in entries:
                if e.canvas_box is None or e.tile_box is None:
                    continue
                want = []
                for q in range(3):
                    o = e.canvas_box[q] - e.tile_box[q]
                    lo = max(o, 0, sub[q] * bs[q] - (sub[q] > 0) * bd[q])
                    hi = min(o + int(sizes[e.tile, q]), nv[q], (sub[q] + 1) * bs[q] + bd[q])
                    want.append((lo, hi))
                if tuple(w[0] for w in want) + tuple(w[1] for w in want) != tuple(e.canvas_box):
                    same = False
                    break
            if not same:
                break
        if not same:
            raise StitchVolumeError(
                f"The primary channel's per-block information {paths[t]} (of "
                f"{stitch_info_fullpath}) does not hold this stitch's batches {first + 1} to "
                f"{last + 1} of {_size_text(bsz)}: its stitching had another batch size (or its "
                f"per-block files are an earlier stitching's, kept by MATLAB or an earlier "
                f"version); blended with it, the result would be wrong. {_BATCH_ADVICE}",
                _MISMATCH,
            )


# ---------------------------------------------------------------------------------------------
# the files of a stitched volume
# ---------------------------------------------------------------------------------------------


def write_xcorr_result(path: str, xyz_shift: Any, dxyz_shift: Any) -> None:
    """``save('-v7.3', path, 'xyz_shift', 'dxyz_shift')``: the shifted tile positions and their
    shifts (``(n, 3)``, x, y, z, um, tiles in the stitching order)."""
    from petakit5d.io import write_mat

    write_mat(
        path,
        {
            "xyz_shift": np.asarray(xyz_shift, dtype=np.float64).reshape(-1, 3),
            "dxyz_shift": np.asarray(dxyz_shift, dtype=np.float64).reshape(-1, 3),
        },
    )


def read_xcorr_result(path: str) -> tuple[np.ndarray, np.ndarray]:
    """``xyz_shift`` and ``dxyz_shift`` of a registration result file (MATLAB's or the port's)"""
    from petakit5d.io import read_mat

    a = read_mat(path, ["xyz_shift", "dxyz_shift"])
    return (
        np.asarray(a["xyz_shift"], dtype=np.float64).reshape(-1, 3),
        np.asarray(a["dxyz_shift"], dtype=np.float64).reshape(-1, 3),
    )


def _flipped_value(flipped_tile: Any) -> Any:
    """flippedTile as MATLAB holds it: [] when empty, logical flags or doubles"""
    if _empty(flipped_tile):
        return None
    a = np.asarray(flipped_tile)
    if a.dtype != np.bool_:
        a = a.astype(np.float64)
    return a


def write_stitch_info(
    path: str,
    *,
    params: dict,
    flipped_tile: Any,
    overlap_regions: Any,
    overlap_matrix: Any,
    dxyz_shift: Any,
    shift_method: str,
    p_im_sz: Sequence[float],
    p_tile_sizes: Any,
    xyz_voxel_sizes: Sequence[float],
    data_order: str,
    per_block_info_fullpaths: Sequence[str],
    imdist_fullpaths: Sequence[str],
    imdist_file_idx: Sequence[int] | None,
    xyz_orig: Any,
) -> None:
    """The stitch information file of a primary channel (v7.3, MATLAB's variables and values):
    ``params`` is the call's ``ip.Results`` (MATLAB's values) saved as the struct ``ip``;
    ``p_im_sz`` (``(z, y, x)``) and ``p_tile_sizes`` (``(n, 3)`` in array order) are saved in
    the tiles' dimensions, ``imdist_file_idx`` 1-based."""
    from petakit5d.io import write_mat
    from petakit5d.stitch.geometry import data_order_axes_to_matlab, parse_data_order

    idx = None
    if imdist_file_idx is not None and len(imdist_file_idx) > 0:
        v = np.asarray([float(i) + 1 for i in imdist_file_idx], dtype=np.float64)
        idx = v[0] if v.size == 1 else v.reshape(-1, 1)
    xp, yp, zp = (float(v) for v in xyz_voxel_sizes)
    n = np.asarray(dxyz_shift).reshape(-1, 3).shape[0]
    values = {
        "ip": {"Results": params},
        "flippedTile": _flipped_value(flipped_tile),
        "overlap_regions": np.asarray(overlap_regions, dtype=np.float64).reshape(-1, 6),
        "overlap_matrix": np.asarray(overlap_matrix, dtype=bool).reshape(n, n),
        "dxyz_shift": np.asarray(dxyz_shift, dtype=np.float64).reshape(-1, 3),
        "shiftMethod": str(shift_method),
        "pImSz": np.asarray(_msize(p_im_sz), dtype=np.float64),
        "pTileSizes": _msizes(p_tile_sizes),
        "xp": xp,
        "yp": yp,
        "zp": zp,
        "data_order_mat": np.asarray(
            data_order_axes_to_matlab(parse_data_order(data_order)), dtype=np.float64
        ),
        "PerBlockInfoFullpaths": _column_cell([os.fspath(p) for p in per_block_info_fullpaths]),
        "imdistFullpaths": _column_cell([os.fspath(p) for p in imdist_fullpaths]),
        "imdistFileIdx": idx,
        "xyz_orig": np.asarray(xyz_orig, dtype=np.float64).reshape(-1, 3),
    }
    write_mat(path, values)


def read_stitch_info(path: str, names: Sequence[str] | None = None) -> dict[str, Any]:
    """The variables ``names`` (MATLAB's; all by default) of a stitch information file written
    by MATLAB or the port, in the port's forms, by MATLAB name: ``pImSz`` a size ``(z, y, x)``,
    ``pTileSizes`` ``(n, 3)`` in array order, ``imdistFileIdx`` 0-based ints, ``data_order_mat``
    the array axes of x, y and z (``data_order_axes``), the cells lists of paths,
    ``overlap_matrix`` ``(n, n)`` bool, ``flippedTile`` as MATLAB holds it (None for ``[]``);
    ``ip`` as read (MATLAB's object is not decoded). A variable the file lacks is left out with
    a warning, as MATLAB's ``load`` does."""
    from petakit5d.io import read_mat
    from petakit5d.stitch.geometry import data_order_axes_from_matlab

    a = read_mat(path, None if names is None else list(names))
    out: dict[str, Any] = {}
    for k, v in a.items():
        if k == "pImSz":
            m = np.asarray(v, dtype=np.float64).ravel()
            out[k] = tuple(int(x) for x in (m[2], m[0], m[1])) if m.size == 3 else tuple(m)
        elif k == "pTileSizes":
            out[k] = _psizes(v)
        elif k == "imdistFileIdx":
            out[k] = [int(x) - 1 for x in np.asarray(v, dtype=np.float64).ravel(order="F")]
        elif k == "data_order_mat":
            out[k] = data_order_axes_from_matlab(v)
        elif k in ("PerBlockInfoFullpaths", "imdistFullpaths"):
            # (with '/', also from a file MATLAB wrote on Windows: F10)
            out[k] = [slash_path(str(p)) for p in _cell_list(v)]
        elif k == "overlap_matrix":
            b = np.asarray(v, dtype=bool)
            n = math.isqrt(b.size)
            out[k] = b.reshape(n, n, order="F") if b.size else np.zeros((0, 0), bool)
        elif k in ("dxyz_shift", "xyz_orig", "overlap_regions"):
            # (rows; one row is a 1 x c array, a scalar read for none)
            c = 6 if k == "overlap_regions" else 3
            a2 = np.asarray(v, dtype=np.float64)
            out[k] = a2.reshape(-1, c) if a2.size % c == 0 else a2
        elif k == "flippedTile":
            out[k] = None if _empty(v) else np.asarray(v)
        elif k in ("xp", "yp", "zp"):
            out[k] = float(np.asarray(v).ravel()[0])
        elif k == "shiftMethod":
            out[k] = str(v)
        else:
            out[k] = v
    return out


def pixel_info_name(xp: float, yp: float, zp: float) -> str:
    """``sprintf('px%0.5g_py%0.5g_pz%0.5g', xp, yp, zp)``: the name of the marker file of the
    stitching space's voxel sizes"""
    from petakit5d.core.text import sprintf

    return sprintf("px%0.5g_py%0.5g_pz%0.5g", xp, yp, zp)


def _write_pixel_info(result_root: str, name: str) -> None:
    """the marker file of the voxel sizes in ``result_root`` (made first if it is missing, as
    for a direct call: the wrapper makes it); other markers there are deleted"""
    from petakit5d.core.paths import matlab_dir
    from petakit5d.io.tiff import group_writable

    for e in matlab_dir(f"{result_root}/px*_py*_pz*"):
        if e.name != name:
            os.remove(f"{e.folder}/{e.name}")
    path = f"{result_root}/{name}"
    if not os.path.exists(path):
        os.makedirs(result_root, exist_ok=True)
        open(path, "w").close()
        group_writable(path)


# batches of 512^3 per cluster job where the blending also processes the tiles
PROCESSING_BATCHES = 10


def blend_task_size(
    num_batches: float,
    batch_size: Sequence[float],
    parse_cluster: bool,
    local_worker_num: float = 1,
    processes_tiles: bool = False,
) -> int:
    """The number of batches per blending task: 20 of 512^3 per cluster job (inversely
    proportional to the batch volume, at least 1, and enough for at most 5,000 jobs, within
    ``round(50 * ratio)``), and ``PROCESSING_BATCHES`` where the tasks also process the tiles
    (``processes_tiles``: no copies, parity row ST9), so that the processing, a job a tile with
    copies, is spread over more jobs; locally all batches, at most 500 of 512^3, and about 4
    tasks per local worker."""
    ratio = max(0.1, 512.0**3 / math.prod(float(v) for v in batch_size))
    if parse_cluster:
        ts = max(1.0, _mround((PROCESSING_BATCHES if processes_tiles else 20) * ratio))
        ts = max(ts, min(_mround(50 * ratio), math.ceil(num_batches / 5000)))
    else:
        ts = min(num_batches, _mround(500 * ratio))
        if local_worker_num > 1:
            ts = min(ts, math.ceil(num_batches / (4 * local_worker_num)))
    return int(ts)


def _task_order(block_info_bytes: Sequence[float]) -> list[int]:
    """the cluster's task order: the largest block information first (a stable sort), and above
    10,000 tasks each run of four from the four quarters of that order"""
    n = len(block_info_bytes)
    sinds = sorted(range(n), key=lambda i: -float(block_info_bytes[i]))
    if n > 10000:
        m = n // 4 * 4
        q = m // 4
        # reshape(sinds(1 : m), [], 4)' then (:): column k // 4, row k % 4
        head = [sinds[(k % 4) * q + k // 4] for k in range(m)]
        sinds[:m] = head
    return sinds


# ---------------------------------------------------------------------------------------------
# tile preparation (stitch_process_tiles: stitch.tiles)
# ---------------------------------------------------------------------------------------------


def process_zarr_tile(*args: Any, **kwargs: Any) -> None:
    """``stitch.tiles.process_zarr_tile`` (stitch_process_zarr_tile)"""
    from petakit5d.stitch.tiles import process_zarr_tile as f

    f(*args, **kwargs)


def _process_tiles(input_fullpaths: Sequence[str], **kw: Any) -> None:
    """``stitch_process_tiles`` (``stitch.tiles.process_tiles``) with the channel pattern '.'"""
    from petakit5d.stitch.tiles import process_tiles

    process_tiles(list(input_fullpaths), **kw)


# ---------------------------------------------------------------------------------------------
# the frame
# ---------------------------------------------------------------------------------------------


def _tile_sources(
    save_processed_tiles: bool | None,
    paths: Sequence[str],
    copies: Sequence[str],
    why_copies: str,
    **settings: Any,
) -> list[Any] | None:
    """the tiles ``paths`` as they are read without a processed copy (``stitch.tile_source``;
    ``settings``: the tile preparation's), or None for the ``copies``: those asked for, those
    all there already, and those that the stitching or the processing needs (``why_copies``: what
    is known of that, '' for nothing). One line says which"""
    from petakit5d.stitch import tile_source as TS
    from petakit5d.stitch.tiles import tile_settings

    if _empty(save_processed_tiles):
        save_processed_tiles = None
    elif save_processed_tiles:
        return None
    folder = os.path.basename(os.path.dirname(copies[0]))
    if save_processed_tiles is None and not why_copies and all(_isdir(c) for c in copies):
        _print(
            f"The processed tiles in {folder}/ are used: every tile has one "
            f"(saveProcessedTiles=false reads the raw tiles instead)."
        )
        return None
    try:
        if why_copies:
            raise TS.CopiesNeeded(why_copies)
        each = tile_settings(paths, **settings)
        if each is None:
            raise TS.CopiesNeeded("there is no box and no tile function")
        sources = TS.tile_sources(paths, each)
        if save_processed_tiles is None:
            slow = TS.faster_with_copies(paths[0])
            if slow:
                raise TS.CopiesNeeded(slow)
    except TS.CopiesNeeded as why:
        if save_processed_tiles is not None:
            raise StitchVolumeError(
                f"saveProcessedTiles is false, but this stitching needs processed copies of its "
                f"tiles: {why}. Leave the option out (or give true) to have them written.",
                _COPIES_NEEDED,
            ) from None
        _print(f"The processed tiles are written to {folder}/ first: {why}.")
        return None
    _print(
        f"The tiles are processed as they are read, without copies in {folder}/ "
        f"(saveProcessedTiles=true writes them)."
    )
    return sources


# in the folder of a volume's registration results: the tiles they were made of, where those were
# read without a processed copy
_REGISTERED = "tile_sources.txt"


def _registered_as_copied(
    made: Sequence[Any], raw: Sequence[str], copies: Sequence[str], when: int
) -> bool:
    """whether the ``copies`` that are stitched are of the raw tiles as they were registered
    (``made``, at the time ``when``, ns). A copy stays as it was made. One made since the
    registration is of the registered tile if that is as it was, or was changed only after the
    copy was made (a copy made of a changed tile had the registration removed by the stitching that
    made it); an older one if the tile wasn't touched since. In doubt it is not."""
    from petakit5d.jobs.files import change_time_ns
    from petakit5d.stitch import tile_source as TS

    for s, path, copy in zip(made, raw, copies, strict=True):
        if isinstance(s, str):  # (no raw tile was read for it)
            continue
        try:
            now = TS._tile_stamps(path)
            # (its folder's time can be later: anything put in it changes that)
            copied = min(t[1] for t in TS._tile_stamps(copy))
            same = [t[1:] for t in now] == [t[1:] for t in s.stamps[:2]]
            # (the raw tiles themselves are stitched where nothing is processed)
            if os.path.normpath(copy) == os.path.normpath(path):
                fits = same
            elif copied >= when:
                # (both times: a modification time can be ahead of the clock of the storage)
                fits = same or any(copied < min(t[1], change_time_ns(t[0])) for t in now)
            else:
                # (its change time: a tile put in its place can have an older modification time)
                fits = same and all(change_time_ns(t[0]) < copied for t in now)
        except (OSError, StopIteration):
            return False
        if not fits:
            return False
    return True


def _keep_registration(
    xcorr_dir: str,
    xcorr_final: str,
    sources: list[Any] | None,
    raw: Sequence[str],
    copies: Sequence[str],
) -> None:
    """Before the tiles are registered: results in ``xcorr/`` that an earlier stitching made of raw
    tiles (``_REGISTERED``) other than those stitched now are removed: tiles that were changed
    since, or, where processed copies are stitched (``sources`` None), copies of the tiles before
    or after a change (``_registered_as_copied``); what is registered of copies then has an empty
    record, so that it isn't taken for raw tiles later. A registration that is not finished also
    goes when the processing was changed, so that its pairs are of one kind; a finished one is kept
    then, as with copies. Without that record (copies, MATLAB, an earlier version) everything is
    kept."""
    from petakit5d.jobs.publish import remove_at_once
    from petakit5d.stitch import tile_source as TS

    try:
        with open(f"{xcorr_dir}/{_REGISTERED}", encoding="utf-8") as f:
            text = f.read()
            when = os.fstat(f.fileno()).st_mtime_ns
        made = TS.sources_from_text(copies, text)
    except (OSError, ValueError, KeyError, TypeError):
        return

    def tile(s: Any) -> tuple:
        if isinstance(s, str):  # (its copy)
            return ()
        return (s.size, s.start, s.flip, [t[1:] for t in s.stamps[:2]])

    if sources is None:
        same = _registered_as_copied(made, raw, copies, when)
        same = same and (os.path.exists(xcorr_final) or not TS.changed(made))
    elif os.path.exists(xcorr_final):
        same = [tile(s) for s in made] == [tile(s) for s in sources]
    else:
        same = text == TS.record_of(sources)
    if not same:
        _print(
            f"The registration results in {xcorr_dir} were made of tiles (or a processing) other "
            f"than those stitched now: they are removed, and the tiles are registered again."
        )
        # (the finished one first: without the folder's record it would be kept)
        if os.path.exists(xcorr_final):
            os.remove(xcorr_final)
        remove_at_once(xcorr_dir)
        if sources is None:
            # (the new ones are of the copies, which the next stitching of raw tiles must see)
            _record_registered(xcorr_dir, copies)


def _record_registered(xcorr_dir: str, tiles: Sequence[Any]) -> None:
    """writes what a volume's registration is made of (``_REGISTERED``): empty for copies"""
    from petakit5d.stitch import tile_source as TS

    _mkdir_shared(xcorr_dir)
    path = f"{xcorr_dir}/{_REGISTERED}"
    tmp = f"{path}_{secrets.token_hex(4)}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(TS.record_of(tiles))
    os.replace(tmp, path)


def _register_raw(xcorr_dir: str, sources: list[Any], register: Callable[[], Any]) -> Any:
    """``register()`` of tiles read without a processed copy: its results are kept only if no tile
    was changed or removed meanwhile (the next stitching would take them over)"""
    from petakit5d.jobs.publish import remove_at_once
    from petakit5d.stitch import tile_source as TS

    _record_registered(xcorr_dir, sources)
    shifts = failed = None
    try:
        shifts = register()
    except Exception as err:
        failed = err
    what = TS.changed(sources)
    if what:
        remove_at_once(xcorr_dir)
        # (a job that still runs can leave a result there: the record is for the next stitching,
        # which then removes it)
        _record_registered(xcorr_dir, sources)
        raise StitchVolumeError(
            f"{what} while the tiles were registered: they have to stay as they are until the "
            f"stitching is done. The registration is not kept; stitch this volume again.",
            _TILE_CHANGED,
        ) from failed
    if failed is not None:
        raise failed
    return shifts


def _task_reads(
    canvas_boxes: Any, tile_boxes: Any, valid: Any, nv_size: Sequence[int],
    batch_size: Sequence[int], border_size: Sequence[int], task_size: int,
) -> list[list[list[tuple[int, list[int]]]]]:  # fmt: skip
    """per blending task and batch the ``(tile, box)`` it reads (the per-block information's
    ``tile_box``), from the tiles' boxes in the volume and in themselves
    (``geometry.tile_canvas_boxes``)"""
    sub = [-(-a // b) for a, b in zip(nv_size, batch_size, strict=True)]
    n = math.prod(sub)
    out: list[list[list[tuple[int, list[int]]]]] = [
        [[] for _ in range(min(task_size, n - t))] for t in range(0, n, task_size)
    ]
    for tile, (cb, tb, ok) in enumerate(zip(canvas_boxes, tile_boxes, valid, strict=True)):
        if not ok:
            continue
        parts = []
        for q in range(3):
            lo, hi, size, edge = int(cb[q]), int(cb[q + 3]), batch_size[q], border_size[q]
            rows = []
            for k in range(lo // size, min((hi - 1) // size + 1, sub[q])):
                a = max(lo, k * size - edge * (k != 0))
                b = min(hi, (k + 1) * size + edge * (k != sub[q] - 1))
                rows.append((k, a - lo + int(tb[q]), b - lo + int(tb[q])))
            parts.append(rows)
        for z, z0, z1 in parts[0]:
            for y, y0, y1 in parts[1]:
                for x, x0, x1 in parts[2]:
                    b = z * sub[1] * sub[2] + x * sub[1] + y
                    out[b // task_size][b % task_size].append((tile, [z0, y0, x0, z1, y1, x1]))
    return out


def _tile_memory_ask(
    need: float, mem: float, cpus: int, parse_cluster: bool, config_file: str, workers: float
) -> float:
    """the GB a blending task asks for beside ``mem`` to keep parts of its tiles in memory:
    ``need``, or half of it and so on, so that the task gets no more CPUs, the master computes the
    same tasks and the local pool has as many workers as without"""
    from petakit5d.jobs.config import cluster_config_value
    from petakit5d.jobs.coordinator import master_task_fits
    from petakit5d.jobs.local import pool_worker_num

    per_cpu = float(cluster_config_value(config_file, "memPerCPU", 20.9))
    most = float(cluster_config_value(config_file, "maxCPUNum", 24))

    def shape(m: float) -> tuple:
        if not parse_cluster:
            return (pool_worker_num(workers, m),)
        return max(cpus, math.ceil(m / per_cpu)), master_task_fits(m, cpus, per_cpu, most, 1)

    while shape(mem + need) != shape(mem):
        need = need / 2 if need > 0.01 else 0.0
    return need


def _bbox_rows_in(v: Any) -> Any:
    """one box, or one box per tile location (rows)"""
    from petakit5d.io.convert import _bbox_rows_in as f

    return f(v)


def _bbox_rows_out(v: Any) -> Any:
    from petakit5d.io.convert import _bbox_rows_out as f

    return f(v)


def _out_bbox_in(v: Any) -> Any:
    """outBbox: a box (or MATLAB's 3 x 2 [starts ends]) as a Python box"""
    from petakit5d.core.bbox import box_from_matlab

    if _empty(v):
        return None
    return box_from_matlab(np.asarray(v, dtype=np.float64).ravel(order="F"))


def _out_bbox_out(v: Any) -> Any:
    from petakit5d.core.bbox import box_to_matlab

    return None if _empty(v) else box_to_matlab(v)


def _half_order_in(v: Any) -> Any:
    from petakit5d.stitch.geometry import half_order_from_matlab

    return None if _empty(v) else half_order_from_matlab(v)


def _half_order_out(v: Any) -> Any:
    from petakit5d.stitch.geometry import half_order_to_matlab

    return None if _empty(v) else half_order_to_matlab(v)


def _stitch_mip_flags(stitch_mip: Any) -> tuple[bool, bool, bool] | None:
    """stitchMIP expanded to three flags (z, y, x): one value is z; of several the first in
    MATLAB's order (y, x, z) is kept"""
    if _empty(stitch_mip):
        return None
    v = [bool(x) for x in np.asarray(stitch_mip).ravel()]
    if not any(v):
        return None
    if len(v) == 1:
        return (v[0], False, False)
    f = list(v)
    if sum(f) > 1:
        first = next(a for a in (1, 2, 0) if f[a])
        f = [a == first for a in range(3)]
    return (f[0], f[1], f[2])


def _slab_merge_fits(
    im_size: Sequence[int], batch_size: Sequence[int], block_size: Sequence[int], dtype: str
) -> bool:
    """whether mip_zarr's merge of the MIP slabs from the MIPs of the blending batches
    (``tools.mip.merge_memory`` of the result, batches of ``batch_size``) fits half of this
    process's memory, mip_zarr's limit for it (it runs here; unknown memory: no limit)"""
    from petakit5d.core import memory
    from petakit5d.tools.mip import merge_memory

    limit = memory.get_system_memory() / 2
    if math.isnan(limit):
        return True
    return merge_memory(im_size, batch_size, block_size, dtype) <= limit


def _remove_mips(mip_path: str, fsname: str, axis: Sequence[Any], tmp_path: str) -> None:
    """an earlier result's MIPs that mip_zarr would keep: the MIP tiffs of the flagged axes (z,
    y, x) and the three MIP slabs, if they are older than the temporary result (another job of this
    volume made its own after it, and may have put the result in place)"""
    from petakit5d.jobs.resume import _written

    made = _written(tmp_path)
    paths = [f"{mip_path}/{fsname}_MIP_{lab}.tif" for lab, f in zip("zyx", axis, strict=True) if f]
    for p in (*paths, *(f"{mip_path}/{fsname}_{lab}.zarr" for lab in "yxz")):
        if os.path.exists(p) and _written(p) < made:
            _rmtree(p) if os.path.isdir(p) else os.remove(p)


def _mip_axis_flags(mip_axis: Any) -> tuple[bool, bool, bool]:
    """mipAxis as three flags (z, y, x), nonzero values true (as mip_zarr's axis)"""
    a = np.asarray(mip_axis if mip_axis is not None else [], dtype=np.float64).ravel()
    if a.size != 3 or not np.all(np.isfinite(a)):
        raise StitchVolumeError(
            f"mip_axis needs 3 finite flags (z, y, x), got {mip_axis!r}",
            "petakit5d:stitch:badMipAxis",
        )
    return (bool(a[0] != 0), bool(a[1] != 0), bool(a[2] != 0))


def _edge_function(dsr: bool, stitch_mip, tile_offset: float, edge_artifacts: float) -> str:
    """the edge-erosion function of the tiles (MATLAB code, as MATLAB writes it)"""
    from petakit5d.core.text import sprintf

    if dsr:
        if stitch_mip is None:
            return sprintf("@(x)erodeVolumeBy2DProjection(x,%d)", edge_artifacts)
        return ""
    # (skewed space: TileOffset counts are added, so that no data voxel is 0)
    if tile_offset != 0:
        return sprintf("@(x)erodeVolumeBy2DProjection(x+%d,%d)", tile_offset, edge_artifacts)
    return sprintf("@(x)erodeVolumeBy2DProjection(x,%d)", edge_artifacts)


def _max_offsets(xy_max_offset: Any, z_max_offset: Any) -> tuple[float, float, float]:
    """the registration's max offsets (z, y, x) of ``xy_max_offset`` (one value, or (y, x)):
    MATLAB's ``[xyMaxOffset(1), xyMaxOffset(end), zMaxOffset]`` (x, y, z; two values made five
    until 0fe22a5)"""
    xy = [float(v) for v in np.asarray(xy_max_offset, dtype=np.float64).ravel()]
    z = float(np.asarray(z_max_offset, dtype=np.float64).ravel()[0])
    return (z, xy[0], xy[-1])


def _process_fun_rows(process_fun_path: Any) -> list[list[str]] | None:
    """processFunPath as MATLAB's cell: rows of function files (None: MATLAB's ``{''}``); a flat
    sequence is one row (the wrapper passes ``1 x k``), one path (text) the cell of it"""
    if _empty(process_fun_path):
        return None
    if isinstance(process_fun_path, str):
        # (one path, for all tiles, as the wrapper gives it in a cell)
        return [[process_fun_path]]
    items = list(process_fun_path)
    if items and all(isinstance(x, str) for x in items):
        rows = [[str(x) for x in items]]
    else:
        rows = [[str(x) for x in r] for r in items]
    if all(not f for r in rows for f in r):
        return None
    return rows


@register(
    "XR_stitching_frame_zarr_dev_v1",
    Param(
        "tileFullpaths",
        "@iscell",
        "The tiles (tiff or zarr files; raw names with processed tiles).",
    ),
    Param(
        "coordinates",
        "@isnumeric",
        "Stage coordinates (x, y, z, um), one row per tile.",
        convert="same",
    ),
    Param("ResultPath", "@ischar", "The stitched zarr ('': <data>/matlab_stitch/<name>.zarr)."),
    Param(
        "tileInfoFullpath",
        "@ischar",
        "A .mat file with the tiles, coordinates, tile indices and flips.",
    ),
    Param("stitchInfoDir", "@ischar", "Folder of the stitch information in the result folder."),
    Param(
        "stitchInfoFullpath", "@ischar", "The primary channel's stitch information (secondaries)."
    ),
    Param(
        "ProcessedDirstr", "@ischar", "Folder of processed tiles in the data folder (e.g. 'DSR')."
    ),
    Param("Overwrite", "@islogical", "Not used."),
    Param("SkewAngle", "@isscalar", "Skew angle (degrees)."),
    Param(
        "axisOrder",
        "@ischar",
        "Axis order of the stage coordinates ('x,y,z', '-x,y,z', ...).",
        convert="same",
    ),
    Param("dataOrder", "@ischar", "Axes of the tile arrays ('z,y,x').", convert="data_order"),
    Param(
        "flippedTile",
        "@(x) isempty(x) || all(islogical(x) | isnumeric(x))",
        "Per tile: flipped (bidirectional scan).",
        convert="same",
    ),
    Param("dz", "@isscalar", "Scan step (um)."),
    Param("xyPixelSize", "@isscalar", "Pixel size (um)."),
    Param("objectiveScan", "@islogical", "Objective scan."),
    Param("IOScan", "@islogical", "Scan of the sample stage along the objective (no deskew)."),
    Param("sCMOSCameraFlip", "@islogical", "Not used."),
    Param("Reverse", "@islogical", "Not used."),
    Param("Crop", "@islogical", "Not used."),
    Param(
        "InputBbox",
        "@isnumeric",
        "Box of each tile read (z0, y0, x0, z1, y1, x1) (or one per tile location).",
        convert=(_bbox_rows_in, _bbox_rows_out),
    ),
    Param(
        "tileOutBbox",
        "@isnumeric",
        "Box of each tile kept after the flip (or one per tile location).",
        convert=(_bbox_rows_in, _bbox_rows_out),
    ),
    Param(
        "TileOffset",
        "@isnumeric",
        "Counts added to the tiles (skewed space, edge erosion).",
        convert="same",
    ),
    Param("df", "@isnumeric", "Not used."),
    Param("save16bit", "@islogical", "Save the result as uint16.", convert="same"),
    Param("EdgeArtifacts", "@isnumeric", "Edge erosion of the tiles (voxels; 0: none)."),
    Param("Decon", "@islogical", "Not used."),
    Param("DS", "@islogical", "Tiles deskewed."),
    Param("DSR", "@islogical", "Tiles deskewed and rotated."),
    Param(
        "resampleType",
        "@ischar",
        "'xy_isotropic', 'isotropic', 'method_1' or 'given'.",
        convert="same",
    ),
    Param(
        "resampleFactor",
        "@isnumeric",
        "Resampling of the tiles (z, y, x), in the tiles' axis order (None: none).",
        convert="resample_yxz",
    ),
    Param("deconRotate", "@islogical", "Not used."),
    Param("BlendMethod", "@ischar", "'none', 'feather', 'max', 'mean', 'median' or 'separate'."),
    Param("blendWeightDegree", "@isnumeric", "Power of the feather weights."),
    Param(
        "halfOrder",
        "@isnumeric",
        "Order of the axes (z, y, x) in which overlaps are split.",
        convert=(_half_order_in, _half_order_out),
    ),
    Param("overlapType", "@ischar", "'' (by the blend method), 'none', 'half', 'full'."),
    Param("xcorrShift", "@islogical", "Register the tiles."),
    Param(
        "isPrimaryCh", "@islogical", "Primary channel (registered); else the primary's information."
    ),
    Param(
        "usePrimaryCoords",
        "@islogical",
        "A secondary takes the primary's stage coordinates.",
        convert="same",
    ),
    Param(
        "stitchPadSize",
        "@(x) isnumeric(x) && numel(x) == 3",
        "Padding per tile along each axis (z, y, x) with registration.",
        convert="size_yxz",
    ),
    Param(
        "outBbox",
        "@(x) isnumeric(x) && (isempty(x) || all(size(x) == [3, 2]) || numel(x) == 6)",
        "Box of the stitched volume kept (None ends: to the end).",
        convert=(_out_bbox_in, _out_bbox_out),
    ),
    Param("zNormalize", "@islogical", "Not used."),
    Param(
        "xcorrDownsample",
        "@isnumeric",
        "Downsampling of the registration (z, y, x).",
        convert="size_yxz",
    ),
    Param("xcorrThresh", "@isnumeric", "Pairs below this correlation are not used."),
    Param(
        "xyMaxOffset",
        "@isnumeric",
        "Largest shift in x and y (voxels): one value, or (y, x).",
        convert="per_axis_xyz",
    ),
    Param("zMaxOffset", "@isnumeric", "Largest shift in z (voxels)."),
    Param("shiftMethod", "@ischar", "'grid', 'local', 'global', 'group' or 'test'."),
    Param(
        "axisWeight",
        "@isnumeric",
        "Weights of the tile index axes (z, y, x) in the assignment.",
        convert="size_yxz",
    ),
    Param("groupFile", "@ischar", "Groups of tiles (csv) for 'group'."),
    Param(
        "pairCheck",
        "@ischar",
        "Check the measured tile matches against each other: 'warn' names those that contradict "
        "the others, 'none' does not check; the same results.",
        python_only=True,
    ),
    Param("singleDistMap", "@islogical", "One distance map for the tiles of a location."),
    Param("distBboxes", "@isnumeric", "Boxes of the distance maps.", convert="bboxes"),
    Param("zarrFile", "@islogical", "Tiles are zarr."),
    Param("largeFile", "@islogical", "Large tiles (registration and maps on MIP slabs)."),
    Param(
        "poolSize",
        "@isnumeric",
        "Pooling of the MIP slabs (z, y, x) for large files.",
        convert="size_yxz",
    ),
    Param("blockSize", "@isnumeric", "Chunk size of the result (z, y, x).", convert="size_yxz"),
    Param("batchSize", "@isnumeric", "Batch size of the blending (z, y, x).", convert="size_yxz"),
    Param("shardSize", "@isnumeric", "Shard size (z, y, x) (Zarr v3).", convert="size_yxz"),
    Param("saveMultires", "@islogical", "Not ported (a multi-resolution result)."),
    Param("resLevel", "@isnumeric", "Not ported (levels of the multi-resolution result)."),
    Param(
        "BorderSize", "@isnumeric", "Border of the blending batches (z, y, x).", convert="size_yxz"
    ),
    Param("saveMIP", "@islogical", "Save the z MIP of the result."),
    Param(
        "mipAxis",
        "@isnumeric",
        "Axes (z, y, x) of the result's MIPs with saveMIP (nonzero); y and x made during blending.",
        convert="flags_yxz",
        python_only=True,
    ),
    Param(
        "tileIdx",
        "@isnumeric",
        "Tile indices (x, y, z, location), one row per tile.",
        convert="same",
    ),
    Param(
        "processFunPath",
        "@(x) isempty(x) || iscell(x) || ischar(x)",
        "Function files (.mat or .txt) applied to the tiles.",
    ),
    Param(
        "stitchMIP",
        "@(x) isempty(x)  || (islogical(x) && (numel(x) == 1 || numel(x) == 3))",
        "Stitch the tiles' MIPs (flags z, y, x; one value: z).",
        convert="flags_yxz",
    ),
    Param("stitch2D", "@(x)islogical(x)", "Not used (2D is decided from the tiles)."),
    Param("bigStitchData", "@(x)islogical(x)", "Big data: one CPU per blending task."),
    Param(
        "maxFileNumPerFolder", "@(x)isscalar(x)", "Files per folder of block information and flags."
    ),
    Param("parseCluster", "@islogical", "Run the tasks as Slurm jobs."),
    Param("masterCompute", "@islogical", "This process computes tasks too."),
    Param("jobLogDir", "@ischar", "Folder of the job logs."),
    Param("cpusPerTask", "@isnumeric", "Not used."),
    Param("uuid", "@ischar", "Id of the temporary results ('': a new one)."),
    Param("maxTrialNum", "@isnumeric", "Not used (two tries per round)."),
    Param("unitWaitTime", "@isnumeric", "Not used."),
    Param("mccMode", "@islogical", "MATLAB's compiled mode (MATLAB-only)."),
    Param("configFile", "@ischar", "Cluster configuration file."),
    Param(
        "localWorkerNum",
        "@isnumeric",
        "Local worker processes without the cluster (None: 1 for the frame's tasks, the tile "
        "preparation's own default for the tiles).",
        differs="MATLAB's default 1 stands for 'not given' here (None): the frame's tasks then "
        "run one at a time as with 1, and the tile preparation sizes its own local pool; a "
        "given 1 runs the tiles one at a time too",
    ),
    Param("debug", "@islogical", "Keep the temporary results and flags."),
    Param(
        "localWorkerNumTiles",
        None,
        "localWorkerNum also sets the tile preparation's workers (false: the preparation's own "
        "default; the stitching wrapper's own number).",
        python_only=True,
    ),
    Param(
        "saveProcessedTiles",
        "@(x) isempty(x) || islogical(x)",
        "Zarr tiles that need processing: true writes a processed copy of each (MATLAB's "
        "zarr_processed), false processes them as they are read, empty chooses the second where "
        "it can and is as fast; the same result.",
        python_only=True,
    ),
    task="S08",
)
@_one_job
def stitch_volume(
    tile_fullpaths: Sequence[str],
    coordinates: Any,
    *,
    result_path: str = "",
    tile_info_fullpath: str = "",
    stitch_info_dir: str = "stitchInfo",
    stitch_info_fullpath: str = "",
    processed_dirstr: str = "",
    overwrite: bool = False,
    skew_angle: float = 32.45,
    axis_order: str = "x,y,z",
    data_order: str = "z,y,x",
    flipped_tile: Any = None,
    dz: float = 0.5,
    xy_pixel_size: float = 0.108,
    objective_scan: bool = False,
    io_scan: bool = False,
    s_cmos_camera_flip: bool = False,
    reverse: bool = False,
    crop: bool = False,
    input_bbox: Any = None,
    tile_out_bbox: Any = None,
    tile_offset: float = 0,
    df: Any = None,
    save_16bit: bool = True,
    edge_artifacts: float = 0,
    decon: bool = False,
    ds: bool = False,
    dsr: bool = False,
    resample_type: str = "xy_isotropic",
    resample_factor: Sequence[float] | None = None,
    decon_rotate: bool = False,
    blend_method: str = "none",
    blend_weight_degree: float = 10,
    half_order: Sequence[int] = (0, 1, 2),
    overlap_type: str = "",
    xcorr_shift: bool = True,
    is_primary_ch: bool = True,
    use_primary_coords: bool = False,
    stitch_pad_size: Sequence[float] = (2, 2, 2),
    out_bbox: Sequence[int | None] | None = None,
    z_normalize: bool = False,
    xcorr_downsample: Sequence[float] = (1, 2, 2),
    xcorr_thresh: float = 0.25,
    xy_max_offset: float = 300,
    z_max_offset: float = 50,
    shift_method: str = "grid",
    axis_weight: Sequence[float] = (10, 1, 0.1),
    group_file: str = "",
    pair_check: str = "warn",
    single_dist_map: bool = True,
    dist_bboxes: Any = None,
    zarr_file: bool = False,
    large_file: bool = False,
    pool_size: Sequence[float] | None = None,
    block_size: Sequence[int] = (500, 500, 500),
    batch_size: Sequence[int] = (500, 500, 500),
    shard_size: Sequence[int] | None = None,
    save_multires: bool = False,
    res_level: float = 4,
    border_size: Sequence[int] = (0, 0, 0),
    save_mip: bool = True,
    mip_axis: Sequence[float] = (1, 0, 0),
    tile_idx: Any = None,
    process_fun_path: Any = "",
    stitch_mip: Any = None,
    stitch_2d: bool = False,
    big_stitch_data: bool = False,
    max_file_num_per_folder: float = 20000,
    parse_cluster: bool = True,
    master_compute: bool = True,
    job_log_dir: str = "../job_logs",
    cpus_per_task: float = 2,
    uuid: str = "",
    max_trial_num: float = 3,
    unit_wait_time: float = 30,
    mcc_mode: bool = False,
    config_file: str = "",
    local_worker_num: float | None = None,
    debug: bool = False,
    local_worker_num_tiles: bool = True,
    save_processed_tiles: bool | None = None,
) -> None:
    """Stitch one volume from its tiles (``XR_stitching_frame_zarr_dev_v1``; the steps and files
    are in the module's docstring): the tiles (``tile_fullpaths``, at stage ``coordinates``)
    are prepared, registered (a primary channel with ``xcorr_shift``) or placed with a primary
    channel's shifts (``is_primary_ch`` False, ``stitch_info_fullpath``), blended by
    ``blend_method`` in batches and published as ``result_path`` (by default
    ``<data>/matlab_stitch/<name>.zarr``, the first tile's name without its last 21
    characters), with its z MIP in ``MIPs/`` (``mip_axis``, Python-only: also its y and x MIPs,
    see ``_blend``). An existing result is kept. ``save_processed_tiles`` (Python-only): whether
    zarr tiles that need processing get a processed copy each first, as in MATLAB, or are processed
    as they are read (None: that where it can be; ``_tile_sources``); the result is the same."""
    given = dict(locals())
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.paths import fileparts
    from petakit5d.jobs.resume import Resumable
    from petakit5d.params import matlab_results
    from petakit5d.params.values import to_plain
    from petakit5d.stitch.pair_check import check_mode

    check_mode(pair_check)
    if save_multires:
        raise NotImplementedError(
            "saveMultires (a multi-resolution result) is not ported (PLAN.md 4.3)"
        )
    # (not given: the frame's tasks as with MATLAB's 1; the tile preparation's own default, also
    # for the stitching wrapper's own number)
    tile_workers = (
        None if _empty(local_worker_num) or not local_worker_num_tiles else local_worker_num
    )
    if _empty(local_worker_num):
        local_worker_num = 1
    params = {k: to_plain(v) for k, v in matlab_results(stitch_volume, locals()).items()}

    tile_fullpaths = [os.fspath(p) for p in tile_fullpaths]
    # tile paths and coordinates from a file
    if tile_info_fullpath:
        from petakit5d.io import read_mat

        a = read_mat(tile_info_fullpath)
        # (with '/', also from a file MATLAB wrote on Windows: F10)
        tile_fullpaths = [slash_path(str(p)) for p in _cell_list(a["tile_fullpaths"])]
        coordinates = np.asarray(a["xyz"], dtype=np.float64)
        tile_idx = a["tileIdx"]
        flipped_tile = a["flippedTile"]
    data_path = fileparts(tile_fullpaths[0])[0]
    if not result_path:
        result_path = _default_result(tile_fullpaths[0])
    n_f = len(tile_fullpaths)

    mip_axis_flags = _mip_axis_flags(mip_axis)
    mip_flags = _stitch_mip_flags(stitch_mip)
    # a 2D (MIP) stitch of fewer than 50 tiles runs in this process
    if mip_flags is not None and n_f < 50:
        parse_cluster = False
    if parse_cluster:
        from petakit5d.jobs.slurm import check_slurm_cluster

        parse_cluster = bool(check_slurm_cluster(data_path).parse_cluster)
    cluster_mode = parse_cluster
    if not uuid:
        uuid = get_uuid()

    nv_fullname = result_path
    pstr, nv_fsname, _ = fileparts(result_path)
    result_dir = fileparts(pstr)[1]
    result_root = f"{data_path}/{result_dir}"
    if _isdir(nv_fullname):
        _print(f"Stitched result {nv_fullname} is already exist, skip it!")
        return
    _print("Stitch for tiles:\n" + "\n".join(tile_fullpaths))
    if io_scan:
        dsr = False

    from petakit5d.stitch import geometry as G

    G.check_axis_order(axis_order)
    dop = G.parse_data_order(data_order)
    xyz_override = None

    # a secondary channel or time point takes the primary's flipped tiles (and coordinates)
    if not is_primary_ch:
        if not os.path.exists(stitch_info_fullpath):
            raise StitchVolumeError(
                f"The stitch information filename {stitch_info_fullpath} does not exist!"
            )
        if _empty(flipped_tile):
            flipped_tile = read_stitch_info(stitch_info_fullpath, ["flippedTile"])["flippedTile"]
        if use_primary_coords:
            xyz_override = read_stitch_info(stitch_info_fullpath, ["xyz_orig"])["xyz_orig"]

    tidx_in = None if _empty(tile_idx) else np.asarray(tile_idx, dtype=np.float64).reshape(n_f, -1)
    if tidx_in is not None:
        tidx_sorted, sinds = G.sort_tiles(tidx_in)
    else:
        tidx_sorted, sinds = np.zeros((n_f, 4)), np.arange(n_f, dtype=np.intp)
    tile_fullpaths = [tile_fullpaths[k] for k in sinds]
    flipped_sorted = None if _empty(flipped_tile) else np.asarray(flipped_tile).ravel()
    if flipped_sorted is not None and flipped_sorted.size == n_f:
        flipped_sorted = flipped_sorted[sinds]

    space = G.stitch_pixel_sizes(
        xy_pixel_size,
        dz,
        skew_angle,
        resample_type=resample_type,
        resample_factor=resample_factor,
        objective_scan=objective_scan,
        io_scan=io_scan,
        dsr=dsr,
        data_order=data_order,
    )
    xp, yp, zp = space.xp, space.yp, space.zp

    # the marker file of the voxel sizes
    _write_pixel_info(result_root, pixel_info_name(xp, yp, zp))

    if not ds and not dsr and mip_flags is None:
        single_dist_map = True

    fun_rows = _process_fun_rows(process_fun_path)
    if fun_rows is None:
        fun_rows = [[""]]
        if edge_artifacts > 0:
            from petakit5d.io import write_mat

            usr_fun = _edge_function(dsr, mip_flags, float(tile_offset), float(edge_artifacts))
            # a name of its own: the jobs of other volumes write to the same folder at the same
            # time (the run's uuid is shared by them)
            tmp_dir = f"{pstr}/tmp/"
            fn = f"{tmp_dir}/processFunction_{get_uuid()}.mat"
            os.makedirs(tmp_dir, exist_ok=True)
            write_mat(fn, {"usrFun": usr_fun})
            if usr_fun:
                fun_rows = [[fn]]

    # DSR tiles are stitched as they are (resampling happens later in the pipeline)
    rf = (1.0, 1.0, 1.0) if _empty(resample_factor) else tuple(float(v) for v in resample_factor)
    zarr_flipped: list[bool] = [False] * (0 if flipped_sorted is None else flipped_sorted.size)
    stitch_resample = (1.0, 1.0, 1.0)
    if not dsr:
        stitch_resample = rf
        if not processed_dirstr and flipped_sorted is not None:
            zarr_flipped = [bool(v > 0) for v in flipped_sorted.astype(np.float64)]
    # partial files of tiles in skewed space
    partial_file = not ds and not dsr
    has_fun = any(f for r in fun_rows for f in r)
    process_tiles = not zarr_file or (
        not _empty(input_bbox)
        or not _empty(tile_out_bbox)
        or has_fun
        or any(zarr_flipped)
        or any(v != 1 for v in stitch_resample)
    )
    from petakit5d.core.axes import to_yxz
    from petakit5d.stitch.imagelist import process_filenames

    input_fullpaths, zarr_fullpaths, _, zarr_pathstr = process_filenames(
        tile_fullpaths,
        processed_dirstr,
        mip_flags is not None,
        [float(v) for v in to_yxz(list(stitch_resample))],
        zarr_file,
        process_tiles,
    )

    # 2D tiles (the first 3D tile ends the check; its size decides big data)
    from petakit5d.io import get_image_dtype, get_image_size, get_image_size_batch

    im_size: tuple[int, ...] = ()
    for f in range(n_f):
        im_size = tuple(get_image_size(input_fullpaths[f]))
        s3 = im_size if len(im_size) >= 3 else (1, *im_size)
        if s3[dop[2]] > 1:
            stitch_2d = False
            break
        stitch_2d = True
    if stitch_2d and n_f < 50:
        parse_cluster = False

    if large_file:
        if _empty(pool_size):
            raise StitchVolumeError("poolSize must not be empty when largeFile is true!")
    else:
        pool_size = None

    node_factor = 2
    compressor = "zstd"
    if (
        not stitch_2d
        and not big_stitch_data
        and n_f > 4
        and math.prod(float(v) for v in im_size) * n_f * 4 > BIG_DATA_BYTES
    ) or large_file:
        big_stitch_data = True
    if big_stitch_data:
        node_factor = 1

    loc_ids = [float(v) for v in tidx_sorted[:, 3]]
    prepare = {
        "loc_ids": loc_ids,
        "flipped_tile": zarr_flipped,
        "resample": stitch_resample,
        "input_bbox": input_bbox,
        "tile_out_bbox": tile_out_bbox,
        "process_fun_path": fun_rows,
    }
    # the tiles read where they are, processed on the way, instead of from a copy each
    sources = None
    if process_tiles:
        sources = _tile_sources(
            save_processed_tiles,
            input_fullpaths,
            zarr_fullpaths,
            "tiff tiles are converted to zarr" if not zarr_file
            else "large files are read by path" if large_file
            else "separate tiles are written from them" if blend_method.lower() == "separate"
            else "MIPs of tiles are read by path" if mip_flags is not None
            else "",
            **prepare,
        )  # fmt: skip
    # (the masks of the tiles' edge erosion, which the tasks make and share, until the volume is
    # done; a run that was stopped leaves them to the next one)
    masks_dir = f"{pstr}/tmp/edge_masks_{nv_fsname}"
    if sources is not None:
        from petakit5d.stitch.tile_source import with_masks

        sources = with_masks(sources, masks_dir)
    if sources is None:
        _process_tiles(
            input_fullpaths,
            result_dir_name=zarr_pathstr,
            zarr_file=zarr_file,
            block_size=_half(block_size) or [],
            shard_size=_half(shard_size),
            partial_file=partial_file,
            parse_cluster=parse_cluster,
            master_compute=master_compute,
            big_data=big_stitch_data,
            mcc_mode=mcc_mode,
            config_file=config_file,
            # (the frame's local workers when given, else the preparation's own number)
            local_worker_num=tile_workers,
            **prepare,
        )

    # the processed tiles' sizes (z, y, x)
    if sources is None:
        im_sizes = np.asarray(get_image_size_batch(zarr_fullpaths), dtype=np.float64)
        dtype = get_image_dtype(zarr_fullpaths[0])
    else:
        im_sizes = np.asarray([s.size for s in sources], dtype=np.float64)
        dtype = sources[0].dtype
    if mip_flags is not None and im_sizes.shape[1] == 2:
        im_sizes = np.column_stack([np.ones(n_f), im_sizes])
    if save_16bit:
        dtype = "uint16"

    # a secondary channel or time point stitches with the primary's per-block information,
    # which is made for the primary's tile sizes and stitched size. If its tiles (e.g., a tile
    # whose acquisition stopped early) or its stitched size differ, it makes its own, with the
    # primary's tile positions (its coordinates, here, and its shifts) and task size
    own_block_info = False
    coord_sizes = None
    if not is_primary_ch:
        p_info = read_stitch_info(stitch_info_fullpath, ["pImSz", "pTileSizes"])
        p_im_sz = tuple(float(v) for v in p_info["pImSz"])
        p_tile_sizes = p_info["pTileSizes"]
        sv = list(p_im_sz)
        if out_bbox is not None and not _empty(out_bbox):
            b = list(out_bbox)
            sv = [(sv[a] if b[3 + a] is None else float(b[3 + a])) - float(b[a]) for a in range(3)]
        diff_tiles: list[int] = []
        if im_sizes.shape == p_tile_sizes.shape:
            diff_tiles = [int(k) for k in np.nonzero(np.any(im_sizes != p_tile_sizes, axis=1))[0]]
        if diff_tiles:
            texts = [
                f"Tile {k + 1} ({fileparts(tile_fullpaths[k])[1]}) is {_size_text(im_sizes[k])}, "
                f"the primary's {_size_text(p_tile_sizes[k])}"
                for k in diff_tiles
            ]
            _warn(
                "; ".join(texts) + ": so this volume gets its own block information, with the "
                "primary's tile positions.",
                "XR_stitching_frame_zarr_dev_v1:tileSizes",
            )
        if list(sv) != list(p_im_sz):
            _warn(
                f"The stitched size {_size_text(sv)} differs from the primary's "
                f"{_size_text(p_im_sz)}, so this volume gets its own block information, with "
                "the primary's tile positions.",
                "XR_stitching_frame_zarr_dev_v1:stitchedSize",
            )
        own_block_info = bool(diff_tiles) or list(sv) != list(p_im_sz)
        # (tiles of other sizes get distance maps of their own)
        if (
            blend_method.lower() == "feather"
            and np.array_equal(im_sizes, p_tile_sizes)
            and _mat_has(stitch_info_fullpath, "imdistFullpaths")
        ):
            _check_distance_maps(stitch_info_fullpath)
        if own_block_info and _mat_has(stitch_info_fullpath, "xyz_orig"):
            xyz_override = read_stitch_info(stitch_info_fullpath, ["xyz_orig"])["xyz_orig"]
            coord_sizes = p_tile_sizes

    # the geometry: coordinates in stitching space, cuboids, overlaps (im_sizes back in the
    # listed order, as prepare_layout sorts them with the tiles)
    listed = np.empty_like(im_sizes)
    listed[sinds] = im_sizes
    lay = G.prepare_layout(
        coordinates,
        listed,
        tile_idx=tidx_in,
        flipped_tile=None if _empty(flipped_tile) else flipped_tile,
        axis_order=axis_order,
        data_order=data_order,
        xy_pixel_size=xy_pixel_size,
        dz=dz,
        skew_angle=skew_angle,
        objective_scan=objective_scan,
        io_scan=io_scan,
        ds=ds,
        dsr=dsr,
        resample_type=resample_type,
        resample_factor=resample_factor,
        stitch_2d=stitch_2d,
        coord_sizes=coord_sizes,
        xyz_orig=xyz_override,
    )
    stitch_2d = lay.stitch_2d
    vs = (xp, yp, zp)

    # the shifts: registration of a primary channel, or the primary's
    dxyz_shift = np.zeros((n_f, 3))
    xyz_shift = lay.xyz
    p_im_sz_pl = None
    imdist_fullpaths: list[str] = []
    imdist_file_idx: list[int] = []
    p_tile_sizes_si = None
    if xcorr_shift and is_primary_ch:
        xcorr_dir = f"{result_root}/xcorr/{nv_fsname}/"
        xcorr_final = f"{result_root}/xcorr/{nv_fsname}.mat"
        _keep_registration(xcorr_dir, xcorr_final, sources, input_fullpaths, zarr_fullpaths)
        if not os.path.exists(xcorr_final):
            from petakit5d.stitch.assignment import shift_assignment

            # (a name of this process's own: two jobs of one volume have the same uuid)
            xcorr_tmp = f"{result_root}/xcorr/{nv_fsname}_{uuid}_{secrets.token_hex(4)}.mat"
            register = functools.partial(
                shift_assignment,
                zarr_fullpaths,
                xcorr_dir,
                lay.im_sizes,
                lay.xyz,
                vs,
                data_order,
                lay.overlap_matrix,
                lay.overlap_regions,
                _max_offsets(xy_max_offset, z_max_offset),
                xcorr_downsample,
                xcorr_thresh,
                lay.tile_idx,
                shift_method,
                stitch_2d,
                axis_weight,
                group_file,
                large_file,
                pool_size,
                parse_cluster,
                node_factor,
                mcc_mode,
                config_file,
                int(local_worker_num),
                pair_check,
                **({} if sources is None else {"tile_sources": sources}),
            )
            xyz_shift, dxyz_shift = (
                register() if sources is None else _register_raw(xcorr_dir, sources, register)
            )
            write_xcorr_result(xcorr_tmp, xyz_shift, dxyz_shift)
            os.replace(xcorr_tmp, xcorr_final)
        else:
            xyz_shift, dxyz_shift = read_xcorr_result(xcorr_final)
    elif not is_primary_ch:
        si = read_stitch_info(
            stitch_info_fullpath,
            ["overlap_matrix", "dxyz_shift", "pImSz", "pTileSizes", "imdistFullpaths",
             "imdistFileIdx"],
        )  # fmt: skip
        om_p = si["overlap_matrix"]
        om = lay.overlap_matrix
        if om_p.shape != om.shape:
            raise StitchVolumeError(
                "Arrays have incompatible sizes for this operation.",
                "MATLAB:sizeDimensionsMustMatch",
            )
        if not np.all(om_p == om):
            _warn(
                "The overlap matrix of current overlap matrix is different from the one in the "
                "stitch info, use the common ones!"
            )
            lay.overlap_matrix = om & om_p
        dxyz_shift = np.asarray(si["dxyz_shift"], dtype=np.float64).reshape(-1, 3)
        xyz_shift = lay.xyz + dxyz_shift
        p_im_sz_pl = si["pImSz"]
        p_tile_sizes_si = si["pTileSizes"]
        imdist_fullpaths = list(si.get("imdistFullpaths", []))
        imdist_file_idx = list(si.get("imdistFileIdx", []))

    # placement: the overlaps after the shifts, the half-overlap regions, the canvas, batches
    pl = G.place_tiles(
        lay,
        xyz_shift,
        blend_method=blend_method,
        overlap_type=overlap_type,
        half_order=tuple(half_order),
        xcorr_shift=xcorr_shift,
        stitch_pad_size=tuple(stitch_pad_size),
        stitch_mip=mip_flags,
        out_bbox=None if _empty(out_bbox) else list(out_bbox),
        p_im_sz=p_im_sz_pl,
        batch_size=tuple(batch_size),
        block_size=tuple(block_size),
    )
    nv_size = [int(v) for v in pl.nv_size]
    bsz = [int(v) for v in pl.batch_size]
    blk = [int(v) for v in pl.block_size]
    num_batches = int(pl.num_batches)

    stitch_info_path = f"{data_path}/{result_dir}/{stitch_info_dir}"
    if not os.path.isdir(stitch_info_path):
        _mkdir_shared(stitch_info_path)

    from petakit5d.stitch import block as SB
    from petakit5d.stitch import blockinfo as SBI
    from petakit5d.stitch import tile_source as TS

    # a small volume is stitched in this process, if its blocks and distance maps fit it
    if SB.in_process(num_batches, bsz, dtype, blend_method, im_sizes, parse_cluster, config_file):
        parse_cluster = False
    task_size = blend_task_size(
        num_batches, bsz, parse_cluster, local_worker_num, processes_tiles=sources is not None
    )
    # secondary channels use the per-task block info of the primary channel, so they take its
    # task size, which depends on the mode and the local workers
    if not is_primary_ch and _mat_has(stitch_info_fullpath, "PerBlockInfoFullpaths"):
        import re

        pbi = read_stitch_info(stitch_info_fullpath, ["PerBlockInfoFullpaths"])
        tok = re.search(r"_task_size_(\d+)", pbi["PerBlockInfoFullpaths"][0])
        if tok:
            task_size = int(tok.group(1))

    # (checked before this volume's block information file is written: it may have the
    # primary's name)
    if not (is_primary_ch or own_block_info) and blend_method.lower() != "separate":
        _check_primary_block_info(
            stitch_info_fullpath, task_size, batch_size, bsz, num_batches,
            int(max_file_num_per_folder), im_sizes, nv_size, tuple(int(v) for v in border_size),
        )  # fmt: skip
    if (
        not is_primary_ch
        and blend_method.lower() == "feather"
        and not imdist_fullpaths
        and np.array_equal(im_sizes, p_tile_sizes_si)
        and _tiles_share_a_batch(pl.int_xyz_shift, im_sizes, nv_size, bsz, data_order, stitch_2d)
    ):
        raise StitchVolumeError(
            f"The stitch information file {stitch_info_fullpath} lists no distance maps, with "
            f"which a feather stitch blends the tiles where they meet: the primary channel was "
            f"stitched with another blend_method. Stitch this volume with the primary's, or the "
            f"primary channel again with blend_method='feather' (delete its stitched result "
            f"first; its registration in xcorr/ is used again), then this volume.",
            _MAPS_MISSING,
        )
    block_info_fullname, per_block_info_fullpaths, block_info_bytes = SBI.process_block_info(
        pl.int_xyz_shift,
        im_sizes,
        nv_size,
        bsz,
        data_order,
        pl.overlap_matrix,
        pl.full_regions,
        pl.half_regions,
        pl.pairs,
        tuple(border_size),
        zarr_fullpaths,
        stitch_info_path,
        nv_fsname,
        is_primary_ch or own_block_info,
        stitch_info_fullpath=stitch_info_fullpath,
        stitch_2d=stitch_2d,
        task_size=task_size,
        max_file_num_per_folder=int(max_file_num_per_folder),
        uuid=uuid,
        parse_cluster=parse_cluster,
        mcc_mode=mcc_mode,
        config_file=config_file,
        **({} if sources is None else {"tile_sources": TS.sources_to_text(sources)}),
    )

    # the temporary stitched zarr next to the final one, named after it: it is published by a
    # rename, and the large-file MIPs are named after the final one
    # it and the flags of its blocks are of these settings, tiles and shifts only: a master that ran
    # out of time leaves them for the next one of the same call (the MIPs are made from the result
    # where the flags don't hold them)
    call = Resumable(
        uuid, "stitch_volume", given,
        ignore=("local_worker_num", "local_worker_num_tiles", "max_file_num_per_folder",
                "max_trial_num", "mip_axis", "save_mip", "save_processed_tiles", "unit_wait_time"),
        inputs=[
            (str(p), s, dtype)
            for p, s in zip(zarr_fullpaths if sources is None else sources, im_sizes, strict=True)
        ],
        extra={
            "shifts": pl.int_xyz_shift, "overlaps": pl.overlap_matrix, "pairs": pl.pairs,
            "half_regions": pl.half_regions, "full_regions": pl.full_regions,
            "size": nv_size, "batch_size": bsz, "block_size": blk,
            # (with the change times of the tiles and of their functions' images)
            **({} if sources is None else {"tile_sources": TS.sources_to_text(sources)}),
        },
    )  # fmt: skip
    if os.name == "nt" and len(uuid) > 4:
        nv_tmp_fullname = f"{nv_fullname}_{uuid[:4]}_{call.digest}"
    else:
        nv_tmp_fullname = f"{nv_fullname}_{call.id}"
    from petakit5d.io import create_zarr

    n_chunks = math.prod(math.ceil(a / b) for a, b in zip(nv_size, blk, strict=True))
    call.start(
        nv_tmp_fullname,
        # (separate tiles are no blocks of it)
        ""
        if blend_method.lower() == "separate"
        else f"{result_root}/zarr_flags/{nv_fsname}_{call.id}/",
        lambda path: create_zarr(
            path,
            data_size=nv_size,
            block_size=blk,
            shard_size=None if _empty(shard_size) else _ints(shard_size),
            dtype=dtype,
            compressor=compressor,
            dim_separator="/" if n_chunks > 10000 else ".",
        ),
    )

    # feather blending: the tiles' distance maps
    stitch_path = f"{data_path}/{result_dir}/"
    if blend_method.lower() == "feather":
        # one map per location only if the tiles of each location have one size
        uniq: dict[float, int] = {}
        for k, v in enumerate(loc_ids):
            uniq.setdefault(v, k)
        for v in sorted(uniq):
            same = np.all(im_sizes[np.asarray(loc_ids) == v] == im_sizes[uniq[v]])
            single_dist_map = bool(single_dist_map and same)
            if not single_dist_map:
                break
        dist_kw = {
            "data_order_axes": dop,
            "blend_weight_degree": blend_weight_degree,
            "single_dist_map": single_dist_map,
            "loc_ids": loc_ids,
            "dist_bboxes": None if _empty(dist_bboxes) else dist_bboxes,
            "block_size": _half(blk),
            "shard_size": _half(shard_size),
            "compressor": compressor,
            "large_file": large_file,
            "pool_size": pool_size,
            "parse_cluster": parse_cluster,
            "mcc_mode": mcc_mode,
            "config_file": config_file,
        }
        from petakit5d.stitch.distance import compute_tile_distance_transform

        use_primary = False
        if not is_primary_ch:
            try:
                np.broadcast_shapes(im_sizes.shape, p_tile_sizes_si.shape)
            except ValueError:
                raise StitchVolumeError(
                    "Arrays have incompatible sizes for this operation.",
                    "MATLAB:sizeDimensionsMustMatch",
                ) from None
            use_primary = bool(np.all(im_sizes == p_tile_sizes_si))
        if is_primary_ch or not use_primary:
            _mkdir_shared(f"{data_path}/{result_dir}/imdist/")
            imdist_fullpaths, imdist_file_idx = compute_tile_distance_transform(
                block_info_fullname, stitch_path, zarr_fullpaths, **dist_kw,
                **({} if sources is None else {"tile_sources": sources}),
            )  # fmt: skip
    else:
        imdist_fullpaths, imdist_file_idx = [], []

    # the stitch information of a primary channel
    if is_primary_ch:
        stitch_info_tmp = (
            f"{result_root}/{stitch_info_dir}/{nv_fsname}_{uuid}_{secrets.token_hex(4)}.mat"
        )
        stitch_info_fullpath = f"{result_root}/{stitch_info_dir}/{nv_fsname}.mat"
        p_im_sz_si = nv_size
        write_stitch_info(
            stitch_info_tmp,
            params=params,
            flipped_tile=flipped_tile,
            overlap_regions=lay.overlap_regions,
            overlap_matrix=pl.overlap_matrix,
            dxyz_shift=dxyz_shift,
            shift_method=shift_method,
            p_im_sz=p_im_sz_si,
            p_tile_sizes=im_sizes,
            xyz_voxel_sizes=vs,
            data_order=data_order,
            per_block_info_fullpaths=per_block_info_fullpaths,
            imdist_fullpaths=imdist_fullpaths,
            imdist_file_idx=imdist_file_idx,
            xyz_orig=lay.xyz_orig,
        )
        os.replace(stitch_info_tmp, stitch_info_fullpath)
    else:
        p_im_sz_si = [int(v) for v in p_im_sz_pl]

    # 'separate': each tile on a canvas of its own at its place in the stitched volume
    if blend_method.lower() == "separate":
        from petakit5d.jobs.publish import publish_result

        SB.process_separate_tiles(
            zarr_fullpaths,
            stitch_path,
            pl.int_xyz_shift,
            p_im_sz_si,
            batch_size=[max(2048, b) for b in blk],
            block_size=blk,
            parse_cluster=parse_cluster,
            master_compute=master_compute,
            mcc_mode=mcc_mode,
            config_file=config_file,
        )
        nv_fullname = f"{data_path}/{result_dir}/{nv_fsname}.zarr"
        publish_result(nv_tmp_fullname, nv_fullname)
        return

    _blend(
        nv_fullname=nv_fullname,
        nv_tmp_fullname=nv_tmp_fullname,
        result_root=result_root,
        nv_fsname=nv_fsname,
        uuid=call.id,
        num_batches=num_batches,
        task_size=task_size,
        max_file_num_per_folder=int(max_file_num_per_folder),
        block_info_fullname=block_info_fullname,
        per_block_info_fullpaths=per_block_info_fullpaths,
        block_info_bytes=block_info_bytes,
        nv_size=nv_size,
        batch_size=bsz,
        dtype=dtype,
        blend_method=blend_method,
        border_size=[int(v) for v in border_size],
        imdist_fullpaths=imdist_fullpaths,
        imdist_file_idx=imdist_file_idx,
        pool_size=pool_size,
        blend_weight_degree=blend_weight_degree,
        save_mip=save_mip,
        mip_axis=mip_axis_flags,
        cluster_mode=cluster_mode,
        parse_cluster=parse_cluster,
        master_compute=master_compute,
        node_factor=node_factor,
        job_log_dir=job_log_dir,
        mcc_mode=mcc_mode,
        config_file=config_file,
        local_worker_num=local_worker_num,
        mip_flags=mip_flags,
        debug=debug,
        tiles=zarr_fullpaths if sources is None else sources,
        tile_boxes=G.tile_canvas_boxes(pl.int_xyz_shift, im_sizes, nv_size, data_order, stitch_2d),
    )
    if sources is not None and not debug:
        # (another job of this volume may remove it at the same time)
        shutil.rmtree(masks_dir, ignore_errors=True)


def _first(paths: Any) -> str:
    """a task's input, or the first of its inputs"""
    return paths if isinstance(paths, str) else paths[0]


def _blend(**k: Any) -> None:
    """the blending tasks, the MIP and the publication of the stitched volume"""
    from petakit5d.jobs.writers import other_result_counts

    flag_path = f"{k['result_root']}/zarr_flags/{k['nv_fsname']}_{k['uuid']}/"
    kept = ("", "") if k["debug"] else (k["nv_tmp_fullname"], flag_path)
    with other_result_counts(k["nv_fullname"], *kept):
        _blend_volume(**k)


def _blend_volume(**k: Any) -> None:
    from petakit5d.core.arrays import data_type_to_byte_number
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.text import num2str, through_text
    from petakit5d.io.tiff import group_writable
    from petakit5d.jobs import framework
    from petakit5d.jobs.files import batch_file_exist
    from petakit5d.jobs.publish import publish_result, remove_at_once, remove_path
    from petakit5d.jobs.tasks import Task
    from petakit5d.stitch import block as SB
    from petakit5d.stitch.tile_source import TileSource, changed

    _print("Process blocks for stitched result...")
    nv_fullname, nv_tmp = k["nv_fullname"], k["nv_tmp_fullname"]
    num_batches, task_size = k["num_batches"], k["task_size"]
    n_file = k["max_file_num_per_folder"]
    num_tasks = math.ceil(num_batches / task_size)
    debug = bool(k["debug"])

    # the flag folder of this run (``Resumable.start`` removed flags without a temporary result)
    flag_root = f"{k['result_root']}/zarr_flags/"
    flag_path = f"{k['result_root']}/zarr_flags/{k['nv_fsname']}_{k['uuid']}/"
    os.makedirs(flag_path, exist_ok=True)
    group_writable(flag_root)
    group_writable(flag_path)
    flag_paths = [flag_path]
    if num_tasks > n_file:
        flag_paths = []
        for f in range(math.ceil(num_tasks / n_file)):
            sub = f"{flag_path}/tasks_{f * n_file + 1}_{(f + 1) * n_file}/"
            _mkdir_shared(sub)
            flag_paths.append(sub)

    dtype = k["dtype"]
    save_mip = bool(k["save_mip"])
    nv_size = k["nv_size"]
    mip_mem = math.nan
    fuse_mip = False
    # data up to half of the memory: the tasks save the z MIPs of their batches, merged into the
    # result's MIP, instead of reading the result again (one slice: the MIP is the result)
    if save_mip:
        mip_mem = SB.mip_memory(k["cluster_mode"], k["config_file"])
        fuse_mip = (
            len(nv_size) == 3
            and nv_size[0] > 1
            and math.prod(nv_size) * data_type_to_byte_number(dtype) / 2**30 < mip_mem / 2
            and k["mip_axis"][0]
        )
    # the MIPs of mip_zarr: MATLAB's y, x and z for data over half of the memory (read from the
    # result, as MATLAB does), and the y and/or x that the Python-only mip_axis asks for. Only
    # with mip_axis asking for y or x, the tasks save the y, x and z MIPs of their batches for
    # mip_zarr's slabs, which it merges in this process instead of reading the result again,
    # when the merge fits its memory (it reads the result if they can't be merged: flags of an
    # earlier run without them)
    large_mip = save_mip and not (
        math.prod(nv_size) * data_type_to_byte_number(dtype) / 2**30 < mip_mem / 2
    )
    xy_asked = save_mip and any(k["mip_axis"][1:])
    xy_mip = xy_asked and not large_mip
    slab_mbs = None
    if xy_asked and len(nv_size) == 3 and _isdir(nv_tmp):
        from petakit5d.io import get_zarr_info
        from petakit5d.tools.mip import mip_zarr_batch_size

        zi = get_zarr_info(nv_tmp)
        if _slab_merge_fits(zi.size, k["batch_size"], zi.block_size, zi.dtype):
            slab_mbs = [int(v) for v in mip_zarr_batch_size(zi.size, zi.block_size, zi.dtype)]
        else:
            _print(
                "The MIPs of the blocks would not fit the memory of the merge, the MIPs are "
                "computed from the stitched result."
            )

    imdist = list(k["imdist_fullpaths"])
    idx = list(k["imdist_file_idx"])
    pool = None if _empty(k["pool_size"]) else _ints(k["pool_size"])
    # the weight degree as MATLAB's task text has it (%d)
    wd = float(through_text(float(k["blend_weight_degree"]), "%d"))
    # the memory for the parts of the tiles that several batches of a task need, beside the task's
    byte_num = data_type_to_byte_number(dtype)
    cpus = 1 * k["node_factor"]
    mem = math.prod(k["batch_size"]) * byte_num / 1024**3 * 20
    tiles = k["tiles"]
    reads = _task_reads(*k["tile_boxes"], nv_size, k["batch_size"], k["border_size"], task_size)
    kept = max((SB.tile_regions(r, tiles, dtype, math.inf)[1] for r in reads), default=0)
    ask = _tile_memory_ask(
        kept / 1024**3, mem, cpus, k["parse_cluster"], k["config_file"], k["local_worker_num"]
    )
    mem += ask
    flags, tasks = [], []
    for t in range(num_tasks):
        b0, b1 = t * task_size, min((t + 1) * task_size, num_batches)
        folder = flag_paths[math.ceil((t + 1) / n_file) - 1] if num_tasks > n_file else flag_path
        flags.append(f"{folder}/blocks_{b0 + 1}_{b1}.mat")
        tasks.append(
            Task.of(
                SB.process_stitch_block,
                list(range(b0, b1)),
                k["block_info_fullname"],
                k["per_block_info_fullpaths"][t],
                flags[-1],
                nv_tmp,
                None,
                None,
                im_size=list(nv_size),
                batch_size=list(k["batch_size"]),
                dtype=dtype,
                blend_method=k["blend_method"],
                border_size=list(k["border_size"]),
                imdist_fullpaths=imdist,
                imdist_file_idx=idx,
                pool_size=pool,
                weight_degree=wd,
                save_mip=fuse_mip,
                **({} if slab_mbs is None else {"mip_batch_size": slab_mbs}),
                **({"tile_memory": math.ceil(ask * 1024**3)} if ask else {}),
            )
        )
    inputs: list[Any] = list(k["per_block_info_fullpaths"])
    if any(isinstance(s, TileSource) for s in tiles):
        # (the raw tiles a task reads are its inputs too)
        inputs = [
            [p, *sorted({str(tiles[i]) for batch in r for i, _ in batch})]
            for p, r in zip(inputs, reads, strict=True)
        ]
    outputs = list(flags)
    if k["parse_cluster"]:
        # the tasks with the most block information first
        order = _task_order(k["block_info_bytes"])
        inputs = [inputs[i] for i in order]
        outputs = [outputs[i] for i in order]
        tasks = [tasks[i] for i in order]

    jtl = task_size * (3 / 60)
    common = {
        "final_out_fullpath": nv_fullname,
        "max_trial_num": 2,
        "master_compute": k["master_compute"],
        "parse_cluster": k["parse_cluster"],
        "job_log_dir": k["job_log_dir"],
        "mcc_mode": k["mcc_mode"],
        "config_file": k["config_file"],
    }

    def refuse_missing(after: bool) -> bool:
        # the job framework counts a task whose input is missing as done (MATLAB's rule), which
        # would publish its batches empty: a blending task without its flag must have its
        # per-block file before the framework runs, and its flag after (parity row ST2).
        # Returns True when another copy of this volume (the same uuid) finished the tasks and
        # removed their flags: it publishes the result. (Also before a run or a retry, where the
        # tasks would all fail without the folder, and this copy then remove the temporary result
        # while the other one makes its MIP.)
        if _isdir(nv_fullname):
            return False
        if not batch_file_exist([flag_path])[0]:
            if not _isdir(nv_tmp):
                # (the other copy failed: its failure path removed both)
                raise StitchVolumeError(
                    f"The flags of the blending tasks of {nv_fullname} and its temporary result "
                    f"{nv_tmp} were removed by another copy of this volume (the same uuid), "
                    f"which did not publish it: it failed. Nothing is published; stitch this "
                    f"volume again.",
                    _OTHER_COPY,
                )
            _print(f"Stitched result {nv_fullname} is finished by another job, skip it!")
            return True
        what = changed(tiles)
        if what:
            if not debug:
                remove_at_once(nv_tmp)
                _rmtree(flag_path)
            raise StitchVolumeError(
                f"{what} while {nv_fullname} was stitched from the raw tiles: they have to stay "
                f"as they are until it is done. Nothing is published; stitch this volume again "
                f"(with saveProcessedTiles=true the stitching needs the raw tiles only until each "
                f"has a processed copy).",
                _TILE_CHANGED,
            )
        have = batch_file_exist(outputs, None, True)
        bad = [i for i, h in enumerate(have) if not h]
        if not after and bad:
            # (the framework's listing: files other nodes just made)
            there = batch_file_exist([_first(inputs[i]) for i in bad], None, True)
            bad = [i for i, t in zip(bad, there, strict=True) if not t]
        if not bad:
            return False
        if not debug:
            remove_at_once(nv_tmp)
            _rmtree(flag_path)
        raise StitchVolumeError(
            f"{len(bad)} of the {len(inputs)} blending tasks of {nv_fullname} have no per-block "
            f"information file, e.g. {_first(inputs[bad[0]])}"
            f"{' (it was missing while the tasks ran)' if after else ''}: the per-block "
            f"information was probably made again while this volume was stitched (its primary "
            f"channel, or this volume, stitched again at the same time); blended without it, "
            f"the result would be empty. Nothing is published; stitch this volume again when "
            f"the other stitch has finished.",
            _PBI_MISSING,
        )

    done = None
    if not _isdir(nv_fullname):
        if refuse_missing(False):
            return
        done = framework.run_tasks(
            inputs, outputs, tasks, cpus_per_task=cpus, mem_allocate=mem, job_time_limit=jtl,
            local_worker_num=k["local_worker_num"], **common,
        )  # fmt: skip
    # retries with more CPUs, memory and time, on the same local workers
    for i in range(1, 4):
        if not _isdir(nv_fullname) and not all(done or [False]):
            if refuse_missing(False):
                return
            done = framework.run_tasks(
                inputs, outputs, tasks, cpus_per_task=cpus * 2**i, mem_allocate=mem * 2**i,
                job_time_limit=jtl * 2**i, local_worker_num=k["local_worker_num"], **common,
            )  # fmt: skip
    if done is not None and all(done):
        if refuse_missing(True):
            return
    elif refuse_missing(False):
        return
    if not _isdir(nv_fullname) and done is not None and not all(done):
        if not debug:
            remove_at_once(nv_tmp)
            _rmtree(flag_path)
        if _isdir(nv_fullname):
            _print(f"Stitched result {nv_fullname} is finished by another job, skip it!")
            return
        failed = [i + 1 for i, d in enumerate(done) if not d]
        raise StitchVolumeError(
            f"The block processing for blocks [{num2str(failed)}] cannot be finished!"
        )

    # another run may have published the result while this one ran (the job framework then
    # reports all tasks as done): that result and its MIP are kept
    if _isdir(nv_fullname) and (
        k["mip_flags"] is None or not all(batch_file_exist(flags, None, True))
    ):
        if not debug:
            remove_at_once(nv_tmp)
            _rmtree(flag_path)
        _print(f"Stitched result {nv_fullname} is finished by another job, skip it!")
        return

    # the z MIP from the blending tasks' flags (None if a flag has none)
    fused = None
    if fuse_mip and _isdir(nv_tmp):
        fused = SB.merge_block_mips(flags, nv_size, dtype)
    # (the flags with the MIPs of the slabs are removed after mip_zarr has merged them)
    if not debug and slab_mbs is None:
        remove_path(flag_path, folder_only=True)
    slab_flags = flags if slab_mbs is not None else []

    # the MIP from the temporary result: the caller counts the stitching as done once the
    # result exists
    if save_mip and _isdir(nv_tmp):
        t0 = time.perf_counter()
        mip_path = f"{k['result_root']}/MIPs/"
        if not os.path.isdir(mip_path):
            _mkdir_shared(mip_path)
        mip_name = f"{mip_path}{k['nv_fsname']}_MIP_z.tif"
        mip_kw = {
            "parse_cluster": k["parse_cluster"],
            "master_compute": k["master_compute"],
            "job_log_dir": k["job_log_dir"],
            "mcc_mode": k["mcc_mode"],
            "config_file": k["config_file"],
            "block_flag_fullpaths": slab_flags,
        }
        # (mip_axis's y and x MIPs and slabs go to the z MIP's folder, named after the result
        # as it is: an earlier result's are replaced, as its z MIP is)
        xy_dir = slash_path(os.path.abspath(mip_path))
        if xy_asked:
            asked = (1, 1, 1) if large_mip else k["mip_axis"]
            _remove_mips(xy_dir, k["nv_fsname"], asked, nv_tmp)
        if large_mip:
            # data greater than half of the memory: the large-file MIPs (cluster)
            from petakit5d.tools import mip as TM

            if xy_asked:
                TM._mip_zarr(nv_tmp, xy_dir, k["nv_fsname"], axis=(1, 1, 1), **mip_kw)
            else:
                TM.mip_zarr(nv_tmp, axis=(1, 1, 1), **mip_kw)
        elif k["mip_axis"][0]:
            if fused is not None:
                from petakit5d.io import write_tiff

                tmp = f"{mip_name[:-4]}_{get_uuid()}.tif"
                write_tiff(fused, tmp)
                os.replace(tmp, mip_name)
            else:
                from petakit5d.tools.mip import save_mip_zarr

                save_mip_zarr(nv_tmp, mip_name, dtype=dtype, axis=(1, 0, 0))
        if xy_mip:
            # the y and x MIPs mip_axis asks for, as mip_zarr makes them of the result
            from petakit5d.tools import mip as TM

            axis = (0, *(int(f) for f in k["mip_axis"][1:]))
            TM._mip_zarr(nv_tmp, xy_dir, k["nv_fsname"], axis=axis, **mip_kw)
        _print(f"Elapsed time is {time.perf_counter() - t0:f} seconds.")
    if not debug:
        remove_path(flag_path, folder_only=True)

    # publish (a result another writer published meanwhile is kept, also for MIP stitching,
    # where MATLAB replaced it)
    if _isdir(nv_tmp):
        publish_result(nv_tmp, nv_fullname)
    elif not batch_file_exist([nv_fullname])[0]:
        raise StitchVolumeError(
            f"The temporary result {nv_tmp} was removed by another copy of this volume (the same "
            f"uuid), which failed. Nothing is published; stitch this volume again.",
            _OTHER_COPY,
        )
    if _isdir(nv_tmp) and not debug:
        shutil.rmtree(nv_tmp)
