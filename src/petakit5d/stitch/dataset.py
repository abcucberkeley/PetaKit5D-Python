"""Stitching of datasets (``XR_matlab_stitching_wrapper``): every volume of an image list,
stitched by ``stitch.volume.stitch_volume`` (XR_stitching_frame_zarr_dev_v1) here or in Slurm
jobs.

``stitch_dataset`` is XR_matlab_stitching_wrapper.m at the oracle commit:

- **Folders and parameters**: ``<data path>/<result_dir_name>/`` (of the first data path with
  ``multi_loc``) with ``stitchInfo/`` and ``tmp/``, made group-writable, and parameters.mat
  (v7.3) and parameters.json of the call (MATLAB's ``ip.Results``: the values as given).
- **Volumes**: the image list (S01's ``imagelist.parse_image_list``, or
  ``parse_multi_loc_image_list`` for one list per folder) gives the tiles; a volume is a time
  point (fullIter), camera, stack, channel and, for online stitching while streaming, z layer.
  Its result is ``<result folder>/<prefix>Scan_Iter_<iter>[_Cam<c>]_ch<n>_CAM1_stack<s>_<laser>
  nm_<msec>msec_<msecAbs>msecAbs[_<z>z][_<n>ntile].zarr``, named after its first tile; a
  result that exists is kept. Tiles may be processed ones (``processed_dir_str``, e.g. DSR
  tiles) of the raw names.
- **Primaries and secondaries** (``xcorr_mode``): 'primaryFirst' registers the primary
  channel (``primary_ch``, else the first found) at the first time point, and every other volume
  waits for its stitch information file and is placed with its shifts, so a time series is
  registered once and every time point has the same canvas; volumes with another number of
  tiles than the primary are skipped. 'primary' registers the primary channel at each time
  point, the other channels use it. 'all' registers every volume. A given stitch information
  file (``stitch_info_fullpath``) pins every volume to it ('stitchInfo'). While a secondary's
  stitch information file is the earlier one (there before the primary's first try in the run,
  with the same modification time), it also waits for its primary, the volume of this run that
  makes the file, to finish (done, or its result there): the primary makes the file and its
  per-block files again, and blending before would use the earlier ones (parity row ST3; MATLAB
  waits for the file only). A file of this run lets it go on, also if the primary fails later.
  A primary given up in the run (its last try failed or was refused, or its tiles are missing)
  that left no file of this run makes its secondaries count tries, as missing processed tiles
  do, until they are given up too ("The primary channel's result ... was not made in this run,
  skip it!"). A secondary whose result is there is done, also without the file. A secondary
  waiting for its primary is not the master's last volume (cluster mode). With streaming, the
  tiles of one waiting for its primary or for the file count as new only in the round they
  come, so a primary whose tiles come later than the limit below is not stitched, nor the
  volumes waiting for it.
- **Streaming** (``streaming``): raw tiles are taken when they have not changed for a minute
  (another machine may still write them; parity row PL2), and the run does not end before;
  tiles that don't exist yet are waited for (5 s rounds), up to
  100 rounds per tile of the list without a new tile (5 with ``online_stitch``); online
  stitching stitches the tiles there are, per z layer, names the result by its tile count and
  removes results of fewer tiles. Without streaming, the secondaries look for the primary's
  stitch information file by that name too, as the frame writes it (parity row ST4; MATLAB
  looks for the name without the tile count and waits for ever). Missing processed tiles count
  as tries, except in cluster mode while the pipeline's marker ``deskew_in_progress.tmp`` in
  their folder is less than 10 minutes old (``processed_tiles_coming``).
- **The end of the run:** a run names the results not made (volumes given up, such as those whose
  processed tiles are missing, or left when streaming ends at its limit; the first 20), in
  cluster mode with the folder of the job logs, since a failed job's error does not reach the
  caller. Only the local pipeline's calls say nothing (``caller_names_results``): it calls the
  function after each file, with the tiles of other volumes still to come, and names the results
  not made itself, at its end. It says there, too, whether it is streaming and which stage
  intervals it has read; a volume that waits for a setting file is left for its next round.
- **Values in transit**: MATLAB hands each volume to the frame as a function string that it
  evaluates, here and in its jobs, so every number goes through ``sprintf`` (``%0.10f`` for the
  pixel size, z step, angle, offsets, threshold and edge erosion, ``%d`` for the tile offset,
  ``mat2str`` with 15 digits for the coordinates, sizes, boxes and weights, ``%.10d`` for the
  resample factor). ``frame_task_string`` writes that string and ``frame_task`` reads it back
  as MATLAB's parser does (``params.literal``) and binds it to ``stitch_volume``'s parameters,
  so the frame gets MATLAB's values in both modes. Without the cluster and with
  ``local_worker_num`` > 1 (or given: also 1, which MATLAB leaves out) the string ends in
  ``'localWorkerNum',<n>`` (for the wrapper's own number then ``'localWorkerNumTiles',false``,
  the port's: the frame's tile preparation takes its own default); in cluster mode without
  ``master_compute`` in ``'masterCompute',false``.
- **Local mode** (no Slurm, or ``parse_cluster`` False): each volume in turn, here, with
  MATLAB's ``.tmp`` markers (a marker younger than ``unit_wait_time`` minutes per tile is
  another process's volume), up to ``max_trial_num`` tries. The run removes the markers it made
  of volumes that are not done when it ends without an error, when a stitch is refused (an
  error ``petakit5d:stitch:<name>``) or when the user stops it; after another error, such as a
  damaged tile, they stay, as MATLAB's (parity row ST7).
  ``local_worker_num`` None: 1, or
  for datasets with 32 or more tiles per volume to register or 32 G voxels in all, up to 8 local
  workers (one per 3 CPUs of this process) for the frame's tasks; a given number also sets the
  workers of the frame's tile preparation, which otherwise sizes its own
  (``io.convert.local_workers``).
- **Cluster mode**: one single job per volume (``jobs.single``: never waiting, task runners
  from the second volume on, the call's pools ended with it) with ``coordinator_nice``, from
  ``config_file``. A volume of 30 batches or more (unless 2D or MIP with fewer than 50 tiles)
  runs its tile, map and block tasks as jobs it waits for, so its job is sized as a
  coordinator that computes blocks too (``coordinator_resources``: a block worker's 2 CPUs, 1
  for big data; with the config's ``coordinatorCompute`` false one CPU and its MIP's memory,
  whatever ``master_compute``; parity row J1); a smaller one is stitched in its
  job (``cpus_per_task``, 8 bytes per voxel of its tiles). With ``master_compute`` this process
  stitches the last unfinished volume itself if no job of it runs and it fits this process's
  job (``master_task_fits``), and the registered primary of 'primaryFirst' first. More than 10
  tiles go to the frame in ``stitchInfo/<name>_tile_info.mat``. A volume is done when its
  result exists (``batch_file_exist``); a volume's last try is waited for, and between rounds
  the wait returns within a second of the results, tiles or stitch information still to come
  (for a secondary waiting for its primary: of the primary's result).

A volume is named after its first tile's msec and fpga times (the tiles' msec fields may
differ); a missing primary volume in 'primary' mode skips that time point's volumes of every
camera and channel; ``process_fun_path`` has one path per channel pattern (one path: for all),
chosen by the first tile's path (``contains``) of each volume; a resample factor of one or two
values is completed to three (``[r r r]``, ``[xy xy z]``) and a 3 x 2 ``out_bbox`` (``[min max]``
per axis) is its 1 x 6 form; the job log folder goes to the frame unless it is the default.

The MATLAB function's quirks are kept: the axis-order check never raises; the job sizes use
the first tile size seen for every volume; 'primary' secondaries without camera names take the
first stack's stitch information. Where MATLAB's function string would be garbled (a vector
where it formats a scalar), the port raises ``StitchDatasetError``.

Waiting on others: the registration (S04, through the frame: without it a registered primary
with overlapping tiles needs its ``xcorr/<name>.mat``). Tile functions written as MATLAB code
are read in their standard forms only (``stitch.tile_functions``).
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import math
import os
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from petakit5d.params import Param, register
from petakit5d.pipeline.filenames import ZARR_FILE_DIFFERS

if TYPE_CHECKING:
    from petakit5d.jobs.files import Looks

__all__ = [
    "FRAME_FORMAT",
    "StitchDatasetError",
    "caller_names_results",
    "frame_task",
    "frame_task_string",
    "processed_tiles_coming",
    "split_call",
    "stitch_dataset",
    "tile_key",
]

# the jobs' function (XR_stitching_frame_zarr_dev_v1)
FRAME_FUNC = "petakit5d.stitch.volume:stitch_volume"
FRAME_NAME = "XR_stitching_frame_zarr_dev_v1"
ARRAY_ID_MODULUS = 5000
# tiles above which cluster jobs get them in a tile information file
TILE_INFO_MIN = 10
# the pipeline's marker of deskew jobs still making tiles, and its age limit (minutes)
DESKEW_MARKER = "deskew_in_progress.tmp"
DESKEW_MARKER_MINUTES = 10
# (streaming) the minutes a raw tile must be unchanged, the pipeline's default min_modify_time
RAW_TILE_MINUTES = 1
# a round's wait (s) for the results, tiles and stitch information still to come
ROUND_WAIT = 5
# a stitching job is a coordinator from this many batches on
COORDINATOR_BATCHES = 30
# 2D and MIP volumes of fewer tiles are stitched in their job
SMALL_2D_TILES = 50
BIG_DATA_BYTES = 100 * 2**30
# local workers without localWorkerNum: tiles per volume to register, voxels in all
LOCAL_WORKER_TILES = 32
LOCAL_WORKER_VOXELS = 32e9

# XR_matlab_stitching_wrapper's function string of a volume (lines 669-693), MATLAB's quotes
# undone
FRAME_FORMAT = (
    "XR_stitching_frame_zarr_dev_v1(%s,%s,'axisOrder','%s','dataOrder','%s',"
    "'xyPixelSize',%0.10f,'dz',%0.10f,'skewAngle',%0.10f,'reverse',%s,'objectiveScan',%s,"
    "'IOScan',%s,'resultPath','%s','tileInfoFullpath','%s','stitchInfoDir','%s',"
    "'stitchInfoFullpath','%s','processedDirStr','%s','DS',%s,'DSR',%s,'zarrFile',%s,"
    "'largeFile',%s,'poolSize',%s,'batchSize',%s,'blockSize',%s,'shardSize',%s,"
    "'resampleType','%s',"
    "'resampleFactor',[%s],'inputBbox',%s,'tileOutBbox',%s,'tileOffset',%d,'blendMethod','%s',"
    "'overlapType','%s','xcorrShift',%s,'xyMaxOffset',%s,'zMaxOffset',%0.10f,"
    "'xcorrDownsample',%s,"
    "'xcorrThresh',%0.10f,'shiftMethod','%s','axisWeight',[%s],'groupFile','%s',"
    "'isPrimaryCh',%s,"
    "'usePrimaryCoords',%s,'outBbox',[%s],'save16bit',%s,"
    "'tileIdx',%s,'flippedTile',[%s],'processFunPath',%s,'stitchMIP',%s,'bigStitchData',%s,"
    "'edgeArtifacts',%0.10f,'distBboxes',%s,'saveMIP',%s,'parseCluster',%s,'uuid','%s',"
    "'mccMode',%s,'configFile','%s')"
)
# the values of the conversions, in order (s: text, l: string() of a logical, n: a number)
FRAME_FIELDS = (
    ("tile_fullpaths", "s"),
    ("xyz", "s"),
    ("axis_order", "s"),
    ("data_order", "s"),
    ("xy_pixel_size", "n"),
    ("dz", "n"),
    ("skew_angle", "n"),
    ("reverse", "l"),
    ("objective_scan", "l"),
    ("io_scan", "l"),
    ("result_path", "s"),
    ("tile_info_fullpath", "s"),
    ("stitch_info_dir", "s"),
    ("stitch_info_fullpath", "s"),
    ("processed_dir_str", "s"),
    ("ds", "l"),
    ("dsr", "l"),
    ("zarr_file", "l"),
    ("large_file", "l"),
    ("pool_size", "s"),
    ("batch_size", "s"),
    ("block_size", "s"),
    ("shard_size", "s"),
    ("resample_type", "s"),
    ("resample_factor", "s"),
    ("input_bbox", "s"),
    ("tile_out_bbox", "s"),
    ("tile_offset", "n"),
    ("blend_method", "s"),
    ("overlap_type", "s"),
    ("xcorr_shift", "l"),
    ("xy_max_offset", "s"),
    ("z_max_offset", "n"),
    ("xcorr_downsample", "s"),
    ("xcorr_thresh", "n"),
    ("shift_method", "s"),
    ("axis_weight", "s"),
    ("group_file", "s"),
    ("is_primary_ch", "l"),
    ("use_primary_coords", "l"),
    ("out_bbox", "s"),
    ("save_16bit", "l"),
    ("tile_idx", "s"),
    ("flipped_tile", "s"),
    ("process_fun_path", "s"),
    ("stitch_mip", "s"),
    ("big_stitch_data", "l"),
    ("edge_artifacts", "n"),
    ("dist_bboxes", "s"),
    ("save_mip", "l"),
    ("parse_cluster", "l"),
    ("uuid", "s"),
    ("mcc_mode", "l"),
    ("config_file", "s"),
)
# the volume names (the result, its .tmp marker and the stitch information files)
_NAME_CAM = "%s/%sScan_Iter_%s_Cam%s_ch%d_CAM1_stack%04d_%dnm_%07dmsec_%010dmsecAbs%s"
_NAME_NOCAM = "%s/%sScan_Iter_%s_ch%d_CAM1_stack%04d_%dnm_%07dmsec_%010dmsecAbs%s"
_CONVERSION = re.compile(r"%(?:%|[-+ 0#]*\d*(?:\.\d+)?[dfsgeiuxXoc])")


class StitchDatasetError(ValueError):
    """An error where MATLAB raises one, with its identifier ('' where MATLAB's has none)."""

    def __init__(self, message: str, identifier: str = "") -> None:
        super().__init__(message)
        self.identifier = identifier


def _print(msg: str = "") -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------------------------
# the function string of a volume and its values
# ---------------------------------------------------------------------------------------------


def _pieces(fmt: str) -> list[str]:
    """the format cut after each conversion's literal text: one conversion per piece"""
    out, start = [], 0
    convs = [m for m in _CONVERSION.finditer(fmt) if m.group(0) != "%%"]
    for k, m in enumerate(convs):
        end = convs[k + 1].start() if k + 1 < len(convs) else len(fmt)
        out.append(fmt[start:end])
        start = end
        del m
    return out


_FRAME_PIECES = _pieces(FRAME_FORMAT)


def _empty(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return v == ""
    return np.size(np.asarray(v, dtype=object)) == 0


def _matlab_string(v: Any) -> str:
    """``string(x)`` of a logical (or of [], which prints nothing)"""
    if _empty(v):
        return ""
    a = np.asarray(v)
    if a.size != 1:
        raise StitchDatasetError(
            f"A logical value {v!r} with several elements garbles MATLAB's function string"
        )
    return "true" if bool(a.reshape(-1)[0]) else "false"


def _scalar_number(name: str, v: Any) -> float | int | bool:
    a = np.asarray(v)
    if a.size != 1 or a.dtype.kind not in "biuf":
        raise StitchDatasetError(
            f"{name}: {v!r} is not one number; in MATLAB's function string it would shift the "
            "values after it (MATLAB's volumes would get other parameters)"
        )
    x = a.reshape(-1)[0]
    return bool(x) if a.dtype.kind == "b" else x.item()


def xy_max_offset_text(v: Any, fmt: str) -> str:
    """MATLAB's text of ``xyMaxOffset`` in a function string: ``fmt`` of the number, or
    ``[fmt,fmt]`` of two values ([x, y]; two garbled the string until 0fe22a5)"""
    from petakit5d.core.text import sprintf

    a = [x.item() for x in np.asarray(v).ravel()]
    if len(a) == 2:
        return sprintf(f"[{fmt},{fmt}]", *a)
    return sprintf(fmt, *a)


def frame_task_string(values: dict[str, Any]) -> str:
    """XR_matlab_stitching_wrapper's function string of a volume, ``sprintf`` of
    ``FRAME_FORMAT``: ``values`` has the keys of ``FRAME_FIELDS`` (texts already in MATLAB's
    form: the tiles' cell text, ``mat2str`` of the matrices and sizes, ``num2str`` of the resample
    factor, the out box and the flips). Each conversion is formatted with its own value, as
    MATLAB does for scalars (an empty value prints nothing and keeps its place)."""
    from petakit5d.core.text import sprintf

    parts = []
    for piece, (key, kind) in zip(_FRAME_PIECES, FRAME_FIELDS, strict=True):
        v = values[key]
        if kind == "l":
            arg: Any = _matlab_string(v)
        elif kind == "s":
            arg = os.fspath(v) if isinstance(v, os.PathLike) else str(v)
        else:
            arg = _scalar_number(key, v)
        parts.append(sprintf(piece, arg))
    return "".join(parts)


def split_call(func_str: str) -> tuple[str, list[Any]]:
    """The function name and the arguments (MATLAB model values) of a function string, read as
    MATLAB's parser reads it (``eval``)."""
    from petakit5d.params import literal
    from petakit5d.params.values import MArray

    m = re.match(r"\s*([A-Za-z]\w*)\((.*)\)\s*$", func_str, re.S)
    if m is None:
        raise StitchDatasetError(f"Not a function call: {func_str}")
    args = literal.parse("{" + m.group(2) + "}")
    # (char rows as text: parameter names, paths)
    out = [
        a.text()
        if isinstance(a, MArray) and a.mclass == "char" and len(a.shape) == 2 and a.shape[0] <= 1
        else a
        for a in args
    ]
    return m.group(1), out


def frame_task(func_str: str) -> Any:
    """The job task of a function string of XR_stitching_frame_zarr_dev_v1: ``stitch_volume``
    with the values MATLAB's evaluation of the string gives (names, case and conversions
    through the registry)."""
    from petakit5d.jobs.tasks import Task
    from petakit5d.params.registry import REGISTRY

    name, args = split_call(func_str)
    spec = REGISTRY.find(name)
    kwargs = spec.bind_matlab(args)
    hook = spec.matlab_in
    if hook is not None:
        kwargs = hook(kwargs)
    return Task(FRAME_FUNC, kwargs=kwargs)


def _mat2str_commas(v: Any) -> str:
    """``strrep(mat2str(v), ' ', ',')`` of a MATLAB value (None is [])"""
    from petakit5d.core.text import mat2str

    if v is None:
        return "[]"
    a = np.asarray(v)
    if a.dtype.kind not in "biuf":
        raise StitchDatasetError(f"{v!r} is not numeric or logical")
    if a.dtype.kind == "f" and a.dtype != np.float64:
        a = a.astype(np.float64)
    return mat2str(a).replace(" ", ",")


def _num2str_commas(v: Any, fmt: str) -> str:
    """``strrep(num2str(v, fmt), ' ', '')`` of a MATLAB row (None is [], which prints '')"""
    from petakit5d.core.text import num2str

    if v is None:
        return ""
    a = np.asarray(v)
    if a.size == 0:
        return ""
    if a.ndim > 1 and a.shape[0] > 1:
        raise StitchDatasetError(
            f"{v!r}: num2str of a matrix gives several rows, which garble MATLAB's function string"
        )
    return num2str(a.reshape(1, -1), fmt).replace(" ", "")


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _as_list(x: Any) -> list[Any]:
    if x is None:
        return []
    if isinstance(x, (str, os.PathLike)):
        return [os.fspath(x)]
    return [os.fspath(e) if isinstance(e, os.PathLike) else e for e in x]


def _mtrue(v: Any) -> bool:
    """MATLAB's ``if v``: not empty and all nonzero"""
    a = np.asarray(v)
    return bool(a.size > 0 and np.all(a))


def _unique(a: np.ndarray) -> np.ndarray:
    """MATLAB's unique of a double column (sorted; NaNs kept, each one)"""
    a = np.asarray(a, dtype=np.float64).ravel()
    fin = np.unique(a[~np.isnan(a)])
    return np.concatenate([fin, a[np.isnan(a)]])


def _mkdir_shared(path: str) -> None:
    from petakit5d.core.paths import mkdir_recursive
    from petakit5d.io.tiff import group_writable

    if not os.path.isdir(path):
        mkdir_recursive(path)
        group_writable(path)


def _save_parameters(root: str, pr: dict[str, Any]) -> None:
    """parameters.mat and .json of the call (MATLAB's ``pr``; ``processFunPath``, a path per
    channel pattern, as the column cell MATLAB takes)"""
    from petakit5d.core.textfiles import write_json_file
    from petakit5d.io import write_mat
    from petakit5d.io.convert import fun_cell
    from petakit5d.io.tiff import group_writable

    write_mat(
        root + "/parameters.mat", {"pr": {**pr, "processFunPath": fun_cell(pr["processFunPath"])}}
    )
    write_json_file(pr, root + "/parameters.json")
    group_writable(root + "/parameters.mat")
    group_writable(root + "/parameters.json")


def _touch(path: str) -> None:
    """``fclose(fopen(path, 'w'))``"""
    try:
        with open(path, "w"):
            pass
    except (OSError, ValueError):
        # (fopen gives -1, which fclose refuses)
        raise StitchDatasetError(
            "Invalid file identifier. Use fopen to generate a valid file identifier.",
            "MATLAB:FileIO:InvalidFid",
        ) from None


def _make_marker(path: str) -> bool:
    """``_touch`` of a marker that was not there; whether this call made it (not another process
    in the meantime)"""
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
    except OSError:
        # (there now; or it can't be made, MATLAB's error)
        _touch(path)
        return False
    return True


def _delete(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _exist_file(path: str) -> bool:
    """``exist(path, 'file')`` (a file or folder)"""
    from petakit5d.jobs.files import exist

    return exist(path)


def _batch_exist(paths: Sequence[str]) -> list[bool]:
    from petakit5d.jobs import files

    return files.batch_file_exist(list(paths))


def _file_identity(path: str) -> int | None:
    """a file's modification time (ns; None if it cannot be read). The primary writes its
    stitch information file anew and renames it, so this run's file has another time than an
    earlier one. The inode is left out: some file systems give a file a new inode number when
    their cache drops it, which would make the earlier file look new (blending with it, the race);
    an equal time only makes a secondary wait for the primary's result"""
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _marker_time(path: str) -> int | None:
    """a marker's ``_file_identity`` as the file server has it (``jobs.files.marker_time``)"""
    from petakit5d.jobs import files

    try:
        return files.marker_time(path)
    except OSError:
        return None


def _marker_age(path: str, limit: float) -> float:
    from petakit5d.jobs import files

    return files.marker_age_minutes(path, limit)


def _wait(groups: list[list[str]], wait_time: float) -> None:
    from petakit5d.jobs import files

    files.wait_for_files(groups, wait_time)


class _Caller:
    """the local pipeline, as the ``stitch_dataset`` in its process sees it: its ``looks`` (None: it
    isn't streaming) and the stage intervals it has read, by ``tile_key``; ``waiting`` gets the
    tiles (``tile_key``) of the volumes left for its next round"""

    def __init__(self, looks: Looks | None, known: Mapping[str, float]) -> None:
        self.looks = looks
        self.known = {tile_key(f): x for f, x in known.items()}
        self.waiting: set[str] = set()


_caller_names: contextvars.ContextVar[_Caller | None] = contextvars.ContextVar(
    "petakit5d_stitch_caller_names", default=None
)


def tile_key(path: str) -> str:
    """a tile's path as the pipeline and its stitching both have it: without the extension (a tiff
    can be a zarr tile in the image list's rows) and doubled slashes"""
    from petakit5d.core.paths import fileparts, slash_path

    folder, stem, _ = fileparts(slash_path(path))
    return re.sub("/+", "/", f"{folder}/{stem}")


@contextlib.contextmanager
def caller_names_results(
    looks: Looks | None = None, known: Mapping[str, float] | None = None
) -> Iterator[_Caller]:
    """within it ``stitch_dataset`` doesn't name the results it didn't make: the caller (the local
    pipeline, whose calls come while other volumes' tiles are still to come) names them.

    known: the stage intervals that the caller has read, by raw file: they hold where a setting
    file can't be read (parity row PL8).
    looks: a streaming caller's. A volume with another tile whose setting file is still being
    written is then left for a later call: ``stitch_dataset`` returns, and ``waiting`` of the object
    that this gives has the tiles (``tile_key``) of the volumes left. Without ``looks`` such a file
    is an error at once."""
    caller = _Caller(looks, known or {})
    token = _caller_names.set(caller)
    try:
        yield caller
    finally:
        _caller_names.reset(token)


def processed_tiles_coming(tile_fullpaths: Sequence[str]) -> bool:
    """Whether jobs still make these processed tiles: the pipeline (XR_microscopeAutomatic
    Processing) keeps the marker ``deskew_in_progress.tmp`` in their folder, written again each
    minute, while deskew jobs of the dataset are pending or running. A marker 10 minutes old is
    left from a pipeline that ended."""
    from petakit5d.core.paths import fileparts

    folders = sorted({fileparts(p)[0] for p in tile_fullpaths})
    for folder in folders:
        marker = f"{folder}/{DESKEW_MARKER}"
        # (batch_file_exist sees a marker another node just made)
        if _batch_exist([marker])[0]:
            try:
                age = _marker_age(marker, DESKEW_MARKER_MINUTES)
            except OSError:
                continue
            if age < DESKEW_MARKER_MINUTES:
                return True
    return False


def _get_image_size(path: str) -> tuple[int, ...]:
    from petakit5d.io import get_image_size

    return tuple(int(v) for v in get_image_size(path))


def _sprintf(fmt: str, *args: Any) -> str:
    from petakit5d.core.text import sprintf

    return sprintf(fmt, *args)


# ---------------------------------------------------------------------------------------------
# the wrapper
# ---------------------------------------------------------------------------------------------


@register(
    "XR_matlab_stitching_wrapper",
    Param(
        "dataPaths",
        "@(x) ischar(x) || iscell(x)",
        "Folder(s) of the tiles (one per group with multiLoc).",
    ),
    Param(
        "imageListFullpaths",
        "@(x) ischar(x) || iscell(x)",
        "Image list(s), in the order of the folders.",
    ),
    Param("resultDirName", "@ischar", "Result folder under the (first) data folder."),
    Param(
        "streaming",
        "@islogical",
        "Wait for tiles that don't exist yet (real-time processing); raw tiles are taken when they "
        "have not changed for a minute.",
    ),
    Param("channelPatterns", "@iscell", "Channel identifiers of the tiles to stitch."),
    Param("multiLoc", "@islogical", "Tiles in several folders, a group per folder."),
    Param(
        "processedDirStr",
        "@ischar",
        "Folder of processed tiles under the data folder (e.g. 'DSR').",
    ),
    Param(
        "stitchInfoFullpath", "@ischar", "A stitch information file to stitch every volume with."
    ),
    Param("DS", "@islogical", "Tiles deskewed."),
    Param("DSR", "@islogical", "Tiles deskewed and rotated (stage coordinates)."),
    Param("xyPixelSize", "@isnumeric", "Pixel size (um)."),
    Param("dz", "@isnumeric", "Scan step (um)."),
    Param("skewAngle", "@isnumeric", "Skew angle (degrees)."),
    Param("reverse", "@islogical", "Reverse the z axis."),
    Param(
        "parseSettingFile",
        "@islogical",
        "Flip tiles whose setting files have a negative stage interval.",
    ),
    Param(
        "flipZstack",
        "@islogical",
        "(with parseSettingFile) Flip the tiles without a setting file whose direction those of "
        "the other tiles of the time point and channel don't tell.",
        python_only=True,
    ),
    Param(
        "axisOrder",
        "@ischar",
        "Axis order of the stage coordinates ('x,y,z', '-x,y,z', ...).",
        convert="same",
    ),
    Param("dataOrder", "@ischar", "Axes of the tile arrays ('z,y,x').", convert="data_order"),
    Param("objectiveScan", "@islogical", "Objective scan (DS space)."),
    Param("IOScan", "@islogical", "Inverted objective scan (stage coordinates, DSR space)."),
    Param(
        "zarrFile",
        "@islogical",
        "Tiles are zarr ([]: the format that is there).",
        matlab_default="false",
        differs=ZARR_FILE_DIFFERS,
    ),
    Param("largeFile", "@islogical", "Large tiles (registration and maps on MIP slabs)."),
    Param(
        "poolSize",
        "@isnumeric",
        "Pooling of the MIP slabs (z, y, x) for large files.",
        convert="size_yxz",
    ),
    Param(
        "batchSize", "@isnumeric", "Batch size (z, y, x) of the blending tasks.", convert="size_yxz"
    ),
    Param("blockSize", "@isnumeric", "Chunk size (z, y, x) of the results.", convert="size_yxz"),
    Param(
        "shardSize",
        "@isnumeric",
        "Shard size (z, y, x) of the results (Zarr v3).",
        convert="size_yxz",
    ),
    Param("resampleType", "@ischar", "'given', 'isotropic' or 'xy_isotropic'.", convert="same"),
    Param(
        "resampleFactor",
        "@isnumeric",
        "Resampling (z, y, x) in the tiles' axis order (None: none).",
        convert="resample_yxz",
    ),
    Param(
        "inputBbox", "@isnumeric", "Box (z0, y0, x0, z1, y1, x1) of each tile read.", convert="bbox"
    ),
    Param(
        "tileOutBbox", "@isnumeric", "Box of each tile kept after its processing.", convert="bbox"
    ),
    Param(
        "tileOffset", "@isnumeric", "Counts added to the tiles in their processing.", convert="same"
    ),
    Param("blendMethod", "@ischar", "'none', 'feather', 'mean', 'median', 'max' or 'separate'."),
    Param("overlapType", "@ischar", "'' (by the blend method), 'none', 'half' or 'full'."),
    Param("xcorrShift", "@islogical", "Register the tiles."),
    Param(
        "xyMaxOffset",
        "@(x) isvector(x) && numel(x) <= 2",
        "Largest shift in x and y (voxels): one value, or (y, x).",
        convert="per_axis_xyz",
    ),
    Param("zMaxOffset", "@isnumeric", "Largest shift in z (voxels)."),
    Param(
        "xcorrDownsample",
        "@isnumeric",
        "Downsampling (z, y, x) of the registration.",
        convert="size_yxz",
    ),
    Param("xcorrThresh", "@isnumeric", "Pairs below this correlation are not used."),
    Param(
        "outBbox",
        "@(x) isnumeric(x) && (isempty(x) || all(size(x) == [3, 2]) || numel(x) == 6)",
        "Box of the stitched volume kept (None ends: to the end).",
        convert="bbox",
    ),
    Param(
        "xcorrMode",
        "@(x) ismember(x, {'primary', 'primaryFirst', 'all'})",
        "'primaryFirst', 'primary' or 'all' (see the module).",
    ),
    Param("shiftMethod", "@ischar", "'grid', 'local', 'global' or 'group'."),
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
    Param(
        "primaryCh",
        "@(x) isempty(x) || ischar(x)",
        "The primary channel ('Cam<c>_ch<n>' or 'ch<n>'; '': the first found).",
    ),
    Param(
        "usePrimaryCoords",
        "@islogical",
        "Secondaries take the primary's stage coordinates.",
        convert="same",
    ),
    Param("save16bit", "@islogical", "Save the results as uint16.", convert="same"),
    Param("edgeArtifacts", "@isnumeric", "Edge erosion of the tiles (voxels; 0: none)."),
    Param("distBboxes", "@isnumeric", "Boxes of the feather distance maps.", convert="bboxes"),
    Param("saveMIP", "@islogical", "Save the z MIPs of the results."),
    Param(
        "mipAxis",
        "@isnumeric",
        "Axes (z, y, x) of the results' MIPs with saveMIP (nonzero); y and x made during blending.",
        convert="flags_yxz",
        python_only=True,
    ),
    Param(
        "stitchMIP",
        "@(x) isempty(x)  || (islogical(x) && (numel(x) == 1 || numel(x) == 3))",
        "Stitch the tiles' MIPs (flags z, y, x; one value: z).",
        convert="flags_yxz",
    ),
    Param(
        "onlineStitch",
        "@(x) islogical(x)",
        "Stitch the tiles there are (with streaming, per z layer).",
    ),
    Param(
        "processFunPath",
        "@(x) isempty(x) || ischar(x) || iscell(x)",
        "Function files (.mat or .txt) for the tiles, one per channel pattern.",
    ),
    Param("parseCluster", "@islogical", "Stitch the volumes in Slurm jobs."),
    Param("masterCompute", "@islogical", "This process stitches volumes too."),
    Param("jobLogDir", "@ischar", "Folder of the job logs."),
    Param("cpusPerTask", "@isnumeric", "CPUs of a volume's job (a volume stitched in its job)."),
    Param("uuid", "@ischar", "Id of the temporary names (empty: a new one)."),
    Param("maxTrialNum", "@isnumeric", "Tries per volume."),
    Param(
        "unitWaitTime", "@isnumeric", "Minutes per tile a local .tmp marker counts as another's."
    ),
    Param("mccMode", "@islogical", "MATLAB's compiled mode (MATLAB-only; passed on, ignored)."),
    Param("configFile", "@ischar", "Cluster configuration file."),
    Param(
        "localWorkerNum",
        "@isnumeric",
        "Local workers of the frame's tasks and its tile preparation without the cluster "
        "(None: by the dataset's size for the tasks, the preparation's own default for the "
        "tiles).",
    ),
    Param(
        "saveProcessedTiles",
        "@(x) isempty(x) || islogical(x)",
        "Zarr tiles that need processing: true writes a processed copy of each (MATLAB's "
        "zarr_processed), false processes them as they are read, empty chooses the second where "
        "it can and is as fast; the same result.",
        python_only=True,
    ),
    task="S09",
)
def stitch_dataset(
    data_paths,
    image_list_fullpaths,
    *,
    result_dir_name="matlab_stitch",
    streaming=False,
    channel_patterns=("CamA_ch0", "CamA_ch1", "CamB_ch0"),
    multi_loc=False,
    processed_dir_str="",
    stitch_info_fullpath="",
    ds=False,
    dsr=False,
    xy_pixel_size=0.108,
    dz=0.5,
    skew_angle=32.45,
    reverse=False,
    parse_setting_file=False,
    flip_zstack=False,
    axis_order="x,y,z",
    data_order="z,y,x",
    objective_scan=False,
    io_scan=False,
    zarr_file=None,
    large_file=False,
    pool_size=None,
    batch_size=(512, 512, 512),
    block_size=(256, 256, 256),
    shard_size=None,
    resample_type="xy_isotropic",
    resample_factor=None,
    input_bbox=None,
    tile_out_bbox=None,
    tile_offset=0,
    blend_method="feather",
    overlap_type="",
    xcorr_shift=True,
    xy_max_offset=300,
    z_max_offset=50,
    xcorr_downsample=(1, 2, 2),
    xcorr_thresh=0.25,
    out_bbox=None,
    xcorr_mode="primaryFirst",
    shift_method="grid",
    axis_weight=(10, 1, 0.1),
    group_file="",
    pair_check="warn",
    primary_ch="",
    use_primary_coords=False,
    save_16bit=True,
    edge_artifacts=0,
    dist_bboxes=None,
    save_mip=True,
    mip_axis=(1, 0, 0),
    stitch_mip=None,
    online_stitch=False,
    process_fun_path="",
    parse_cluster=True,
    master_compute=True,
    job_log_dir="../job_logs",
    cpus_per_task=8,
    uuid="",
    max_trial_num=3,
    unit_wait_time=0.1,
    mcc_mode=False,
    config_file="",
    local_worker_num=None,
    save_processed_tiles=None,
) -> None:
    """Stitch every volume of the image list(s) (XR_matlab_stitching_wrapper): see the module.
    Sizes and per-axis values in (z, y, x), boxes 0-based and end-exclusive."""
    values = dict(locals())
    from petakit5d.core.ids import get_uuid
    from petakit5d.params import matlab_results
    from petakit5d.params.values import to_plain
    from petakit5d.stitch.pair_check import check_mode
    from petakit5d.stitch.volume import _mip_axis_flags

    check_mode(pair_check)
    mip_axis = _mip_axis_flags(mip_axis)
    zarr_file = _tiles_are_zarr(
        [str(p) for p in _as_list(data_paths)][: None if multi_loc else 1],
        [str(p) for p in _as_list(image_list_fullpaths)][: None if multi_loc else 1],
        [str(c) for c in _as_list(channel_patterns)],
        zarr_file,
        str(processed_dir_str or ""),
        bool(streaming),
    )
    values["zarr_file"] = zarr_file
    pr = {k: to_plain(v) for k, v in matlab_results(stitch_dataset, values).items()}

    # the root folder
    if multi_loc:
        paths = [str(p) for p in _as_list(data_paths)]
        lists = [str(p) for p in _as_list(image_list_fullpaths)]
        stitching_rt = f"{paths[0]}/{result_dir_name}"
        data_path_1: Any = paths
    else:
        paths = _as_list(data_paths)
        lists = _as_list(image_list_fullpaths)
        data_path_1 = str(paths[0]) if paths else ""
        lists = [str(lists[0])] if lists else [""]
        stitching_rt = f"{data_path_1}/{result_dir_name}"
    _mkdir_shared(stitching_rt)
    _save_parameters(stitching_rt, pr)
    # the frame takes 3 resampling factors (y, x, z): 1 value for all axes, 2 for xy and z
    if not _empty(pr["resampleFactor"]):
        rf = [float(v) for v in np.asarray(pr["resampleFactor"], dtype=np.float64).ravel()]
        if len(rf) == 1:
            rf = rf * 3
        elif len(rf) == 2:
            rf = [rf[0], rf[0], rf[1]]
        pr["resampleFactor"] = rf
        if len(rf) == 3:
            resample_factor = (rf[2], rf[0], rf[1])
    # (a 3 x 2 outBbox, [min max] per axis, as its 1 x 6 form)
    if not _empty(pr["outBbox"]):
        pr["outBbox"] = [float(v) for v in np.asarray(pr["outBbox"], np.float64).ravel(order="F")]

    # the axis order (MATLAB's check never raises: `~regexpi(...)` is false for a match and
    # for no match)
    axis_order = str(axis_order).replace(" ", "")

    stitch_info_dir = "stitchInfo"
    stitch_info_path = f"{stitching_rt}/{stitch_info_dir}"
    _warn_of_other_voxels(
        stitch_info_path,
        (xy_pixel_size, dz, skew_angle),
        resample_type=resample_type,
        resample_factor=resample_factor,
        objective_scan=objective_scan,
        io_scan=io_scan,
        dsr=dsr,
        data_order=data_order,
    )
    _mkdir_shared(stitch_info_path)
    _mkdir_shared(f"{stitching_rt}/tmp")

    job_log_fname = job_error_fname = ""
    if parse_cluster:
        from petakit5d.jobs.slurm import check_slurm_cluster

        check = check_slurm_cluster(paths[0] if multi_loc else data_path_1, job_log_dir)
        parse_cluster = bool(check.parse_cluster)
        job_log_fname, job_error_fname = check.job_log_fname, check.job_log_error_fname
    if parse_cluster and not config_file:
        from petakit5d.jobs.config import default_config_file

        config_file = default_config_file()

    if not uuid:
        uuid = get_uuid()
    mip_flags = _mtrue_any(stitch_mip)
    if mip_flags:
        cpus_per_task = 1

    use_processed = bool(processed_dir_str)
    from petakit5d.stitch import imagelist as IL

    kw = {
        "streaming": bool(streaming),
        "online_stitch": bool(online_stitch),
        "stitch_info_fullpath": str(stitch_info_fullpath),
        "stitch_info_path": stitch_info_path,
        "zarr_file": zarr_file,
        "channel_patterns": [str(c) for c in _as_list(channel_patterns)],
        "use_processed_data": use_processed,
        "processed_dir_str": str(processed_dir_str),
        "xcorr_mode": str(xcorr_mode),
        "primary_ch": "" if primary_ch is None else str(primary_ch),
    }
    if multi_loc:
        info = IL.parse_multi_loc_image_list(paths, lists, **kw)
    else:
        info = IL.parse_image_list(data_path_1, lists[0], **kw)

    channels = [str(c) for c in _as_list(channel_patterns)]
    if isinstance(process_fun_path, str) or process_fun_path is None:
        fun_rows = [process_fun_path or ""] * len(channels)
    else:
        # one path per channel pattern (as the rows are chosen by channel), or one for all
        fun_rows = ["" if _empty(p) else str(p) for p in process_fun_path]
        if len(fun_rows) == 1 and len(channels) > 1:
            fun_rows = fun_rows * len(channels)

    s = {
        "multi_loc": bool(multi_loc),
        "paths": paths if multi_loc else [data_path_1],
        "stitching_rt": stitching_rt,
        "stitch_info_path": stitch_info_path,
        "stitch_info_dir": stitch_info_dir,
        "info": info,
        "use_processed": use_processed,
        "processed_dir_str": str(processed_dir_str),
        "streaming": bool(streaming),
        "online_stitch": bool(online_stitch),
        "parse_setting_file": bool(parse_setting_file),
        "flip_zstack": bool(flip_zstack),
        "channels": channels,
        "fun_rows": fun_rows,
        "parse_cluster": parse_cluster,
        "master_compute": bool(master_compute),
        "job_log_dir": job_log_dir,
        "job_log_fname": job_log_fname,
        "job_error_fname": job_error_fname,
        "cpus_per_task": cpus_per_task,
        "config_file": config_file,
        "mcc_mode": mcc_mode,
        "uuid": uuid,
        "unit_wait_time": float(unit_wait_time),
        "save_16bit": bool(save_16bit),
        "large_file": bool(large_file),
        "xcorr_shift": bool(xcorr_shift),
        "stitch_mip": mip_flags,
        "mip_axis": mip_axis,
        "pair_check": pair_check,
        "save_processed_tiles": None if _empty(save_processed_tiles) else save_processed_tiles,
        "pr": pr,
        "axis_order": axis_order,
        # (the size estimate's Python values)
        "estimate": {
            "axis_order": axis_order,
            "data_order": data_order,
            "xy_pixel_size": xy_pixel_size,
            "dz": dz,
            "skew_angle": skew_angle,
            "objective_scan": objective_scan,
            "io_scan": io_scan,
            "ds": ds,
            "dsr": dsr,
            "resample_type": resample_type,
            "resample_factor": resample_factor,
            "input_bbox": input_bbox,
            "tile_out_bbox": tile_out_bbox,
            "xcorr_shift": xcorr_shift,
            "xy_max_offset": xy_max_offset,
            "z_max_offset": z_max_offset,
            "out_bbox": out_bbox,
            "stitch_mip": stitch_mip,
            "batch_size": batch_size,
            "block_size": block_size,
        },
    }
    s["local_worker_num"] = _local_worker_num(local_worker_num, s)
    # (a given number goes to the frames, also 1: their tile preparation then runs one at a time)
    s["local_worker_num_given"] = not _empty(local_worker_num)
    loop = _Loop(s, max_trial_num=float(max_trial_num))
    loop.run()


def _warn_of_other_voxels(folder: str, values: tuple, **kw: Any) -> None:
    """Warn when the volumes that a run finds were stitched with another voxel size, as those of
    MATLAB's pipeline are (parity row PL4): they are kept, and with 'primaryFirst' the new volumes
    take the places of the tiles from the first one's stitch information"""
    import warnings

    from petakit5d.core.paths import matlab_dir
    from petakit5d.stitch.geometry import stitch_pixel_sizes
    from petakit5d.stitch.volume import read_stitch_info

    # (beside them are the files of the stitch blocks)
    names = [e.name for e in matlab_dir(f"{folder}/*.mat") if "_block_info_" not in e.name]
    for name in names[:1]:
        try:
            info = read_stitch_info(f"{folder}/{name}", ["xp", "yp", "zp"])
            was = [info[k] for k in ("xp", "yp", "zp")]
            now = stitch_pixel_sizes(*values, **kw).pixel_sizes
        except Exception:
            return  # (a file that can't be read, or values that the stitching refuses)
        if not np.allclose(was, now, rtol=1e-6, atol=0):
            sizes = " and ".join(" x ".join(f"{v:.5g}" for v in x) for x in (was, now))
            w = UserWarning(
                f"Volumes in {os.path.dirname(folder)} were stitched with another voxel size than "
                f"this call's (x, y, z: {sizes} um). They are kept, and new volumes can take their "
                "tiles' places from them: stitch all of them again, in a new or emptied folder."
            )
            w.identifier = "petakit5d:stitch:otherVoxelSize"
            warnings.warn(w, stacklevel=3)


def _tile_indices(tab: Any) -> np.ndarray:
    """the tile indices of rows of the image list (tiles x (x, y, z, did))"""
    return np.column_stack([np.asarray(tab[k], dtype=np.float64) for k in ("x", "y", "z", "did")])


def _warn_of_other_tiles(volume: str, tab: Any, primary: Any) -> None:
    """Warn when a volume that takes its tiles' shifts and places from a primary has other tiles
    than it: the frame takes them in the list's order (parity row ST10). Volumes that number their
    tiles apart (no index in common), or give one index to several tiles, are not compared."""
    import warnings

    from petakit5d.core.callers import caller_level

    def indices(t: Any) -> list[tuple]:
        # (the folders by their order: the channels can each be in one of their own)
        v = _tile_indices(t)
        v[:, 3] = np.unique(v[:, 3], return_inverse=True)[1]
        return list(map(tuple, v.tolist()))

    a, b = indices(tab), indices(primary)
    if a == b or len(a) != len(b):  # (another number of tiles is refused)
        return
    if len(set(a)) < len(a) or len(set(b)) < len(b) or set(a).isdisjoint(b):
        return
    k = next(i for i, (p, q) in enumerate(zip(a, b, strict=True)) if p != q)
    here, there = (t["Filename"][k] for t in (tab, primary))
    w = UserWarning(
        f"{volume}: its tiles are not those of the primary volume whose shifts and tile places it "
        f"takes, or are in another order: tile {k + 1} of {len(a)} is {here} here and {there} in "
        "the primary. The tiles are matched by their order, so tiles can get another tile's shift "
        "or place, and the volume can be stitched wrongly. Give both volumes the same tiles, "
        "numbered alike, or register each volume by itself (xcorr_mode='all'), and stitch again "
        "in another result folder: existing results are kept."
    )
    w.identifier = "petakit5d:stitch:otherTiles"
    warnings.warn(w, stacklevel=caller_level())


def _tiles_are_zarr(
    paths: list[str],
    lists: list[str],
    channels: list[str],
    zarr_file: Any,
    processed_dir_str: str,
    streaming: bool,
) -> bool:
    """whether the tiles are zarr (``pipeline.filenames.input_is_zarr``; parity row PL5): the
    processed ones where they are used and there, else the raw ones"""
    from petakit5d.pipeline.filenames import _formats_there, input_is_zarr

    given = None if _empty(zarr_file) else bool(zarr_file)
    if streaming and given is not None:
        return given
    for fn in lists:
        try:
            with open(fn, encoding="utf-8", errors="replace") as fh:
                if "mappedFilename" in fh.readline():
                    channels = [""]  # (the patterns are for the mapped names)
        except OSError:
            pass
    if processed_dir_str:
        folders = [f"{p}/{processed_dir_str}" for p in paths]
        if given is None:
            one = input_is_zarr(folders, channels, needed=False, left_out=False)
            if one is not None:
                return one
        else:
            there = [_formats_there(f, channels)[0] for f in folders]
            ext, other = (".zarr", ".tif") if given else (".tif", ".zarr")
            if any(x[ext] for x in there):
                return given
            # (tiles that jobs or the pipeline still make may be of the format given)
            if (
                any(x[other] for x in there)
                and not _caller_names.get()
                and not processed_tiles_coming([f"{f}/x" for f in folders])
            ):
                input_is_zarr(folders, channels, given)  # (raises)
            input_is_zarr(paths, channels, left_out=False, said=False)  # (raises without any)
            return given
    one = input_is_zarr(paths, channels, given, needed=not streaming, left_out=False)
    return bool(one)


def _other_format(paths: Sequence[str]) -> list[str]:
    """the names of files in the other of the two formats"""
    from petakit5d.core.paths import fileparts

    out = []
    for p in paths:
        folder, stem, ext = fileparts(p)
        out.append(f"{folder}/{stem}{'.tif' if ext == '.zarr' else '.zarr'}")
    return out


def _mtrue_any(v: Any) -> bool:
    """``any(stitchMIP)``"""
    if v is None:
        return False
    return bool(np.any(np.asarray(v, dtype=bool)))


def _local_worker_num(local_worker_num: Any, s: dict[str, Any]) -> float:
    """the frame's local workers: the given number, or 1, or for large datasets without the
    cluster up to 8, one per 3 CPUs of this process (MATLAB's: of maxNumCompThreads)"""
    if not _empty(local_worker_num):
        v = float(np.asarray(local_worker_num, dtype=np.float64).ravel()[0])
        return int(v) if v.is_integer() else v
    info = s["info"]
    tab = info.tab
    n = 1
    if s["parse_cluster"] or tab.height == 0:
        return n
    did = int(tab["did"][0]) if s["multi_loc"] else 1
    folder = s["paths"][did - 1]
    tile = f"{folder}/{s['processed_dir_str']}/{tab['Filename'][0]}"
    mask = (
        (tab["ch"] == info.ch[0])
        & (tab["camera"] == info.cam[0])
        & (tab["fullIter"] == info.full_iter[0])
        & (tab["stack"] == info.stackn[0])
    )
    if _mtrue(info.zlayer_stitch):
        mask &= tab["z"] == info.nz[0]
    tile_num = int(np.sum(mask))
    if _exist_file(tile):
        try:
            voxels = math.prod(float(v) for v in _get_image_size(tile))
        except Exception:
            if not s["streaming"]:
                raise
            return n  # (a tile still being written)
        if (s["xcorr_shift"] and tile_num >= LOCAL_WORKER_TILES) or (
            tab.height * voxels >= LOCAL_WORKER_VOXELS
        ):
            from petakit5d.core.threads import available_cpus

            n = max(1, min(8, available_cpus() // 3))
    return n


# ---------------------------------------------------------------------------------------------
# the rounds over the volumes
# ---------------------------------------------------------------------------------------------


class _Loop:
    """XR_matlab_stitching_wrapper's rounds over the volumes (time points x cameras x stacks x
    channels x z layers, in MATLAB's linear order for its numbers)"""

    def __init__(self, s: dict[str, Any], *, max_trial_num: float) -> None:
        info = s["info"]
        self.s = s
        self.info = info
        self.dims = (
            len(info.full_iter),
            len(info.cam),
            len(info.stackn),
            len(info.ch),
            len(info.nz),
        )
        shape = self.dims
        self.row_exist = np.ones(shape, dtype=bool)
        self.done = np.zeros(shape, dtype=bool)
        # the volumes skipped though they have tiles (they count as done): named at the end of the
        # run if their results are not there then
        self.skipped: list[tuple[int, ...]] = []
        self.trials = np.zeros(shape, dtype=np.float64)
        self.max_trial = float(max_trial_num)
        self.active = np.zeros(shape, dtype=bool)
        self.job_ids = -np.ones(shape, dtype=np.int64)
        # secondaries waiting for their primary in the last round (not the master's last volume)
        self.waiting = np.zeros(shape, dtype=bool)
        # volumes registered in this process (their warnings reach the caller)
        self.here: set[tuple[int, ...]] = set()
        # volumes with all their tiles seen in an earlier round (streaming: a waiting volume's
        # tiles count as new only in the round they come)
        self.seen = np.zeros(shape, dtype=bool)
        self.cluster = bool(s["parse_cluster"])
        self.im_size: tuple[int, ...] | None = None
        self.stream_counter = 0
        # (streaming) the raw tiles opened and taken so far; whether this round found young ones
        from petakit5d.jobs.files import Looks

        self.caller = _caller_names.get()
        self.looks = Looks()
        self.too_young = False
        # (whether a volume of this round waits for a setting file)
        self.setting_waits = False
        self.flips_said: set[str] = set()  # (the tiles named since they have no setting file)
        self._scanned: dict | None = None  # (_directions of this round)
        tab = info.tab
        if s["online_stitch"]:
            self.stream_max = 5
        else:
            self.stream_max = 100 * tab.height
        self.big_stitch_data = self._big_stitch_data()
        self.nice = 0
        self.job_mem_per_cpu = 20.9
        self.job_max_cpu_num = 24.0
        self.max_jobs = math.inf  # the most volumes with a job at once (maxJobNum)
        self.master_mem: float | None = None
        self._known: dict[tuple[int, ...], tuple[int, int]] = {}
        self._known_time = -math.inf
        self._task_ids: dict[tuple[int, ...], int] = {}
        self._tasks: dict[str, Any] = {}
        # the stitch information file and result each volume makes as a primary
        self._own: dict[tuple[int, ...], tuple[str, str] | None] = {}
        # each primary stitch information file before the primary's first try (its modification
        # time; None: not there), recorded at the primary's first visit or a secondary's first look
        self._first_info: dict[str, int | None] = {}
        # the secondaries whose tiles were compared with their primary's
        self._compared: set[tuple[int, ...]] = set()
        # the image list's rows by volume (_tiles), made anew each round
        self._index: dict[bool, dict[tuple, list[int]]] = {}
        self._index_of: tuple = ()
        # since when a secondary waits for the stitch information of primaries that have finished
        self._no_info: dict[tuple[int, ...], tuple[float, float]] = {}
        # the .tmp markers this run made or took over, by volume: the path, its modification
        # time since, and for one taken over the time before
        self._markers: dict[tuple[int, ...], tuple[str, int | None, int | None]] = {}

    def _big_stitch_data(self) -> bool:
        s, info = self.s, self.info
        tab = info.tab
        if s["online_stitch"] or s["stitch_mip"] or s["streaming"] or tab.height <= 20:
            return False
        fn = tab["Filename"][0]
        did = int(tab["did"][0]) if s["multi_loc"] else 1
        folder = s["paths"][did - 1]
        if s["use_processed"]:
            tile = f"{folder}/{s['processed_dir_str']}/{fn}"
        else:
            tile = f"{folder}/{fn}"
        sz = _get_image_size(tile)
        return math.prod(float(v) for v in sz) * 4 * tab.height > 100 * 1024**3

    def _f(self, sub: tuple[int, ...]) -> int:
        """MATLAB's sub2ind (1-based linear index, the first subscript fastest)"""
        return int(np.ravel_multi_index(sub, self.dims, order="F")) + 1

    def _settled(self) -> bool:
        return bool(np.all(self.done | ((self.trials >= self.max_trial) & ~self.active)))

    def _last_f(self) -> int:
        cand = (~self.done & ~self.waiting & (self.trials < self.max_trial)).ravel(order="F")
        idx = np.flatnonzero(cand)
        return int(idx[-1]) + 1 if idx.size else 0

    def run(self) -> None:
        s = self.s
        mark = None
        if self.cluster:
            from petakit5d.jobs import single
            from petakit5d.jobs.config import cluster_config_value, job_limit

            cfg = s["config_file"]
            self.max_jobs = job_limit(cfg)
            self.job_mem_per_cpu = float(cluster_config_value(cfg, "memPerCPU", 20.9))
            self.job_max_cpu_num = float(cluster_config_value(cfg, "maxCPUNum", 24))
            if s["master_compute"] and os.environ.get("SLURM_JOB_ID"):
                from petakit5d.core import memory

                self.master_mem = float(memory.get_system_memory())
            from petakit5d.jobs.coordinator import coordinator_nice

            # the stitching jobs wait for jobs they submit: these go first
            self.nice = coordinator_nice()
            # the pools of task runners that the call's single jobs make end with the call
            mark = single.mark()
        release = True
        try:
            self._rounds()
        except Exception as e:
            # (another error than a refusal, such as a damaged tile: the marker stays, as
            # MATLAB's, and other runs of the dataset go on with the volumes after this one)
            release = str(getattr(e, "identifier", "")).startswith("petakit5d:stitch:")
            raise
        finally:
            if release:
                self._release_markers()
            if mark is not None:
                from petakit5d.jobs import single

                single.end(mark)

    def _release_markers(self) -> None:
        """at the end of the run, unless by an error that is no refusal: a volume that was not
        made (refused, stopped by the user or given up) leaves no ``.tmp`` marker of this run,
        with which a run started again would wait for a process that is gone (parity row ST7). A
        marker that was there before gets its earlier time back; one that another process has
        written since stays, as does that of a volume whose job is still there."""
        for sub, (path, made, before) in self._markers.items():
            if self.done[sub] or self.active[sub] or made is None or _marker_time(path) != made:
                continue
            try:
                if before is None:
                    os.remove(path)
                else:
                    os.utime(path, ns=(before, before))
            except OSError:
                # (gone, or not ours to change: the run's own error is the one to see)
                pass

    # -- one round ---------------------------------------------------------------------------
    def _rounds(self) -> None:
        s = self.s
        ends = "The stitching ends"
        while not self._settled():
            # exit if no new images are transferred
            if s["streaming"] and self.stream_counter > self.stream_max and not self.too_young:
                ends = "No new tiles, streaming ends"
                break
            self.too_young = False
            self.looks.begin()
            last_f = self._last_f()
            # the files volumes wait for (cells of paths), and the results still to come
            awaited: list[list[str]] = []
            results: list[str] = []
            self._known = {}
            self._known_time = -math.inf
            self._index = {}
            self._scanned = None
            nn, ncam, ns, nc, nzz = self.dims
            for n in range(nn):
                for cam in range(ncam):
                    for st in range(ns):
                        for c in range(nc):
                            for z in range(nzz):
                                self._volume((n, cam, st, c, z), last_f, awaited, results)
            if self.setting_waits and self.caller is not None:
                # (the pipeline goes on with its files, and calls again)
                self._leave_waiting()
                break
            if s["streaming"]:
                self.stream_counter += 1
            # wait if some volumes are still to come
            if not bool(np.all(self.done | (self.trials >= self.max_trial))) or (
                self.cluster and bool(np.any(self.active & ~self.done))
            ):
                if not s["streaming"]:
                    _wait([results, *awaited], ROUND_WAIT)
                else:
                    _wait([], ROUND_WAIT)
        if self.cluster or s["streaming"] or self.caller is None:
            self._report_not_made(ends)
        if self.cluster and s["pair_check"] == "warn" and s["xcorr_shift"]:
            self._report_pair_checks()

    def _leave_waiting(self) -> None:
        """the caller gets the tiles of the volumes that it has to call for again: those waiting for
        a setting file, for such a primary or for another process"""
        left = ~self.done & (self.trials < self.max_trial) & self.row_exist
        for sub in map(tuple, np.argwhere(left)):
            self.caller.waiting.update(map(tile_key, self._paths_of(self._rows(sub))))

    def _volume(self, sub, last_f: int, awaited: list, results: list) -> None:  # noqa: C901
        s, info = self.s, self.info
        n, ncam, st, c, z = sub
        if self.done[sub] or (self.trials[sub] >= self.max_trial and not self.active[sub]):
            return
        self.waiting[sub] = False
        if not self.row_exist[sub]:
            self.done[sub] = True
            return
        f = self._f(sub)
        cam = info.cam[ncam]
        zlayer = _mtrue(info.zlayer_stitch)
        cur = self._rows(sub)
        xcorr_mode = info.xcorr_mode
        if cur.height == 0:
            self.row_exist[sub] = False
            self.done[sub] = True
            # if the primary channel is missing, the other channels of the time point are
            # skipped in 'primary' mode
            if ncam == 0 and c == 0 and xcorr_mode == "primary":
                others = itertools.product(range(self.dims[1]), range(self.dims[3]))
                self.skipped += [(n, cam_, st, c_, z) for cam_, c_ in others]
                self.row_exist[n, :, st, :, z] = False
                self.done[n, :, st, :, z] = True
            return

        # 'primaryFirst': the number of tiles must be the primary channel's
        if (
            xcorr_mode.lower() == "primaryfirst"
            and info.primary_tab is not None
            and cur.height != info.primary_tab.height
        ):
            _print("The number of tiles is different from the number of tiles in the primary "
                   "channel, skip it!")  # fmt: skip
            for fn in cur["Filename"]:
                _print(f"    {{'{fn}'}}")
            self.skipped.append(tuple(int(v) for v in sub))
            self.done[sub] = True
            return

        laser, abstime, fpgatime, z_str = self._name_parts(sub, cur)
        xyz = np.column_stack(
            [
                np.asarray(cur[k], dtype=np.float64)
                for k in ("StageX_um_", "StageY_um_", "StageZ_um_")
            ]
        )
        # the data path's number is part of the tile indices
        tile_idx = _tile_indices(cur)
        fnames = [str(x) for x in cur["Filename"]]
        nf = len(fnames)
        if s["multi_loc"]:
            did = [int(v) for v in cur["did"]]
            tile_fullpaths = [f"{s['paths'][d - 1]}/{x}" for d, x in zip(did, fnames, strict=True)]
        else:
            tile_fullpaths = [f"{s['paths'][0]}/{x}" for x in fnames]

        flipped: np.ndarray | None = None
        waiting: list[str] = []  # (the tiles whose setting files are still being written)
        if s["parse_setting_file"]:
            from petakit5d.pipeline.settings import scan_flips

            if self.caller is not None:
                # (here in the pipeline's process, whose deskew has named them)
                self.flips_said.update(tile_fullpaths)
            flipped = scan_flips(
                tile_fullpaths,
                s["flip_zstack"],
                self.flips_said,
                known=self._known_steps(tile_fullpaths),
                dataset=self._directions,
                looks=self._setting_looks(),
                waiting=waiting,
            )

        # streaming: the tiles must be there; processed tiles must be there
        counter = self.stream_counter
        if s["streaming"]:
            # (batch_file_exist sees tiles that arrived from another machine)
            there = _batch_exist(tile_fullpaths)
            if s["use_processed"] and not all(there):
                # (the raw tiles may have the other format than the processed ones)
                there = [
                    a or b
                    for a, b in zip(there, _batch_exist(_other_format(tile_fullpaths)), strict=True)
                ]
            if not all(there):
                self.stream_counter += 1
                return
            self.stream_counter = 0
            if not s["use_processed"] and not self._tiles_finished(tile_fullpaths):
                return
        processed_dir_str = s["processed_dir_str"]
        tile_processed = []
        if s["use_processed"]:
            if s["multi_loc"]:
                tile_processed = [
                    f"{s['paths'][d - 1]}/{processed_dir_str}/{x}"
                    for d, x in zip(did, fnames, strict=True)
                ]
            else:
                tile_processed = [f"{s['paths'][0]}/{processed_dir_str}/{x}" for x in fnames]
            exist = _batch_exist(tile_processed)
            if s["streaming"]:
                if not all(exist):
                    self.stream_counter += 1
                    return
                self.stream_counter = 0
            elif not all(exist):
                # (cluster) not a try while jobs of the pipeline still make the tiles
                missing = [p for p, e in zip(tile_processed, exist, strict=True) if not e]
                if self.cluster and processed_tiles_coming(missing):
                    awaited.append(missing)
                else:
                    self.trials[sub] += 1
                return
        else:
            processed_dir_str = ""
        if waiting:
            # (the volume waits as with a raw tile that is still being written; after the look for
            # the processed tiles: the pipeline, in this process, has to make one that is missing)
            self.too_young = self.setting_waits = True
            return

        specify_cam = _mtrue(info.specify_cam)
        prefix = info.prefix
        fi = info.full_iter[n]
        sip = s["stitch_info_path"]
        stitch_info_fullpath = info.stitch_info_fullpath

        # a secondary channel waits for its primary (see _primary_wait)
        is_primary = True
        if xcorr_mode == "primaryFirst":
            if sub != (0, 0, 0, 0, 0):
                is_primary = False
            if s["online_stitch"]:
                # the frame names the file by the result, with its tile count (parity row ST4)
                stitch_info_fullpath = self._own_names((0, 0, 0, 0, 0))[0]
        elif xcorr_mode == "stitchInfo":
            is_primary = False
        elif xcorr_mode in ("primary", "all"):
            stitch_info_fullpath = self._own_names(sub)[0]
        if xcorr_mode.lower() == "primary" and not (ncam == 0 and c == 0):
            is_primary = False
            ptab = self._tiles(info.ch[0], info.cam[0], fi, info.stackn[st])
            if ptab.height == 0:
                raise StitchDatasetError(
                    "Index exceeds the number of array elements. Index must not exceed 0.",
                    "MATLAB:badsubscript",
                )
            p_laser = _unique(ptab["laser"])
            p_abstime = float(ptab["abstime"][0])
            p_fpgatime = float(ptab["fpgatime"][0])
            p_z = _unique(ptab["z"])[0]
            if p_laser.size > 1:
                p_laser = p_laser[:1]
            pz_str = _sprintf("_%03dz", p_z) if zlayer else ""
            if s["online_stitch"]:
                # the frame names the file by the result, with the tile count of the file's
                # volume (parity row ST4)
                pst = info.stackn[st] if specify_cam else info.stackn[0]
                ntile = self._tiles(info.ch[0], info.cam[0], fi, pst).height
                pz_str = _sprintf("%s_%03dntile", pz_str, ntile)
            if specify_cam:
                stitch_info_fullpath = _sprintf(
                    _NAME_CAM + ".mat", sip, prefix, fi, info.cam[0], info.ch[0],
                    info.stackn[st], p_laser, p_abstime, p_fpgatime, pz_str,
                )  # fmt: skip
            else:
                # (MATLAB takes the first stack here)
                stitch_info_fullpath = _sprintf(
                    _NAME_NOCAM + ".mat", sip, prefix, fi, info.ch[0], info.stackn[0],
                    p_laser, p_abstime, p_fpgatime, pz_str,
                )  # fmt: skip
        if is_primary and xcorr_mode.lower() in ("primaryfirst", "primary"):
            # (its stitch information file before this run's primary can replace it)
            self._record_info(stitch_info_fullpath)
        if not is_primary and self._primary_wait(sub, stitch_info_fullpath, awaited):
            # (a secondary waiting for its primary is not a new tile after its first round)
            if self.seen[sub]:
                self.stream_counter = counter
            self.seen[sub] = True
            self.waiting[sub] = True
            return
        # (batch_file_exist sees a file another node just made; a volume whose result is there
        # goes on to be done)
        if not is_primary and not any(
            _batch_exist([stitch_info_fullpath, self._own_names(sub)[1]])
        ):
            if self._primary_left_no_info(sub, stitch_info_fullpath):
                return
            awaited.append([stitch_info_fullpath])
            if self.seen[sub]:
                self.stream_counter = counter
            self.seen[sub] = True
            return
        self._no_info.pop(sub, None)

        rt = s["stitching_rt"]
        save_fsname = self._name(
            rt, fi, cam, info.ch[c], info.stackn[st], laser, abstime, fpgatime, z_str, ""
        )
        tmp_fname = save_fsname + ".tmp"
        save_fname = save_fsname + ".zarr"
        from petakit5d.core.paths import fileparts

        fsname = fileparts(save_fname)[1]

        # online stitching: results of fewer tiles are removed
        if s["online_stitch"]:
            self._remove_fewer_tiles(save_fsname, z_str, nf, sub, zlayer)

        # first check if the volume is done
        if _batch_exist([save_fname])[0]:
            self.done[sub] = True
            if os.path.isfile(tmp_fname):
                _delete(tmp_fname)
            return

        if not is_primary and sub not in self._compared:
            self._compared.add(sub)
            if xcorr_mode == "primaryFirst":
                _warn_of_other_tiles(fsname, cur, info.primary_tab)
            elif xcorr_mode == "primary":
                # (without camera names the first stack's, as the file above)
                st0 = st if specify_cam else 0
                key = (info.ch[0], info.cam[0], fi, info.stackn[st0])
                _warn_of_other_tiles(fsname, cur, self._tiles(*key))

        func_str = self._func_str(
            sub, tile_fullpaths, xyz, tile_idx, flipped, cur, save_fname, fsname,
            stitch_info_fullpath, processed_dir_str, is_primary,
        )  # fmt: skip

        job_running = False
        master_compute_f = s["master_compute"]
        stitch_cpus = s["cpus_per_task"]
        stitch_mem = 0.0
        if self.cluster:
            master_compute_f, stitch_cpus, stitch_mem = self._job_size(
                tile_fullpaths, tile_processed, xyz, tile_idx, flipped
            )
            # at most maxJobNum volumes with a job at once (their block jobs are counted in their
            # own processes, so none waits for a place that volumes have); the others wait for a
            # later round, but for the ones that this process stitches itself
            here = master_compute_f and (
                f == last_f
                or (s["xcorr_shift"] and xcorr_mode.lower() == "primaryfirst" and is_primary)
            )
            if (
                self.job_ids[sub] <= 0
                and not here
                and np.count_nonzero(self.active & ~self.done) >= self.max_jobs
            ):
                return
        primary_first_master = (
            master_compute_f and s["xcorr_shift"] and xcorr_mode.lower() == "primaryfirst"
            and is_primary
        )  # fmt: skip
        if os.path.isfile(tmp_fname) or (self.cluster and not primary_first_master):
            if self.cluster:
                if not (master_compute_f and f == last_f and self._job_id_at(f) == 0):
                    last_file = master_compute_f and f == last_f
                    job_running = self._submit(
                        sub, func_str, f, last_file, master_compute_f, stitch_cpus, stitch_mem,
                        save_fname,
                    )  # fmt: skip
            else:
                age = _marker_age(tmp_fname, nf * s["unit_wait_time"])
                if age < nf * s["unit_wait_time"]:
                    # (another process stitches it)
                    results.append(save_fname)
                    return
                before = _marker_time(tmp_fname)
                _touch(tmp_fname)
                own = self._markers.get(sub)
                if own is not None and own[1] == before:
                    # (this run's own marker, of an earlier try)
                    before = own[2]
                self._markers[sub] = (tmp_fname, _marker_time(tmp_fname), before)
        elif _make_marker(tmp_fname):
            self._markers[sub] = (tmp_fname, _marker_time(tmp_fname), None)

        # the master takes over the last unfinished volume, unless its job runs (it would
        # write the same files at the same time; a pending job of it was cancelled)
        if not self.cluster or (
            master_compute_f
            and (
                (f == last_f and not job_running)
                or (primary_first_master and self.job_ids[sub] == -1)
            )
        ):
            self.trials[sub] += 1
            if not os.path.exists(f"{rt}/xcorr/{fsname}.mat"):
                # (else it takes a registration made before, perhaps by a job)
                self.here.add(sub)
            from petakit5d.jobs.tasks import run_record, task_record

            t0 = time.perf_counter()
            run_record(task_record(self._task(func_str), "python"))
            _print(f"\nStitching result {fsname} is generated. Elapsed time is "
                   f"{time.perf_counter() - t0:f} seconds.\n")  # fmt: skip

        if _batch_exist([save_fname])[0]:
            self.done[sub] = True
            if os.path.isfile(tmp_fname):
                _delete(tmp_fname)
        elif self.cluster and self.active[sub]:
            # (its job still makes it)
            results.append(save_fname)

    # -- primaries ---------------------------------------------------------------------------
    def _tiles_finished(self, tiles: list[str]) -> bool:
        """(streaming) whether no raw tile was changed in the last RAW_TILE_MINUTES minutes: the
        microscope may still write it (parity row PL2). Processed tiles don't need this: they are
        published by a rename, after their raw tiles were read."""
        from petakit5d.jobs.files import finished_files

        if all(p in self.looks.taken for p in tiles):
            return True
        done, young = finished_files(tiles, RAW_TILE_MINUTES, self.looks)
        self.too_young = self.too_young or young
        return len(done) == len(tiles)

    def _primary_wait(self, sub, stitch_info_fullpath: str, awaited: list) -> bool:
        """whether a secondary waits (or, its primary given up, counts a try) for a volume of
        this run that makes its stitch information file as a primary (parity row ST3): while
        the file is the one that was there before the primary's first try in this run (its
        modification time as recorded at the primary's first visit, or else at the secondary's
        first look), since the primary makes it and its per-block files again and blending
        before would use the earlier ones; a file listed but not readable counts as that one.
        It goes on, as MATLAB does, when no such volume is in the run ('stitchInfo', 'all'),
        when the primary has finished (done, or its result there), when its own result is
        there, and once the file is new in this run (written after the per-block files, so
        final also if the primary fails later). Without the file it waits for it, as MATLAB
        does, unless the primary was given up.
        """
        prim = self._primaries(sub, stitch_info_fullpath)
        if not prim or any(self.done[p] for p in prim):
            return False
        # (batch_file_exist sees files another node just made)
        there = _batch_exist(
            [stitch_info_fullpath, self._own_names(sub)[1], *(self._own[p][1] for p in prim)]
        )
        if any(there[1:]):
            # (its own result or the primary's: the later checks take it)
            return False
        if there[0]:
            # (listed but not readable: taken for the earlier file, nothing recorded)
            ident = _file_identity(stitch_info_fullpath)
            if ident is not None:
                first = self._first_info.setdefault(stitch_info_fullpath, ident)
                if ident != first:  # (also when there was none: first is None)
                    # this run's file
                    return False
        else:
            self._first_info.setdefault(stitch_info_fullpath, None)
        pending = [p for p in prim if self.trials[p] < self.max_trial or self.active[p]]
        if pending:
            if not there[0]:
                # (no file yet: the file is waited for, as MATLAB does)
                return False
            # (the wait between rounds returns soon after the primary's result comes)
            awaited.extend([self._own[p][1]] for p in pending)
            return True
        # its primary was given up in this run (failed, refused or its tiles missing) and left
        # no file of this run
        if self._own_job_lives(sub):
            return True
        self.trials[sub] += 1
        # (with max_trial_num=inf a primary is given up only for good, its job refused: no count
        # of rounds would end the wait)
        if self.trials[sub] >= self.max_trial or math.isinf(self.max_trial):
            from petakit5d.core.paths import fileparts

            self.trials[sub], self.active[sub] = max(self.trials[sub], self.max_trial), False
            pname = fileparts(self._own[prim[0]][1])[1]
            _print(f"The primary channel's result {pname} was not made in this run, skip it!")
        return True

    def _own_job_lives(self, sub) -> bool:
        """whether a secondary's own job, submitted while its stitch information file was there,
        is still queued or runs (it is not looked at while the secondary waits for that file)"""
        if not self.active[sub]:
            return False
        from petakit5d.jobs import single

        job_id, task_id = int(self.job_ids[sub]), self._task_ids[tuple(sub)]
        return single.check_single_job_status(job_id, task_id) >= 0

    def _primary_left_no_info(self, sub, stitch_info_fullpath: str) -> bool:
        """whether a secondary's stitch information file, which is not there, can't come any more:
        every volume of this run that makes it as a primary is done or given up, and so is not
        stitched (the file was removed, or its result is an earlier run's without it), and the
        file has stayed away for files.LATE_FILE_TIME. Then the secondary is given up (parity row
        ST3; MATLAB waits for ever)"""
        from petakit5d.jobs import files

        prim = self._primaries(sub, stitch_info_fullpath)
        if (
            not prim
            or any(
                not self.done[p] and (self.trials[p] < self.max_trial or self.active[p])
                for p in prim
            )
            or self._own_job_lives(sub)
        ):
            self._no_info.pop(sub, None)
            return False
        if not files.overdue(self._no_info, sub):
            return False
        from petakit5d.core.paths import fileparts

        self.active[sub] = False
        self.trials[sub] = max(self.trials[sub], self.max_trial)
        _print(f"{fileparts(self._own_names(sub)[1])[1]} can't be stitched, skip it! The primary "
               f"channel's result {self._own[prim[0]][1]} is there, but its stitch information "
               f"file {stitch_info_fullpath} is not: remove that result, so that it is stitched "
               "again and writes the file.")  # fmt: skip
        return True

    def _report_not_made(self, ends: str) -> None:
        """at the end of the run: the results not made (volumes not done: given up, or at the
        end of streaming waiting for tiles or for their primary; skipped, since the primary has
        another number of tiles or none), and in cluster mode where the errors of failed jobs are
        (they don't reach the caller)"""
        from petakit5d.core.paths import fileparts

        results = []
        left = [t for t in map(tuple, np.argwhere(~self.done)) if self.row_exist[t]]
        for sub in dict.fromkeys(left + self.skipped):
            own = self._own_names(sub)  # (None without tiles)
            if own is not None:
                results.append(own[1])
        # (a job's result can appear after its volume's last round)
        there = _batch_exist(results) if results else []
        names = [fileparts(r)[1] for r, t in zip(results, there, strict=True) if not t]
        if names:
            more = f" and {len(names) - 20} more" if len(names) > 20 else ""
            from petakit5d.jobs.single import DEFAULT_JOB_ERROR_FNAME, warn_not_made

            line = (f"{ends}: {len(names)} result{'s' if len(names) > 1 else ''} not made: "
                    f"{', '.join(names[:20])}{more}")  # fmt: skip
            _print(line)
            logs = ""
            if self.cluster:
                logs = fileparts(self.s["job_error_fname"] or DEFAULT_JOB_ERROR_FNAME)[0]
                _print(f"    The errors of failed jobs are in the job logs (.err): {logs}")
            warn_not_made(line, logs)

    def _report_pair_checks(self) -> None:
        """at the end of a cluster run: the warnings of the pair check (``pair_check``) of the
        registrations this run's volumes used, unless they were made in this process: a job's
        warning is in its log only, an earlier run's may not have reached its caller. An error
        here does not fail the run."""
        from petakit5d.core.paths import fileparts
        from petakit5d.stitch.assignment import _reason, _say, warn_of_job_pair_checks

        try:
            own = [self._own_names(t) for t in self._registrations() if t not in self.here]
            rt = self.s["stitching_rt"]
            warn_of_job_pair_checks([f"{rt}/xcorr/{fileparts(o[1])[1]}" for o in own if o])
        except Exception as err:
            _say(f"The lists of the jobs' pair checks were not read: {_reason(err)}")

    def _registrations(self) -> list[tuple[int, ...]]:
        """the volumes whose registrations the volumes tried in this run used (a primary's can be
        an earlier run's)"""
        tried = [tuple(int(v) for v in t) for t in np.argwhere(self.trials > 0)]
        mode = self.info.xcorr_mode
        if mode == "stitchInfo":
            return []
        if mode == "primaryFirst":
            return [(0, 0, 0, 0, 0)] if tried else []
        if mode == "primary":
            # (a secondary's as `_volume` names its file: the first stack's without camera
            # names, the first z layer's)
            cams = _mtrue(self.info.specify_cam)
            for k, (n, cam, st, c, _) in enumerate(tried):
                if cam or c:
                    prim = [(n, 0, st if cams else 0, 0, z) for z in range(self.dims[4])]
                    tried[k] = next((p for p in prim if self._own_names(p)), prim[0])
        return list(dict.fromkeys(tried))

    def _record_info(self, stitch_info_fullpath: str) -> None:
        """records, at a primary's first visit, its stitch information file as it is before this
        run's try (None: not there; not recorded if listed but not readable)"""
        if stitch_info_fullpath in self._first_info:
            return
        if not _batch_exist([stitch_info_fullpath])[0]:
            self._first_info[stitch_info_fullpath] = None
            return
        ident = _file_identity(stitch_info_fullpath)
        if ident is not None:
            self._first_info[stitch_info_fullpath] = ident

    def _primaries(self, sub, stitch_info_fullpath: str) -> list[tuple[int, ...]]:
        """the volumes of this run that make ``stitch_info_fullpath`` as primaries: in
        'primaryFirst' the first volume, in 'primary' the primary channel's of the time point
        (its first stack's without camera names, as MATLAB names the file)"""
        mode = self.info.xcorr_mode
        if mode == "primaryFirst":
            cands = [(0, 0, 0, 0, 0)]
        elif mode == "primary":
            _, _, ns, _, nzz = self.dims
            cands = [(sub[0], 0, s2, 0, z2) for s2 in range(ns) for z2 in range(nzz)]
        else:
            return []
        out = []
        for p in cands:
            own = self._own_names(p)
            if own is not None and own[0] == stitch_info_fullpath:
                out.append(p)
        return out

    def _own_names(self, sub) -> tuple[str, str] | None:
        """the stitch information file and the result a volume makes as a primary (None
        without tiles)"""
        sub = tuple(int(v) for v in sub)
        if sub in self._own:
            return self._own[sub]
        info = self.info
        cur = self._rows(sub)
        own = None
        if cur.height:
            n, ncam, st, c, _ = sub
            laser, abstime, fpgatime, z_str = self._name_parts(sub, cur)
            fi, cam, ch, stack = info.full_iter[n], info.cam[ncam], info.ch[c], info.stackn[st]
            if info.xcorr_mode == "primaryFirst" and not self.s["online_stitch"]:
                si = info.stitch_info_fullpath
            else:
                si = self._name(self.s["stitch_info_path"], fi, cam, ch, stack, laser, abstime,
                                fpgatime, z_str, ".mat")  # fmt: skip
            rt = self.s["stitching_rt"]
            res = self._name(rt, fi, cam, ch, stack, laser, abstime, fpgatime, z_str, "") + ".zarr"
            own = (si, res)
        self._own[sub] = own
        return own

    def _directions(self) -> dict:
        """the scan directions that the setting files of all tiles of the image list give, read once
        a round, for a volume without any setting file"""
        if self._scanned is None:
            from petakit5d.pipeline.settings import scan_directions

            tiles = self._paths_of(self.info.tab)
            self._scanned = scan_directions(
                tiles, looks=self._setting_looks(), known=self._known_steps(tiles)
            )
        return self._scanned

    def _paths_of(self, tab) -> list[str]:
        """the raw tiles of rows of the image list"""
        paths = self.s["paths"]
        did = tab["did"] if self.s["multi_loc"] else [1] * tab.height
        return [f"{paths[int(d) - 1]}/{x}" for d, x in zip(did, tab["Filename"], strict=True)]

    def _setting_looks(self) -> Looks | None:
        """the looks of a streaming run, where a setting file can still be written: this one's, or
        those of the pipeline that calls in its process (a file's age counts over its calls)"""
        if self.s["streaming"]:
            return self.looks
        return None if self.caller is None else self.caller.looks

    def _known_steps(self, tiles: Sequence[str]) -> dict[str, float] | None:
        """the stage intervals of these tiles that the calling pipeline has read"""
        if self.caller is None:
            return None
        known = self.caller.known
        return {f: known[k] for f in tiles if (k := tile_key(f)) in known}

    def _rows(self, sub):
        """the image list's rows (tiles) of a volume"""
        info = self.info
        n, ncam, st, c, z = sub
        key = (info.ch[c], info.cam[ncam], info.full_iter[n], info.stackn[st])
        return self._tiles(*key, *((info.nz[z],) if _mtrue(info.zlayer_stitch) else ()))

    def _tiles(self, *key):
        """the image list's rows of a channel, camera, fullIter and stack (and z layer), in the
        list's order: from an index of the list, which is read once a round, or again when its
        columns were replaced (a comparison with the whole list for every volume grows with the
        square of their number)"""
        tab = self.info.tab
        names = ("ch", "camera", "fullIter", "stack", "z")
        cols = tuple(tab[c] for c in names[: len(key)])
        # (the columns are kept with the index: an id alone may come again)
        if len(self._index_of) < len(cols) or any(
            a is not b for a, b in zip(cols, self._index_of, strict=False)
        ):
            self._index, self._index_of = {}, cols
        with_z = len(key) == len(names)
        index = self._index.get(with_z)
        if index is None:
            index = self._index[with_z] = {}
            for i, k in enumerate(zip(*(c.tolist() for c in cols), strict=True)):
                # (NaN equals nothing)
                if all(v == v for v in k):
                    index.setdefault(k, []).append(i)
        return tab[np.asarray(index.get(key, ()), dtype=np.intp)]

    def _name_parts(self, sub, cur):
        """a volume's laser, msec and fpga times and z-layer part of its names"""
        info = self.info
        laser = _unique(cur["laser"])
        # the first tile's, as its fpga time (tiles' msec fields may differ)
        abstime = float(cur["abstime"][0])
        fpgatime = float(cur["fpgatime"][0])
        if laser.size > 1:
            laser = laser[:1]
        z_str = _sprintf("_%03dz", info.nz[sub[4]]) if _mtrue(info.zlayer_stitch) else ""
        if self.s["online_stitch"]:
            z_str = _sprintf("%s_%03dntile", z_str, cur.height)
        return laser, abstime, fpgatime, z_str

    # -- names -------------------------------------------------------------------------------
    def _name(self, folder, fi, cam, ch, stack, laser, abstime, fpgatime, z_str, ext) -> str:
        prefix = self.info.prefix
        if _mtrue(self.info.specify_cam):
            return _sprintf(
                _NAME_CAM + ext, folder, prefix, fi, cam, ch, stack, laser, abstime, fpgatime,
                z_str,
            )  # fmt: skip
        return _sprintf(
            _NAME_NOCAM + ext, folder, prefix, fi, ch, stack, laser, abstime, fpgatime, z_str
        )

    def _remove_fewer_tiles(self, save_fsname: str, z_str: str, nf: int, sub, zlayer: bool) -> None:
        from petakit5d.core.paths import fileparts, matlab_dir
        from petakit5d.jobs.publish import remove_path

        rt = self.s["stitching_rt"]
        # (for bidirectional scans the fpga time may change; without streaming the names have
        # no z layer)
        if zlayer:
            pattern = f"{save_fsname[:-32]}_*msecAbs_{z_str[1:5]}*ntile.zarr"
        else:
            pattern = f"{save_fsname[: max(0, len(save_fsname) - 18 - len(z_str))]}"
            pattern += "_*msecAbs_*ntile.zarr"
        names = [e.name for e in matlab_dir(pattern)]
        for name in names:
            m = re.search(r"_(\d+)ntile", name)
            num = float(m.group(1)) if m else math.nan
            full = f"{rt}/{name}"
            mip = f"{rt}/MIPs/{fileparts(full)[1]}_MIP_z.tif"
            if num < nf and _exist_file(full):
                if os.path.isdir(full):
                    remove_path(full)
                else:
                    _delete(full)
                _delete(mip)
                # (and, when this run asks for y or x MIPs (mipAxis), its y and x MIPs and MIP
                # slabs; else as MATLAB, which leaves those of its large-data MIPs)
                if any(self.s["mip_axis"][1:]):
                    base = f"{rt}/MIPs/{fileparts(full)[1]}"
                    for lab in ("y", "x"):
                        _delete(f"{base}_MIP_{lab}.tif")
                    for lab in ("y", "x", "z"):
                        if os.path.isdir(f"{base}_{lab}.zarr"):
                            remove_path(f"{base}_{lab}.zarr")
                self.done[sub] = False

    # -- the function string -----------------------------------------------------------------
    def _func_str(
        self, sub, tile_fullpaths, xyz, tile_idx, flipped, cur, save_fname, fsname,
        stitch_info_fullpath, processed_dir_str, is_primary,
    ) -> str:  # fmt: skip
        s = self.s
        pr = s["pr"]
        tiles_str = "{'" + "','".join(tile_fullpaths) + "'}"
        xyz_str = _mat2str_commas(xyz)
        tile_idx_str = _mat2str_commas(tile_idx)
        tile_info_fullpath = ""
        flipped_str = "" if flipped is None else _num2str_commas(flipped, "%d,")

        # the process function of the first tile's channel pattern
        hits = [p in tile_fullpaths[0] for p in s["channels"]]
        if not any(hits) and "mappedFilename" in cur:
            mapped = str(cur["mappedFilename"][0])
            hits = [p in mapped for p in s["channels"]]
        rows = s["fun_rows"]
        for i, h in enumerate(hits):
            if h and i >= len(rows):
                raise StitchDatasetError(
                    f"Index in position 1 exceeds array bounds. Index must not exceed {len(rows)}.",
                    "MATLAB:badsubscript",
                )
        fun_str = "{'" + "','".join(r for r, h in zip(rows, hits, strict=False) if h) + "'}"

        # more than 10 tiles: the tiles' paths and coordinates in a file for the job
        if len(tile_fullpaths) > TILE_INFO_MIN and self.cluster:
            tile_info_fullpath = f"{s['stitching_rt']}/stitchInfo/{fsname}_tile_info.mat"
            if not os.path.exists(tile_info_fullpath):
                from petakit5d.io import write_mat

                _print("Save tile paths and coordinates to disk...")
                tmp = f"{s['stitching_rt']}/stitchInfo/{fsname}_tile_info_{s['uuid']}.mat"
                col = np.empty((len(tile_fullpaths), 1), dtype=object)
                for i, p in enumerate(tile_fullpaths):
                    col[i, 0] = p
                write_mat(
                    tmp,
                    {
                        "tile_fullpaths": col,
                        "xyz": xyz,
                        "tileIdx": tile_idx,
                        "flippedTile": None if flipped is None else flipped.reshape(1, -1),
                    },
                )
                os.replace(tmp, tile_info_fullpath)
            tiles_str, xyz_str, tile_idx_str, flipped_str = "{}", "[]", "[]", ""

        out_bbox = pr["outBbox"]
        v = {
            "tile_fullpaths": tiles_str,
            "xyz": xyz_str,
            "axis_order": s["axis_order"],
            "data_order": pr["dataOrder"],
            "xy_pixel_size": pr["xyPixelSize"],
            "dz": pr["dz"],
            "skew_angle": pr["skewAngle"],
            "reverse": pr["reverse"],
            "objective_scan": pr["objectiveScan"],
            "io_scan": pr["IOScan"],
            "result_path": save_fname,
            "tile_info_fullpath": tile_info_fullpath,
            "stitch_info_dir": s["stitch_info_dir"],
            "stitch_info_fullpath": stitch_info_fullpath,
            "processed_dir_str": processed_dir_str,
            "ds": pr["DS"],
            "dsr": pr["DSR"],
            "zarr_file": pr["zarrFile"],
            "large_file": pr["largeFile"],
            "pool_size": _mat2str_commas(pr["poolSize"]),
            "batch_size": _mat2str_commas(pr["batchSize"]),
            "block_size": _mat2str_commas(pr["blockSize"]),
            "shard_size": _mat2str_commas(pr["shardSize"]),
            "resample_type": pr["resampleType"],
            "resample_factor": _num2str_commas(pr["resampleFactor"], "%.10d,"),
            "input_bbox": _mat2str_commas(pr["inputBbox"]),
            "tile_out_bbox": _mat2str_commas(pr["tileOutBbox"]),
            "tile_offset": pr["tileOffset"],
            "blend_method": pr["blendMethod"],
            "overlap_type": pr["overlapType"],
            "xcorr_shift": pr["xcorrShift"],
            "xy_max_offset": xy_max_offset_text(pr["xyMaxOffset"], "%0.10f"),
            "z_max_offset": pr["zMaxOffset"],
            "xcorr_downsample": _mat2str_commas(pr["xcorrDownsample"]),
            "xcorr_thresh": pr["xcorrThresh"],
            "shift_method": pr["shiftMethod"],
            "axis_weight": _mat2str_commas(pr["axisWeight"]),
            "group_file": pr["groupFile"],
            "is_primary_ch": is_primary,
            "use_primary_coords": pr["usePrimaryCoords"],
            "out_bbox": _num2str_commas(out_bbox, "%d,"),
            "save_16bit": pr["save16bit"],
            "tile_idx": tile_idx_str,
            "flipped_tile": flipped_str,
            "process_fun_path": fun_str,
            "stitch_mip": _mat2str_commas(pr["stitchMIP"]),
            "big_stitch_data": self.big_stitch_data,
            "edge_artifacts": pr["edgeArtifacts"],
            "dist_bboxes": _mat2str_commas(pr["distBboxes"]),
            "save_mip": pr["saveMIP"],
            "parse_cluster": self.cluster,
            "uuid": s["uuid"],
            "mcc_mode": pr["mccMode"],
            "config_file": s["config_file"],
        }
        func_str = frame_task_string(v)
        # (the Python-only mipAxis, MATLAB's [y x z], only when it asks for more than z)
        if any(s["mip_axis"][1:]) or not s["mip_axis"][0]:
            z, y, x = (int(f) for f in s["mip_axis"])
            func_str = _sprintf("%s,'mipAxis',[%d,%d,%d])", func_str[:-1], y, x, z)
        # (the Python-only pairCheck, only when it is not the frame's default)
        if s["pair_check"] != "warn":
            func_str = _sprintf("%s,'pairCheck','%s')", func_str[:-1], s["pair_check"])
        # (and the Python-only saveProcessedTiles, when given)
        if s["save_processed_tiles"] is not None:
            flag = "true" if s["save_processed_tiles"] else "false"
            func_str = f"{func_str[:-1]},'saveProcessedTiles',{flag})"
        # (only then, so that the jobs of before the option still run)
        if not self.cluster and (s["local_worker_num"] > 1 or s["local_worker_num_given"]):
            func_str = _sprintf("%s,'localWorkerNum',%d)", func_str[:-1], s["local_worker_num"])
            # (the wrapper's own number is the frame's tasks' only: the tiles take their default)
            if not s["local_worker_num_given"]:
                func_str = func_str[:-1] + ",'localWorkerNumTiles',false)"
        # (and masterCompute only when off, as the frame's default is true)
        if self.cluster and not s["master_compute"]:
            func_str = func_str[:-1] + ",'masterCompute',false)"
        # (and the job log folder unless it is the frame's default, so that its jobs log there)
        if s["job_log_dir"] != "../job_logs":
            func_str = _sprintf("%s,'jobLogDir','%s')", func_str[:-1], s["job_log_dir"])
        return func_str

    # -- cluster jobs ------------------------------------------------------------------------
    def _job_size(self, tile_fullpaths, tile_processed, xyz, tile_idx, flipped):
        """(master_compute_f, cpus, memory) of the volume's job (XR_matlab_stitching_wrapper
        lines 713-776)"""
        s = self.s
        from petakit5d.jobs.coordinator import (
            coordinator_computes,
            coordinator_resources,
            master_task_fits,
        )

        if self.im_size is None:
            # (MATLAB measures the first volume's first tile once, for every volume)
            src = tile_processed[0] if s["use_processed"] else tile_fullpaths[0]
            self.im_size = _get_image_size(src)
        datasize = math.prod(float(v) for v in self.im_size)
        total_size = datasize * len(tile_fullpaths)
        # assume for double
        total_dsize = total_size * 4 / 1024**3
        mem_factor = 2
        master_compute_f = bool(s["master_compute"]) and master_task_fits(
            total_dsize * mem_factor, s["cpus_per_task"], self.job_mem_per_cpu,
            self.job_max_cpu_num, None, self.master_mem,
        )  # fmt: skip

        cpus: float = s["cpus_per_task"]
        mem = total_dsize * mem_factor
        from petakit5d.stitch.geometry import stitch_volume_size_estimate

        est = dict(s["estimate"])
        _, _, nv_range, nb_range = stitch_volume_size_estimate(
            xyz, self.im_size, tile_idx=tile_idx, flipped_tile=flipped, **est
        )
        nv = [float(v) for v in nv_range[1]]
        small_2d = (s["stitch_mip"] or any(v == 1 for v in nv)) and len(
            tile_fullpaths
        ) < SMALL_2D_TILES
        if nb_range[0] >= COORDINATOR_BATCHES and not small_2d:
            dtype = "uint16"
            if not s["save_16bit"]:
                from petakit5d.io import get_image_dtype

                dtype = get_image_dtype(tile_fullpaths[0])
            from petakit5d.core.arrays import data_type_to_byte_number

            nbytes = data_type_to_byte_number(dtype)
            nz_, ny_, nx_ = nv
            mip_mem = ny_ * nx_ * nbytes / 2**30
            if nz_ * ny_ * nx_ * nbytes / 2**30 >= self.job_max_cpu_num * self.job_mem_per_cpu / 2:
                mip_mem = (ny_ * nx_ + ny_ * nz_ + nx_ * nz_) * nbytes / 2**30
            elif any(s["mip_axis"][1:]):
                # (the y and x MIPs that mipAxis asks for)
                mip_mem += (ny_ * nz_ * s["mip_axis"][2] + nx_ * nz_ * s["mip_axis"][1]) * (
                    nbytes / 2**30
                )
            # (a block's job: 2 CPUs, 1 for big data)
            big = (
                self.big_stitch_data
                or s["large_file"]
                or (len(tile_fullpaths) > 4 and datasize * len(tile_fullpaths) * 4 > BIG_DATA_BYTES)
            )
            bsz = [float(v) for v in np.asarray(s["estimate"]["batch_size"]).ravel()]
            blk = [float(v) for v in np.asarray(s["estimate"]["block_size"]).ravel()]
            # (rounded up to whole blocks, as the frame's batch_grid does)
            bsz = [min(b, v) for b, v in zip(bsz, nv, strict=True)]
            bsz = [math.ceil(b / min(b, c)) * min(b, c) for b, c in zip(bsz, blk, strict=True)]
            block_mem = math.prod(bsz) * nbytes / 2**30 * 20
            computes = coordinator_computes(s["config_file"])
            cpus, mem = coordinator_resources(mip_mem, computes, 2 - int(big), block_mem)
        return master_compute_f, cpus, mem

    def _job_id_at(self, f: int) -> int:
        """``job_ids(f)``: the job of linear index f (0 when out of range, never compared true
        then, as MATLAB's index would fail only where the rule can't reach it)"""
        flat = self.job_ids.ravel(order="F")
        return int(flat[f - 1]) if 1 <= f <= flat.size else -1

    def _known_status(self, sub, last_file: bool) -> int | None:
        """the job's state from one squeue per round for the volumes' jobs (made again after
        10 s); a pending job of the master's last volume is looked at by itself (it is
        cancelled on it)"""
        if last_file:
            return None
        from petakit5d.jobs import single

        now = time.monotonic()
        if now - self._known_time > 10:
            subs = [tuple(int(x) for x in t) for t in np.argwhere((self.job_ids > 0) & ~self.done)]
            self._known = {}
            if subs:
                ids = [int(self.job_ids[t]) for t in subs]
                arr = [self._task_ids.get(t, 0) % ARRAY_ID_MODULUS for t in subs]
                for t, j, st in zip(subs, ids, single.job_states(ids, arr), strict=True):
                    self._known[t] = (j, st)
            self._known_time = time.monotonic()
        hit = self._known.pop(tuple(sub), None)
        if hit is None or hit[0] != int(self.job_ids[sub]):
            return None
        return hit[1]

    def _task(self, func_str: str) -> Any:
        """frame_task of a function string (read once per string)"""
        task = self._tasks.get(func_str)
        if task is None:
            task = self._tasks[func_str] = frame_task(func_str)
        return task

    def _submit(self, sub, func_str, f, last_file, master_compute_f, cpus, mem, save_fname) -> bool:
        from petakit5d.jobs import single

        s = self.s
        job_id = int(self.job_ids[sub])
        task_id = f % ARRAY_ID_MODULUS
        known = self._known_status(sub, last_file) if job_id > 0 else None
        if self.trials[sub] < self.max_trial:
            try:
                job_id, job_status, submit_status = single.submit_single_job(
                    self._task(func_str),
                    job_id,
                    task_id,
                    job_log_dir=s["job_log_dir"],
                    job_log_fname=s["job_log_fname"],
                    job_error_fname=s["job_error_fname"],
                    master_compute=master_compute_f,
                    cpus_per_task=cpus,
                    last_file=last_file,
                    mem_allocate=mem,
                    mcc_mode=s["mcc_mode"],
                    config_file=s["config_file"],
                    nice=self.nice,
                    known_status=known,
                    output=save_fname,
                    caller_computes=bool(master_compute_f),
                )
            except single.JobRefusedError as err:
                single.give_up(err, save_fname)
                self.trials[sub], self.active[sub] = self.max_trial, False
                return False
        else:
            # the last try: only whether its job (or a task runner of another job that took
            # its task) is still there
            job_status = single.check_single_job_status(job_id, task_id, known_status=known)
            submit_status = 0
        self.job_ids[sub] = job_id
        self._task_ids[tuple(sub)] = task_id
        self.trials[sub] += submit_status
        self.active[sub] = submit_status > 0 or job_status >= 0
        return job_status > 0
