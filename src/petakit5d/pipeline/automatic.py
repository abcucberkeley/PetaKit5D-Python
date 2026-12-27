"""The microscope pipeline (``XR_microscopeAutomaticProcessing``): every file of the datasets
deskewed and rotated (with the flat-field correction) by ``deskew_rotate.file.deskew_rotate_file``
(XR_deskewRotateFrame), and each dataset stitched by ``stitch.dataset.stitch_dataset``
(XR_matlab_stitching_wrapper), here or in Slurm jobs, on existing data or while it is acquired.

``automatic_processing`` is XR_microscopeAutomaticProcessing.m at the oracle commit (decon is
no longer a step of it: ``decon.dataset.decon_dataset`` is its own wrapper):

- **Folders**: ``<data path>/DS/`` (without the combined deskew and rotation), ``<data
  path>/DSR/`` and, for stitching, ``<data path>//<stitch_result_dir_name>/`` (by default
  ``matlab_stitch`` or ``matlab_stitch_<blend method>``), each removed first with its
  ``overwrite`` flag (DS, DSR, stitch) and made group-writable. Stitching turns deskew and
  rotation on; without rotation the combined path is off, and the combined path turns both on.
  While streaming, data folders that don't exist yet are made.
- **Files**: XR_parseImageFilenames (``pipeline.filenames.parse_dataset_filenames``): the files of
  the channel patterns with their partial files, sizes and z flips (setting files with
  ``parse_setting_file``; a file without one goes as the other tiles of its time point and channel,
  else as ``flip_zstack`` or, if that is off, flipped where all others of its channel are, here and
  in the stitching: parity row PL8); in streaming mode files
  changed in the last ``min_modify_time`` minutes are left for a later round (by the file server's
  times: parity row PL2).
- **Values in transit**: MATLAB hands each file to XR_deskewRotateFrame and each dataset to
  XR_matlab_stitching_wrapper as a function string that it evaluates, here and in its jobs,
  so every value goes through ``sprintf`` (``%.20d`` for the pixel size, z step, angle and
  lower limit, ``num2str`` with ``%0.10f`` for the offset, ``mat2str`` for the resample factor
  and the box, ``%.10f`` for the offsets of the registration, ``%d`` for the edge erosion and
  the tries, ``num2str`` with ``%.10d,`` for the stitching's resample factor). ``task_string``
  writes these strings and ``task_of`` reads them back as MATLAB's parser does
  (``params.literal``) and binds them to the port's functions through the registry, so the
  steps get MATLAB's values in both modes.
- **Two flags per file**: deskew (and rotation) and stitching; a file is finished when both
  are done (or the stitching is off). A file deleted during the run is finished. A deskew
  result is seen by ``batch_file_exist`` (results another node just made included); a
  stitched result by the pattern ``<stitch folder>/<name less 39 characters>*Abs.zarr`` with
  any msec field (the result has its volume's first tile's).
- **Local mode** (no Slurm, or ``parse_cluster`` False): each file in turn, here, with MATLAB's
  ``.tmp`` markers (a marker younger than ``unit_wait_time`` minutes is another process's file);
  after each deskew the dataset's stitching is called (it stitches the volumes whose tiles are
  there and leaves the others), and the round ends with a look for the stitched results. The
  deskew of the files keeps its memory from file to file (``deskew_rotate.file.keep_buffers``)
  and gives it back before the stitching of a volume whose files are all deskewed.
- **Cluster mode**: one single job per file (``jobs.single``: never waiting, task runners from the
  second task of a kind, the call's pools ended with it) with MATLAB's memory requests (the
  combined path: ``size / 2^30 * 2 * (7 + 3 / prod(resample) + 8 * tries)`` GB; the separate
  path: XR_estimateComputingMemory's deskew estimate), and one stitching job per dataset,
  submitted after its deskew jobs (``size / 2^30 * 2 * 20`` GB, 2 instead of 20 for MIP
  stitching), whose tries and state are those of all the dataset's files. While a dataset's
  deskew jobs are pending or running, ``<DSR folder>/deskew_in_progress.tmp`` tells its
  stitching job that tiles are coming (written at the start of each round and again once it is
  a minute old, removed when they are done and when the call ends). Each job's last try is
  waited for. The wait between rounds is 0.3 s per unfinished file (3 to 30 s; 30 s locally),
  returning within a second of the results still to come.
- **Streaming** (``streaming``): new files are added each round; the run ends when every file
  is done, ``max_wait_loop_num`` idle rounds (30 s each) have passed and no new file has come to
  any data folder for ``max_modify_time`` minutes: no look found one, or left one out as too
  recent (``min_modify_time``). A folder whose newest files are that old at the start counts as
  complete until a new one comes. MATLAB goes by the newest files' age at the last look that
  found new ones: it can end while files still come, or never, and then looks for files without
  a pause (parity row PL1). A data folder without any file yet is waited for until the run is
  stopped, as in MATLAB. With ``generate_image_list``
  (``'from_encoder'``, ``'from_sqlite'``) a dataset's image list is made again before its
  stitching.

The data paths are sorted (unique) and the image lists follow them; a new file is one with no
listed file of its name in its data folder; the stitching gets the pixel size, the z step (the
encoder's with ``dz_from_encoder``) and the skew angle of the deskew, the axis order of its results
(``output_axis_order``) and its resample factor in that order (parity row PL4: MATLAB leaves the
first four at the stitching's defaults), and ``master_compute`` and ``job_log_dir`` for its own
jobs (parity row PL7); one ``save_16bit`` value is for both steps; in local mode a
dataset's stitching try counts once its files are deskewed or given up, and a file whose deskew is
given up gives up its stitching; a two-value ``xy_max_offset`` (y, x) reaches the stitching as
MATLAB's ``[x, y]``.

The MATLAB function's quirks are kept (each has a test): the axis-order check never raises;
the stitching folders are made (and deskew and rotation forced on) even when a missing image
list turns the stitching off; a local stitching has one try, whatever ``max_trial_num`` says (in
MATLAB the deskews too, from the first stitching on: parity row PL3); the job log folder is
checked with the last data path; the stitched result's ``.tmp`` marker is ``<name>..tmp``.
"""

from __future__ import annotations

import math
import os
import re
import sys
import time
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from petakit5d.core.paths import slash_path
from petakit5d.params import Param, register
from petakit5d.pipeline.filenames import ZARR_FILE_DIFFERS, input_is_zarr, results_there

__all__ = [
    "DESKEW_FORMAT",
    "STITCH_FORMAT",
    "AutomaticProcessingError",
    "automatic_processing",
    "check_resample_setting",
    "task_of",
    "task_string",
]

ARRAY_ID_MODULUS = 5000
DESKEW_MARKER = "deskew_in_progress.tmp"
# the job functions of the strings' MATLAB functions
TASK_FUNCS = {
    "XR_deskewRotateFrame": "petakit5d.deskew_rotate.file:deskew_rotate_file",
    "XR_matlab_stitching_wrapper": "petakit5d.stitch.dataset:stitch_dataset",
}

# XR_microscopeAutomaticProcessing's function strings (lines 527-532 and 649-655), MATLAB's
# quotes undone
DESKEW_FORMAT = (
    "XR_deskewRotateFrame(%s,%.20d,%.20d,'skewAngle',%.20d,"
    "'objectiveScan',%s,'zStageScan',%s,'reverse',%s,'inputAxisOrder','%s',"
    "'outputAxisOrder','%s','FFCorrection',%s,'BKRemoval',%s,'lowerLimit',%.20d,"
    "'constOffset',[%s],'FFImage','%s','BackgroundImage','%s','rotate',%s,"
    "'resampleFactor',[%s],'DSRCombined',%s,'inputBbox',%s,'flipZstack',%s,"
    "'save16bit',%s,'save3DStack',%s,'saveZarr',%s,'uuid','%s')"
)
STITCH_FORMAT = (
    "XR_matlab_stitching_wrapper('%s','%s','ResultDir','%s',"
    "'streaming',%s,'DS',%s,'DSR',%s,'xyPixelSize',%.20d,'dz',%.20d,'skewAngle',%.20d,"
    "'channelPatterns',%s,'ProcessedDirStr','%s',"
    "'axisOrder','%s','dataOrder','%s','resampleType','%s','resampleFactor',[%s],'reverse',%s,"
    "'parseSettingFile',%s,'xcorrShift',%s,'xcorrMode','%s','xyMaxOffset',%s,"
    "'zMaxOffset',%.10f,'edgeArtifacts',%d,'blendMethod','%s',"
    "'outBbox',[%s],'save16bit',%s,'primaryCh','%s','stitchMIP',%s,'onlineStitch',%s,"
    "'zarrFile',%s,'maxTrialNum',%d,'parseCluster',%s,'masterCompute',%s,'jobLogDir','%s',"
    "'mccMode',%s,'configFile','%s','uuid','%s')"
)


class AutomaticProcessingError(ValueError):
    """An error where MATLAB raises one, with its identifier ('' where MATLAB's has none)."""

    def __init__(self, message: str, identifier: str = "") -> None:
        super().__init__(message)
        self.identifier = identifier


def _warn(message: str, identifier: str = "") -> None:
    w = UserWarning(message)
    w.identifier = identifier
    warnings.warn(w, stacklevel=3)


# ---------------------------------------------------------------------------------------------
# values in MATLAB's strings
# ---------------------------------------------------------------------------------------------


def _empty(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return v == ""
    return np.size(np.asarray(v, dtype=object)) == 0


def _string(v: Any) -> str:
    """``string(x)`` of a logical (or of [], which prints nothing)"""
    if _empty(v):
        return ""
    a = np.asarray(v)
    if a.size != 1:
        raise AutomaticProcessingError(
            f"A logical value {v!r} with several elements garbles MATLAB's function string"
        )
    return "true" if bool(a.reshape(-1)[0]) else "false"


def _number(v: Any) -> Any:
    """a numeric MATLAB value for sprintf (a scalar as a Python number, else its array)"""
    if v is None:
        return np.zeros((0, 0))
    a = np.asarray(v)
    if a.dtype.kind == "b":
        a = a.astype(np.float64)
    return a.reshape(-1)[0].item() if a.size == 1 else a


def _mat2str_comma(v: Any) -> str:
    """``mat2str_comma(v)``: ``strrep(mat2str(v), ' ', ',')`` ([] for None)"""
    from petakit5d.core.text import mat2str

    if v is None:
        return "[]"
    a = np.asarray(v)
    if a.dtype.kind == "f" and a.dtype != np.float64:
        a = a.astype(np.float64)
    return mat2str(a).replace(" ", ",")


def _num2str(v: Any, fmt: str) -> str:
    """``num2str(v, fmt)`` of a row ('' for [])"""
    from petakit5d.core.text import num2str

    if v is None or np.size(v) == 0:
        return ""
    a = np.asarray(v, dtype=np.float64)
    if a.ndim > 1 and a.shape[0] > 1:
        raise AutomaticProcessingError(
            f"{v!r}: num2str of a matrix gives several rows, which garble MATLAB's function string"
        )
    return num2str(a.reshape(1, -1), fmt)


def _cell_text(items: Sequence[str]) -> str:
    """``sprintf('{''%s''}', strjoin(items, ''','''))``"""
    return "{'" + "','".join(items) + "'}"


def task_string(fmt: str, *args: Any) -> str:
    """``sprintf(fmt, args...)`` as MATLAB formats the pipeline's strings: one call, so a value
    of several elements takes the conversions after its own, as in MATLAB."""
    from petakit5d.core.text import sprintf

    return sprintf(fmt, *args)


def _split_call(func_str: str) -> tuple[str, list[Any]]:
    from petakit5d.decon.dataset import split_call

    return split_call(func_str)


def task_of(func_str: str) -> Any:
    """The job task of one of the pipeline's function strings: the port's function of the
    string's MATLAB function, with the values MATLAB's evaluation of the string gives (names,
    case, prefixes and conversions through the registry)."""
    from petakit5d.jobs.tasks import Task
    from petakit5d.params.registry import REGISTRY

    name, args = _split_call(func_str)
    spec = REGISTRY.find(name)
    kwargs = spec.bind_matlab(args)
    hook = spec.matlab_in
    if hook is not None:
        kwargs = hook(kwargs)
    return Task(TASK_FUNCS[spec.matlab_name], kwargs=kwargs)


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def check_resample_setting(
    resample_type: str,
    resample: Any,
    objective_scan: bool,
    skew_angle: float,
    xy_pixel_size: float,
    dz: float,
) -> tuple[Any, float]:
    """``XR_checkResampleSetting``: the resample factor (MATLAB's ``[x y z]`` of the deskew,
    as a list; None for a type it doesn't know and no factor) and ``zAniso``. 'given' completes
    one value to three and two to ``[r1 r1 r2]``; 'isotropic' is ``[1 1 1]``; 'xy_isotropic'
    ``[1 1 zf]`` with ``zf`` the ratio that makes the voxels of the rotation isotropic."""
    from petakit5d.matlabcompat import elementary as E

    if objective_scan:
        z_aniso = dz / xy_pixel_size
    else:
        z_aniso = float(E.sind(skew_angle)) * dz / xy_pixel_size
    r = None if resample is None else [float(x) for x in np.asarray(resample).reshape(-1)]
    if resample_type == "given":
        if not r:
            raise AutomaticProcessingError(
                'For resample Type "given", the parameter resample must not be empty!'
            )
        if len(r) == 1:
            r = [r[0]] * 3
        elif len(r) == 2:
            r = [r[0], r[0], r[1]]
    elif resample_type == "isotropic":
        r = [1.0, 1.0, 1.0]
    elif resample_type == "xy_isotropic":
        theta = skew_angle * math.pi / 180
        st = float(E.sin(theta))
        ct = float(E.cos(theta))
        zf = float(E.sqrt((st**2 + z_aniso**2 * ct**2) / (ct**2 + z_aniso**2 * st**2)))
        r = [1.0, 1.0, zf]
    return r, z_aniso


def _batch_exist(path: str) -> bool:
    from petakit5d.jobs.files import batch_file_exist

    return batch_file_exist([path])[0]


def _exist(path: str) -> bool:
    from petakit5d.jobs.files import exist

    return exist(path)


def _touch(path: str) -> None:
    """``fclose(fopen(path, 'w'))``"""
    try:
        with open(path, "w"):
            pass
    except OSError:
        raise AutomaticProcessingError(
            "Invalid file identifier. Use fopen to generate a valid file identifier.",
            "MATLAB:FileIO:InvalidFid",
        ) from None


def _delete(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _make_folder(path: str) -> None:
    from petakit5d.core.paths import mkdir_recursive
    from petakit5d.io.tiff import group_writable

    if not os.path.isdir(path):
        mkdir_recursive(path)
        group_writable(path)


def _remove_folder(path: str) -> None:
    from petakit5d.jobs.publish import remove_path

    if os.path.isdir(path):
        remove_path(path)


def _dir_names(pattern: str) -> list[str]:
    from petakit5d.core.paths import matlab_dir

    return [e.name for e in matlab_dir(pattern)]


def _stitch_prefix(fsname: str) -> str:
    """``fsname(1 : end - 39)``: the name without its msecAbs value and tile fields"""
    return fsname[: max(0, len(fsname) - 39)]


def _pause(seconds: float) -> None:
    from petakit5d.jobs import files

    files._pause(seconds)


def _marker_age(path: str, limit: float) -> float:
    from petakit5d.jobs import files

    return files.marker_age_minutes(path, limit)


def _minutes() -> float:
    """a clock of this computer in minutes (not the files' times, which can come from another
    computer or from before a copy)"""
    return time.monotonic() / 60


def _wait_for_files(groups: list[list[str]], wait_time: float) -> None:
    from petakit5d.jobs import files

    files.wait_for_files(groups, wait_time)


def update_deskew_markers(marker_fullpaths: Sequence[str], fd_inds, deskewing) -> None:
    """The marker of each dataset with a file whose deskewing is pending (written again once
    it is a minute old, so that it stays recent while the jobs wait in the queue); the
    others' removed."""
    ds = [False] * len(marker_fullpaths)
    for d, on in zip(fd_inds, deskewing, strict=True):
        if on:
            ds[int(d)] = True
    for d, fn in enumerate(marker_fullpaths):
        try:
            mtime = os.path.getmtime(fn)
        except OSError:
            mtime = None
        if ds[d]:
            if mtime is None or (time.time() - mtime) / 60 >= 1:
                try:
                    with open(fn, "w"):
                        pass
                except OSError:
                    pass
        elif mtime is not None:
            _delete(fn)


# ---------------------------------------------------------------------------------------------
# the wrapper
# ---------------------------------------------------------------------------------------------


@register(
    "XR_microscopeAutomaticProcessing",
    Param("dataPaths", "@(x) ischar(x) || iscell(x)", "Dataset folder(s) of the same settings."),
    Param(
        "overwrite",
        "@(x) (numel(x) == 1 || numel(x) == 3) && islogical(x)",
        "Remove the results first (one value, or DS, DSR and stitch).",
        convert="same",
    ),
    Param("streaming", "@islogical", "Real-time processing: wait for files still to come."),
    Param("channelPatterns", "@iscell", "Channel identifiers of the files."),
    Param("skewAngle", "@isscalar", "Skew angle (degrees)."),
    Param("dz", "@isscalar", "Scan step (um)."),
    Param("xyPixelSize", "@isscalar", "Pixel size (um)."),
    Param("reverse", "@islogical", "Reverse the z axis."),
    Param("objectiveScan", "@islogical", "Objective scan."),
    Param("zStageScan", "@islogical", "Z stage scan."),
    Param(
        "save16bit",
        "@(x) (numel(x) == 1 || numel(x) == 2) && islogical(x)",
        "uint16 results of deskew/rotation and of stitching.",
        convert="same",
    ),
    Param("dzFromEncoder", "@islogical", "Estimate dz from the encoder positions."),
    Param(
        "zarrFile",
        "@islogical",
        "The files are zarr ([]: the format that is there).",
        matlab_default="false",
        differs=ZARR_FILE_DIFFERS,
    ),
    Param("saveZarr", "@islogical", "Save the results as zarr."),
    Param("save3DStack", "@islogical", "Save the DS and DSR volumes."),
    Param("deskew", "@islogical", "Deskew the files."),
    Param("rotate", "@islogical", "Rotate the deskewed files."),
    Param("stitch", "@islogical", "Stitch the deskewed and rotated files."),
    Param("parseSettingFile", "@islogical", "Flip z stacks after their setting files."),
    Param("flipZstack", "@islogical", "Flip the z stacks."),
    Param("inputAxisOrder", "@ischar", "Axis order of the input.", convert="axis_string"),
    Param("outputAxisOrder", "@ischar", "Axis order of the output.", convert="axis_string"),
    Param("DSRCombined", "@islogical", "Combined deskew and rotation."),
    Param("FFCorrection", "@islogical", "Flat-field correction."),
    Param("BKRemoval", "@islogical", "Background removal in the flat-field correction."),
    Param("lowerLimit", "@isnumeric", "Lowest value of the normalized flat field."),
    Param(
        "constOffset",
        "@(x) isnumeric(x)",
        "Constant offset after the flat field (None: the background).",
        convert="same",
    ),
    Param("FFImagePaths", "@iscell", "Flat-field images, in the order of channel_patterns."),
    Param("backgroundPaths", "@iscell", "Background images, in the order of channel_patterns."),
    Param("resampleType", "@ischar", "'given', 'isotropic' or 'xy_isotropic'.", convert="same"),
    Param(
        "resampleFactor",
        "@isnumeric",
        "Resampling (z, y, x) of the deskew (None: by resample_type).",
        convert="resample_xyz",
    ),
    Param("inputBbox", "@isnumeric", "Box (z0, y0, x0, z1, y1, x1) of the input.", convert="bbox"),
    Param("stitchResultDirName", "@ischar", "Stitching result folder (empty: by blend method)."),
    Param("imageListFullpaths", "@(x) ischar(x) || iscell(x)", "Image list(s), one per dataset."),
    Param(
        "axisOrder",
        "@(x) ischar(x)",
        "Axis order of the stage coordinates ('x,y,z', '-x,y,z', ...).",
        convert="same",
    ),
    Param("blendMethod", "@ischar", "'none', 'feather', 'mean', 'median' or 'max'."),
    Param("xcorrShift", "@islogical", "Register the tiles."),
    Param(
        "xcorrMode",
        "@(x) ismember(lower(x), {'primary', 'primaryfirst', 'all'})",
        "'primaryFirst', 'primary' or 'all'.",
    ),
    Param(
        "xyMaxOffset",
        "@isnumeric",
        "Largest shift in x and y (voxels): one value, or (y, x).",
        convert="per_axis_xyz",
    ),
    Param("zMaxOffset", "@isnumeric", "Largest shift in z (voxels)."),
    Param("edgeArtifacts", "@isnumeric", "Edge erosion of the tiles (voxels)."),
    Param("primaryCh", "@ischar", "The primary channel of the registration."),
    Param(
        "stitchMIP",
        "@(x) isempty(x)  || (islogical(x) && (numel(x) == 1 || numel(x) == 3))",
        "Stitch the tiles' MIPs (flags z, y, x; one value: z).",
        convert="flags_yxz",
    ),
    Param("onlineStitch", "@(x) islogical(x)", "Stitch the tiles there are."),
    Param("generateImageList", "@(x) ischar(x)", "'', 'from_encoder' or 'from_sqlite'."),
    Param("parseCluster", "@islogical", "Process in Slurm jobs."),
    Param("masterCompute", "@islogical", "This process computes tasks too."),
    Param("jobLogDir", "@ischar", "Folder of the job logs."),
    Param("cpusPerTask", "@isnumeric", "CPUs of a job."),
    Param("uuid", "@ischar", "Id of the temporary names."),
    Param("maxTrialNum", "@isnumeric", "Tries per file."),
    Param("unitWaitTime", "@isnumeric", "Minutes a local .tmp marker counts as another's."),
    Param(
        "minModifyTime",
        "@isnumeric",
        "Minutes a file must be unchanged before it is taken (streaming): more than the longest "
        "pause of the program that writes it.",
    ),
    Param("maxModifyTime", "@isnumeric", "Minutes to wait for new files (streaming)."),
    Param("maxWaitLoopNum", "@isnumeric", "Idle rounds before the end (streaming)."),
    Param("mccMode", "@islogical", "MATLAB's compiled mode (MATLAB-only; passed on, ignored)."),
    Param("configFile", "@ischar", "Cluster configuration file."),
    Param(
        "saveProcessedTiles",
        "@(x) isempty(x) || islogical(x)",
        "Passed on to the stitching, for deskewed zarr tiles whose edges it erodes: true writes a "
        "processed copy of each, false never, empty only where it needs them.",
        python_only=True,
    ),
    task="P02",
)
def automatic_processing(
    data_paths,
    *,
    overwrite=False,
    streaming=True,
    channel_patterns=("CamA_ch0", "CamA_ch1", "CamB_ch0"),
    skew_angle=32.45,
    dz=0.5,
    xy_pixel_size=0.108,
    reverse=True,
    objective_scan=False,
    z_stage_scan=False,
    save_16bit=(True, True),
    dz_from_encoder=False,
    zarr_file=None,
    save_zarr=False,
    save_3d_stack=True,
    deskew=True,
    rotate=True,
    stitch=False,
    parse_setting_file=False,
    flip_zstack=False,
    input_axis_order="zyx",
    output_axis_order="zyx",
    dsr_combined=True,
    ff_correction=False,
    bk_removal=False,
    lower_limit=0.4,
    const_offset=None,
    ff_image_paths=("", "", ""),
    background_paths=("", "", ""),
    resample_type="isotropic",
    resample_factor=None,
    input_bbox=None,
    stitch_result_dir_name="",
    image_list_fullpaths="",
    axis_order="xyz",
    blend_method="none",
    xcorr_shift=False,
    xcorr_mode="primaryFirst",
    xy_max_offset=300,
    z_max_offset=50,
    edge_artifacts=2,
    primary_ch="",
    stitch_mip=None,
    online_stitch=False,
    generate_image_list="",
    parse_cluster=True,
    master_compute=True,
    job_log_dir="../job_logs",
    cpus_per_task=1,
    uuid="",
    max_trial_num=3,
    unit_wait_time=1,
    min_modify_time=1,
    max_modify_time=10,
    max_wait_loop_num=10,
    mcc_mode=False,
    config_file="",
    save_processed_tiles=None,
) -> None:
    """Deskew/rotate and stitch the datasets' files (XR_microscopeAutomaticProcessing): see the
    module. Python values: boxes (z0, y0, x0, z1, y1, x1), resample factors (z, y, x), axis
    orders 'zyx', MIP flags (z, y, x)."""
    from petakit5d.core.paths import matlab_sort_key
    from petakit5d.params import matlab_results
    from petakit5d.params.values import to_plain

    m = {k: to_plain(v) for k, v in matlab_results(automatic_processing, dict(locals())).items()}
    m["saveProcessedTiles"] = save_processed_tiles  # (Python-only: not among MATLAB's results)
    paths = m["dataPaths"]
    paths = [paths] if isinstance(paths, str) else [str(p) for p in paths]
    n_given = len(paths)
    # unique: sorted, each once (with its first index)
    uinds = sorted({p: i for i, p in reversed(list(enumerate(paths)))}.values(),
                   key=lambda i: matlab_sort_key(paths[i]))  # fmt: skip
    paths = [paths[i] for i in uinds]
    lists = m["imageListFullpaths"]
    lists = [lists] if isinstance(lists, str) else [str(p) for p in lists]
    # (the image lists in the order of the data paths, as they were given)
    if len(lists) == n_given:
        lists = [lists[i] for i in uinds]

    s = _State(m, paths, lists)
    s.setup()
    s.run()


class _State:
    """XR_microscopeAutomaticProcessing's variables and rounds (MATLAB's names in snake_case;
    values in MATLAB's form, file indices 0-based)"""

    def __init__(self, m: dict[str, Any], paths: list[str], lists: list[str]) -> None:
        self.m = m
        self.paths = paths
        self.lists = lists
        self.nd = len(paths)
        ow = [bool(x) for x in np.atleast_1d(np.asarray(m["overwrite"])).reshape(-1)]
        self.overwrite = ow * 3 if len(ow) == 1 else ow
        self.streaming = bool(m["streaming"])
        if self.streaming and not math.isfinite(float(_number(m["minModifyTime"]))):
            raise AutomaticProcessingError(
                f"min_modify_time is {_number(m['minModifyTime'])}: with streaming no file would "
                "ever be old enough, and the run would not end.",
                "petakit5d:pipeline:badValue",
            )
        from petakit5d.jobs.files import Looks

        self.looks = Looks()  # (the files opened and taken so far)
        # (None with streaming: until the first look that finds files)
        self.find_format = _empty(m["zarrFile"])
        self.zarr_file = None if self.find_format else bool(m["zarrFile"])
        self.steps_seen: set[int] = set()  # (the data paths whose setting file was compared)
        self.channels = [str(c) for c in m["channelPatterns"]]
        self.save16 = [bool(x) for x in np.atleast_1d(np.asarray(m["save16bit"])).reshape(-1)]
        # (one value for both deskew/rotate and stitch)
        if len(self.save16) == 1:
            self.save16 = self.save16 * 2
        self.deskew = bool(m["deskew"])
        self.rotate = bool(m["rotate"])
        self.stitch = bool(m["stitch"])
        self.stitch_off = False  # (asked for, and switched off for want of the image lists)
        self.dsr_combined = bool(m["DSRCombined"])
        self.flip_zstack = bool(m["flipZstack"])
        self.flips_said: set[str] = set()  # (the files named since they have no setting file)
        self.flips_known: dict[str, float] = {}  # (the stage intervals of earlier looks)
        # (local) this round's tiles of volumes that the stitching left for the next one
        self.stitch_waits: set[str] = set()
        self.parse_cluster = bool(m["parseCluster"])
        # the tries of a file's deskew, and of a dataset's stitching (one without jobs, see _file)
        self.max_trial = self.max_stitch = float(_number(m["maxTrialNum"]))
        # (without jobs) files whose stitching is given up as long as their tile isn't there
        self.no_tile: set[int] = set()
        self.mcc_mode = m["mccMode"]
        self.stitch_dir = m["stitchResultDirName"]
        self.axis_order = m["axisOrder"]
        self.resample_type = m["resampleType"]
        self.ext = ".zarr" if m["saveZarr"] else ".tif"
        self.ds_paths: list[str] = []
        self.dsr_paths: list[str] = []
        self.stch_paths: list[str] = []
        self.job_log_dir = m["jobLogDir"]
        self.job_log_fname = ""
        self.job_error_fname = ""

    # -- folders and settings (lines 204-391) ------------------------------------------------
    def setup(self) -> None:
        m = self.m
        nd = self.nd
        last = ""
        for d in range(nd):
            last = self.paths[d]
            if not self.paths[d].endswith("/"):
                self.paths[d] = self.paths[d] + "/"
        if self.streaming:
            for d in range(nd):
                last = self.paths[d]
                _make_folder(last)
        # (MATLAB's strrep of '\\' on Windows; core.paths.slash_path, F10)
        self.paths = [slash_path(p) for p in self.paths]
        self.lists = [slash_path(p) for p in self.lists]
        if not self.streaming:
            self.zarr_file = bool(
                input_is_zarr(
                    self.paths, self.channels, self.zarr_file, needed=not self._made_before()
                )
            )

        if self.parse_cluster:
            from petakit5d.jobs.slurm import check_slurm_cluster

            chk = check_slurm_cluster(last, self.job_log_dir)
            self.parse_cluster = bool(chk.parse_cluster)
            self.job_log_fname = chk.job_log_fname
            self.job_error_fname = chk.job_log_error_fname
        if self.parse_cluster and not m["configFile"]:
            from petakit5d.jobs.config import default_config_file

            m["configFile"] = default_config_file()

        if self.stitch:
            if not self.streaming:
                if len(self.lists) != nd:
                    _warn(
                        "The number of image list files does not match that of the data paths, "
                        "please make sure image list files are provided for each dataset!"
                    )
                    self.stitch = False
                    self.stitch_off = True
                else:
                    for d in range(nd):
                        if not _exist(self.lists[d]):
                            _warn(
                                f"Image list filename {self.lists[d]} does not exist, set stitch "
                                "option as False"
                            )
                            self.stitch = False
                            self.stitch_off = True
                            break
            if self.stitch and not m["save3DStack"] and not self._volumes_saved():
                # (the stitching stopped at the first tile, an empty file: PL9)
                raise AutomaticProcessingError(
                    "With save_3d_stack=False there are no deskewed volumes to stitch (an earlier "
                    "run didn't save them all): set save_3d_stack=True, or stitch=False.",
                    "petakit5d:pipeline:noVolumesToStitch",
                )
            self.deskew = True
            self.rotate = True
            for d in range(nd):
                if not self.stitch_dir:
                    if m["blendMethod"] == "none":
                        self.stitch_dir = "matlab_stitch"
                    else:
                        self.stitch_dir = f"matlab_stitch_{m['blendMethod']}"
                stch = f"{self.paths[d]}/{self.stitch_dir}/"
                if self.overwrite[2]:
                    _remove_folder(stch)
                _make_folder(stch)
                self.stch_paths.append(stch)
            # (MATLAB's check: ~regexpi(...) is false for a match and for none, so it never
            # raises)
            self.axis_order = self.axis_order.replace(" ", "")

        if not self.rotate:
            self.dsr_combined = False
        if self.dsr_combined:
            self.deskew = True
            self.rotate = True

        if self.deskew:
            if not self.dsr_combined:
                for d in range(nd):
                    ds = f"{self.paths[d]}/DS/"
                    if self.overwrite[0]:
                        _remove_folder(ds)
                    _make_folder(ds)
                    self.ds_paths.append(ds)
            if m["FFCorrection"]:
                ffs = list(m["FFImagePaths"])
                bgs = list(m["backgroundPaths"])
                if len(self.channels) != len(ffs) or len(self.channels) != len(bgs):
                    raise AutomaticProcessingError(
                        "The number of channels in channelPatterns does not match the number of "
                        "LS files or Background Files!"
                    )
                for c in range(len(ffs)):
                    if not _exist(ffs[c]):
                        raise AutomaticProcessingError(f"LS Image file {ffs[c]} does not exist!")
                    if not _exist(bgs[c]):
                        # (MATLAB's message names the background an LS image too)
                        raise AutomaticProcessingError(f"LS Image file {bgs[c]} does not exist!")
        else:
            self.rotate = False

        if self.rotate:
            for d in range(nd):
                dsr = f"{self.paths[d]}/DSR/"
                if self.overwrite[1]:
                    _remove_folder(dsr)
                _make_folder(dsr)
                self.dsr_paths.append(dsr)

        rtype = self.resample_type
        if not _empty(m["resampleFactor"]):
            rtype = "given"
        self.resample, _ = check_resample_setting(
            rtype,
            m["resampleFactor"],
            bool(m["objectiveScan"]),
            float(_number(m["skewAngle"])),
            float(_number(m["xyPixelSize"])),
            float(_number(m["dz"])),
        )

        dz = _number(m["dz"])
        if m["dzFromEncoder"] and not self.streaming:
            from petakit5d.stitch.imagelist_generation import estimate_actual_step_size_from_encoder

            self.dz_all = [
                estimate_actual_step_size_from_encoder(self.paths[d], dz=dz) for d in range(nd)
            ]
        else:
            self.dz_all = [dz] * nd

    # -- files ---------------------------------------------------------------------------
    def _made_before(self) -> bool:
        """whether results of an earlier run are there, which this call keeps"""
        blend = self.m["blendMethod"]
        stitched = "matlab_stitch" if blend == "none" else f"matlab_stitch_{blend}"
        names = ("DS", "DSR", self.stitch_dir or stitched)
        return not any(self.overwrite) and results_there(
            [f"{p}{name}" for p in self.paths for name in names]
        )

    def _volumes_saved(self) -> bool:
        """whether an earlier run saved the deskewed volume of every file that is there now, and
        this one keeps them: they can be stitched with ``save_3d_stack`` off, too (row PL9)"""
        from petakit5d.core.paths import fileparts
        from petakit5d.pipeline.filenames import parse_dataset_filenames

        zarr = self.zarr_file
        if zarr is None:
            zarr = input_is_zarr(
                self.paths, self.channels, needed=False, left_out=False, said=False
            )
        if self.overwrite[1] or zarr is None:
            return False
        r = parse_dataset_filenames(
            self.paths, self.channels, False, False, False, [], False, 0, bool(zarr)
        )
        volumes = [
            f"{self.paths[d]}/DSR/{fileparts(x)[1]}{self.ext}"
            for d, x in zip(r.fd_inds, r.fnames, strict=True)
        ]
        # (one that isn't saved is an empty file, for zarr too)
        return bool(volumes) and all(
            os.path.isdir(p) or (os.path.isfile(p) and os.path.getsize(p) > 0) for p in volumes
        )

    def _parse(self):
        from petakit5d.pipeline.filenames import parse_dataset_filenames

        self.looks.begin()
        if self.streaming and self.find_format and self.zarr_file is not False:
            # (the files come later: no error, and no folder is left out; tiffs that come after
            # zarr files are taken from then on, as without zarr files)
            found = input_is_zarr(
                self.paths,
                self.channels,
                needed=False,
                left_out=False,
                said=self.zarr_file is None,
            )
            if self.zarr_file and found is False:
                print(
                    "Tiff files came: from now on they are taken (zarr_file=True takes only the "
                    ".zarr files).",
                    flush=True,
                )
            self.zarr_file = self.zarr_file if found is None else found
        parsed = parse_dataset_filenames(
            self.paths,
            self.channels,
            bool(self.m["parseSettingFile"]),
            self.flip_zstack,
            False,
            [],
            self.streaming,
            float(_number(self.m["minModifyTime"])),
            bool(self.zarr_file),
            looks=self.looks,
            said=self.flips_said,
            known=self.flips_known,
        )
        self._compare_steps(parsed)
        return parsed

    def _compare_steps(self, parsed) -> None:
        """once per data path: its first file's setting file against dz and the flip"""
        from petakit5d.pipeline.settings import warn_of_stage_step

        m = self.m
        if m["objectiveScan"] or m["zStageScan"]:
            return
        for d, first in enumerate(parsed.ftp_inds):
            if first >= 0 and d not in self.steps_seen:
                self.steps_seen.add(d)
                raw = self.paths[d] + parsed.fnames[first]
                warn_of_stage_step(raw, _number(m["dz"]), m["flipZstack"], m["parseSettingFile"])

    # -- the rounds (lines 393-795) --------------------------------------------------------
    def run(self) -> None:
        parsed = self._parse()
        self.fnames = list(parsed.fnames)
        self.fd_inds = [int(v) for v in parsed.fd_inds]
        self.gfnames = [list(g) for g in parsed.gfnames]
        self.partialvols = [bool(v) for v in parsed.partialvols]
        self.data_sizes = [float(v) for v in parsed.data_sizes]
        self.flips = [bool(v) for v in parsed.flip_zstack]
        # the age of each data path's newest files at the start (MATLAB's latest_modify_times, that
        # of the N-th newest file for N channel patterns); 0 once a new file comes
        self.latest = [float(v) for v in parsed.latest_modify_times]
        # the start of the last look for files, and the end of the last one that found new files
        # of a data path or left some out as too recent (minutes)
        self.look = _minutes()
        self.last_new = [self.look] * self.nd
        self.left_out = [bool(v) for v in parsed.left_out]
        n = len(self.fnames)
        self.done = [[False, False] for _ in range(n)]
        self.trials = [[0, 0] for _ in range(n)]
        # how long a tile that was made, and a raw file still needed, are not there (files.overdue)
        self.gone_since: dict[int, tuple[float, float]] = {}
        self.raw_lost: dict[int, tuple[float, float]] = {}
        self.raw_gone: list[int] = []  # the files a round gave up, since they are not there
        # all of the run's: which of their results (deskewed, stitched) were not there
        self.not_there: dict[int, tuple[bool, bool]] = {}
        self.active = [[False, False] for _ in range(n)]
        self.job_ids = [[-1, -1] for _ in range(n)]
        self.wait_loop = 0
        # (streaming) the data paths by their image lists: taken, not there, and there but young
        self.lists_taken: set[int] = set()
        self.no_list: set[int] = set()
        self.young_list: set[int] = set()
        self.list_came: dict[int, float] = {}  # (when each was seen first, _minutes)
        # the most jobs in the queue at once (maxJobNum), and whether steps wait for a place
        self.max_jobs = math.inf
        self.held = False
        if self.parse_cluster:
            from petakit5d.jobs.config import job_limit

            self.max_jobs = job_limit(self.m["configFile"])
        if not self.streaming and not self.stitch:
            for f in range(n):
                self.done[f][1] = True

        self.markers: list[str] = []
        # each file's stitched result's pattern, and the files of each pattern (_volume_deskewed)
        self._pattern_of: list[str] = []
        self._volume_files: dict[str, list[int]] = {}
        mark = None
        if self.parse_cluster:
            from petakit5d.jobs import single

            mark = single.mark()
        if self.parse_cluster and self.stitch:
            self.markers = [p + DESKEW_MARKER for p in self.dsr_paths]
        from contextlib import nullcontext

        from petakit5d.deskew_rotate.file import keep_buffers

        try:
            # locally, the files' deskew and rotation keep their buffers from file to file
            with keep_buffers() if not self.parse_cluster else nullcontext():
                self._rounds()
        finally:
            if self.markers:
                update_deskew_markers(self.markers, [], [])
            if mark is not None:
                from petakit5d.jobs import single

                single.end(mark)

    def settled(self) -> bool:
        # (a stitching without its image list: the run ends as if nothing were left to do)
        return all(
            self.done[f][k] or self._given_up(f, k) or (k == 1 and self.fd_inds[f] in self.no_list)
            for f in range(len(self.fnames))
            for k in (0, 1)
        )

    def _given_up(self, f: int, k: int) -> bool:
        """whether file f's deskew (k = 0) or stitching (1) has no try left and no job; the
        stitching also as long as its deskewed tile isn't there"""
        if k and f in self.no_tile:
            return True
        most = self.max_stitch if k else self.max_trial
        return self.trials[f][k] >= most and not self.active[f][k]

    def _look_for_lists(self, first: bool = False) -> None:
        """(streaming) the data paths whose image list is not there (``no_list``), or still being
        written (``young_list``): their stitching waits for it, as the deskew for tiles (parity row
        PL10). A list that is there at the start is taken as it is, one that came later once it has
        stayed the same for min_modify_time minutes, as a raw file, or, if something keeps changing
        it, as it is once it has been there for as long as such a raw file is held back without a
        word: the run has to end."""
        from petakit5d.jobs import files

        if not (self.streaming and self.stitch) or self.m["generateImageList"]:
            return
        minutes = float(_number(self.m["minModifyTime"]))
        longest = max(files.HELD_TIMES * minutes, files.HELD_MINUTES)
        for d, fn in enumerate(self.lists[: self.nd]):
            if not fn or d in self.lists_taken:
                continue
            there = _batch_exist(fn)
            self.young_list.discard(d)
            if there:
                self.no_list.discard(d)
                # (this first: finished_files would warn that the run waits on)
                held = _minutes() - self.list_came.setdefault(d, _minutes()) >= longest
                if held:
                    print(f"The image list {fn} came at least {longest:g} minutes ago and may "
                          "still be changing: it is read as it is now.", flush=True)  # fmt: skip
                if first or held or files.finished_files([fn], minutes, self.looks)[0]:
                    self.lists_taken.add(d)
                else:
                    self.young_list.add(d)
            else:
                if d not in self.no_list:
                    print(f"The image list {fn} is not there yet: its tiles are stitched once it "
                          "is.", flush=True)  # fmt: skip
                self.no_list.add(d)

    def _files_may_come(self, d: int, max_modify: float) -> bool:
        """(streaming) whether data path d may still get files: it has none yet, or the last
        look left one out as too recent, or a look found a new one, or left one out, in the last
        max_modify minutes. The start counts as such a look unless its newest files were
        max_modify minutes old then, as in MATLAB, which goes by that age at the last look with
        new files for the whole run (parity rows PL1, PL2)"""
        if self.left_out[d]:
            return True
        if self.latest[d] >= max_modify:
            return False
        return d not in self.fd_inds or self.look - self.last_new[d] < max_modify

    def _deskewing(self) -> list[bool]:
        return [not self.done[f][0] and not self._given_up(f, 0) for f in range(len(self.fnames))]

    def _rounds(self) -> None:
        m = self.m
        ts = time.perf_counter()
        marker_time = 0.0
        max_modify = float(_number(m["maxModifyTime"]))
        max_wait_loops = float(_number(m["maxWaitLoopNum"]))
        self._look_for_lists(first=True)
        while not self.settled() or (
            self.streaming
            and (
                len(self.fnames) == 0
                or any(self._files_may_come(d, max_modify) for d in range(self.nd))
                or self.wait_loop < max_wait_loops
            )
        ):
            if self.markers:
                update_deskew_markers(self.markers, self.fd_inds, self._deskewing())
                marker_time = time.perf_counter() - ts
            self.held = False
            self.stitch_waits = set()
            for f in range(len(self.fnames)):
                if self.markers and time.perf_counter() - ts - marker_time >= 60:
                    update_deskew_markers(self.markers, self.fd_inds, self._deskewing())
                    marker_time = time.perf_counter() - ts
                if all(self.done[f]):
                    continue
                self._file(f)
            self._say_gone()

            if not self.parse_cluster and self.stitch:
                # a later file's stitching can finish the dataset of files checked before it
                for f in range(len(self.fnames)):
                    if self.done[f][1]:
                        continue
                    pat = self._stitch_pattern(f)
                    if _dir_names(pat):
                        self.done[f][1] = True

            if not self.settled():
                self.wait_loop = 0
                wait_time = 30.0
                if self.parse_cluster:
                    left = sum(not all(x) for x in self.done)
                    wait_time = min(30.0, max(3.0, 0.3 * left))
                # (while steps wait for a place: on as soon as the result of one job is there)
                running = self._running() if self.held else []
                _wait_for_files([self._awaited(), *running], wait_time)
                if not self.streaming:
                    continue
            elif self.streaming:
                if self.wait_loop < max_wait_loops:
                    self.wait_loop += 1
                # (MATLAB pauses in the first maxWaitLoopNum idle rounds only, and then looks for
                # new files without a pause: parity row PL1)
                _pause(30)
            else:
                break
            self._new_files()
            self._look_for_lists()
        self._report_not_made()

    def _report_not_made(self) -> None:
        """at the end of a run: the files' results not made (given up, or their raw files went)"""
        from petakit5d.core.paths import fileparts
        from petakit5d.jobs import single

        missing = [
            self.not_there.get(f, (not done[0], not done[1])) for f, done in enumerate(self.done)
        ]
        results = []
        for f in range(len(self.fnames)):
            name = f"{fileparts(self.fnames[f])[1]}{self.ext}"
            fd = self.fd_inds[f]
            if missing[f][0]:
                # (what _deskewed looks for: one can be there from an earlier run)
                folders = [] if self.dsr_combined else [self.ds_paths[fd]]
                folders += [self.dsr_paths[fd]] if self.rotate else []
                results += [p + name for p in folders]
        # (a volume's stitched result has the name of its first tile: named by its pattern)
        left = {self._stitch_pattern(f): None for f in range(len(self.fnames)) if missing[f][1]}
        results += [p for p in left if not _dir_names(p)]
        single.report_not_made(
            "The processing ends",
            results,
            self.job_error_fname,
            jobs=self.parse_cluster,
            folders=self.rotate and not self.dsr_combined,
        )
        if self.stitch_off:
            from petakit5d.pipeline import datasets

            # (the warning came when it was switched off, as MATLAB's)
            print(
                "The processing ends: nothing was stitched, for want of the image lists", flush=True
            )
            datasets.count_failed()
        # (the volumes that were not stitched are among the results not made)
        for d in sorted(self.no_list & {self.fd_inds[f] for f, m in enumerate(missing) if m[1]}):
            _warn(
                f"The image list {self.lists[d]} did not come before the streaming run ended: "
                f"nothing was stitched in {self.paths[d]}. Run it again when the list is there; "
                "what was processed is kept.",
                "petakit5d:pipeline:imageListMissing",
            )

    def _stitch_pattern(self, f: int) -> str:
        """the stitched result of a file's volume (a pattern for dir): the file's name up to its
        laser, with any msec field, as the result has the msec field of the volume's first
        tile, which other tiles may not have"""
        from petakit5d.core.paths import fileparts

        fsname = fileparts(self.fnames[f])[1]
        prefix = re.sub(r"_\d+msec\Z", "_*msec", _stitch_prefix(fsname))
        return f"{self.stch_paths[self.fd_inds[f]]}/{prefix}*Abs.zarr"

    def _volume_deskewed(self, f: int) -> bool:
        """whether every listed file of f's volume (the files of its stitched result's pattern)
        is deskewed"""
        while len(self._pattern_of) < len(self.fnames):
            i = len(self._pattern_of)
            p = self._stitch_pattern(i)
            self._pattern_of.append(p)
            self._volume_files.setdefault(p, []).append(i)
        return all(self.done[i][0] for i in self._volume_files[self._pattern_of[f]])

    def _place(self, deskew: bool) -> bool:
        """whether another job may go out under maxJobNum: the files' deskew jobs and the datasets'
        stitching jobs in the queue are fewer. While streaming, a stitching job waits for tiles
        whose deskew has no job yet, so that one deskew job may go out in any case."""
        if math.isinf(self.max_jobs):
            return True
        n = sum(a[0] and not d[0] for a, d in zip(self.active, self.done, strict=True))
        jobs = zip(self.active, self.done, self.fd_inds, strict=True)
        stitching = {fd for a, d, fd in jobs if a[1] and not d[1]}
        free = n + len(stitching) < self.max_jobs or (deskew and self.streaming and n == 0)
        self.held = self.held or not free
        return free

    def _running(self) -> list[list[str]]:
        """the results of each step that has a job"""
        from petakit5d.core.paths import fileparts

        out = []
        for f in range(len(self.fnames)):
            name = f"{fileparts(self.fnames[f])[1]}{self.ext}"
            fd = self.fd_inds[f]
            if self.active[f][0] and not self.done[f][0]:
                folders = [] if self.dsr_combined else [self.ds_paths[fd]]
                folders += [self.dsr_paths[fd]] if self.rotate else []
                out.append([p + name for p in folders])
            if self.active[f][1] and not self.done[f][1]:
                out.append([self._stitch_pattern(f)])
        return out

    def _awaited(self) -> list[str]:
        """the results of the steps still to come, as a round looks for them"""
        from petakit5d.core.paths import fileparts

        out = []
        for f in range(len(self.fnames)):
            coming = [not self.done[f][k] and not self._given_up(f, k) for k in (0, 1)]
            fd = self.fd_inds[f]
            # (nothing is stitched before the image list is there)
            coming[1] = coming[1] and fd not in self.no_list
            if not any(coming):
                continue
            fsname = fileparts(self.fnames[f])[1]
            if coming[0] and not self.dsr_combined and self.ds_paths:
                out.append(f"{self.ds_paths[fd]}{fsname}{self.ext}")
            if coming[0] and self.rotate and self.dsr_paths:
                out.append(f"{self.dsr_paths[fd]}{fsname}{self.ext}")
            if coming[1] and self.stch_paths:
                out.append(self._stitch_pattern(f))
        return out

    def _new_files(self) -> None:
        """the files that came since the last look (streaming)"""
        self.look = _minutes()
        parsed = self._parse()
        self.left_out = [bool(v) for v in parsed.left_out]
        new_names = list(parsed.fnames)
        # (new: no listed file of that name in its data folder)
        listed = set(zip(self.fnames, self.fd_inds, strict=True))
        new = [(x, int(fd)) not in listed for x, fd in zip(new_names, parsed.fd_inds, strict=True)]
        coming = {int(fd) for fd, k in zip(parsed.fd_inds, new, strict=True) if k}
        coming.update(int(d) for d in np.flatnonzero(parsed.left_out))
        self._compare_flips(parsed)
        now = _minutes()
        for d in coming:
            self.last_new[d] = now
            self.latest[d] = 0.0
        if not any(new):
            return
        for i, k in enumerate(new):
            if not k:
                continue
            self.fnames.append(new_names[i])
            self.fd_inds.append(int(parsed.fd_inds[i]))
            self.partialvols.append(bool(parsed.partialvols[i]))
            self.gfnames.append(list(parsed.gfnames[i]))
            self.flips.append(bool(parsed.flip_zstack[i]))
            self.data_sizes.append(float(parsed.data_sizes[i]))
            self.done.append([False, False])
            self.trials.append([0, 0])
            self.active.append([False, False])
            self.job_ids.append([-1, -1])

    def _compare_flips(self, parsed) -> None:
        """(streaming, parse_setting_file) files that came without a setting file and are now known
        to be scanned the other way, by their own late setting file or by the other tiles: flipped
        so if they are not deskewed yet, else named once (parity row PL8)"""
        if not self.m["parseSettingFile"]:
            return
        now = {
            (x, int(fd)): bool(v)
            for x, fd, v in zip(parsed.fnames, parsed.fd_inds, parsed.flip_zstack, strict=False)
        }
        wrong: list[str] = []
        for f, key in enumerate(zip(self.fnames, self.fd_inds, strict=True)):
            if now.get(key, self.flips[f]) == self.flips[f]:
                continue
            started = self.done[f][0] or self.trials[f][0] > 0
            if started and self.deskew:
                wrong.append(self.paths[key[1]] + key[0])
            # (also if it is deskewed: named once)
            self.flips[f] = now[key]
        if wrong:
            from petakit5d.jobs.files import name_some

            _warn(
                f"The setting files that came later give {name_some(wrong)} another scan direction "
                "than its deskew took, so its results are wrong if they are right. Process it "
                "again when the acquisition is done (overwrite=True, streaming=False).",
                "petakit5d:pipeline:lateSettingFile",
            )

    # -- one file --------------------------------------------------------------------------
    def _file(self, f: int) -> None:
        from petakit5d.core.paths import fileparts

        m = self.m
        fname = self.fnames[f]
        fsname = fileparts(fname)[1]
        fd = self.fd_inds[f]
        data_path = self.paths[fd]
        frame = data_path + fname
        if not _exist(frame):
            self._raw_missing(f, fsname, fd)
            return
        self.raw_lost.pop(f, None)
        task_id = (f + 1) % ARRAY_ID_MODULUS
        ds_full = dsr_full = tmp = ""

        if self.deskew:
            if not self.dsr_combined:
                ds_full = f"{self.ds_paths[fd]}{fsname}{self.ext}"
                tmp = f"{self.ds_paths[fd]}/{fsname}.tmp"
            if self.rotate:
                dsr_full = f"{self.dsr_paths[fd]}{fsname}{self.ext}"
                tmp = f"{self.dsr_paths[fd]}/{fsname}.tmp"
            if self._deskewed(ds_full, dsr_full):
                self.done[f][0] = True
                if os.path.isfile(tmp):
                    _delete(tmp)
        else:
            self.done[f][0] = True

        if not self.done[f][0]:
            # (while streaming the rounds go on when a file is given up; a job counts its own tries)
            tried = not self.parse_cluster and self.trials[f][0] >= self.max_trial
            if not tried and not self._deskew(f, frame, data_path, task_id, ds_full, dsr_full, tmp):
                # (a young .tmp marker: another process's file)
                return

        # then stitching
        stch_full = stch_tmp = ""
        found = False
        if self.stitch:
            if self.done[f][1]:
                return
            pattern = self._stitch_pattern(f)
            names = _dir_names(pattern)
            if names:
                found = True
                stch_full = self.stch_paths[fd] + names[0]
                stch_tmp = stch_full[:-4] + ".tmp"
                if _exist(stch_full):
                    self.done[f][1] = True
                    if os.path.isfile(stch_tmp):
                        _delete(stch_tmp)
            gen = m["generateImageList"]
            if self.streaming and gen:
                firsts = [
                    i
                    for i in range(len(self.fnames))
                    if not self.done[i][1] and self.fd_inds[i] == fd
                ]
                if firsts and f == firsts[0]:
                    from petakit5d.stitch import imagelist_generation as G

                    if gen == "from_encoder":
                        self._set_list(
                            fd,
                            G.generate_image_list_from_encoder(
                                data_path, self.dz_all[fd], self.channels
                            ),
                        )
                    elif gen == "from_sqlite":
                        self._set_list(fd, G.generate_image_list_from_sqlite(data_path))
        else:
            self.done[f][1] = True

        if self.done[f][1]:
            return
        if self.parse_cluster or (_exist(frame) and _exist(dsr_full)):
            self.gone_since.pop(f, None)
            if f in self.no_tile:
                # (the tile came after all: the stitching of its dataset has its try again)
                self.no_tile.discard(f)
                for i in range(len(self.fnames)):
                    if self.fd_inds[i] == fd:
                        self.trials[i][1] = 0
        else:
            # (a file whose deskew was given up, or whose tile was removed after it was made, has
            # no tile to stitch: its stitching is given up too, so that the run ends)
            from petakit5d.jobs import files

            if not self.done[f][0]:
                gone = self.trials[f][0] >= self.max_trial
            elif _exist(frame) and _batch_exist(dsr_full):
                # (exist() can miss a tile another node just made: that one is waited for)
                gone = False
                self.gone_since.pop(f, None)
            else:
                gone = files.overdue(self.gone_since, f)
            if gone and f not in self.no_tile:
                what = f"its deskewed tile {dsr_full}" if _exist(frame) else "the file"
                print(
                    f"Warning: the stitching of {data_path}{fname} is given up: {what} is not "
                    "there.",
                    file=sys.stderr,
                    flush=True,
                )
                self.no_tile.add(f)
            return
        if fd in self.no_list or fd in self.young_list:
            return
        # (locally, the dataset's stitching was tried and gave no result)
        if not self.parse_cluster and self.trials[f][1] >= self.max_stitch:
            return
        from petakit5d.stitch.dataset import caller_names_results, tile_key

        if self.stitch_waits and tile_key(frame) in self.stitch_waits:
            return
        if not self.parse_cluster:
            self.mcc_mode = False
            # (MATLAB's maxTrialNum = 1, there for the rest of the call and the deskews too)
            self.max_stitch = 1.0
        func_str = self._stitch_string(fd)
        if self.parse_cluster:
            ds_inds = [i for i in range(len(self.fnames)) if self.fd_inds[i] == fd]
            if any(not self.done[i][0] and self.trials[i][0] == 0 for i in ds_inds):
                return
            first = ds_inds[0]
            if self.job_ids[first][1] <= 0 and not self._place(False):
                return
            mem_factor = 2 if _any_true(m["stitchMIP"]) else 20
            est = self.data_sizes[f] / 2**30 * 2 * mem_factor
            job_id, job_status, submit_status = self._submit(
                func_str, self.job_ids[first][1], (first + 1) % ARRAY_ID_MODULUS, est,
                self.trials[first][1], None,
            )  # fmt: skip
            # one stitching job per dataset: its tries and state are those of all its files
            trials = self.trials[first][1] + submit_status
            for i in ds_inds:
                self.job_ids[i][1] = job_id
                self.trials[i][1] = trials
                self.active[i][1] = submit_status > 0 or job_status >= 0
        else:
            if self._volume_deskewed(f):
                # the stitching of the volume (its tiles all there) needs memory of its own: the
                # files' kept buffers go back first
                from petakit5d.deskew_rotate.file import release_kept_buffers

                release_kept_buffers()
            looks = self.looks if self.streaming else None
            with caller_names_results(looks, self.flips_known) as call:
                self._run_here(func_str)
            self.stitch_waits |= call.waiting
            # a try once the deskew of the dataset's files is done or given up (before, the
            # stitching waits for its tiles), so that a stitching without result isn't run every
            # round; none for a volume that waits for a setting file
            ds_inds = [i for i in range(len(self.fnames)) if self.fd_inds[i] == fd]
            if all(self.done[i][0] or self.trials[i][0] >= self.max_trial for i in ds_inds):
                for i in ds_inds:
                    if not call.waiting or tile_key(data_path + self.fnames[i]) not in call.waiting:
                        self.trials[i][1] += 1
        if found and _exist(stch_full):
            self.done[f][1] = True
            if os.path.isfile(stch_tmp):
                _delete(stch_tmp)

    def _raw_missing(self, f: int, fsname: str, fd: int) -> None:
        """a raw file that is not there: done if its results are; else given up once it has been
        away for files.LATE_FILE_TIME and no job of it is left"""
        from petakit5d.jobs import files, single

        stitched = self.stitch and bool(_dir_names(self._stitch_pattern(f)))
        ds_full = f"{self.ds_paths[fd]}{fsname}{self.ext}" if self.ds_paths else ""
        dsr_full = f"{self.dsr_paths[fd]}{fsname}{self.ext}" if self.dsr_paths else ""
        if stitched or not self.deskew or self._deskewed(ds_full, dsr_full):
            self.done[f][0] = True
        if stitched or not self.stitch:
            self.done[f][1] = True
        if all(self.done[f]):
            return
        first = self.fd_inds.index(fd)
        for k, i in ((0, f), (1, first)):
            job_id = self.job_ids[f][k]
            if self.done[f][k] or job_id <= 0:
                continue
            if single.check_single_job_status(job_id, (i + 1) % ARRAY_ID_MODULUS) >= 0:
                self.raw_lost.pop(f, None)
                return
        if files.overdue(self.raw_lost, f):
            self.not_there[f] = (not self.done[f][0], not self.done[f][1])
            self.done[f] = [True, True]
            self.raw_gone.append(f)

    def _say_gone(self) -> None:
        """one warning per data folder names the raw files that a round gave up"""
        from petakit5d.jobs.files import name_some

        for fd in sorted({self.fd_inds[f] for f in self.raw_gone}):
            names = [self.fnames[f] for f in self.raw_gone if self.fd_inds[f] == fd]
            what = "1 file" if len(names) == 1 else f"{len(names)} files"
            print(
                f"Warning: the processing of {what} of {self.paths[fd]} is given up, since "
                f"{'it is' if len(names) == 1 else 'they are'} not there any more: "
                f"{name_some(names)}.",
                file=sys.stderr,
                flush=True,
            )
        self.raw_gone = []

    def _set_list(self, fd: int, fn: str) -> None:
        while len(self.lists) <= fd:
            self.lists.append("")
        self.lists[fd] = fn

    def _deskewed(self, ds_full: str, dsr_full: str) -> bool:
        # batch_file_exist sees a result another node just made, which exist() can miss
        return (self.dsr_combined or _batch_exist(ds_full)) and (
            not self.rotate or _batch_exist(dsr_full)
        )

    def _deskew(self, f, frame, data_path, task_id, ds_full, dsr_full, tmp) -> bool:
        """the file's deskew (and rotation) here or in its job; False if another process has
        the file (its young .tmp marker)"""
        m = self.m
        ff_image = bg_image = ""
        if m["FFCorrection"]:
            hits = [c in frame for c in self.channels]
            sel = [i for i, h in enumerate(hits) if h]
            if not sel:
                raise AutomaticProcessingError(
                    "Insufficient number of outputs from right hand side of equal sign to "
                    "satisfy assignment.",
                    "MATLAB:needMoreRhsOutputs",
                )
            ff_image = m["FFImagePaths"][sel[0]]
            bg_image = m["backgroundPaths"][sel[0]]
        inputs = [frame]
        if self.partialvols[f]:
            inputs = [data_path + x for x in self.gfnames[f]]
        func_str = task_string(
            DESKEW_FORMAT,
            _cell_text(inputs),
            _number(m["xyPixelSize"]),
            _number(self.dz_all[self.fd_inds[f]]),
            _number(m["skewAngle"]),
            _string(m["objectiveScan"]),
            _string(m["zStageScan"]),
            _string(m["reverse"]),
            m["inputAxisOrder"],
            m["outputAxisOrder"],
            _string(m["FFCorrection"]),
            _string(m["BKRemoval"]),
            _number(m["lowerLimit"]),
            _num2str(m["constOffset"], "%0.10f"),
            ff_image,
            bg_image,
            _string(self.rotate),
            _mat2str_comma(self.resample),
            _string(self.dsr_combined),
            _mat2str_comma(m["inputBbox"]),
            _string(self.flips[f]),
            _string(self.save16[0]),
            _string(m["save3DStack"]),
            _string(m["saveZarr"]),
            m["uuid"],
        )
        if os.path.exists(tmp) or self.parse_cluster:
            if self.parse_cluster:
                if self.job_ids[f][0] <= 0 and not self._place(True):
                    # (its stitching waits too: it has had no try)
                    return True
                if not self.dsr_combined:
                    from petakit5d.tools.memory_estimate import estimate_computing_memory

                    est = float(np.asarray(estimate_computing_memory(frame, ("deskew",))[0])[0])
                else:
                    r = 1.0 if self.resample is None else math.prod(self.resample)
                    est = self.data_sizes[f] / 2**30 * 2 * (7 + 3 / r + self.trials[f][0] * 8)
                # (both results: with one of an earlier run a failed job would count as finished)
                job_id, job_status, submit_status = self._submit(
                    func_str, self.job_ids[f][0], task_id, est, self.trials[f][0],
                    [p for p in (ds_full, dsr_full) if p],
                )  # fmt: skip
                self.job_ids[f][0] = job_id
                self.trials[f][0] += submit_status
                self.active[f][0] = submit_status > 0 or job_status >= 0
            else:
                try:
                    age = _marker_age(tmp, float(_number(m["unitWaitTime"])))
                except OSError:
                    age = math.inf
                if age < float(_number(m["unitWaitTime"])):
                    return False
                _touch(tmp)
        else:
            _touch(tmp)
        if not self.parse_cluster:
            self._run_here(func_str)
            self.trials[f][0] += 1
        if self._deskewed(ds_full, dsr_full):
            self.done[f][0] = True
            if os.path.isfile(tmp):
                _delete(tmp)
        return True

    def _stitch_string(self, fd: int) -> str:
        from petakit5d.stitch.dataset import xy_max_offset_text

        m = self.m
        if len(self.save16) < 2:
            raise AutomaticProcessingError(
                "Index exceeds the number of array elements. Index must not exceed "
                f"{len(self.save16)}.",
                "MATLAB:badsubscript",
            )
        if fd >= len(self.lists):
            raise AutomaticProcessingError(
                "Index exceeds the number of array elements. Index must not exceed "
                f"{len(self.lists)}.",
                "MATLAB:badsubscript",
            )
        mip = m["stitchMIP"]
        func_str = task_string(
            STITCH_FORMAT,
            self.paths[fd],
            self.lists[fd],
            self.stitch_dir,
            _string(self.parse_cluster and self.streaming),
            _string(False),
            _string(True),
            _number(m["xyPixelSize"]),
            _number(self.dz_all[fd]),
            _number(m["skewAngle"]),
            _cell_text(self.channels),
            "DSR",
            self.axis_order,
            ",".join(self._tile_axes()),
            "isotropic",
            _num2str(self._stitch_resample(), "%.10d,").replace(" ", ""),
            _string(m["reverse"]),
            _string(m["parseSettingFile"]),
            _string(m["xcorrShift"]),
            m["xcorrMode"],
            xy_max_offset_text(m["xyMaxOffset"], "%.10f"),
            _number(m["zMaxOffset"]),
            _number(m["edgeArtifacts"]),
            m["blendMethod"],
            "",
            _string(self.save16[1]),
            m["primaryCh"],
            _mat2str_comma(mip),
            _string(m["onlineStitch"]),
            _string(m["saveZarr"]),
            _number(self.max_stitch),
            _string(self.parse_cluster),
            _string(m["masterCompute"]),
            self.job_log_dir,
            _string(self.mcc_mode),
            m["configFile"],
            m["uuid"],
        )
        if m["parseSettingFile"] and self.flip_zstack:
            # (the port's, after MATLAB's string: the direction the deskew gave the tiles whose
            # setting files don't say it, PL8)
            func_str = func_str[:-1] + ",'flipZstack',true)"
        if not _empty(m["saveProcessedTiles"]):
            # (Python-only, when given)
            flag = _string(m["saveProcessedTiles"])
            func_str = f"{func_str[:-1]},'saveProcessedTiles',{flag})"
        return func_str

    def _tile_axes(self) -> str:
        """the axes of the deskewed tiles' arrays, as MATLAB names them (``outputAxisOrder``, by
        default 'yxz')"""
        return "".join(c for c in self.m["outputAxisOrder"].lower() if c in "xyz")

    def _stitch_resample(self) -> Any:
        """the deskew's factor ([x y z]) in the tiles' axis order (by default [y x z]), as the
        stitching reads it"""
        r = self.resample
        if r is not None and np.size(r) == 3:
            v = np.asarray(r, dtype=np.float64).ravel()
            return [float(v["xyz".index(c)]) for c in self._tile_axes()]
        return r

    def _run_here(self, func_str: str) -> None:
        """MATLAB's ``feval(str2func(['@()', func_str]))``"""
        from petakit5d.jobs.tasks import run_record, task_record

        t0 = time.perf_counter()
        run_record(task_record(task_of(func_str), "python"))
        print(f"Elapsed time is {time.perf_counter() - t0:f} seconds.\n", flush=True)

    def _submit(self, func_str, job_id, task_id, mem, trials, output):
        """generic_single_job_submit_wrapper while tries are left, else the last try's
        check_single_job_status; returns (job_id, job_status, submit_status)"""
        from petakit5d.jobs import single

        if trials < self.max_trial:
            try:
                return single.submit_single_job(
                    task_of(func_str),
                    job_id,
                    task_id,
                    job_log_dir=self.job_log_dir,
                    job_log_fname=self.job_log_fname,
                    job_error_fname=self.job_error_fname,
                    master_compute=bool(self.m["masterCompute"]),
                    cpus_per_task=_number(self.m["cpusPerTask"]),
                    mem_allocate=mem,
                    mcc_mode=self.mcc_mode,
                    config_file=self.m["configFile"],
                    output=output,
                )
            except single.JobRefusedError as err:
                # (its tries are used up; the next round sees that it has no job)
                what = output[-1] if output else f"the stitching of file {task_id}'s dataset"
                single.give_up(err, what)
                return job_id, single.GONE, self.max_trial - trials
        return job_id, single.check_single_job_status(job_id, task_id), 0


def _any_true(v: Any) -> bool:
    if v is None:
        return False
    return bool(np.any(np.asarray(v)))
