"""Deconvolution of datasets (``XR_decon_data_wrapper``): every file of the datasets that
matches a channel pattern, deconvolved by ``decon.file.decon_file`` (XR_RLdeconFrame3D) here or
in Slurm jobs.

``decon_dataset`` is XR_decon_data_wrapper.m at the oracle commit:

- **Folders and parameters**: the result folder ``<data path>/<result_dir_name>/`` of each
  dataset (removed first with ``overwrite``), made group-writable, with parameters.mat (v7.3) and
  parameters.json of the call (MATLAB's ``ip.Results``: the values as given, but for the method
  and the iterations, which hold what ran: 'omw' for a method left out and the method's default
  for iterations left out or empty, where MATLAB's hold 'simplified' and 15 or []; parity row DC3).
  parameters.json also holds what the port's options do where it isn't MATLAB's way
  (``fftPadding`` 'mirror', ``gpuSpectra`` 'half', ``edgeFill`` 'mean' or 'lines'), after MATLAB's
  fields (DC6).
- **PSFs**: with ``psf_gen``, each PSF is cleaned and resampled to ``dz`` (psf_gen_new 'masked',
  1.5) and, for methods other than OMW in any case, cropped to its support
  (``crop_psf_support``), then written to ``<result folder>/psfgen/<psf>_<RLMethod>.tif`` of each
  dataset (a temporary name, then a rename). A PSF file that doesn't exist is an error. The
  tasks read that file under the method name as given, whatever its case (parity row DC1).
  MATLAB's crop test is case-sensitive (it crops for 'OMW'), and its tasks look for the
  lower-case name, so on a case-sensitive file system a name such as 'OMW' makes them generate
  their own PSF at ``dz sind(angle)``; ``matlab_quirks`` keeps both.
- **Files**: XR_parseImageFilenames (``pipeline.filenames.parse_dataset_filenames``); a file's PSF,
  background, scale factor and (OMW) Wiener alpha and OTF threshold are those of the first channel
  pattern it matches (``regexpi``); iterations may be given per dataset. Results are
  ``<result folder>/<name>.tif`` (``.zarr`` with ``save_zarr``, forced by the in-place large-file
  method); an existing result is kept.
- **Values in transit**: MATLAB hands each file to XR_RLdeconFrame3D as a function string that it
  evaluates, here and in its jobs, so every number goes through ``sprintf`` (``%.10f`` for the
  pixel size and the z steps, ``%d`` for the background, angle, erosion, iterations, damp and
  scale factors and offset, which keeps 7 significant digits of a non-integer, ``%.20f`` for the
  OMW alpha and threshold, ``mat2str`` for the bounds and sizes). ``frame_task_string`` writes
  that string conversion by conversion and ``frame_task`` reads it back as MATLAB's parser does
  (``params.literal``) and binds it to ``decon_file``'s parameters, so the files get MATLAB's
  values in both modes.
- **First time point** (``edge_erosion`` > 0 with ``erode_by_ftp``, not for large files): the
  first file of each dataset saves its eroded mask (``Masks/<name>_eroded.zarr``; for a
  finished file without its mask a job makes only the mask, and the result is kept, where
  MATLAB deletes it first; parity row DC9), and the others wait for it and use it (their own
  erosion if its size differs, with MATLAB's warning). Once that mask can't come any more (the
  first file's tries are used up, Slurm refuses its job, or the file is gone) and has stayed
  away for two minutes, the files that wait for it are given up with one warning per dataset
  that names them and the reason; MATLAB waits for ever (parity row DC7). A job whose mask is gone
  again fails and is tried again (parity row DC12).
- **Resumed datasets**: existing results are kept whatever made them. If the last call in a result
  folder (its ``parameters.json``) had other settings for results that this call keeps, one
  warning names the folder and the settings that differ
  (``petakit5d:decon:resumedWithOtherSettings``; parity row DC6); MATLAB says nothing.
- **An older mask of the first time point** that isn't of this call's settings is removed before any
  file starts, if the first file is still to be made: the others wait for the new one. MATLAB's take
  the older one (parity row DC8).
- **Local mode** (no Slurm, or ``parse_cluster`` False): each file in turn, with MATLAB's
  ``.tmp`` markers (a marker younger than ``unit_wait_time`` minutes is another process's file),
  up to ``max_trial_num`` tries per file. A call that ends since it finds no GPU leaves none (parity
  row DC13).
- **Cluster mode**: one single job per file (``jobs.single``; never waiting, task runners from
  the second task of a kind, the call's pools ended with it), 10 x 4 bytes per voxel of memory,
  ``config_file``; GPU jobs use ``gpu_config_file`` with at most 4 CPUs (the config's
  ``minCPUNum`` can raise it). Files are done when the result folder's listing has them; a
  file's job is looked at once per round (one squeue for all), its last try is waited for, and
  the wait between rounds is 0.3 s per unfinished file (3 to 30 s), returning within a second of
  the results still to come or of a mask files wait for.
- **Files per job**: with ``task_batch_num`` > 1, or for GPU jobs without it (up to 8 files, as
  long as there are 16 jobs: ``max(1, min(8, files // 16))``), files of the same settings (the
  function string after the file) and size share a job; files submitted again get a job each.
- **OMW on the cluster** (not large files): the back projector of each PSF is made once here,
  before the jobs, from the first dataset with a file of its channel (no figure), and copied to
  the other datasets.
- **In-place large files on the cluster**: a job per volume runs its block jobs (R07's
  ``decon_large_in_place``), with ``in_place_controller_resources`` for its CPUs and memory,
  ``coordinator_nice`` for its priority, the caller's ``master_compute`` (when False; a job
  computes CPU blocks whatever it is, see ``coordinator_computes``) and ``job_log_dir``; a
  volume another call's controller still makes is waited for, without a try. A GPU decon's volume
  of one GPU task (up to 20 batches) has a direct job instead: the GPU job itself, with the GPU
  config file's options, at most its ``maxJobNum`` at once (``_direct_gpu_settings``; its
  ``coordinatorCompute`` false: a controller; parity row J6).

The MATLAB function's quirks are kept (each has a test): the background defaults to 100;
``skew_angle`` reaches the files through ``%d``; ``mask_fullpaths`` empty reaches them as
``{''}``; the job log names come from the last dataset's folder; ``.zarr`` results have the marker
``<name>..tmp``. Where MATLAB's function string would be garbled (a vector where it formats a
scalar, a file of two channels), the port raises ``DeconDatasetError``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import sys
import time
import uuid as _uuid
import warnings
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from petakit5d.decon.defaults import ITERATIONS_DIFFERS, METHOD_DIFFERS
from petakit5d.decon.defaults import resolve as resolve_method
from petakit5d.decon.edges import EDGE_FILL_PARAM
from petakit5d.decon.padding import FFT_PADDING_PARAM
from petakit5d.decon.spectra import GPU_SPECTRA_PARAM
from petakit5d.params import Param, register
from petakit5d.pipeline.filenames import ZARR_FILE_DIFFERS

__all__ = [
    "FRAME_FORMAT",
    "DeconDatasetError",
    "decon_dataset",
    "frame_task",
    "frame_task_string",
    "split_call",
]

# the job's function (XR_RLdeconFrame3D)
FRAME_FUNC = "petakit5d.decon.file:decon_file"
FRAME_NAME = "XR_RLdeconFrame3D"
ARRAY_ID_MODULUS = 5000
# files per GPU job without task_batch_num: at most 8, while there are 16 jobs
AUTO_BATCH_MAX = 8
AUTO_BATCH_JOBS = 16
# CPUs of a GPU job (with a GPU config file)
GPU_JOB_CPUS = 4
# the job of an in-place volume that is one GPU task is its GPU job, where the GPU config file has
# no coordinatorCompute (parity row J6)
DIRECT_GPU_JOBS = True

# XR_decon_data_wrapper's function string of a file (lines 547-555), MATLAB's quotes undone
FRAME_FORMAT = (
    "XR_RLdeconFrame3D('%s',%.10f,%.10f,'%s','PSFfile','%s',"
    "'dzPSF',%.10f,'background',[%d],'skewAngle',%d,'flipZstack',%s,"
    "'edgeErosion',%d,'ErodeMaskfile','%s','SaveMaskfile',%s,'Rotate',%s,"
    "'deconIter',%d,'RLMethod','%s','wienerAlpha',%.20f,'OTFCumThresh',%.20f,"
    "'hannWinBounds',%s,'skewed',[%s],'debug',%s,'saveStep',%d,'psfGen',%s,'saveZarr',%s,"
    "'parseCluster',%s,'parseParfor',%s,'GPUJob',%s,'save16bit',%s,"
    "'largeFile',%s,'largeMethod','%s','batchSize',%s,'blockSize',%s,"
    "'dampFactor',%d,'scaleFactor',[%d],'deconOffset',%d,'maskFullpaths',%s,"
    "'uuid','%s','cpusPerTask',%d,'mccMode',%s,'configFile','%s','GPUConfigFile','%s')"
)
# the values of the conversions, in order (s: text, l: string() of a logical or [])
FRAME_FIELDS = (
    ("frame", "s"),
    ("xy_pixel_size", "n"),
    ("dz", "n"),
    ("decon_path", "s"),
    ("psf", "s"),
    ("dz_psf", "n"),
    ("background", "n"),
    ("skew_angle", "n"),
    ("flip_zstack", "l"),
    ("edge_erosion", "n"),
    ("erode_mask", "s"),
    ("save_maskfile", "l"),
    ("rotate", "l"),
    ("decon_iter", "n"),
    ("rl_method", "s"),
    ("wiener_alpha", "n"),
    ("otf_cum_thresh", "n"),
    ("hann_win_bounds", "s"),
    ("skewed", "l"),
    ("debug", "l"),
    ("save_step", "n"),
    ("psf_gen", "l"),
    ("save_zarr", "l"),
    ("parse_cluster", "l"),
    ("parse_parfor", "l"),
    ("gpu_job", "l"),
    ("save_16bit", "l"),
    ("large_file", "l"),
    ("large_method", "s"),
    ("batch_size", "s"),
    ("block_size", "s"),
    ("damp_factor", "n"),
    ("scale_factor", "n"),
    ("decon_offset", "n"),
    ("mask_fullpaths", "s"),
    ("uuid", "s"),
    ("cpus_per_task", "n"),
    ("mcc_mode", "l"),
    ("config_file", "s"),
    ("gpu_config_file", "s"),
)
_CONVERSION = re.compile(r"%[-+ 0#]*\d*(?:\.\d+)?[a-zA-Z]")


class DeconDatasetError(ValueError):
    """An error where MATLAB raises one, with its identifier ('' where MATLAB's has none)."""

    def __init__(self, message: str, identifier: str = "") -> None:
        super().__init__(message)
        self.identifier = identifier


def _warn(message: str, identifier: str = "") -> None:
    w = UserWarning(message)
    w.identifier = identifier
    warnings.warn(w, stacklevel=3)


# ---------------------------------------------------------------------------------------------
# the function string of a file and its values
# ---------------------------------------------------------------------------------------------


def _pieces(fmt: str) -> list[str]:
    """the format cut after each conversion's literal text: one conversion per piece"""
    out, start = [], 0
    for m in _CONVERSION.finditer(fmt):
        nxt = _CONVERSION.search(fmt, m.end())
        end = nxt.start() if nxt else len(fmt)
        out.append(fmt[start:end])
        start = end
    return out


_FRAME_PIECES = _pieces(FRAME_FORMAT)


def _matlab_string(v: Any) -> str:
    """``string(x)`` of a logical (or of [], which prints nothing)"""
    if v is None or (isinstance(v, (list, tuple, np.ndarray)) and np.size(v) == 0):
        return ""
    a = np.asarray(v)
    if a.size != 1:
        raise DeconDatasetError(
            f"A logical value {v!r} with several elements garbles MATLAB's function string"
        )
    return "true" if bool(a.reshape(-1)[0]) else "false"


def _scalar_number(name: str, v: Any) -> float | int | bool:
    a = np.asarray(v)
    if a.size != 1 or a.dtype.kind not in "biuf":
        raise DeconDatasetError(
            f"{name}: {v!r} is not one number; in MATLAB's function string it would shift the "
            "values after it (MATLAB's files would get other parameters)"
        )
    x = a.reshape(-1)[0]
    return bool(x) if a.dtype.kind == "b" else x.item()


def frame_task_string(values: dict[str, Any]) -> str:
    """XR_decon_data_wrapper's function string of a file, ``sprintf`` of ``FRAME_FORMAT``:
    ``values`` has the keys of ``FRAME_FIELDS`` (texts already in MATLAB's form: mat2str of the
    bounds and sizes, the masks' cell text). Each conversion is formatted with its own value, as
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
        raise DeconDatasetError(f"Not a function call: {func_str}")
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
    """The job task of a function string of XR_RLdeconFrame3D: ``decon_file`` with the values
    MATLAB's evaluation of the string gives (names, case and conversions through the registry)."""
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
    """``strrep(mat2str(v), ' ', ',')``"""
    from petakit5d.core.text import mat2str

    return mat2str(np.asarray(v, dtype=np.float64)).replace(" ", ",")


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _as_list(x: Any) -> list[Any]:
    if x is None:
        return []
    if isinstance(x, (str, os.PathLike)):
        return [os.fspath(x)]
    return [os.fspath(e) if isinstance(e, os.PathLike) else e for e in x]


def _vector(x: Any) -> np.ndarray:
    return np.atleast_1d(np.asarray(x, dtype=np.float64)).reshape(-1)


def _per_channel(x: Any, n_channels: int) -> np.ndarray:
    """MATLAB's ``x * ones(1, numel(channelPatterns))`` for a scalar with several channels"""
    v = _vector(x)
    if n_channels > 1 and v.size == 1:
        v = np.full(n_channels, v[0])
    return v


def _pick(v: np.ndarray, mapping: list[bool], what: str):
    """``v(psfMapping)``: the value of the file's channel (one, or MATLAB's string garbles)"""
    sel = [v[i] for i, m in enumerate(mapping) if m]
    if len(mapping) > v.size and any(mapping[v.size :]):
        raise DeconDatasetError(
            f"Index exceeds the number of array elements. Index must not exceed {v.size}.",
            "MATLAB:badsubscript",
        )
    if len(sel) != 1:
        raise DeconDatasetError(
            f"The file matches {len(sel)} channel patterns: its {what} would be several values "
            "in MATLAB's function string"
        )
    x = float(sel[0])
    return int(x) if x.is_integer() and abs(x) < 2**53 else x


def _listing(folder: str) -> set[str]:
    """the names in a folder (MATLAB's dir: results are moved into place under their final
    names, so a listed name is a finished result)"""
    try:
        return set(os.listdir(folder))
    except OSError:
        return set()


def _in_listing(path: str) -> bool:
    from petakit5d.core.paths import fileparts

    folder, name, ext = fileparts(path)
    return (name + ext) in _listing(folder or ".")


def _exist(path: str) -> bool:
    from petakit5d.jobs.files import exist

    return exist(path)


def _touch(path: str) -> None:
    with open(path, "w"):
        pass


def _delete(path: str) -> None:
    """MATLAB's ``delete``: a file is removed; a folder stays, with MATLAB's warning"""
    if os.path.isdir(path):
        _warn(
            f"'{path}' is a directory.  Use rmdir to delete directories.",
            "MATLAB:DELETE:DirectoryDeletion",
        )
    else:
        # (another process of the call may remove it first)
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def _msize(shape: Sequence[int]) -> list[int]:
    """getImageSize's [y x z] of a (z, y, x) size"""
    s = [int(v) for v in shape]
    if len(s) >= 3:
        return [s[1], s[2], s[0], *s[3:]]
    return s


def _channel_hits(path: str, patterns: Sequence[str]) -> list[bool]:
    """``~cellfun(@isempty, regexpi(path, patterns))``"""
    from petakit5d.pipeline.filenames import matlab_regex

    return [matlab_regex(p, True).search(path) is not None for p in patterns]


def _save_parameters(decon_path: str, pr: dict[str, Any], own: dict[str, Any]) -> None:
    """parameters.mat and parameters.json (MATLAB's); ``own``: the port's options of this call
    (``_own_settings``), after MATLAB's fields in parameters.json"""
    from petakit5d.core.textfiles import write_json_file
    from petakit5d.io import write_mat

    write_mat(decon_path + "/parameters.mat", {"pr": pr})
    write_json_file({**pr, **own}, decon_path + "/parameters.json")


# ---------------------------------------------------------------------------------------------
# a dataset resumed with other settings (parity row DC6)
# ---------------------------------------------------------------------------------------------

# the parameters.json settings that a file's result depends on (MATLAB's names): of the call, one
# per channel (with its value where none is given), and those of one method or mode only
_CALL_SETTINGS = (
    "dz", "dzPSF", "xyPixelSize", "skewAngle", "save16bit", "edgeErosion", "dampFactor",
    "deconOffset", "flipZstack", "parseSettingFile", "psfGen", "maskFullpaths", "deconRotate",
    "largeFile",
)  # fmt: skip
_CHANNEL_SETTINGS = {"psfFullpaths": None, "background": 100, "scaleFactor": 1}
_OMW_SETTINGS = ("hannWinBounds", "skewed")
_OMW_CHANNEL_SETTINGS = {"wienerAlpha": None, "OTFCumThresh": None}
_LARGE_SETTINGS = ("largeMethod", "batchSize")
# the port's own options, with the values that are MATLAB's way: recorded when a call's differ (else
# the file is MATLAB's, byte for byte), so a record without one ran MATLAB's way, or is of a version
# that didn't record them
_OWN_SETTINGS = {"fftPadding": "none", "gpuSpectra": "full", "edgeFill": "none"}


# the reads of a parameters.json that isn't whole, and the seconds between them
PARAMETER_READS = 5
PARAMETER_PAUSE = 0.2


def _own_settings(
    method: str, gpu_job: bool, fft_padding: Any, gpu_spectra: Any, edge_fill: Any
) -> dict[str, str]:
    """what the port's options do in a call (the defaults resolved), where it isn't MATLAB's way;
    ``gpu_spectra`` does nothing on the CPU"""
    from petakit5d.decon import edges, padding, spectra

    did = (
        padding.resolve(fft_padding, method),
        spectra.resolve(gpu_spectra, method) if gpu_job else "full",
        edges.resolve(edge_fill),
    )
    pairs = zip(_OWN_SETTINGS.items(), did, strict=True)
    return {name: v for (name, matlabs), v in pairs if v != matlabs}


def _read_parameters(decon_path: str) -> dict[str, Any] | None:
    """the settings that the last call left in a result folder (None: none that can be read)"""
    for _ in range(PARAMETER_READS):
        try:
            with open(decon_path + "/parameters.json", encoding="utf-8") as f:
                pr = json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, RecursionError):
            # (another process of the call may be writing it)
            time.sleep(PARAMETER_PAUSE)
            continue
        return pr if isinstance(pr, dict) else None
    return None


# the settings that the first time point's mask depends on, beside its raw file
_MASK_SETTINGS = ("edgeErosion", "flipZstack", "parseSettingFile")


def _masks_there(decon_path: str) -> dict[str, os.stat_result]:
    """the masks of first time points in a result folder, as they are now"""
    out = {}
    for name in sorted(_listing(f"{decon_path}Masks")):
        if name.endswith("_eroded.zarr"):
            with contextlib.suppress(OSError):
                out[name] = os.lstat(f"{decon_path}Masks/{name}")
    return out


# the port's field of parameters.json for the masks of other settings that a call keeps, as their
# first files have results (DC8): {mask: its settings, and "time", which tells one made since}
_OLDER_MASKS = "olderMasks"


def _mask_records(old: dict[str, Any] | None, masks: dict[str, os.stat_result]) -> dict[str, Any]:
    """the older masks that the last call recorded, those of them that are still there"""
    said = (old or {}).get(_OLDER_MASKS)
    return {
        k: r
        for k, r in (said.items() if isinstance(said, dict) else ())
        if k in masks and isinstance(r, dict) and r.get("time") == str(masks[k].st_mtime_ns)
    }


def _same_mask_settings(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return all(_one_form(k, a.get(k)) == _one_form(k, b.get(k)) for k in _MASK_SETTINGS)


def _uses_mask(pr: dict[str, Any]) -> bool:
    """whether a call erodes with the first time point's mask"""
    erodes = any(float(v) > 0 for v in _items(pr.get("edgeErosion")))
    return bool(erodes and pr.get("erodeByFTP") and not pr.get("largeFile"))


def _kept_mask(
    records: dict[str, Any],
    masks: dict[str, os.stat_result],
    old: dict[str, Any] | None,
    new: dict[str, Any],
    raw: str,
    files: Sequence[str],
    decon_path: str,
    ext: str,
) -> None:
    """Brings ``records`` (``_mask_records``) up to date for the mask of a dataset's first file
    (``raw``), if it has a result and so keeps its mask, and warns of missing results that an older
    mask erodes where DC6's warning doesn't, as the last call had this one's settings or was for
    other channels"""
    name = os.path.splitext(os.path.basename(raw))[0]
    listing, there = _listing(decon_path), f"{name}_eroded.zarr" in masks
    if old is None or not there or name + ext not in listing:
        return
    name += "_eroded.zarr"
    new = {**new, "edgeErosion": np.asarray(new["edgeErosion"]).tolist()}
    hit = any(_channel_hits(raw, [str(c) for c in _items(old.get("channelPatterns"))]))
    if name not in records and hit and _uses_mask(old):
        records[name] = {k: old.get(k) for k in _MASK_SETTINGS}
        records[name]["time"] = str(masks[name].st_mtime_ns)
    if name not in records or _same_mask_settings(records[name], new):
        records.pop(name, None)
        return
    n = sum(os.path.splitext(f)[0] + ext not in listing for f in files)
    if n and _uses_mask(new) and (not hit or _same_mask_settings(old, new)):
        made = ", ".join(f"{k} {_setting_text(records[name].get(k))}" for k in _MASK_SETTINGS)
        _warn(
            f"{n} missing results in {decon_path} are eroded with the older mask {name}, made with "
            f"other settings ({made}), as its file has its result: if the mask is removed, the "
            "next call makes it with its own settings.",
            "petakit5d:decon:olderMask",
        )


def _remove_older_mask(
    masks: dict[str, os.stat_result],
    old: dict[str, Any] | None,
    new: dict[str, Any],
    raw: str,
    decon_path: str,
    ext: str,
) -> None:
    """Removes the mask of a dataset's first file (``raw``) that is still to be made (without a
    result) if it isn't of this call: the last call there (parameters ``old``) had other settings
    for it, was for other channels or left none that can be read, or the raw file is newer. Else
    the other files would start with the older mask, before the first file's job replaces it
    (parity row DC8).

    ``masks`` (``_masks_there``) is of before ``old`` was read, and this call records its settings
    after this: another process of the same call submits its jobs after it recorded them, so a mask
    that one of these made is not in ``masks`` unless ``old`` has the same settings. A mask that
    took the place of the one in ``masks`` since is kept."""
    from petakit5d.core.textfiles import jsonencode
    from petakit5d.jobs import publish

    fsname = os.path.splitext(os.path.basename(raw))[0]
    st = masks.get(f"{fsname}_eroded.zarr")
    # (a call that doesn't erode with it removes it too: it would pass for one of this call later)
    used = new.get("erodeByFTP") and not new.get("largeFile")
    new = json.loads(jsonencode({k: new.get(k) for k in _MASK_SETTINGS}))
    erodes = any(float(v) > 0 for v in _items(new["edgeErosion"]))
    if st is None or not erodes or fsname + ext in _listing(decon_path):
        return
    mask = f"{decon_path}Masks/{fsname}_eroded.zarr"
    if old is None:
        why = "the settings it was made with are not known"
    elif not any(_channel_hits(raw, [str(c) for c in _items(old.get("channelPatterns"))])):
        # (each channel with a call of its own: the record says nothing about this one's mask)
        why = "the last call was for other channels"
    elif other := [
        f"{k} {_setting_text(old[k]) if k in old else 'not recorded'} (now {_setting_text(new[k])})"
        for k in _MASK_SETTINGS
        if k not in old or _one_form(k, old[k]) != _one_form(k, new[k])
    ]:
        why = "the last call had other settings: " + ", ".join(other)
    elif _newer_raw(raw, mask, st):
        why = "its raw file has changed since"
    else:
        return
    # (renamed away first, so that no reader sees a part of it)
    away = f"{mask}_{_uuid.uuid4().hex[:8]}"
    try:
        if not publish._is_same(mask, st):
            return
        os.rename(mask, away)
    except OSError as e:
        if os.path.isdir(mask):
            _warn(f"The older mask {mask} can't be removed ({e}): other files may start with it.")
        return
    if not publish._is_same(away, st) and publish.rename_no_replace(away, mask):
        # (another process had just replaced it)
        return
    publish.remove_path(away)
    again = " and made again with its file" if used else ""
    print(f"The mask {mask} is removed{again}, since {why}.", flush=True)


def _newer_raw(raw: str, mask: str, st: os.stat_result) -> bool:
    """whether a raw file was written after its mask (``st``: as it was found), by the time of the
    storage (the modification time that a copy keeps can be older)"""
    from petakit5d.jobs.files import change_time_ns

    try:
        # (Windows' stat has no change time; a mask replaced since is newer than the one found)
        made = change_time_ns(mask, follow=False) if os.name == "nt" else st.st_ctime_ns
        return change_time_ns(raw) > made
    except OSError:
        return False


def _items(v: Any) -> list[Any]:
    return v if isinstance(v, list) else [] if v is None else [v]


def _one_form(name: str, v: Any) -> Any:
    """a setting's value in one form: files by their real path without empty names, a list of one
    value (the pixel size as (0.1, 0.1)) as that value"""
    v = _items(v)
    if name in ("psfFullpaths", "maskFullpaths"):
        v = [os.path.realpath(x) for x in v if isinstance(x, str) and x]
    return v[0] if v and all(x == v[0] for x in v) else v


def _file_settings(pr: dict[str, Any], path: str, channel: str) -> dict[tuple[str, str], Any]:
    """{(setting, channel or ''): value} for the files of a dataset folder and a channel in a call
    with parameters ``pr``; a setting that isn't recorded, or not for this folder or channel, is
    left out"""
    out: dict[tuple[str, str], Any] = {}
    channels = _items(pr.get("channelPatterns"))
    if channel not in channels:
        return out
    k = channels.index(channel)
    method = str(pr.get("RLMethod")).lower()
    names = list(_CALL_SETTINGS)
    per_channel = dict(_CHANNEL_SETTINGS)
    if method == "omw":
        names += _OMW_SETTINGS
        per_channel.update(_OMW_CHANNEL_SETTINGS)
    if pr.get("largeFile"):
        names += _LARGE_SETTINGS
    if pr.get("edgeErosion"):
        names.append("erodeByFTP")
    out["RLMethod", ""] = method
    iters = _items(pr.get("deconIter"))
    folders = [os.path.realpath(str(p)) for p in _items(pr.get("dataPaths"))]
    path = os.path.realpath(path)
    if len(iters) == 1:
        out["deconIter", ""] = iters[0]
    elif len(iters) == len(folders) and path in folders:
        out["deconIter", ""] = iters[folders.index(path)]
    for name in names:
        if name in pr:
            out[name, ""] = _one_form(name, pr[name])
    for name, default in per_channel.items():
        if name in pr:
            v = _items(pr[name]) or [default]
            if len(v) == 1 and name != "psfFullpaths":
                v = v * len(channels)
            if k < len(v) and v[k] is not None:
                out[name, channel] = _one_form(name, v[k])
    for name, matlabs in _OWN_SETTINGS.items():
        # (on the CPU the spectra are half ones whatever the option says)
        if name != "gpuSpectra" or pr.get("GPUJob"):
            out[name, ""] = pr.get(name, matlabs)
    return out


def _setting_text(v: Any) -> str:
    if isinstance(v, str):
        return f"'{v}'"
    if isinstance(v, list):
        return "[" + ", ".join(_setting_text(x) for x in v) + "]"
    return json.dumps(v)


def _files_are_zarr(
    data_paths: Any, channel_patterns: Any, zarr_file: Any, result_dir: str, overwrite: Any
) -> bool:
    """whether the files are zarr (``pipeline.filenames.input_is_zarr``; parity row PL5): no
    files at all are an error, unless results of an earlier call are there and kept"""
    from petakit5d.pipeline.filenames import input_is_zarr, results_there

    paths = _as_list(data_paths)
    kept = not np.any(overwrite) and results_there([f"{p}/{result_dir}" for p in paths])
    channels = [str(c) for c in _as_list(channel_patterns)]
    return bool(input_is_zarr(paths, channels, zarr_file, needed=not kept))


def _other_settings(
    before: Sequence[dict[str, Any] | None],
    paths: Sequence[str],
    decon_paths: Sequence[str],
    channels: Sequence[str],
    fnames: Sequence[str],
    fd_inds: Sequence[int],
    ftp_inds: Sequence[int],
    ext: str,
    records: Sequence[dict[str, dict[str, Any]]],
) -> str:
    """the text of the warning that results of this call's files exist already, in folders whose
    last call (parameters ``before``) had other settings for them; '' if there are none.
    ``records``: the older masks that the last calls recorded (``_mask_records``)"""
    folders = []
    for d, old in enumerate(before):
        new = _read_parameters(decon_paths[d])
        files = [fnames[i] for i in range(len(fnames)) if fd_inds[i] == d]
        if old is None or new is None or not files:
            continue
        listing = _listing(decon_paths[d])
        kept = [f for f in files if os.path.splitext(f)[0] + ext in listing]
        # (each file's channel: the first pattern that it matches)
        of = [([*_channel_hits(paths[d] + f, channels), True]).index(True) for f in kept]
        found: dict[tuple[str, str], list[str]] = {}  # (setting, its values) -> channels
        n_other = 0
        for k, c in enumerate(channels):
            n = of.count(k)
            was, now = (_file_settings(p, paths[d], c) for p in (old, new))
            # (their defaults follow the method, which is named then)
            other = [
                key
                for key in now
                if key in was
                and was[key] != now[key]
                and (
                    key[0] not in ("fftPadding", "gpuSpectra")
                    or was["RLMethod", ""] == now["RLMethod", ""]
                )
            ]
            if not n or not other:
                continue
            n_other += n
            for name, ch in other:
                unknown = name in _OWN_SETTINGS and name not in old
                text = _setting_text(was[name, ch]) + (" or not recorded" if unknown else "")
                text += f" (now {_setting_text(now[name, ch])})"
                found.setdefault((name, text), []).extend([ch] if ch else [])
        if found:
            names = [
                f"{name} {text}" + (f" for {', '.join(chs)}" if chs else "")
                for (name, text), chs in found.items()
            ]
            folders.append(
                f"{decon_paths[d]} ({n_other} of {len(files)} results exist): {', '.join(names)}"
            )
            # (a first file that has its result keeps its mask, DC8)
            first = fnames[ftp_inds[d]]
            mask = f"{decon_paths[d]}Masks/{os.path.splitext(first)[0]}_eroded.zarr"
            made = records[d].get(os.path.basename(mask))
            if (
                any(name in _MASK_SETTINGS for name, _ in found)
                and new.get("erodeByFTP")
                and not new.get("largeFile")
                and any(float(v) > 0 for v in _items(new.get("edgeErosion")))
                and first in kept
                and len(kept) < len(files)
                and os.path.isdir(mask)
                and not (made and _same_mask_settings(made, new))
            ):
                folders[-1] += (
                    f" (the missing ones are eroded with the older mask {mask}; if it is "
                    "removed, the next call makes it with its own settings)"
                )
    if not folders:
        return ""
    return (
        "Existing results are kept, and only the missing ones are made with this call's settings. "
        "The last call there had others, so the kept results may differ from the new ones: "
        + "; ".join(folders)
        + ". To have one set of results, use the settings the kept ones were made with, or make "
        "all again (overwrite, or another result_dir_name)."
    )


def _write_psfgen(psf: np.ndarray, final: str, uuid_name: str) -> None:
    """writetiff to the temporary name, then movefile onto the final name"""
    from petakit5d.io import write_tiff

    write_tiff(np.ascontiguousarray(psf), uuid_name)
    os.replace(uuid_name, final)


def _copy_into_place(src: str, dst: str, uuid: str) -> None:
    root, ext = os.path.splitext(dst)
    tmp = f"{root}_{uuid}{ext}"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _read_single(fn: str) -> np.ndarray:
    from petakit5d.core import dtypes
    from petakit5d.io import read_tiff

    return np.ascontiguousarray(dtypes.single(read_tiff(fn)))


def _in_place_resources(
    size, kw: dict[str, Any], block_mem: float | None = None
) -> tuple[float, float]:
    from petakit5d import decon

    return decon.in_place_controller_resources(
        size, kw["batch_size"], kw["block_size"], block_mem=block_mem, **kw["opts"]
    )


def _direct_gpu_settings(s: dict[str, Any]) -> dict[str, Any] | None:
    """The GPU jobs' settings (the framework's parameters with the GPU config file's values) if the
    job of an in-place volume of one GPU task is that GPU job (J6); None if every volume has a job
    that submits its GPU jobs: ``coordinatorCompute`` false in the GPU config file, whole-node GPU
    jobs, a local pool in the volume's job, no GPU config file (nothing says how to get a GPU).
    ``cpu_launch``: the CPU config file's PythonLaunchStr."""
    from petakit5d.jobs import framework

    if not (s["gpu_job"] and s["gpu_config_file"]) or s["static"]["parse_parfor"]:
        return None
    base = {p.python: p.default for p in framework.RUN_TASKS_PARAMS}
    base.update(cpus_per_task=GPU_JOB_CPUS, coordinator_compute=DIRECT_GPU_JOBS)
    gpu = framework.apply_config(base, s["gpu_config_file"])
    if not gpu["coordinator_compute"] or gpu["whole_node_job"]:
        return None
    cpu = framework.apply_config(base, s["config_file"]) if s["config_file"] else base
    return {**gpu, "cpu_launch": cpu["python_launch_str"]}


def _direct_resources(size, kw, block_mem, gpu: dict[str, Any]) -> tuple[float, float]:
    """the CPUs and GB of a volume's direct GPU job: those of its GPU task's job, and at least the
    memory that the merge of the MIPs takes"""
    from petakit5d.jobs.shapes import job_cpus

    # (as the job of a volume that computes a block itself)
    opts = {
        **kw["opts"],
        "gpu_job": False,
        "config_file": "",
        "cpus_per_task": gpu["cpus_per_task"],
    }
    cpus, mem = _in_place_resources(size, {**kw, "opts": opts}, block_mem)
    limits = (gpu["mem_per_cpu"], gpu["min_cpu_num"], gpu["max_cpu_num"])
    # (with SlurmAlternatives the submission shapes the request for each place)
    return cpus if gpu["slurm_alternatives"] else job_cpus(cpus, mem, *limits, True), mem


# ---------------------------------------------------------------------------------------------
# the wrapper
# ---------------------------------------------------------------------------------------------


@register(
    "XR_decon_data_wrapper",
    Param("dataPaths", "@(x) ischar(x) || iscell(x)", "Dataset folder(s)."),
    Param("resultDirName", "@(x) ischar(x)", "Result folder under each dataset."),
    Param("overwrite", "@(x) islogical(x)", "Remove the result folders first (overwrite(1))."),
    Param("channelPatterns", "@iscell", "Channel identifiers of the files to deconvolve."),
    Param("skewAngle", "@isscalar", "Skew angle (degrees)."),
    Param("dz", "@isscalar", "Scan step (um)."),
    Param("xyPixelSize", "@(x) isvector(x) && numel(x) <= 2", "Pixel size (um).", convert="same"),
    Param("save16bit", "@(x) numel(x) == 1 && islogical(x)", "uint16 results.", convert="same"),
    Param("parseSettingFile", "@islogical", "Flip z stacks after their setting files."),
    Param("flipZstack", "@islogical", "Flip the z stacks."),
    Param("background", "@isnumeric", "Background, or one per channel ([]: 100).", convert="same"),
    Param("dzPSF", "@isnumeric", "z step of the PSFs (um)."),
    Param("edgeErosion", "@isnumeric", "Erosion of the edges after the decon (voxels)."),
    Param("erodeByFTP", "@islogical", "Erode with the mask of the first time point."),
    Param("psfFullpaths", "@iscell", "PSF files, in the order of channel_patterns."),
    Param(
        "deconIter",
        "@isnumeric",
        "Iterations, or one per dataset (None: 2 for OMW, 15 for the other methods).",
        matlab_default="15",
        differs=ITERATIONS_DIFFERS,
    ),
    Param(
        "RLMethod",
        "@ischar",
        "'omw', 'simplified' or 'original'.",
        matlab_default="'simplified'",
        differs=METHOD_DIFFERS,
    ),
    Param("wienerAlpha", "@isnumeric", "Wiener alpha (OMW), or one per channel."),
    Param("OTFCumThresh", "@isnumeric", "OTF cumulative sum threshold (OMW), or one per channel."),
    Param("hannWinBounds", "@isnumeric", "Apodization range of the distance matrix (OMW)."),
    Param("skewed", "@(x) isempty(x) || islogical(x)", "PSF in skewed space (None: automatic)."),
    Param("debug", "@islogical", "Save the iterations' estimates."),
    Param("saveStep", "@isnumeric", "Save an estimate every save_step iterations (debug)."),
    Param("psfGen", "@islogical", "Generate clean PSFs (psfgen/)."),
    Param(
        "GPUJob",
        "@islogical",
        "Deconvolve on GPUs (None: outside Slurm mode by itself, where it fits and is faster).",
        matlab_default="false",
        differs="None: in Slurm mode false as MATLAB's; else the GPU where the files fit and it is "
        "faster (parity row DC11)",
    ),
    Param("deconRotate", "@islogical", "Deskew and rotate the results (DSR/)."),
    Param("batchSize", "@isvector", "Batch size (z, y, x) of large files.", convert="size_yxz"),
    Param("blockSize", "@isnumeric", "Chunk size (z, y, x) of zarr results.", convert="size_yxz"),
    Param("largeFile", "@islogical", "Deconvolve the files as large files."),
    Param("largeMethod", "@ischar", "Large-file method: 'inmemory' or 'inplace'."),
    Param(
        "zarrFile",
        "@islogical",
        "The files are zarr ([]: the format that is there).",
        matlab_default="false",
        differs=ZARR_FILE_DIFFERS,
    ),
    Param("saveZarr", "@islogical", "Save the results as zarr."),
    Param("dampFactor", "@isnumeric", "Damp factor of the results."),
    Param("scaleFactor", "@isnumeric", "Scale factor, or one per channel ([]: 1)."),
    Param("deconOffset", "@isnumeric", "Offset of the results.", convert="same"),
    Param("maskFullpaths", "@iscell", "2D masks (xy, xz, yz) of the regions to deconvolve."),
    Param("parseCluster", "@islogical", "Deconvolve the files in Slurm jobs."),
    Param("parseParfor", "@islogical", "Use a local pool (large files)."),
    Param("masterCompute", "@islogical", "Passed to the in-place files' tasks."),
    Param("jobLogDir", "@ischar", "Folder of the job logs."),
    Param("cpusPerTask", "@isnumeric", "CPUs of a file's job."),
    Param("taskBatchNum", "@isnumeric", "Files per job (None: automatic for GPU jobs)."),
    Param("uuid", "@ischar", "Id of the temporary names (empty: a new one)."),
    Param("unitWaitTime", "@isnumeric", "Minutes a local .tmp marker counts as another's."),
    Param("maxTrialNum", "@isnumeric", "Tries per file."),
    Param("mccMode", "@islogical", "MATLAB's compiled mode (MATLAB-only; passed on, ignored)."),
    Param("configFile", "@ischar", "Cluster configuration file."),
    Param("GPUConfigFile", "@ischar", "Cluster configuration file of the GPU jobs."),
    Param(
        "matlab_quirks",
        None,
        "MATLAB's PSFs: the generated PSF cropped by a case-sensitive test ('OMW' is cropped, "
        "'omw' not), and looked for in the tasks under the lower-case method name, without it "
        "(a method name not in lower case on a case-sensitive file system) RLdecon's own at dz "
        "sind(SkewAngle) instead of the wrapper's, and any OMW back projector in psfgen/ "
        "reused (decon.md DC1).",
        python_only=True,
    ),
    FFT_PADDING_PARAM,
    GPU_SPECTRA_PARAM,
    EDGE_FILL_PARAM,
    keep_unmatched=True,
    task="R06",
)
def decon_dataset(
    data_paths,
    *,
    result_dir_name="matlab_decon",
    overwrite=False,
    channel_patterns=("CamA_ch0", "CamA_ch1", "CamB_ch0"),
    skew_angle=32.45,
    dz=0.5,
    xy_pixel_size=0.108,
    save_16bit=True,
    parse_setting_file=False,
    flip_zstack=False,
    background=None,
    dz_psf=0.1,
    edge_erosion=0,
    erode_by_ftp=True,
    psf_fullpaths=("", "", ""),
    decon_iter=None,
    rl_method="omw",
    wiener_alpha=0.005,
    otf_cum_thresh=0.9,
    hann_win_bounds=(0.8, 1.0),
    skewed=None,
    debug=False,
    save_step=5,
    psf_gen=True,
    gpu_job=None,
    decon_rotate=False,
    batch_size=(1024, 1024, 1024),
    block_size=(256, 256, 256),
    large_file=False,
    large_method="inmemory",
    zarr_file=None,
    save_zarr=False,
    damp_factor=1,
    scale_factor=None,
    decon_offset=0,
    mask_fullpaths=(),
    parse_cluster=True,
    parse_parfor=False,
    master_compute=True,
    job_log_dir="../job_logs",
    cpus_per_task=2,
    task_batch_num=None,
    uuid="",
    unit_wait_time=1,
    max_trial_num=3,
    mcc_mode=False,
    config_file="",
    gpu_config_file="",
    matlab_quirks: bool = False,
    fft_padding: str | None = None,
    gpu_spectra: str | None = None,
    edge_fill: str | None = None,
) -> None:
    """Deconvolve the datasets' files (XR_decon_data_wrapper): see the module. Sizes in
    (z, y, x)."""
    # (the method's default and its iterations, DC3: resolved before the parameters are recorded)
    rl_method, decon_iter = resolve_method(rl_method, decon_iter)
    zarr_file = _files_are_zarr(
        data_paths, channel_patterns, zarr_file, result_dir_name or "matlab_decon", overwrite
    )
    values = dict(locals())
    from petakit5d.decon import edges, spectra
    from petakit5d.decon.padding import check_fft_padding

    fft_padding = check_fft_padding(fft_padding)
    gpu_spectra = spectra.check_gpu_spectra(gpu_spectra, rl_method)
    edge_fill = edges.check_edge_fill(edge_fill, rl_method)
    from petakit5d.core.ids import get_uuid
    from petakit5d.io.tiff import group_writable
    from petakit5d.jobs.publish import remove_path
    from petakit5d.params import matlab_results
    from petakit5d.params.values import to_plain
    from petakit5d.pipeline.filenames import parse_dataset_filenames
    from petakit5d.pipeline.settings import warn_of_stage_step

    pr = {k: to_plain(v) for k, v in matlab_results(decon_dataset, values).items()}
    if np.size(gpu_job) == 0:
        gpu_job = None
    if not uuid:
        uuid = get_uuid()
    paths = _as_list(data_paths)
    channels = [str(c) for c in _as_list(channel_patterns)]
    psfs = [str(p) for p in _as_list(psf_fullpaths)]
    masks = [str(m) for m in _as_list(mask_fullpaths)]
    nd = len(paths)
    nch = len(channels)
    last_path = paths[-1] if paths else ""
    # (MATLAB's filesep; '/' on every system, F10)
    paths = [p if p.endswith(("/", os.sep)) else p + "/" for p in paths]

    iters = _vector(decon_iter)
    iters = iters if iters.size == nd else np.full(nd, iters[0] if iters.size else np.nan)
    ow = [bool(v) for v in np.atleast_1d(np.asarray(overwrite)).reshape(-1)]
    ow = ow * 2 if len(ow) == 1 else ow
    alphas = _per_channel(wiener_alpha, nch)
    threshs = _per_channel(otf_cum_thresh, nch)
    bgs = _per_channel(100 if background is None or np.size(background) == 0 else background, nch)
    scales = _per_channel(
        1 if scale_factor is None or np.size(scale_factor) == 0 else scale_factor, nch
    )
    method = str(rl_method)

    job_log_fname = job_error_fname = ""
    if parse_cluster:
        from petakit5d.jobs.slurm import check_slurm_cluster

        check = check_slurm_cluster(last_path, job_log_dir)
        parse_cluster = bool(check.parse_cluster)
        job_log_fname, job_error_fname = check.job_log_fname, check.job_log_error_fname
    if parse_cluster:
        from petakit5d.jobs.config import default_config_file, gpu_config, warn_no_gpu

        # (without config files the environment's; before the parameters' record they are as given)
        if gpu_job:
            gpu_config_file = gpu_config(gpu_config_file, config_file)
            warn_no_gpu(gpu_config_file)
        config_file = config_file or default_config_file()

    decon_name = result_dir_name or "matlab_decon"
    decon_paths = []
    before = []  # (the settings of the last call in each folder)
    there = []  # (the masks in each folder)
    for d in range(nd):
        decon_path = f"{paths[d]}{decon_name}/"
        if ow[0] and os.path.isdir(decon_path):
            remove_path(decon_path)
        if not os.path.isdir(decon_path):
            os.makedirs(decon_path, exist_ok=True)
            group_writable(decon_path)
        decon_paths.append(decon_path)
        # (in this order: see _remove_older_mask)
        there.append(_masks_there(decon_path))
        before.append(_read_parameters(decon_path))

    if large_file and large_method == "inplace":
        save_zarr = True

    parsed = parse_dataset_filenames(
        paths, channels, parse_setting_file, flip_zstack, True, decon_paths, False, 1, zarr_file
    )
    by = {}  # (the device recorded for datasets that this call makes nothing of)
    if gpu_job is None:
        gpu_job, by, text = _auto_gpu(
            paths, decon_paths, parsed, before, channels, psfs, method, iters, bgs,
            cluster=parse_cluster, marker_minutes=float(unit_wait_time),
            ext=".zarr" if save_zarr else ".tif",
            erosion=float(_vector(edge_erosion)[0]), offset=decon_offset, debug=bool(debug),
            fft_padding=fft_padding, gpu_spectra=gpu_spectra, edge_fill=edge_fill,
            batches=(batch_size, block_size if large_method == "inplace" else None)
            if large_file else None,
            psf={"psf_gen": bool(psf_gen), "dz_psf": dz_psf, "dz": dz},
        )  # fmt: skip
        pr["GPUJob"] = gpu_job  # (what the files get: a call that goes on with them reads it)
        if text:
            _warn(text, "petakit5d:decon:resumedOnOtherDevice")
    if gpu_job:
        # (a default that isn't MATLAB's is named in the tasks' function strings, DC4)
        gpu_spectra = spectra.named(gpu_spectra, rl_method)
    recorded = [_mask_records(old, masks) for old, masks in zip(before, there, strict=True)]
    for d in range(nd):
        first = int(parsed.ftp_inds[d]) if parsed.fnames else -1
        records = dict(recorded[d])
        if first >= 0:
            raw = paths[d] + parsed.fnames[first]
            ext = ".zarr" if save_zarr else ".tif"
            # (the mask's own settings go before those of the last call)
            mask = os.path.splitext(os.path.basename(raw))[0] + "_eroded.zarr"
            was = before[d] and {**before[d], **records.get(mask, {})}
            _remove_older_mask(there[d], was, pr, raw, decon_paths[d], ext)
            files = [f for f, i in zip(parsed.fnames, parsed.fd_inds, strict=True) if i == d]
            _kept_mask(records, there[d], before[d], pr, raw, files, decon_paths[d], ext)
            warn_of_stage_step(raw, dz, flip_zstack, parse_setting_file)
        gpu = by.get(d, bool(gpu_job))
        own = _own_settings(str(rl_method), gpu, fft_padding, gpu_spectra, edge_fill)
        if records:
            own[_OLDER_MASKS] = records
        _save_parameters(decon_paths[d], {**pr, "GPUJob": gpu} if d in by else pr, own)

    fnames = list(parsed.fnames)
    fd_inds = [int(v) for v in parsed.fd_inds]
    flips = [bool(v) for v in parsed.flip_zstack]
    ftp_inds = [int(v) for v in parsed.ftp_inds]
    mask_paths = list(parsed.mask_fullpaths)
    n_files = len(fnames)
    other = _other_settings(
        before, paths, decon_paths, channels, fnames, fd_inds, ftp_inds,
        ".zarr" if save_zarr else ".tif", recorded,
    )  # fmt: skip
    if other:
        _warn(other, "petakit5d:decon:resumedWithOtherSettings")

    # (after the warning: a call that ends here has recorded its settings, so the next one with
    # them has nothing to warn of)
    _generate_psfs(
        psfs, paths, decon_name, method, dz_psf, dz, psf_gen, uuid, matlab_quirks=matlab_quirks
    )

    if parse_cluster and method == "omw" and not large_file:
        _premake_backprojectors(
            psfs, channels, paths, fnames, fd_inds, decon_name, method, alphas, threshs,
            skewed, hann_win_bounds, psf_gen, uuid,
        )  # fmt: skip

    loop = _Loop(
        n_files=n_files,
        max_trial_num=max_trial_num,
        parse_cluster=parse_cluster,
    )
    static = {
        "xy_pixel_size": xy_pixel_size,
        "dz": dz,
        "dz_psf": dz_psf,
        "skew_angle": skew_angle,
        "edge_erosion": edge_erosion,
        "rotate": decon_rotate,
        "rl_method": method,
        "hann_win_bounds": _hann_text(hann_win_bounds),
        "skewed": skewed,
        "debug": debug,
        "save_step": save_step,
        "psf_gen": psf_gen,
        "save_zarr": save_zarr,
        "parse_cluster": parse_cluster,
        "parse_parfor": parse_parfor,
        "gpu_job": gpu_job,
        "save_16bit": save_16bit,
        "large_file": large_file,
        "large_method": large_method,
        "batch_size": _mat2str_commas(_size_matlab(batch_size)),
        "block_size": _mat2str_commas(_size_matlab(block_size)),
        "damp_factor": damp_factor,
        "decon_offset": decon_offset,
        "mask_fullpaths": "{'" + "','".join(masks) + "'}",
        "uuid": uuid,
        "cpus_per_task": cpus_per_task,
        "mcc_mode": mcc_mode,
        "config_file": config_file,
        "gpu_config_file": gpu_config_file,
    }
    settings = {
        "paths": paths,
        "decon_paths": decon_paths,
        "fnames": fnames,
        "fd_inds": fd_inds,
        "flips": flips,
        "ftp_inds": ftp_inds,
        "mask_paths": mask_paths,
        "channels": channels,
        "psfs": psfs,
        "iters": iters,
        "alphas": alphas,
        "threshs": threshs,
        "bgs": bgs,
        "scales": scales,
        "method": method,
        "static": static,
        "edge_erosion": float(_vector(edge_erosion)[0]),
        "erode_by_ftp": bool(erode_by_ftp),
        "large_file": bool(large_file),
        "in_place": bool(large_file) and large_method == "inplace",
        "save_zarr": bool(save_zarr),
        "zarr_file": bool(zarr_file),
        "gpu_job": bool(gpu_job),
        "master_compute": bool(master_compute),
        "job_log_dir": job_log_dir,
        "job_log_fname": job_log_fname,
        "job_error_fname": job_error_fname,
        "cpus_per_task": cpus_per_task,
        "config_file": config_file,
        "gpu_config_file": gpu_config_file,
        "task_batch_num": task_batch_num,
        "unit_wait_time": float(unit_wait_time),
        "uuid": uuid,
        "mcc_mode": mcc_mode,
        "save_16bit": bool(save_16bit),
        "batch_size": batch_size,
        "block_size": block_size,
        "matlab_quirks": bool(matlab_quirks),
        "fft_padding": fft_padding,
        "gpu_spectra": gpu_spectra,
        "edge_fill": edge_fill,
    }
    loop.run(settings)


def _auto_gpu(
    paths, decon_paths, parsed, before, channels, psfs, method, iters, bgs, *, cluster,
    marker_minutes, ext, erosion, offset, batches, psf, **options,
) -> tuple[bool, dict[int, bool], str]:  # fmt: skip
    """``gpu_job=None`` (parity row DC11, ``decon.auto_gpu``): False with Slurm jobs, else the
    choice, with its line; the device recorded for the datasets without a file to make; and the
    text of the warning that others go on on the other device"""
    from petakit5d.decon import auto_gpu
    from petakit5d.decon.large import border_psf, border_size
    from petakit5d.io import get_image_dtype, get_image_size

    names, of = list(parsed.fnames), [int(v) for v in parsed.fd_inds]
    missing, begun = auto_gpu.files_to_make(paths, decon_paths, names, of, ext, marker_minutes)
    files = [paths[of[i]] + names[i] for i in missing]
    done = set(range(len(paths))) - {of[i] for i in missing}
    said = {d: (before[d] or {}).get("GPUJob") for d in done}
    by = {d: v for d, v in said.items() if isinstance(v, bool)}
    try:
        sizes = [] if cluster else [tuple(int(v) for v in get_image_size(f)[:3]) for f in files]

        def need() -> int:
            """of the largest file of each channel and class (a PSF of its own, or a spectrum)"""
            largest: dict[Any, tuple[int, str, Any]] = {}
            for f, size in zip(files, sizes, strict=True):
                c = ([*_channel_hits(f, channels), True]).index(True)
                n = int(np.prod(size, dtype=np.int64))
                if n > largest.get((c, size[1:]), (0,))[0]:
                    largest[c, size[1:]] = (n, f, size)
            out = 0
            for (c, _), (_, f, size) in largest.items():
                border = (0, 0, 0)
                if batches is not None or (options["edge_fill"] or "none") != "none":
                    border = border_size(border_psf(psfs[c], None, **psf).shape, erosion)
                out = max(out, auto_gpu.gpu_need(
                    size, get_image_dtype(f), method=method.lower(), border=border,
                    mask=erosion > 0 or bool(np.any(np.asarray(offset) != 0)), batches=batches,
                    background=bgs[c] if c < len(bgs) else None, **options,
                ))  # fmt: skip
            return out

        choice = auto_gpu.Choice(False, "") if cluster else auto_gpu.choose(
            method=method, sizes=sizes, iterations=[float(iters[of[i]]) for i in missing],
            need=need, kept=auto_gpu.kept_on(before, begun),
        )  # fmt: skip
    except Exception as e:  # noqa: BLE001 (a file or PSF that can't be read: its decon says why)
        choice = auto_gpu.Choice(False, f"what the GPU needs isn't known ({type(e).__name__}: {e})")
    auto_gpu.say(choice)
    return choice.gpu, by, auto_gpu.mixed(before, begun, decon_paths, choice.gpu)


def _size_matlab(v: Any) -> np.ndarray:
    """a (z, y, x) size (or a scalar) as MATLAB's [y x z]"""
    a = _vector(v)
    if a.size == 3:
        return a[[1, 2, 0]]
    return a


def _hann_text(v: Any) -> str:
    from petakit5d.core.text import mat2str_comma

    return mat2str_comma(np.asarray(v, dtype=np.float64))


def _generate_psfs(
    psfs, paths, decon_name, method, dz_psf, dz, psf_gen, uuid, matlab_quirks=False
) -> None:
    """the generated PSFs of each dataset (psfgen/<psf>_<RLMethod>.tif; the tasks make a missing
    one with the same function, rl_file.make_task_psf); cropped for methods other than OMW in
    any case, or with ``matlab_quirks`` MATLAB's case-sensitive test (DC1)"""
    from petakit5d.core.paths import fileparts
    from petakit5d.decon.rl_file import wrapper_psf

    for fn in psfs:
        if not _exist(fn):
            raise DeconDatasetError(f"PSF file {fn} does not exist!")
        if not psf_gen:
            continue
        print(f"PSF generation for {fn} ...", flush=True)
        fsn = fileparts(fn)[1]
        psf = wrapper_psf(_read_single(fn), dz_psf, dz, method, matlab_quirks=matlab_quirks)
        for data_path in paths:
            final = f"{data_path}/{decon_name}/psfgen/{fsn}_{method}.tif"
            _write_psfgen(psf, final, f"{data_path}/{decon_name}/psfgen/{fsn}_{uuid}.tif")
        print("Done!\n", flush=True)


def _premake_backprojectors(
    psfs, channels, paths, fnames, fd_inds, decon_name, method, alphas, threshs, skewed,
    hann_win_bounds, psf_gen, uuid,
) -> None:  # fmt: skip
    """the OMW back projector of each PSF, made once before the jobs (as the jobs get the
    parameters from the function string), copied to the other datasets by the names of its
    files (``omw_backprojector_files``' second output)"""
    from petakit5d.core.paths import fileparts
    from petakit5d.core.text import mat2str_comma, through_text
    from petakit5d.decon.backprojector import omw_backprojector_files
    from petakit5d.io import get_image_size
    from petakit5d.params.literal import str2num
    from petakit5d.params.values import to_python

    hann = to_python(str2num(mat2str_comma(np.asarray(hann_win_bounds, dtype=np.float64)))[0])
    hann = list(hann) if isinstance(hann, tuple) else [hann]
    for p in range(min(len(psfs), len(channels))):
        psf_fn = psfs[p]
        fsn = fileparts(psf_fn)[1]
        alpha = float(through_text(float(alphas[p]), "%.20f"))
        thresh = float(through_text(float(threshs[p]), "%.20f"))
        names: list[str] = []
        src = ""
        for d, data_path in enumerate(paths):
            full = [data_path + fnames[i] for i in range(len(fnames)) if fd_inds[i] == d]
            hits = [_channel_hits(f, [channels[p]])[0] for f in full]
            if not any(hits):
                continue
            first = full[hits.index(True)]
            psfgen_path = f"{data_path}/{decon_name}/psfgen/"
            psf = _read_single(f"{psfgen_path}/{fsn}_{method}.tif" if psf_gen else psf_fn)
            # RLdecon crops a PSF larger than the data first
            if any(
                a > b for a, b in zip(_psf_size3(psf), _size3(get_image_size(first)), strict=False)
            ):
                continue
            os.makedirs(psfgen_path, exist_ok=True)
            if not src:
                # without the figure, as in the cluster jobs; the names of its files for the
                # other datasets
                names = omw_backprojector_files(
                    psf, psfgen_path, fsn, alpha, thresh, skewed, hann, psf_fn, False
                ).fsns
                src = psfgen_path
            elif not os.path.exists(psfgen_path + names[0]):
                # the same PSF and parameters as in the first dataset
                for name in names:
                    if os.path.exists(src + name):
                        _copy_into_place(src + name, psfgen_path + name, uuid)


def _psf_size3(psf: np.ndarray) -> tuple[int, int, int]:
    """size(psf, 1 : 3) as (z, y, x)"""
    s = psf.shape
    return (1, s[0], s[1]) if psf.ndim == 2 else (s[0], s[1], s[2])


def _size3(size: Sequence[int]) -> tuple[int, ...]:
    s = tuple(int(v) for v in size)
    return s[:3]


def _mark(c: dict[str, Any], limit: float) -> bool:
    """take a file: make its ``.tmp`` marker and keep the marker's time (``_ours``). False where
    another process has the file, whose marker is younger than ``limit`` minutes. One of two
    processes that look at once gets the file, as in ``jobs.framework``"""
    from petakit5d.jobs.files import marker_age_minutes

    try:
        with open(c["tmp_marker"], "x"):
            pass
    except FileExistsError:
        try:
            young = marker_age_minutes(c["tmp_marker"], limit) < limit
        except FileNotFoundError:
            return False  # (gone since: that process is done with the file, the next round looks)
        if young:
            return False
        _touch(c["tmp_marker"])
    _keep_time(c)
    return True


def _keep_time(c: dict[str, Any]) -> None:
    from petakit5d.jobs.files import marker_time

    c["marked"] = None
    with contextlib.suppress(OSError):
        c["marked"] = marker_time(c["tmp_marker"])


def _ours(c: dict[str, Any]) -> bool:
    """whether a file's marker is still the one that this process wrote (as ST7)"""
    from petakit5d.jobs.files import marker_time

    try:
        return marker_time(c["tmp_marker"]) == c["marked"]
    except OSError:
        return False


def _unmark(c: dict[str, Any]) -> None:
    """remove a file's marker, unless another process has written it since"""
    # (one that can't be removed hides no error of the call)
    with contextlib.suppress(OSError):
        if _ours(c):
            os.remove(c["tmp_marker"])


@contextlib.contextmanager
def _marked(files: list[dict[str, Any]]) -> Iterator[None]:
    """the decon of ``files``, whose ``.tmp`` markers this process wrote. If it ends since there is
    no GPU to use, the markers go: every file would end so, and the next call would wait for a
    process that is gone. After another error they stay, as MATLAB's: other runs go on with the
    next files."""
    from petakit5d.gpu.device import NoUsableGPUError

    try:
        yield
    except NoUsableGPUError:
        for c in files:
            _unmark(c)
        raise


class _NextFiles:
    """The files that go on in one ``decon_file`` call of a local GPU run (``file.NEXT_FILES``), so
    that each is read during the decon of the one before (a call per file never does): those of
    ``waiting`` with the first one's settings and size, up to AUTO_BATCH_MAX in all. Each is taken
    (``take``: its ``.tmp`` marker) only when the one before it starts, so that another process
    that does the same dataset still gets its share."""

    def __init__(self, first: dict[str, Any], waiting: list[dict[str, Any]], take: Any) -> None:
        self.waiting, self.take = waiting, take
        self.key = first["key"]
        self.taken = [first]
        self.started = 0

    def _coming(self) -> list[dict[str, Any]]:
        return [c for c in self.waiting if c["key"] == self.key]

    def starts(self, fn: str) -> None:
        # (its marker's age counts from here, as a file's that has a call of its own; one that
        # another process has taken over since stays that process's)
        self.started += 1
        c = self.taken[self.started - 1]
        if self.started > 1 and _ours(c):
            _touch(c["tmp_marker"])
            _keep_time(c)

    def next(self) -> str | None:
        if len(self.taken) >= AUTO_BATCH_MAX:
            return None
        for c in self._coming():
            self.waiting.remove(c)
            if self.take(c):
                self.taken.append(c)
                return c["frame"]
        return None

    def left(self) -> int:
        return min(AUTO_BATCH_MAX - len(self.taken), len(self._coming()))


class _Loop:
    """XR_decon_data_wrapper's rounds over the files"""

    def __init__(self, *, n_files: int, max_trial_num: float, parse_cluster: bool) -> None:
        self.n = n_files
        self.max_trial = float(max_trial_num)
        self.cluster = parse_cluster
        self.done = [False] * n_files
        self.trials = [0] * n_files
        self.job_ids = [-1] * n_files
        self.job_task_ids = [0] * n_files
        self.active = [False] * n_files
        self.other_writer = [False] * n_files
        self.refused = [False] * n_files  # given up, since Slurm refuses their jobs
        # (files.overdue) by dataset: how long no mask can come any more
        self.mask_lost: dict[int, tuple[float, float]] = {}
        self.mask_given_up: set[int] = set()  # the datasets whose files that waited are given up
        # the first files that have a result but no mask, which their job makes (parity row DC9)
        self.mask_only: set[int] = set()
        self.kept_said: set[int] = set()  # those named, whose result is of before this call
        # how long a file without a result is not there
        self.raw_lost: dict[int, tuple[float, float]] = {}
        self.raw_gone: set[int] = set()  # the files given up, since they are not there
        self.psf_shapes: dict[str, tuple[int, ...]] = {}  # (the borders' PSFs)
        self.gpu: dict[str, Any] | None = None  # the GPU jobs' settings, if volumes may be direct
        self.direct: dict[int, bool] = {}
        self.held = False  # files wait for a place under their config file's maxJobNum

    def tries(self, f: int) -> float:
        """the most jobs of a file; for a volume with direct GPU jobs as many as its controllers
        submitted (each one twice the GPU config file's maxTrialNum)"""
        return self.max_trial * (2 * self.gpu["max_trial_num"] if self.direct.get(f) else 1)

    def settled(self) -> bool:
        return all(
            (self.done[i] and i not in self.mask_only)
            or (self.trials[i] >= self.tries(i) and not self.active[i])
            for i in range(self.n)
        )

    def _lacks_mask(self, s: dict[str, Any], f: int) -> bool:
        """whether a file is its dataset's first one, whose mask others need, without that mask"""
        fd = s["fd_inds"][f]
        if f != s["ftp_inds"][fd] or s["large_file"]:
            return False
        if not (s["edge_erosion"] > 0 and s["erode_by_ftp"]):
            return False
        mask = s["mask_paths"][fd] or ""
        return not os.path.isdir(mask) and not (self.cluster and _in_listing(mask))

    def _in_blocks(self, s: dict[str, Any], f: int) -> bool:
        """whether ``decon_file`` deconvolves a file in blocks by its size (its own rule), which
        makes no mask (parity row DC7)"""
        from petakit5d.decon import edges
        from petakit5d.decon import file as DF
        from petakit5d.decon.large import border_size
        from petakit5d.io import get_image_size

        frame = s["paths"][s["fd_inds"][f]] + s["fnames"][f]
        fill = edges.resolve(s["edge_fill"])

        def border():
            return border_size(self._psf_shape(s, frame), s["edge_erosion"])

        try:
            size = tuple(int(v) for v in get_image_size(frame))
            if fill == "none":
                return DF._mem_required(size) > DF.CPU_MAX_MEM
            need = DF._filled_mem_required(fill, border, s["method"], s["fft_padding"])
            return need(size, frame) > DF.CPU_MAX_MEM
        except Exception:  # noqa: BLE001 (the file has gone, or can't be read)
            return False

    def run(self, s: dict[str, Any]) -> None:
        from petakit5d.jobs import single

        mark = single.mark() if self.cluster else None
        try:
            self._rounds(s)
        finally:
            if mark is not None:
                single.end(mark)

    # -- one round ---------------------------------------------------------------------------
    def _rounds(self, s: dict[str, Any]) -> None:
        from petakit5d.core.paths import fileparts
        from petakit5d.jobs import files as F

        n_done = 0
        t0 = time.perf_counter()
        # (the files whose mask is to be made: not one that is there now and goes meanwhile)
        no_mask_yet = {f for f in range(self.n) if self._lacks_mask(s, f)}
        in_place = s["in_place"]
        nice = 0
        controller = None
        if self.cluster and in_place:
            from petakit5d.jobs.coordinator import coordinator_nice

            # (the controllers wait for their block jobs: these go first)
            nice = coordinator_nice()
            controller = {
                "batch_size": s["batch_size"],
                "block_size": s["block_size"],
                "opts": {
                    "save_16bit": s["save_16bit"],
                    "gpu_job": s["gpu_job"],
                    "master_compute": s["master_compute"],
                    "config_file": s["config_file"],
                    "cpus_per_task": s["cpus_per_task"],
                },
            }
            self.gpu = _direct_gpu_settings(s)
        auto_batch = s["task_batch_num"] is None or np.size(s["task_batch_num"]) == 0
        batch_num = 1
        if not auto_batch:
            batch_num = max(1, int(_mround(float(_vector(s["task_batch_num"])[0]))))
        batch_files = (
            self.cluster
            and not s["large_file"]
            and ((auto_batch and s["gpu_job"]) or (not auto_batch and batch_num > 1))
        )
        out_ext = ".zarr" if s["save_zarr"] else ".tif"
        # (locally on the GPU: files in one piece one after another in one call)
        in_runs = not self.cluster and s["gpu_job"] and not s["large_file"]

        while not self.settled():
            runs: list[dict[str, Any]] = []
            cands: list[dict[str, Any]] = []
            listings = [_listing(p) for p in s["decon_paths"]] if self.cluster else []
            awaited: list[str] = []
            # (by dataset: why no mask comes any more, and the files that wait for it)
            no_mask: dict[int, str] = {}
            lost: dict[int, list[int]] = {}
            gone: list[int] = []
            for f in range(self.n):
                # (a finished first file is looked at while its mask is not there)
                if f in self.raw_gone or (self.done[f] and not self._lacks_mask(s, f)):
                    self.mask_only.discard(f)
                    continue
                fname = s["fnames"][f]
                fsname = fileparts(fname)[1]
                fd = s["fd_inds"][f]
                frame = s["paths"][fd] + fname
                task_id = (f + 1) % ARRAY_ID_MODULUS
                decon_path = s["decon_paths"][fd]
                result = f"{decon_path}/{fsname}{out_ext}"
                tmp_marker = result[:-4] + ".tmp"
                rname = fsname + out_ext
                if not _exist(frame):
                    # done if its result is there; else gone once it has been away for
                    # files.LATE_FILE_TIME and no job of it is left
                    if F.batch_file_exist([result])[0] or (self.cluster and rname in listings[fd]):
                        self.done[f] = True
                        if self._job_status(f) < 0:
                            self.mask_only.discard(f)
                    elif self._job_status(f) >= 0:
                        self.raw_lost.pop(f, None)
                    elif F.overdue(self.raw_lost, f):
                        gone.append(f)
                    continue
                self.raw_lost.pop(f, None)
                if _exist(result) or (self.cluster and rname in listings[fd]):
                    self.done[f] = True
                    # (without its mask, the marker may be of a process that makes the mask)
                    if os.path.isfile(tmp_marker) and not self._lacks_mask(s, f):
                        _delete(tmp_marker)
                elif self.refused[f] or (not self.cluster and self.trials[f] >= self.max_trial):
                    # (given up; on the cluster the last job of the others is still looked at)
                    continue

                erode_mask = ""
                save_mask = False
                if s["edge_erosion"] > 0 and s["erode_by_ftp"] and not s["large_file"]:
                    mask_fn = s["mask_paths"][fd] or ""
                    if f == s["ftp_inds"][fd]:
                        save_mask = True
                        # a result without the mask is kept, and the file's job makes only the
                        # mask (decon_file), while there are tries left or the last one's job is
                        # there
                        self.mask_only.discard(f)
                        if (
                            self.done[f]
                            and self._lacks_mask(s, f)
                            and (self.trials[f] < self.max_trial or self._job_status(f) >= 0)
                        ):
                            self.mask_only.add(f)
                            if self.trials[f] == 0 and f not in self.kept_said:
                                # (the last call's record, DC6, can't always tell how it was made)
                                self.kept_said.add(f)
                                print(
                                    f"{result} is there without its mask {mask_fn}: it is kept as "
                                    "it was made, and only the mask is made. If it was made with "
                                    "other settings (without edge_erosion, for example), remove "
                                    "it to have it made again.",
                                    flush=True,
                                )
                        elif self.done[f]:
                            # (its last job has ended: _why_no_mask)
                            self.active[f] = False
                    elif not self.done[f]:
                        erode_mask = mask_fn
                        if not F.batch_file_exist([erode_mask])[0]:
                            if fd not in no_mask:
                                no_mask[fd] = self._why_no_mask(s, fd)
                            if not no_mask[fd]:
                                self.mask_lost.pop(fd, None)
                            if no_mask[fd] and self._job_status(f) < 0:
                                lost.setdefault(fd, []).append(f)
                            else:
                                awaited.append(erode_mask)
                            continue
                        self.mask_lost.pop(fd, None)
                        from petakit5d.io import get_image_size

                        try:
                            mask_sz = _msize(get_image_size(erode_mask))
                        except Exception:
                            if F.batch_file_exist([erode_mask])[0]:
                                raise
                            # (another call removed it since the look above: DC12)
                            awaited.append(erode_mask)
                            continue
                        img_sz = _msize(get_image_size(frame))
                        if mask_sz != img_sz:
                            from petakit5d.core.text import num2str

                            _warn(
                                f"The image size [{num2str(img_sz, '%d ')}] does not match the "
                                f"defined mask size [{num2str(mask_sz, '%d ')}], use its own mask "
                                "for edge erosion..."
                            )
                            erode_mask = ""
                if self.done[f] and f not in self.mask_only:
                    continue

                direct = self._is_direct(s, f, frame)
                func_str = self._func_str(s, f, frame, decon_path, erode_mask, save_mask, direct)
                if in_runs and not save_mask:
                    # (a file whose mask others wait for runs alone, before them)
                    runs.append(self._run_of(f, frame, func_str, result, tmp_marker))
                    continue
                if self.cluster:
                    if in_place:
                        from petakit5d.jobs import writers

                        # the volume's controller of another call that may still make it:
                        # wait for it, without a try
                        live = writers.live(result, s["uuid"])
                        if live:
                            if not self.other_writer[f]:
                                print(
                                    f"{result} is made by a job of another call ({live[0]}), "
                                    "wait for it...",
                                    flush=True,
                                )
                                self.other_writer[f] = True
                            self.active[f] = True
                            continue
                    cands.append(self._candidate(s, f, frame, func_str, task_id, rname, controller))
                    continue
                mark = {"tmp_marker": tmp_marker}
                if not _mark(mark, s["unit_wait_time"]):
                    continue

                # local mode: the file here, from its function string
                from petakit5d.jobs.tasks import run_record, task_record

                t1 = time.perf_counter()
                with _marked([mark]):
                    run_record(task_record(frame_task(func_str), "python"))
                print(f"Elapsed time is {time.perf_counter() - t1:f} seconds.\n", flush=True)
                self.trials[f] += 1
                if _exist(result):
                    self.done[f] = True
                    if os.path.isfile(tmp_marker):
                        _delete(tmp_marker)
                    if not self._lacks_mask(s, f):
                        self.mask_only.discard(f)

            self._run_files(s, runs)

            for fd, files in lost.items():
                mask_fn = s["mask_paths"][fd]
                if not F.overdue(self.mask_lost, fd) or F.batch_file_exist([mask_fn])[0]:
                    # (it may still show up, or was made since this round looked)
                    awaited.append(mask_fn)
                else:
                    self._give_up_waiting(s, files, mask_fn, no_mask[fd])
            self._give_up_gone(s, gone)

            if self.cluster and cands:
                self._submit(s, cands, batch_files, auto_batch, batch_num, nice)

            if not self.settled():
                left = sum(not x for x in self.done)
                wait = 30.0
                if self.cluster:
                    wait = min(30.0, max(3.0, 0.3 * left))
                coming = [
                    i
                    for i in range(self.n)
                    if (not self.done[i] or i in self.mask_only)
                    and not (self.trials[i] >= self.tries(i) and not self.active[i])
                ]
                results = [
                    s["mask_paths"][s["fd_inds"][i]]
                    if i in self.mask_only
                    else f"{s['decon_paths'][s['fd_inds'][i]]}/"
                    f"{fileparts(s['fnames'][i])[1]}{out_ext}"
                    for i in coming
                ]
                groups = [results] + [[m] for m in sorted(set(awaited))]
                if self.held:
                    # (on as soon as one of the running files is done)
                    groups += [[r] for i, r in zip(coming, results, strict=True) if self.active[i]]
                F.wait_for_files(groups, wait)
            if n_done < sum(self.done):
                n_done = sum(self.done)
                print(
                    f"Time {time.perf_counter() - t0:0.2f} s: {n_done} / {self.n} "
                    f"({n_done / self.n * 100:0.2f}%) are finished!",
                    flush=True,
                )
        # (the masks to be made for results that were there; where other files waited for one, the
        # warning that gave them up named it. A file that goes in blocks never has one, so that
        # a finished run would fail each time it is repeated)
        masks = [
            s["mask_paths"][s["fd_inds"][f]]
            for f in sorted(self.kept_said & no_mask_yet)
            if self._lacks_mask(s, f)
            and s["fd_inds"][f] not in self.mask_given_up
            and not self._in_blocks(s, f)
        ]
        if all(self.done) and not masks:
            print(f"All output files ({self.n} / {self.n}) are finished!\n", flush=True)
        else:
            from petakit5d.jobs.single import report_not_made

            if all(self.done):
                print(
                    f"All deconvolved files ({self.n} / {self.n}) are there, but not every mask.",
                    flush=True,
                )
            left = [i for i in range(self.n) if not self.done[i]]
            results = [
                f"{s['decon_paths'][s['fd_inds'][i]]}/{fileparts(s['fnames'][i])[1]}{out_ext}"
                for i in left
            ] + masks
            report_not_made(
                "The deconvolution ends", results, s["job_error_fname"], jobs=self.cluster
            )

    # -- local GPU runs ----------------------------------------------------------------------
    @staticmethod
    def _run_of(f: int, frame: str, func_str: str, result: str, tmp_marker: str) -> dict[str, Any]:
        from petakit5d.io import get_image_size

        try:
            size: Any = tuple(int(v) for v in get_image_size(frame))
        except Exception:  # noqa: BLE001 (a file that can't be read: alone, and its decon says why)
            size = f
        # (the same settings: the function string after the file, as for the jobs' batches)
        key = (func_str[len(f"{FRAME_NAME}('{frame}'") :], size)
        return {"f": f, "frame": frame, "func_str": func_str, "result": result,
                "tmp_marker": tmp_marker, "key": key}  # fmt: skip

    def _run_files(self, s: dict[str, Any], waiting: list[dict[str, Any]]) -> None:
        """the files of a local GPU round (``_run_of``), as many in one ``decon_file`` call as go
        together (``_NextFiles``)"""
        from petakit5d.decon.file import NEXT_FILES
        from petakit5d.jobs.tasks import run_record, task_record

        def take(c: dict[str, Any]) -> bool:
            # (as the round: another process may have made it, or started it, since)
            if _exist(c["result"]) or not _exist(c["frame"]):
                return False
            return _mark(c, s["unit_wait_time"])

        while waiting:
            first = waiting.pop(0)
            if not take(first):
                continue
            run = _NextFiles(first, waiting, take)
            token = NEXT_FILES.set(run)
            t0 = time.perf_counter()
            try:
                with _marked(run.taken):
                    run_record(task_record(frame_task(first["func_str"]), "python"))
            finally:
                NEXT_FILES.reset(token)
                n = max(1, run.started)
                for c in run.taken[:n]:
                    self.trials[c["f"]] += 1
                    if _exist(c["result"]):
                        self.done[c["f"]] = True
                        if os.path.isfile(c["tmp_marker"]):
                            _delete(c["tmp_marker"])
                # (taken for a decon that didn't start: a file too large for one piece, or an error)
                for c in reversed(run.taken[n:]):
                    _unmark(c)
                    waiting.insert(0, c)
            print(f"Elapsed time is {time.perf_counter() - t0:f} seconds.\n", flush=True)

    def _is_direct(self, s, f, frame) -> bool:
        """whether an in-place volume is one GPU task, which its own job then computes as a GPU job
        (J6), instead of submitting a GPU job and waiting for it"""
        if self.gpu is None:
            return False
        if f not in self.direct:
            from petakit5d.decon.large import border_size, in_place_batches, in_place_task_size
            from petakit5d.io import get_image_size

            try:
                border = border_size(self._psf_shape(s, frame), s["edge_erosion"])
            except Exception:  # (a PSF that can't be used: the volume's job fails and says why)
                self.direct[f] = False
                return False
            size = get_image_size(frame)[:3]
            # (edge_fill can only make fewer batches of them)
            n = len(in_place_batches(size, s["batch_size"], s["block_size"], border)[0])
            self.direct[f] = n <= in_place_task_size(n, True, True, s["method"])
        return self.direct[f]

    def _func_str(self, s, f, frame, decon_path, erode_mask, save_mask, direct=False) -> str:
        fd = s["fd_inds"][f]
        hits = _channel_hits(frame, s["channels"])
        psf_idx = [i for i, h in enumerate(hits) if h]
        if not psf_idx:
            raise DeconDatasetError(
                "Insufficient number of outputs from right hand side of equal sign to satisfy "
                "assignment.",
                "MATLAB:needMoreRhsOutputs",
            )
        if psf_idx[0] >= len(s["psfs"]):
            raise DeconDatasetError(
                f"Index exceeds the number of array elements. Index must not exceed "
                f"{len(s['psfs'])}.",
                "MATLAB:badsubscript",
            )
        v = dict(s["static"])
        v["frame"] = frame
        v["decon_path"] = decon_path
        v["psf"] = s["psfs"][psf_idx[0]]
        v["background"] = _pick(s["bgs"], hits, "background")
        it = float(s["iters"][fd])
        v["decon_iter"] = int(it) if it.is_integer() else it
        if s["method"] == "omw":
            v["wiener_alpha"] = _pick(s["alphas"], hits, "Wiener alpha")
            v["otf_cum_thresh"] = _pick(s["threshs"], hits, "OTF threshold")
        else:
            v["wiener_alpha"] = float(s["alphas"][0])
            v["otf_cum_thresh"] = float(s["threshs"][0])
        v["scale_factor"] = _pick(s["scales"], hits, "scale factor")
        v["flip_zstack"] = s["flips"][f]
        v["erode_mask"] = erode_mask
        v["save_maskfile"] = save_mask
        if direct:
            # (the job computes the volume in its own process: it submits no jobs)
            v.update(parse_cluster=False, gpu_config_file="")
        func_str = frame_task_string(v)
        if s["in_place"] and not s["master_compute"]:
            # (only then, as the controller's default is true)
            func_str = func_str[:-1] + ",'masterCompute',false)"
        if s["in_place"]:
            # (and the job log folder, so that the controller's block jobs log where the
            # caller's jobs do)
            func_str = func_str[:-1] + f",'jobLogDir','{s['job_log_dir']}')"
        if s["matlab_quirks"]:
            # (the port's parameter, after MATLAB's string)
            func_str = func_str[:-1] + ",'matlab_quirks',true)"
        if s["fft_padding"] is not None:
            # (the port's parameter, given, after MATLAB's string)
            func_str = func_str[:-1] + f",'fftPadding','{s['fft_padding']}')"
        if s["gpu_spectra"] is not None:
            func_str = func_str[:-1] + f",'gpuSpectra','{s['gpu_spectra']}')"
        if s["edge_fill"] is not None:
            func_str = func_str[:-1] + f",'edgeFill','{s['edge_fill']}')"
        return func_str

    def _candidate(self, s, f, frame, func_str, task_id, rname, controller) -> dict[str, Any]:
        from petakit5d.io import get_image_size

        size = tuple(int(v) for v in get_image_size(frame))
        est = float(np.prod(np.asarray(size, dtype=np.float64))) * 4 / 2**30
        mem = est * 10
        cfg = s["config_file"]
        cpus = s["cpus_per_task"]
        if s["gpu_job"] and not s["in_place"]:
            cfg = s["gpu_config_file"]
            # the GPU deconvolves and the CPUs only read and write the file: at most 4 CPUs,
            # so that every GPU of a node can work
            if not s["large_file"] and s["gpu_config_file"]:
                cpus = min(cpus, GPU_JOB_CPUS)
        batch_mem = self._filled_batch_memory(s, frame, size)
        direct = self.direct.get(f, False)
        if direct:
            cfg = s["gpu_config_file"]
            cpus, mem = _direct_resources(size, controller, batch_mem, self.gpu)
        elif controller is not None:
            cpus, mem = _in_place_resources(size, controller, batch_mem)
        elif batch_mem is not None:
            # (the volume, its result and its mask beside the batch)
            mem = max(mem, batch_mem + float(np.prod(size, dtype=np.float64)) * 13 / 2**30)
        else:
            mem = max(mem, self._filled_file_memory(s, frame, size))
        fd = s["fd_inds"][f]
        out_path = s["decon_paths"][fd]
        if f in self.mask_only:
            # (the job's output is the mask)
            out_path, rname = os.path.split(s["mask_paths"][fd])
        return {
            "f": f,
            "frame": frame,
            "func_str": func_str,
            "task_id": task_id,
            "size": size,
            "out_name": rname,
            "out_path": out_path,
            "fd": fd,
            "mem": mem,
            "cpus": cpus,
            "config_file": cfg,
            "direct": direct,
        }

    def _give_up(self, f: int, output: str = "", err: Exception | None = None) -> None:
        """a file whose job Slurm refuses for good (err), or whose mask is not made"""
        from petakit5d.jobs import single

        if err is not None:
            single.give_up(err, output)
        self.refused[f] = True
        self.trials[f] = max(self.trials[f], self.tries(f))
        self.active[f] = False

    def _job_status(self, f: int) -> int:
        """the status of a file's last job: 0 queued, above 0 running, below 0 ended or none"""
        from petakit5d.jobs import single

        if not self.cluster or self.job_ids[f] <= 0:
            return -1
        return single.check_single_job_status(self.job_ids[f], self.job_task_ids[f])

    def _why_no_mask(self, s: dict[str, Any], fd: int) -> str:
        """why the first time point's file of a dataset, whose mask is not there, makes none any
        more; '' while it still may"""
        f = s["ftp_inds"][fd]
        if self.refused[f]:
            return "Slurm refuses its job"
        if self.done[f] or f in self.raw_lost:
            # (its job can still run: the file was removed after the job was submitted)
            if self._job_status(f) >= 0:
                return ""
            if not _exist(s["paths"][fd] + s["fnames"][f]):
                return "the file is not there any more"
        if self.trials[f] >= self.max_trial and not self.active[f]:
            n = self.trials[f]
            tries = f"{n} {'try' if n == 1 else 'tries'}"
            if self.done[f]:
                return (
                    f"its result is there, but it made no mask in {tries} (a file deconvolved in "
                    "blocks makes none: set erode_by_ftp to False)"
                )
            return f"it made no result in {tries}"
        return ""

    def _give_up_waiting(self, s: dict[str, Any], files: list[int], mask: str, why: str) -> None:
        """gives up the files of a dataset that wait for its first time point's mask"""
        from petakit5d.core.paths import fileparts
        from petakit5d.jobs.files import name_some

        fd = s["fd_inds"][files[0]]
        self.mask_given_up.add(fd)
        names = [fileparts(s["fnames"][f])[1] for f in files]
        what = "1 file" if len(files) == 1 else f"{len(files)} files"
        print(
            f"Warning: the deconvolution of {what} of {s['paths'][fd]} is given up: "
            f"{name_some(names)}. With edge_erosion and erode_by_ftp they need the "
            f"mask of the first time point, {mask}, and {s['fnames'][s['ftp_inds'][fd]]} makes "
            f"none: {why}.",
            file=sys.stderr,
            flush=True,
        )
        for f in files:
            self._give_up(f)

    def _give_up_gone(self, s: dict[str, Any], gone: list[int]) -> None:
        """gives up the files that are not there any more and have no result"""
        from petakit5d.jobs.files import name_some

        by_dataset: dict[int, list[str]] = {}
        for f in gone:
            self.raw_gone.add(f)
            self.trials[f] = max(self.trials[f], self.tries(f))
            self.active[f] = False
            fd = s["fd_inds"][f]
            # (the warning about the files that waited for its mask names a first file)
            if not (f == s["ftp_inds"][fd] and fd in self.mask_given_up):
                by_dataset.setdefault(fd, []).append(s["fnames"][f])
        for fd, names in by_dataset.items():
            what = "1 file" if len(names) == 1 else f"{len(names)} files"
            print(
                f"Warning: the deconvolution of {what} of {s['paths'][fd]} is given up, since "
                f"{'it is' if len(names) == 1 else 'they are'} not there any more: "
                f"{name_some(names)}.",
                file=sys.stderr,
                flush=True,
            )

    def _filled_batch_memory(self, s, frame, size) -> float | None:
        """GB the largest batch of a large file needs with ``edge_fill`` (whose batches can be
        larger than the usual ones, parity row DC5) and of an in-place CPU decon's jobs in any case
        (as their coordinator asks, ``decon.large``); None otherwise, not on the cluster, or with a
        PSF that can't be used"""
        from petakit5d.decon import edges
        from petakit5d.decon.large import border_size, filled_batches, in_place_batches
        from petakit5d.io import get_image_dtype

        fill = edges.resolve(s["edge_fill"])
        usual = fill == "none"
        if not (self.cluster and s["large_file"]):
            return None
        if usual and (s["gpu_job"] or not s["in_place"]):
            return None
        try:
            border = border_size(self._psf_shape(s, frame), s["edge_erosion"])
        except Exception:  # noqa: BLE001 (a PSF that can't be used: the volume's job says why)
            return None
        rule = {"method": s["method"], "fft_padding": s["fft_padding"]}
        block = s["block_size"] if s["in_place"] else None
        dtype = get_image_dtype(frame)
        if usual:
            boxes, _ = in_place_batches(size, s["batch_size"], block, border)
            return edges.batch_memory(boxes, dtype=dtype, reach=None, gpu=False, **rule)
        boxes, _ = filled_batches(size, s["batch_size"], block, border, edge_fill=fill, **rule)
        reach = edges.border_reach(fill, border)
        return edges.batch_memory(boxes, dtype=dtype, reach=reach, gpu=s["gpu_job"], **rule)

    def _filled_file_memory(self, s, frame, size) -> float:
        """GB a file in one piece needs with ``edge_fill``, whose pads the usual request doesn't
        count (parity row DC5; also of a GPU job, which runs a file too large for the GPU on the
        CPU); 0 without it, or not on the cluster"""
        from petakit5d.decon import edges
        from petakit5d.decon.large import border_size
        from petakit5d.io import get_image_dtype

        fill = edges.resolve(s["edge_fill"])
        if not self.cluster or s["large_file"] or fill == "none" or len(size) != 3:
            return 0.0
        try:
            border = border_size(self._psf_shape(s, frame), s["edge_erosion"])
        except Exception:  # noqa: BLE001 (a PSF that can't be used: the file's job says why)
            return 0.0
        rule = {"method": s["method"], "fft_padding": s["fft_padding"]}
        dtype, reach = get_image_dtype(frame), edges.border_reach(fill, border)
        return edges.one_piece_memory(size, dtype=dtype, reach=reach, **rule)

    def _psf_shape(self, s, frame) -> tuple[int, ...]:
        """the size of the PSF a large file's border comes from"""
        from petakit5d.decon.large import border_psf

        psf = s["psfs"][_channel_hits(frame, s["channels"]).index(True)]
        if psf not in self.psf_shapes:
            v = s["static"]
            self.psf_shapes[psf] = border_psf(
                psf, None, psf_gen=bool(v["psf_gen"]), dz_psf=v["dz_psf"], dz=v["dz"]
            ).shape
        return self.psf_shapes[psf]

    # -- cluster jobs ------------------------------------------------------------------------
    def _job_params(self, s: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
        # (a direct job's GPU config file without PythonLaunchStr: the CPU config file's, which
        # started the controllers and so their GPU jobs)
        launch = {"python_launch_str": self.gpu["cpu_launch"]} if c["direct"] else {}
        return {
            **launch,
            "job_log_dir": s["job_log_dir"],
            "job_log_fname": s["job_log_fname"],
            "job_error_fname": s["job_error_fname"],
            "last_file": False,
            "cpus_per_task": c["cpus"],
            "mem_allocate": c["mem"],
            "mcc_mode": s["mcc_mode"],
            "config_file": c["config_file"],
        }

    def _submit(self, s, cands, batch_files, auto_batch, batch_num, nice) -> None:
        from petakit5d.jobs import single

        # one squeue for the jobs of the round's files
        keyed = sorted(
            {
                (self.job_ids[c["f"]], self.job_task_ids[c["f"]])
                for c in cands
                if self.job_ids[c["f"]] > 0
            }
        )
        states = (
            dict(
                zip(
                    keyed,
                    single.job_states(
                        [k[0] for k in keyed], [k[1] % ARRAY_ID_MODULUS for k in keyed]
                    ),
                    strict=True,
                )
            )
            if keyed
            else {}
        )

        # at most a config file's maxJobNum of the files' jobs with it at once, those that have a
        # job first (the block jobs of a volume's job are counted in its own process: they never
        # wait for a place that volumes have)
        from petakit5d.jobs.config import job_limit

        most = {cfg: job_limit(cfg) for cfg in {c["config_file"] for c in cands}}
        n_jobs = dict.fromkeys(most, 0)
        self.held = False
        if min(most.values()) < math.inf:
            cands = sorted(cands, key=lambda c: self.job_ids[c["f"]] <= 0)

        if not batch_files:
            for c in cands:
                f, cfg = c["f"], c["config_file"]
                if self.job_ids[f] <= 0 and n_jobs[cfg] >= most[cfg]:
                    self.held = True
                    continue
                known = states.get((self.job_ids[f], self.job_task_ids[f]))
                submit_status = 0
                if self.trials[f] < self.tries(f):
                    output = f"{c['out_path']}/{c['out_name']}"
                    try:
                        job_id, job_status, submit_status = single.submit_single_job(
                            frame_task(c["func_str"]),
                            self.job_ids[f],
                            c["task_id"],
                            nice=0 if c["direct"] else nice,
                            known_status=known,
                            output=output,
                            **self._job_params(s, c),
                        )
                    except single.JobRefusedError as err:
                        self._give_up(f, output, err)
                        continue
                else:
                    # the last try: only whether its job (or a task runner of another job that
                    # took its task) is still there
                    job_id = self.job_ids[f]
                    job_status = single.check_single_job_status(
                        job_id, c["task_id"], known_status=known
                    )
                    # (it may have ended since the listing at the start of the round)
                    if (
                        job_status < 0
                        and self.active[f]
                        and c["out_name"] in _listing(c["out_path"])
                    ):
                        self.done[f] = True
                self.job_ids[f] = job_id
                self.job_task_ids[f] = c["task_id"]
                self.trials[f] += submit_status
                self.active[f] = submit_status > 0 or job_status >= 0
                n_jobs[cfg] += self.active[f] and not self.done[f]
            return

        # files of several per job: those whose job is pending or running wait for it
        jobs = sorted({(self.job_ids[c["f"]], self.job_task_ids[c["f"]]) for c in cands})
        live = {}
        for j in jobs:
            live[j] = (
                j[0] > 0
                and single.check_single_job_status(j[0], j[1], known_status=states.get(j)) >= 0
            )
        cfg = cands[0]["config_file"]  # (one for all: files of several per job have no blocks)
        n_jobs[cfg] = sum(live.values())
        subs = []
        for c in cands:
            f = c["f"]
            lv = live[(self.job_ids[f], self.job_task_ids[f])]
            self.active[f] = lv
            if not lv:
                subs.append(c)
        # a job may have finished since the listing at the start of the round
        if any(self.trials[c["f"]] > 0 for c in subs):
            listings = {p: _listing(p) for p in {c["out_path"] for c in subs}}
            keep = []
            for c in subs:
                if self.trials[c["f"]] > 0 and c["out_name"] in listings[c["out_path"]]:
                    self.done[c["f"]] = True
                else:
                    keep.append(c)
            subs = keep
        # files whose jobs ended max_trial_num times are not submitted again
        subs = [c for c in subs if self.trials[c["f"]] < self.max_trial]
        # files submitted before (their job failed) get a job each
        retry = [self.trials[c["f"]] > 0 for c in subs]
        if auto_batch:
            batch_num = max(1, min(AUTO_BATCH_MAX, sum(not r for r in retry) // AUTO_BATCH_JOBS))
        # a job takes files of the same settings (the function string after the file) and size
        prefix = [f"{FRAME_NAME}('{c['frame']}'" for c in subs]
        param_strs = [c["func_str"][len(p) :] for c, p in zip(subs, prefix, strict=True)]
        keys = [f"{ps}|{c['size']}" for ps, c in zip(param_strs, subs, strict=True)]
        groups: dict[str, int] = {}
        param_inds = []
        for k in keys:
            groups.setdefault(k, len(groups))
            param_inds.append(groups[k])
        n_groups = len(groups)
        for i, r in enumerate(retry):
            if r:
                param_inds[i] = n_groups
                n_groups += 1
        for p in range(n_groups):
            pos = [i for i, q in enumerate(param_inds) if q == p]
            for b in range(math.ceil(len(pos) / batch_num)):
                if n_jobs[cfg] >= most[cfg]:
                    self.held = True
                    break
                bpos = pos[b * batch_num : (b + 1) * batch_num]
                bfs = [subs[i] for i in bpos]
                func_str = bfs[0]["func_str"]
                if len(bfs) > 1:
                    frames = ",".join(f"'{c['frame']}'" for c in bfs)
                    func_str = f"{FRAME_NAME}({{{frames}}}{param_strs[bpos[0]]}"
                first = bfs[0]
                # (a file submitted again runs as before, without task runners)
                params = {**self._job_params(s, first), "mem_allocate": max(c["mem"] for c in bfs)}
                try:
                    job_id, _, submit_status = single.submit_single_job(
                        frame_task(func_str),
                        -1,
                        first["task_id"],
                        task_runner=not retry[bpos[0]],
                        **params,
                    )
                except single.JobRefusedError as err:
                    for c in bfs:
                        self._give_up(c["f"], f"{c['out_path']}/{c['out_name']}", err)
                    continue
                n_jobs[cfg] += submit_status
                for c in bfs:
                    self.job_ids[c["f"]] = job_id
                    self.job_task_ids[c["f"]] = first["task_id"]
                    self.trials[c["f"]] += submit_status
                    self.active[c["f"]] = submit_status > 0


def _mround(x: float) -> float:
    from petakit5d.core.dtypes import mround

    return float(mround(x))
