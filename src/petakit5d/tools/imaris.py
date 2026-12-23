"""The Imaris conversion (MATLAB's ``XR_imaris_conversion_data_wrapper``) through
Parallel_Imaris_Writer's Python API.

Each dataset (a folder, or several folders of one dataset) becomes one ``.ims`` file in
``<data path>/<result_dir_name>/``, named after the first file of MATLAB's listing: one task of
the job framework per dataset, which calls ``parallel_imaris_writer.convert_to_ims`` (PIW 1.4.0
or newer, the ``imaris`` extra) where MATLAB runs the converter's command line. The command line
is not used: it reads every input as ``(y, x, z)``, which is wrong for the port's ``(z, y, x)``
zarr arrays.

Every call gives PIW the input's axes (``'yxz'`` for TIFF and MATLAB's zarr arrays, ``'zyx'`` for
the port's), ``order='C'`` and ``x_on_imaris_x=False``: the per-axis values are in ``(z, y, x)``
(``pixel_sizes`` ``(dz, dy, dx)``, ``block_size``, the box ``(z0, y0, x0, z1, y1, x1)``,
0-based, end excluded), and Imaris X is the image's y, Imaris Y its x, as the command line
writes. The MATLAB-name layer converts MATLAB's ``[y x z]`` sizes and 1-based box.

As MATLAB: the files of a dataset are checked to have one size (or to contain the box) before
anything is made (MATLAB's ``sizeMismatch``); ``parameters.mat`` and ``parameters.json`` are
written into each result folder; the file is written under a temporary name with the call's
uuid (``<name>_<uuid>.ims``) and published as ``<name>.ims``; ``timepoints.txt`` lists the
folders and the files of each channel, as the command line writes it.

Differences, by design (``docs/parity/tools.md``): the file is PIW 1.4.0's, not the bundled
1.1.0 converter's (the image's true size, the channels named after their patterns, the time
points from the file names, PIW's Creator and Version); a box works with TIFF input as with zarr
(MATLAB refuses it because the bundled converter cropped TIFF wrong); ``converter_path`` must be
empty; values PIW refuses and file sets it cannot convert raise before anything is made, and a
failed conversion raises (MATLAB's bash task ignores the converter's exit status).

``task_per_volume`` (Python only) converts each dataset through PIW's cluster steps instead:
``cluster_plan`` in this process, one framework task per time point and channel
(``cluster_task``), which writes its compressed chunks straight into the one file, and
``cluster_finish`` in this process. The file is the one-process conversion's. By default (None)
the call does so where its tasks are Slurm jobs and the data and the storage allow it, with few
and small jobs that go on with the next volumes (``_volume_jobs``), and goes back to one task per
dataset if the volumes' tasks can't run for a reason that is not the data's.

Before anything is made, the free space of the result folders is compared with what the call
writes (``_check_space``).

TIFF files of different heights or widths with a box take those steps too, one volume after
another in the dataset's task: ``convert_to_ims`` scrambles them (``PIW_BOX_FIXED``).
"""

from __future__ import annotations

import importlib.util
import numbers
import os
import re
import secrets
import sys
import threading
import warnings
from collections.abc import Sequence
from typing import Any

from petakit5d.core.forks import renew_in_child
from petakit5d.core.paths import join_path, slash_path
from petakit5d.params import Param, register

__all__ = [
    "MIN_PIW_VERSION",
    "ImarisError",
    "ImarisWarning",
    "convert_dataset_to_ims",
    "convert_volume_to_ims",
    "imaris_available",
    "imaris_conversion_dataset",
    "write_timepoints",
]

# the release the port requires (the imaris extra's floor): 1.2.0 brought the Python API the port
# calls, 1.3.0 the paths with '/' on Windows and HDF5 2.3.0, 1.3.1 an error where a failed read of a
# zarr chunk file gave the chunk read before it, 1.4.0 every slice of an ImageJ stack saved as one
# TIFF directory (1.3.1 and earlier converted its first slice only) and the libgomp of cpp-tiff and
# cpp-zarr 1.9 (one OpenMP runtime in the process)
MIN_PIW_VERSION = (1, 4, 0)
# the first release whose convert_to_ims crops TIFF files of different heights or widths right
# (None: none yet). 1.2.0 to 1.4.0 scramble, with a box, every file whose height or width differs
# from the first file's, without an error, and their own verify passes; their cluster steps are
# right. When a release has the fix: set this to it (as (1, 5, 0)); once MIN_PIW_VERSION and the
# extra's floor in pyproject.toml reach it, remove this, _box_fault, _refuse_box_fault and
# _convert_by_steps
PIW_BOX_FIXED: tuple[int, ...] | None = None
# one cluster_task or convert_to_ims at a time in a process: in PIW 1.4.0, cluster_task calls of two
# plans in two threads can write one plan's volume into the other's file, without an error
_PIW_LOCK = threading.Lock()
renew_in_child(globals(), _PIW_LOCK=threading.Lock)
_INSTALL = 'pip install "petakit5d[imaris]"'
_SIZE_MISMATCH = "XR_imaris_conversion_data_wrapper:sizeMismatch"
# the classes PIW converts (MATLAB's names)
_TYPES = ("uint8", "uint16", "uint32", "single")
# the classes whose files from PIW's cluster steps equal its one-process files, and their bytes
# (single: the voxels are equal, but the histograms and the display range can differ; uint32:
# PIW's cluster steps do not take it)
_VOLUME_TASK_TYPES = {"uint8": 1, "uint16": 2}
# the stage of PIW's time series plans
_STAGE = "convert"
# GB of a volume's task besides the voxels it holds and its converted part, at most (PIW's own
# allowance when it decides whether the part fits in memory)
_TASK_EXTRA_GB = 8.0
_PART_FACTOR = 1.15
# one task per volume without being asked for (task_per_volume=None): the CPUs of a volume's job,
# and the most jobs and CPUs in the queue at once (more only where one job per dataset asks for
# more). Measured with 1.4.0 (2026-12): 10 jobs of 8 CPUs convert 7 volumes of 53 GB a minute, 0.65
# to 0.84 of 10 times one job's rate
VOLUME_JOB_CPUS = 8
VOLUME_JOBS = 12
VOLUME_JOBS_CPUS = 96
# batches per job where a job does not take the volumes of others (no task runners)
_BATCHES_PER_JOB = 4
# errors of a volume's task that are the node's, not the data's
_NODE_ERRORS = ("ImportError", "ModuleNotFoundError", "MemoryError")
# made in a working folder by the first job that sees it
_SEEN = "seen_by_a_job"
# free space: the file's size is estimated only where the uncompressed data (with the smaller
# resolution levels, 1/7 of the voxels) might not fit. The call is refused below SPACE_REFUSE of the
# estimate, and warns below SPACE_WARN of it
SPACE_LEVELS = 8 / 7
SPACE_REFUSE = 0.5
SPACE_WARN = 1.25
# the estimate's sample: files (spread over the dataset), pieces per axis and their size (z, y, x)
_SAMPLE_FILES = 4
_SAMPLE_GRID = (3, 4, 4)
_SAMPLE_PIECE = (16, 64, 64)
_WINDOWS = os.name == "nt"
# MATLAB's class of a zarr data type (v2's dtype without its byte order, v3's data_type)
_ZARR_CLASS = {
    "u1": "uint8",
    "u2": "uint16",
    "u4": "uint32",
    "u8": "uint64",
    "i1": "int8",
    "i2": "int16",
    "i4": "int32",
    "i8": "int64",
    "f4": "single",
    "f8": "double",
    "b1": "logical",
    "uint8": "uint8",
    "uint16": "uint16",
    "uint32": "uint32",
    "uint64": "uint64",
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "float32": "single",
    "float64": "double",
    "bool": "logical",
}


class ImarisError(RuntimeError):
    """An error of the Imaris conversion; ``identifier`` is MATLAB's error id where MATLAB
    raises it, else the port's (``petakit5d:imaris:<name>``)."""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


class ImarisWarning(UserWarning):
    """a warning MATLAB gives, with its identifier (empty: MATLAB's has none)"""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


def _err(identifier: str, message: str) -> ImarisError:
    return ImarisError(message, identifier)


# ---------------------------------------------------------------------------------------------
# Parallel_Imaris_Writer
# ---------------------------------------------------------------------------------------------


def imaris_available() -> bool:
    """Whether Parallel_Imaris_Writer (the ``imaris`` extra) is installed, without importing it."""
    name = "parallel_imaris_writer"
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _version(text: str) -> tuple[int, ...]:
    """the release numbers of a version text (``'1.2.0rc1'`` is ``(1, 2, 0)``)"""
    out = []
    for part in str(text).split(".")[:3]:
        m = re.match(r"\d+", part)
        if m is None:
            break
        out.append(int(m.group(0)))
    return tuple(out)


def _need(found: str = "") -> str:
    need = ".".join(map(str, MIN_PIW_VERSION))
    msg = f"The Imaris conversion needs Parallel_Imaris_Writer {need} or newer"
    if found:
        msg += f" (found {found})"
    return f"{msg}: {_INSTALL}"


def _piw():
    """the module ``parallel_imaris_writer``, 1.4.0 or newer, or an ImportError that says how to
    install it (tests replace this function with a stand-in)"""
    try:
        import parallel_imaris_writer as piw
    except ImportError as e:
        raise ImportError(_need()) from e
    found = str(getattr(piw, "__version__", ""))
    if _version(found) < MIN_PIW_VERSION:
        raise ImportError(_need(found or "an unknown version"))
    return piw


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _expand_home(p: str) -> str:
    # a leading ~/ as MATLAB expands it in the result folder (and PIW in its folders)
    if os.name != "nt" and (p == "~" or p.startswith("~/")):
        return os.environ.get("HOME", "") + p[1:]
    return p


def _first_flag(v: Any) -> bool:
    # overwrite: MATLAB uses its first element
    if isinstance(v, (str, bytes)):
        raise TypeError("overwrite must be logical")
    try:
        items = list(v)
    except TypeError:
        return bool(v)
    return bool(items[0]) if items else False


def _floats(v: Any, what: str) -> tuple[float, ...]:
    import numpy as np

    try:
        a = np.asarray(v, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        raise _err(
            "petakit5d:imaris:badValue", f"{what} must be three numbers, got {v!r}"
        ) from None
    return tuple(float(x) for x in a)


def _sizes3(v: Any, what: str) -> tuple[int, int, int]:
    import math

    vals = _floats(v, what)
    if len(vals) != 3 or any(not math.isfinite(x) or x < 1 or x != math.floor(x) for x in vals):
        raise _err(
            "petakit5d:imaris:badValue",
            f"{what} must be three whole numbers of at least 1, got {v!r}",
        )
    return (int(vals[0]), int(vals[1]), int(vals[2]))


def _voxel_size(v: Any) -> tuple[float, float, float]:
    import math

    from petakit5d.core.text import through_text

    vals = _floats(v, "pixel_sizes")
    if len(vals) != 3 or any(not math.isfinite(x) or x <= 0 for x in vals):
        raise _err(
            "petakit5d:imaris:badValue",
            f"pixel_sizes must be three positive finite numbers, got {v!r}",
        )
    # MATLAB passes them to the converter as text, '%.20f,' each
    return tuple(float(through_text(x, "%.20f")) for x in vals)  # type: ignore[return-value]


def _box(v: Any) -> tuple | None:
    """the box (z0, y0, x0, z1, y1, x1) as given (ends may be None or NaN), or None"""
    if v is None:
        return None
    vals = tuple(v)
    if len(vals) == 0:
        return None
    if len(vals) != 6:
        raise _err(
            "petakit5d:imaris:badBbox",
            f"input_bbox must have six values (z0, y0, x0, z1, y1, x1), got {v!r}",
        )
    return vals


def _box_problem(box: tuple) -> str:
    """why PIW cannot crop to the box (a start below 0, an end not after its start, an open or
    NaN end), or ''"""
    import math

    for q in range(3):
        s, e = box[q], box[q + 3]
        if (
            s is None
            or isinstance(s, bool)
            or not math.isfinite(float(s))
            or float(s) != math.floor(float(s))
            or s < 0
        ):
            return f"its start {s!r} along axis {q} is not a whole number of at least 0"
        if e is None:
            return f"its end along axis {q} is open"
        if not math.isfinite(float(e)) or float(e) != math.floor(float(e)):
            return f"its end {e!r} along axis {q} is not a whole number"
        if e <= s:
            return f"its end {e!r} along axis {q} is not after its start {s!r}"
    return ""


def _list(folder: str, zarr_file: bool) -> list[str]:
    """MATLAB's ``dir([folder, '*zarr'])`` or ``dir([folder, '*tif'])``: names in its order"""
    from petakit5d.core.paths import matlab_dir

    return [e.name for e in matlab_dir(f"{_expand_home(folder)}{'*zarr' if zarr_file else '*tif'}")]


def _with_pattern(names: Sequence[str], patterns: Sequence[str]) -> list[str]:
    # MATLAB's contains(names, patterns): any pattern, as text
    return [n for n in names if any(p in n for p in patterns)]


def _folder(f: str) -> str:
    return f if f.endswith("/") else f + "/"


def _dataset_files(folders: Sequence[str], zarr_file: bool, patterns: Sequence[str]) -> list[str]:
    """the files of a dataset as MATLAB's check_image_sizes lists them: per folder (with a
    trailing /), the names that contain a pattern"""
    out = []
    for f in folders:
        f = _folder(f)
        out += [f + n for n in _with_pattern(_list(f, zarr_file), patterns)]
    return out


def _size_yxz(path: str) -> list[int]:
    """the file's size as MATLAB's getImageSize gives it in check_image_sizes: [ny nx nz]"""
    from petakit5d.io import get_image_size

    s = [int(x) for x in get_image_size(_expand_home(path))]
    if len(s) >= 3:
        z, y, x = s[:3]
        return [y, x, z]
    return [*s, 1] if len(s) == 2 else [s[0], 1, 1]


def _tiff_size_yxz(path: str) -> list[int]:
    """``_size_yxz`` of a TIFF file, whatever its name ends in: PIW takes .TIF and .TIFF too,
    which MATLAB's list of the files leaves out"""
    from petakit5d.io.imagesize import _tiff_size

    z, y, x = _tiff_size(_expand_home(path))[:3]
    return [int(y), int(x), int(z)]


def check_image_sizes(files: Sequence[str], box: tuple | None) -> list[list[int]]:
    """MATLAB's check_image_sizes: the files of a dataset have one size, or each contains the
    box (the converter takes the first file's size for every time point and channel). Returns the
    sizes [ny nx nz] of several files (of one file, which is not read: none)"""
    from petakit5d.core.bbox import box_to_matlab
    from petakit5d.core.text import mat2str

    if len(files) < 2:
        return []
    sz = [_size_yxz(f) for f in files]
    if box is None:
        k = next((i for i, s in enumerate(sz) if s != sz[0]), None)
        if k is not None:
            raise ImarisError(
                f"The files to convert differ in size ({files[0]}: {mat2str(sz[0])}, "
                f"{files[k]}: {mat2str(sz[k])}); the converter takes the size of the first file "
                "for every time point and channel. Crop them to one size with inputBbox, or "
                "convert them apart.",
                _SIZE_MISMATCH,
            )
        return sz
    mbox = list(box_to_matlab(box))
    ends = mbox[3:]
    # any(sz < inputBbox(4 : 6), 2): an Inf end is past every file, NaN past none
    k = next(
        (i for i, s in enumerate(sz) if any(a < e for a, e in zip(s, ends, strict=True))), None
    )
    if k is not None:
        raise ImarisError(
            f"{files[k]} ({mat2str(sz[k])}) does not contain inputBbox {mat2str(mbox)}, to which "
            "the converter crops every time point and channel.",
            _SIZE_MISMATCH,
        )
    return sz


def _box_fault(piw, zarr_file: bool, box: Sequence[Any] | None, sizes: Sequence[list[int]]) -> bool:
    """whether this PIW's convert_to_ims would scramble files of these sizes [ny nx nz]
    (``PIW_BOX_FIXED``)"""
    if zarr_file or box is None or all(s[:2] == sizes[0][:2] for s in sizes):
        return False
    return PIW_BOX_FIXED is None or _version(piw.__version__) < PIW_BOX_FIXED


def _refuse_box_fault(files: Sequence[str], sizes: Sequence[list[int]]) -> None:
    """refuse a dataset with the fault of ``_box_fault`` that PIW's cluster steps don't take"""
    from petakit5d.core.text import mat2str
    from petakit5d.io.imagesize import _tiff_class, _tiff_header

    c = _tiff_class(_tiff_header(_expand_home(files[0])))
    if c in _VOLUME_TASK_TYPES and not _WINDOWS:
        return
    k = next(i for i, s in enumerate(sizes) if s[:2] != sizes[0][:2])
    raise _err(
        "petakit5d:imaris:boxOfDifferentSizes",
        f"The TIFF files to convert differ in height or width ({files[0]}: {mat2str(sizes[0])}, "
        f"{files[k]}: {mat2str(sizes[k])}). The installed Parallel_Imaris_Writer crops such files "
        "wrong, and the way around it takes only uint8 and uint16 data on Linux and macOS (these "
        f"are {c}{', on Windows' if _WINDOWS else ''}). Crop the files to the box first "
        "(XR_crop_dataset, crop_dataset) and convert the cropped files without it, or convert "
        "zarr arrays.",
    )


_LAYOUT = "petakit5d:imaris:unsupportedLayout"


def _layout_refused(f: str, e: Exception) -> ImarisError:
    return _err(_LAYOUT, f"{f}: {e}")


def _check_layouts(files: Sequence[str]) -> None:
    """refuse zarr arrays whose axes the port does not tell (io's ``ZarrLayoutError``: a Zarr v3
    array of another axis order than the port's or MATLAB's, or one cpp-zarr does not read),
    before MATLAB's size check and before anything is made"""
    from petakit5d.io.imagesize import ZarrLayoutError, zarr_layout, zarr_meta

    for f in files:
        try:
            zarr_layout(zarr_meta(_expand_home(f)))
        except ZarrLayoutError as e:
            raise _layout_refused(f, e) from e


def _zarr_type_and_axes(path: str) -> tuple[str, str]:
    from petakit5d.io.imagesize import zarr_layout, zarr_meta

    meta = zarr_meta(_expand_home(path))
    t = str(meta.get("dtype", meta.get("data_type", "")))
    key = t[-2:] if "dtype" in meta else t
    return _ZARR_CLASS.get(key, t), zarr_layout(meta)


def _types_and_axes(files: Sequence[str], zarr_file: bool, box: tuple | None) -> str:
    """the port's checks of a dataset's files (types, layouts, the box), before anything is
    made; returns the input axes for PIW ('yxz' or 'zyx')"""
    from petakit5d.io import get_image_dtype

    classes, layouts = [], []
    for f in files:
        if zarr_file:
            c, a = _zarr_type_and_axes(f)
        else:
            c, a = get_image_dtype(_expand_home(f)), "yxz"
        if c not in _TYPES:
            raise _err(
                "petakit5d:imaris:unsupportedType",
                f"{f} is of class {c or 'unknown'}; Parallel_Imaris_Writer converts uint8, "
                "uint16, uint32 and single data: convert it to uint16 or single first.",
            )
        classes.append(c)
        layouts.append(a)
    if len(set(classes)) > 1:
        k = next(i for i, c in enumerate(classes) if c != classes[0])
        raise _err(
            "petakit5d:imaris:typeMismatch",
            f"The files to convert differ in class ({files[0]}: {classes[0]}, {files[k]}: "
            f"{classes[k]}); every time point and channel must have one class.",
        )
    if len(set(layouts)) > 1:
        k = next(i for i, a in enumerate(layouts) if a != layouts[0])
        raise _err(
            "petakit5d:imaris:mixedLayouts",
            f"The zarr arrays to convert have two layouts ({files[0]}: {layouts[0]}, "
            f"{files[k]}: {layouts[k]}); convert the arrays of each layout apart.",
        )
    if box is not None:
        why = _box_problem(box)
        if why:
            raise _err(
                "petakit5d:imaris:badBbox",
                f"input_bbox {tuple(box)!r} cannot be cropped to: {why}.",
            )
        if len(files) == 1:
            # (MATLAB's check needs two files)
            s = _size_yxz(files[0])
            zyx = (s[2], s[0], s[1])
            if any(box[q + 3] > zyx[q] for q in range(3)):
                raise _err(
                    "petakit5d:imaris:badBbox",
                    f"{files[0]} (size (z, y, x) {zyx}) does not contain input_bbox {tuple(box)}.",
                )
    return layouts[0] if layouts else "yxz"


def write_timepoints(folder: str, folders: Sequence[str], patterns: Sequence[str], files) -> None:
    """append ``timepoints.txt`` to ``folder`` as the command line writes it: the folders,
    then each channel's pattern and its files, one per time point"""
    lines = [f"Folder Names: {','.join(_expand_home(f) for f in folders)}"]
    for p, ch in zip(patterns, files, strict=True):
        lines.append(f"Channel Pattern: {p}")
        lines += [os.fspath(f) for f in ch]
    with open(join_path(folder, "timepoints.txt"), "a", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def _save_parameters(path: str, values: dict[str, Any], way: dict[str, Any]) -> None:
    """parameters.mat (v7.3) and parameters.json of the call (MATLAB's ``pr``), with the fields of
    ``way``, which MATLAB doesn't have"""
    from petakit5d.core.textfiles import write_json_file
    from petakit5d.io import write_mat
    from petakit5d.params import matlab_results
    from petakit5d.params.values import to_plain

    pr = {k: to_plain(v) for k, v in matlab_results(imaris_conversion_dataset, values).items()}
    if way:
        pr = dict(sorted({**pr, **way}.items(), key=lambda kv: kv[0].lower()))
    write_mat(path + "parameters.mat", {"pr": pr})
    write_json_file(pr, path + "parameters.json")


# ---------------------------------------------------------------------------------------------
# the task of one dataset
# ---------------------------------------------------------------------------------------------


def convert_dataset_to_ims(
    folders: Sequence[str],
    channel_patterns: Sequence[str],
    tmp_fullpath: str,
    out_fullpath: str,
    *,
    zarr_file: bool,
    pixel_sizes: Sequence[float],
    block_size: Sequence[int],
    input_bbox: Sequence[int] | None,
    input_axes: str,
    process_block_size: Sequence[int] | None = None,
) -> None:
    """Convert one dataset to ``out_fullpath`` (a job framework task): ``convert_to_ims`` into
    ``tmp_fullpath`` with every per-axis value in (z, y, x), ``timepoints.txt`` appended, then
    the result published (a result another writer published is kept). A failure does not raise:
    its message goes to ``<tmp name>.error.txt`` for the wrapper, which raises."""

    if os.path.exists(out_fullpath):
        return
    try:
        _convert(
            folders,
            channel_patterns,
            tmp_fullpath,
            out_fullpath,
            zarr_file=zarr_file,
            pixel_sizes=pixel_sizes,
            block_size=block_size,
            input_bbox=input_bbox,
            input_axes=input_axes,
            process_block_size=process_block_size,
        )
    except Exception as e:
        # the wrapper raises for a missing result; the framework would run a task that raises
        # once more in the same process. The cause goes to the wrapper (and the job log).
        import traceback

        traceback.print_exc(file=sys.stdout)
        # a file completed before the failure (timepoints.txt or the publish failed) is not
        # left under its temporary name
        try:
            if os.path.isfile(tmp_fullpath):
                os.remove(tmp_fullpath)
            with open(_error_file(tmp_fullpath), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(f"{type(e).__name__}: {e}")
        except OSError as e2:
            print(f"Could not record the failure: {e2}", flush=True)


def _caller_level() -> int:
    """the stacklevel of a warning that names the first caller outside the petakit5d package
    (the user's line, also through the MATLAB-name layer and the command line)"""
    package = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    frame = sys._getframe(1)
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package):
        frame = frame.f_back
        level += 1
    return level


def _error_file(tmp_fullpath: str) -> str:
    return tmp_fullpath[: -len(".ims")] + ".error.txt"


def _convert(
    folders,
    channel_patterns,
    tmp_fullpath,
    out_fullpath,
    *,
    zarr_file,
    pixel_sizes,
    block_size,
    input_bbox,
    input_axes,
    process_block_size,
) -> None:
    from petakit5d.core.threads import resolve_threads
    from petakit5d.jobs.publish import publish_result

    piw = _piw()
    options = _piw_options(
        folders,
        channel_patterns,
        zarr_file=zarr_file,
        pixel_sizes=pixel_sizes,
        block_size=block_size,
        input_bbox=input_bbox,
        input_axes=input_axes,
        process_block_size=process_block_size,
    )
    files = _input_files(piw, options)
    flat = [] if zarr_file else [f for ch in files for f in ch]
    sizes = [_tiff_size_yxz(f) for f in flat]
    if _box_fault(piw, zarr_file, input_bbox, sizes):
        _refuse_box_fault(flat, sizes)
        _convert_by_steps(tmp_fullpath, out_fullpath, options)
        return
    with _PIW_LOCK:
        piw.convert_to_ims(tmp_fullpath, **options, num_threads=resolve_threads())
    # (the writer checks the sizes at its start and reads the files one after another with the first
    # one's: a TIFF file replaced meanwhile by one of another size is scrambled without an error)
    for f, s in zip(flat, sizes, strict=True):
        if os.path.exists(f) and _tiff_size_yxz(f) != s:
            raise RuntimeError(f"{f} was replaced by a file of another size during the conversion")
    # (written once the file is complete, so that a failed try leaves no lines)
    write_timepoints(
        os.path.dirname(out_fullpath), options["folders"], options["channel_patterns"], files
    )
    publish_result(tmp_fullpath, out_fullpath)


def _convert_by_steps(tmp_fullpath: str, out_fullpath: str, options: dict[str, Any]) -> None:
    """the dataset through PIW's cluster steps in this process, one volume after another, and
    published: the file of ``convert_to_ims``"""
    # (names of its own: another try or call with the same uuid finds nothing of this one)
    tmp = f"{tmp_fullpath[: -len('.ims')]}_{secrets.token_hex(4)}.ims"
    d = _VolumeDataset(tmp, out_fullpath, options)
    try:
        d.plan()
        for i, done in enumerate(d.done):
            convert_volume_to_ims(d.workdir, i, done)
            if not os.path.exists(done):
                break
        d.finish()
    finally:
        d.clean("")
    if d.error:
        raise RuntimeError(d.error)


def _piw_options(
    folders,
    channel_patterns,
    *,
    zarr_file,
    pixel_sizes,
    block_size,
    input_bbox,
    input_axes,
    process_block_size,
) -> dict[str, Any]:
    """the inputs and options of a dataset as ``convert_to_ims`` and ``cluster_plan`` take them"""
    return {
        "folders": [_expand_home(f) for f in folders],
        "channel_patterns": list(channel_patterns),
        "reader": "zarr" if zarr_file else "tiff",
        "voxel_size": tuple(float(v) for v in pixel_sizes),
        "block_size": tuple(int(v) for v in block_size),
        "input_bbox": None if input_bbox is None else tuple(int(v) for v in input_bbox),
        "process_block_size": (
            None if process_block_size is None else tuple(int(v) for v in process_block_size)
        ),
        "order": "C",
        "input_axes": input_axes,
        "x_on_imaris_x": False,
    }


def _input_files(piw, options: dict[str, Any]) -> list[list[str]]:
    """each channel's files, one per time point"""
    # (paths with '/' on every system, parity row F10: the folders reach PIW with '/', and its
    # finder joins a name with '/' on Windows too since 1.3.0; 1.2.0 gave '<folder>/\\<name>')
    found = piw.find_input_files(options["folders"], options["channel_patterns"], options["reader"])
    return [[slash_path(f) for f in ch] for ch in found]


# ---------------------------------------------------------------------------------------------
# one task per volume (PIW's cluster steps)
# ---------------------------------------------------------------------------------------------


def convert_volume_to_ims(
    workdir: str, index: int, done_fullpath: str, unseen_fullpath: str = ""
) -> None:
    """Convert one volume of a planned dataset (a job framework task): PIW's ``cluster_task``
    ``index`` (time point x channels + channel) of ``workdir``, then ``done_fullpath``, a small
    JSON file with the task's times. A volume that is in the file already is skipped; one that
    failed or was killed is run again, and writes the same bytes to the same place. A failure
    does not raise: its message goes to ``<done name>.error.txt`` for the wrapper. Where
    ``workdir`` is not there (a node without the result folder's storage), ``unseen_fullpath``,
    which is not in the result folder, tells the wrapper. With ``unseen_fullpath`` a fault of the
    node raises in a job, so that the job takes no volumes of others, which would fail there too."""
    import json

    from petakit5d.core.threads import resolve_threads
    from petakit5d.jobs.tasks import in_job_process

    if os.path.exists(done_fullpath):
        return
    error = _done_error_file(done_fullpath)
    in_job = bool(unseen_fullpath) and in_job_process()
    if in_job:
        if not _seen(workdir):
            import platform

            # (no message beside the done file: in a folder that shows after all it would count as
            # an error of the data)
            with open(unseen_fullpath, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(platform.node())
            raise FileNotFoundError(f"{workdir} is not there on this node")
        # (before the conversion: a large volume takes longer than another node looks for the
        # folder)
        try:
            with open(f"{workdir}/{_SEEN}", "w"):
                pass
        except OSError:
            pass
    try:
        piw = _piw()
        with _PIW_LOCK:
            r = piw.cluster_task(workdir, _STAGE, int(index), num_threads=resolve_threads())
        # (the framework counts the task as done once this exists: its last step)
        tmp = f"{done_fullpath}_{os.getpid()}"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                {
                    "bytes": r["bytes"],
                    "convertSeconds": r["convert_seconds"],
                    "placeSeconds": r["place_seconds"],
                },
                fh,
            )
        os.replace(tmp, done_fullpath)
    except Exception as e:
        # (as convert_dataset_to_ims: the framework decides about another try)
        import traceback

        traceback.print_exc(file=sys.stdout)
        try:
            with open(error, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(f"{type(e).__name__}: {e}")
        except OSError as e2:
            print(f"Could not record the failure: {e2}", flush=True)
        if in_job and type(e).__name__ in _NODE_ERRORS:
            raise


def _seen(folder: str) -> bool:
    """whether a folder made on another machine is there (shared storage can show it late)"""
    from petakit5d.jobs import files

    end = files._clock() + files.LATE_FILE_TIME
    while not files.batch_file_exist([folder])[0]:
        if files._clock() >= end:
            return False
        files._pause(2.0)
    return True


def _done_error_file(done_fullpath: str) -> str:
    return done_fullpath[: -len(".done")] + ".error.txt"


def _volume_task_class(path: str, zarr_file: bool) -> str:
    from petakit5d.io import get_image_dtype

    return _zarr_type_and_axes(path)[0] if zarr_file else get_image_dtype(_expand_home(path))


def _check_volume_tasks(path: str, zarr_file: bool) -> None:
    """refuse what PIW's cluster steps do not convert to the one-process file"""
    c = _volume_task_class(path, zarr_file)
    if c not in _VOLUME_TASK_TYPES:
        raise _err(
            "petakit5d:imaris:taskPerVolume",
            f"{path} is of class {c}: task_per_volume converts uint8 and uint16 data. Convert "
            "the dataset without it.",
        )


def _volume_task_memory(
    path: str,
    zarr_file: bool,
    box: tuple | None,
    process: Sequence[int] | None,
    block: Sequence[int],
) -> float:
    """GB (2^30) a volume's task needs: the voxels it holds at once (the volume, or a piece of
    process_block_size, which PIW rounds up to whole blocks; of a TIFF file whole planes, also
    with a box), its converted part, which PIW stages in memory, and PIW's buffers"""
    ny, nx, nz = _size_yxz(path)
    size = (nz, ny, nx) if box is None else tuple(int(box[q + 3] - box[q]) for q in range(3))
    voxel = _VOLUME_TASK_TYPES[_volume_task_class(path, zarr_file)]
    raw = size[0] * size[1] * size[2] * voxel / 2**30
    cut = size
    if process is not None:
        cut = tuple(min(-(-p // b) * b, n) for p, b, n in zip(process, block, size, strict=True))
    if not zarr_file:
        # (planes are read whole, then cropped)
        cut = (cut[0], ny, nx)
    held = cut[0] * cut[1] * cut[2] * voxel / 2**30
    return held + _PART_FACTOR * raw + min(max(held, raw), _TASK_EXTRA_GB)


class _VolumeDataset:
    """a dataset converted with one task per volume: PIW's plan in a working folder in the
    result folder, its tasks and their done files, the finished file"""

    def __init__(
        self, tmp_fullpath: str, out_fullpath: str, options: dict[str, Any], number: int = 0
    ) -> None:
        self.tmp = tmp_fullpath
        self.out = out_fullpath
        self.options = options
        self.number = number  # of the dataset in the call
        self.workdir = tmp_fullpath[: -len(".ims")] + ".volumes"
        self.files: list[list[str]] = []
        self.volumes: list[str] = []  # the file of each task
        self.done: list[str] = []  # the done file of each task
        self.error = ""
        self.refused: dict[str, str] = {}  # sbatch's message, by the done file of a refused task
        self.not_data = False  # the error is not the data's: one process may convert them

    def plan(self) -> None:
        """PIW's plan, and the done files' names (a failure is kept for the wrapper's error)"""
        try:
            piw = _piw()
            self.files = _input_files(piw, self.options)
            plan = piw.cluster_plan(self.workdir, file_name=self.tmp, **self.options)
            folder = f"{self.workdir}/done"
            os.makedirs(folder, exist_ok=True)
            nc = plan["channels"]
            name = os.path.basename(self.tmp)[: -len(".ims")]
            for i in range(plan["tasks"]):
                t, c = divmod(i, nc)
                self.volumes.append(self.files[c][t])
                # (a config file's tmpDir is one folder for the markers of every dataset, and two
                # datasets can have files of the same names)
                self.done.append(f"{folder}/{name}_d{self.number}_t{t:04d}_c{c}.done")
        except Exception as e:
            self.volumes, self.done = [], []
            self.error = f"{type(e).__name__}: {e}"
            self.not_data = isinstance(e, OSError)

    def finish(self) -> None:
        """the finished file, once every volume is in it: timepoints.txt, then published"""
        from petakit5d.core.threads import resolve_threads
        from petakit5d.jobs.files import batch_file_exist
        from petakit5d.jobs.publish import publish_result

        if self.error:
            return
        there = batch_file_exist(self.done)
        bad = [i for i, ok in enumerate(there) if not ok]
        if bad:
            i = bad[0]
            why = self.refused.get(self.done[i], "its task left no result (see the job logs)")
            why = self._task_error(i) or why
            self.not_data = self.only_node_errors(bad)
            self.error = (
                f"{len(bad)} of {len(self.done)} volumes were not converted, the first "
                f"{self.volumes[i]}: {why}"
            )
            return
        try:
            _piw().cluster_finish(self.workdir, num_threads=resolve_threads())
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.not_data = True
            return
        try:
            write_timepoints(
                os.path.dirname(self.out),
                self.options["folders"],
                self.options["channel_patterns"],
                self.files,
            )
            publish_result(self.tmp, self.out)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

    def only_node_errors(self, bad: Sequence[int]) -> bool:
        """whether no error of these tasks is the data's"""
        # (a job that left no message was killed, or never started)
        texts = [self._task_error(i) for i in bad]
        return all(not t or t.startswith(_NODE_ERRORS) for t in texts)

    def _task_error(self, i: int) -> str:
        """the message of a task that failed ('': it left none)"""
        try:
            with open(_done_error_file(self.done[i]), encoding="utf-8") as fh:
                return fh.read().strip()
        except OSError:
            return ""

    def seen_by_jobs(self) -> bool:
        """whether a job saw the working folder"""
        from petakit5d.jobs.files import batch_file_exist

        return batch_file_exist([f"{self.workdir}/{_SEEN}"])[0]

    def clean(self, tmp_dir: str) -> None:
        """removes the working folder, the temporary file and the framework's markers"""
        from petakit5d.jobs.publish import remove_path

        if tmp_dir:
            for d in self.done:
                remove_path(join_path(tmp_dir, os.path.basename(d)[: -len(".done")] + ".tmp"))
        for p in (self.workdir, self.tmp):
            if os.path.lexists(p):
                remove_path(p)


def _convert_by_volume(
    datasets: Sequence[_VolumeDataset],
    call: dict[str, Any],
    config_file: str,
    unseen: str = "",
) -> None:
    """Plan the datasets, run one task per volume of all of them (``call``: run_tasks' settings),
    and finish each dataset. ``unseen``: where a task tells that its node does not see the working
    folder; if no job sees it, the tasks end at once."""
    from petakit5d.jobs import framework
    from petakit5d.jobs.config import cluster_config_value
    from petakit5d.jobs.files import batch_file_exist
    from petakit5d.jobs.publish import remove_path
    from petakit5d.jobs.refusals import SlurmSubmitError
    from petakit5d.jobs.tasks import Task

    # (a dataset whose result exists is kept as it is, as by the framework)
    todo = [d for d in datasets if not batch_file_exist([d.out])[0]]
    more = (unseen,) if unseen else ()
    try:
        inputs, outputs, tasks = [], [], []
        for d in todo:
            d.plan()
            inputs += d.volumes
            outputs += d.done
            tasks += [
                Task.of(convert_volume_to_ims, d.workdir, i, f, *more) for i, f in enumerate(d.done)
            ]
        if tasks:
            call = {**call, **_tries(len(tasks), call, call["mem_allocate"])}
            stop = {**call, "final_out_fullpath": unseen}
            try:
                framework.run_tasks(inputs, outputs, tasks, **(stop if unseen else call))
                if unseen and os.path.exists(unseen):
                    with open(unseen, encoding="utf-8") as fh:
                        node = fh.read().strip()
                    if any(d.seen_by_jobs() for d in todo):
                        # (this node only: the others go on, and its volume has its tries)
                        print(f"{node} does not see the result folder; other nodes do.")
                        framework.run_tasks(inputs, outputs, tasks, **call)
                    else:
                        for d in todo:
                            d.error = (
                                d.error or f"{node} does not see the working folder {d.workdir}"
                            )
                            d.not_data = True
                if unseen:
                    _try_left(todo, inputs, outputs, tasks, call)
            except OSError as e:
                # (as a log folder in which this user can't make the call's folder)
                if not unseen:
                    raise
                for d in todo:
                    if not d.error and not all(batch_file_exist(d.done)):
                        d.error, d.not_data = f"{type(e).__name__}: {e}", True
            except SlurmSubmitError as e:
                # (the call's other jobs have ended: the datasets whose volumes are all converted
                # are finished, and the error of the others names the refusal)
                # (without what the refusal says is kept: a dataset not finished keeps nothing)
                text = str(e).partition(" Correct them and run it again")[0]
                why = {outputs[i]: text for i in e.tasks}
                for d in todo:
                    d.refused = why
        for d in todo:
            d.finish()
    finally:
        tmp_dir = cluster_config_value(config_file, "tmpDir", "")
        for d in todo:
            d.clean(tmp_dir)
        if unseen and os.path.lexists(unseen):
            remove_path(unseen)


def _try_left(
    todo: Sequence[_VolumeDataset], inputs: list, outputs: list, tasks: list, call: dict[str, Any]
) -> None:
    """Once more the volumes that failed in all their tries for reasons that aren't the data's (a
    bad node took them each time), if most volumes of their dataset are converted: else a series
    is converted again from its first volume for one that is missing. (If few are, the jobs don't
    work, and more of them wouldn't.)"""
    from petakit5d.jobs import framework
    from petakit5d.jobs.files import batch_file_exist
    from petakit5d.jobs.refusals import SlurmSubmitError

    left: list[int] = []
    first = 0
    for d in todo:
        there = batch_file_exist(d.done)
        bad = [i for i, ok in enumerate(there) if not ok]
        if not d.error and 2 * len(bad) < len(there) and d.only_node_errors(bad):
            left += [first + i for i in bad]
        first += len(there)
    if not left:
        return
    print(
        f"Imaris conversion: the jobs of {len(left)} of {len(outputs)} volumes did not work; these "
        "volumes are tried once more."
    )
    some = [[x[i] for i in left] for x in (inputs, outputs, tasks)]
    try:
        framework.run_tasks(*some, **{**call, **_tries(len(left), call, call["mem_allocate"])})
    except SlurmSubmitError as e:
        e.tasks = tuple(left[i] for i in e.tasks)
        raise


def _run_settings(call: dict[str, Any]) -> dict[str, Any]:
    """run_tasks' settings of a call, the config file's values applied"""
    from petakit5d.jobs import framework

    settings = {p.python: p.default for p in framework.RUN_TASKS_PARAMS}
    settings.update(call)
    if call["config_file"]:
        settings = framework.apply_config(settings, call["config_file"])
    return settings


def _volume_jobs(settings: dict[str, Any], volumes: int, datasets: int) -> dict[str, Any] | None:
    """run_tasks' settings for one task per volume that the user did not ask for, so that a call
    that asked for one large job per dataset does not fill the queue: jobs of at most
    VOLUME_JOB_CPUS CPUs (more where a volume's memory needs them, or the config file asks for
    more), and at once at most VOLUME_JOBS jobs and VOLUME_JOBS_CPUS CPUs, or as many as one job
    per dataset takes, if that is more; never more jobs than the config file's maxJobNum. A job
    goes on with the volumes that have none yet (task runners); jobs that can't (whole nodes, or
    taskRunner off) get their volumes in batches. None if no two volumes can be converted at once.

    settings: the call's with the config file's values, which run_tasks must not read again."""
    from petakit5d.jobs.cluster import job_shape

    s = dict(settings, config_file="")
    if settings["config_file"] and not s["slurm_param"]:
        s["slurm_param"] = " "  # (without any options run_tasks takes the environment's file)
    whole = job_shape(dict(s, mem_allocate=None), datasets).cpus_per_task
    s.update(
        cpus_per_task=min(s["cpus_per_task"], VOLUME_JOB_CPUS),
        task_batch_num=1,
        min_batch_num=1,
        para_batch_num=1,
        min_task_job_num=1,
        run_extra_tasks=False,
    )
    if not s["whole_node_job"]:
        # (mem_allocate is one volume's)
        s.update(gnu_parallel=False, para_job_num=1)
    shape = job_shape(s, volumes)
    jobs = max(VOLUME_JOBS_CPUS, datasets * whole) // shape.cpus_per_task
    jobs = max(1, min(jobs, max(VOLUME_JOBS, datasets), s["max_job_num"], volumes))
    if jobs * shape.para_job_num < 2:
        return None
    s["max_job_num"] = jobs
    if shape.slot_mode or not s["task_runner"]:
        s["task_batch_num"] = -(-volumes // int(jobs * _BATCHES_PER_JOB))
    return s


def _takes_hard_links(folder: str) -> bool:
    """whether files in a folder can have hard links"""
    a = f"{folder}/.pk5d_link_{secrets.token_hex(8)}"
    b = f"{a}_2"
    try:
        with open(a, "x"):
            pass
        os.link(a, b)
        return True
    except (OSError, NotImplementedError, AttributeError):
        return False
    finally:
        for p in (b, a):
            try:
                os.remove(p)
            except OSError:
                pass


# ---------------------------------------------------------------------------------------------
# free space
# ---------------------------------------------------------------------------------------------


def _folder_bytes(folder: str) -> int:
    """what removing a folder frees (a killed call's working folder can hold a whole file)"""
    n = 0
    for d, _, names in os.walk(folder):
        for name in names:
            try:
                st = os.lstat(os.path.join(d, name))
            except OSError:
                continue
            n += getattr(st, "st_blocks", 0) * 512 or st.st_size
    return n


def _raw_bytes(size: Sequence[int], cls: str, box: tuple | None) -> int:
    """bytes of a volume (MATLAB's size) or of its box, uncompressed"""
    n = [int(v) for v in size] if box is None else [int(box[q + 3] - box[q]) for q in range(3)]
    return n[0] * n[1] * n[2] * {"uint8": 1, "uint16": 2}.get(cls, 4)


def _sample(path: str, zarr_file: bool, box: tuple | None):
    """pieces of a volume (or its box), spread over it, as one (z, y, x) array"""
    import numpy as np

    from petakit5d.io import read_tiff, read_zarr

    ny, nx, nz = _size_yxz(path)
    box = (0, 0, 0, nz, ny, nx) if box is None else box
    starts = []
    for q in range(3):
        n, piece = box[q + 3] - box[q], min(_SAMPLE_PIECE[q], box[q + 3] - box[q])
        count = min(_SAMPLE_GRID[q], n // piece)
        # (one in each of count equal parts, at uneven distances: at even ones they can be copies of
        # each other in data with a period, which the compression would find)
        part = n / count
        at = {
            box[q] + int(k * part + (0.5 + 0.618034 * k) % 1 * (part - piece)) for k in range(count)
        }
        starts.append([(a, a + piece) for a in sorted(at)])
    f = _expand_home(path)
    planes = []
    for z in starts[0]:
        if zarr_file:
            rows = [
                [
                    # (one plane comes back as an image)
                    read_zarr(f, input_bbox=(z[0], y[0], x[0], z[1], y[1], x[1])).reshape(
                        z[1] - z[0], y[1] - y[0], x[1] - x[0]
                    )
                    for x in starts[2]
                ]
                for y in starts[1]
            ]
        else:
            a = read_tiff(f, range=z).reshape(z[1] - z[0], ny, nx)
            rows = [[a[:, y[0] : y[1], x[0] : x[1]] for x in starts[2]] for y in starts[1]]
        planes.append(np.concatenate([np.concatenate(r, axis=2) for r in rows], axis=1))
    return np.ascontiguousarray(np.concatenate(planes, axis=0))


def _compressed_share(files: Sequence[str], zarr_file: bool, box: tuple | None) -> float:
    """the compressed size of the .ims chunks of a dataset over its uncompressed size: PIW writes
    samples of a few files to a temporary .ims"""
    import tempfile

    import h5py

    n = min(_SAMPLE_FILES, len(files))
    some = [files[round(k * (len(files) - 1) / max(1, n - 1))] for k in range(n)]
    stored = raw = 0
    with tempfile.TemporaryDirectory() as folder:
        for f in dict.fromkeys(some):
            a = _sample(f, zarr_file, box)
            out = f"{folder}/sample.ims"
            with _PIW_LOCK:
                _piw().write_ims(out, a)
            with h5py.File(out, "r") as h:
                data = h["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data"]
                stored += data.id.get_storage_size()
            raw += a.nbytes
    return min(1.0, stored / raw)


def _check_space(
    datasets: Sequence[tuple[str, int, int, Sequence[str]]],
    zarr_file: bool,
    box: tuple | None,
    refuse: bool,
) -> None:
    """Refuse a call whose files clearly don't fit in the free space of their folders, and warn
    if it is close, or without ``refuse``. datasets: per file to write its folder (or the
    nearest one that exists), the bytes the call removes there first, those of its volumes
    uncompressed, and the inputs. A conversion holds nothing but the file being written there (a
    volume's converted part is in memory, where the job has it)."""
    import shutil

    disks: dict[Any, list] = {}
    for d in datasets:
        try:
            disks.setdefault(os.stat(d[0]).st_dev, []).append(d)
        except OSError:
            continue
    for some in disks.values():
        folder = some[0][0]
        try:
            disk = shutil.disk_usage(folder)
            if disk.total <= 0:
                continue  # (a file system that doesn't tell: FUSE's default)
            free = disk.free + sum(d[1] for d in some)
            if free >= SPACE_WARN * SPACE_LEVELS * sum(d[2] for d in some):
                continue
            need = SPACE_LEVELS * sum(
                raw * _compressed_share(files, zarr_file, box) for _, _, raw, files in some
            )
        except Exception as e:
            # (a file that can't be read is the conversion's to report)
            print(f"The free space of {folder} could not be checked: {type(e).__name__}: {e}")
            continue
        what = "file" if len(some) == 1 else f"{len(some)} files"
        text = (
            f"The Imaris {what} to write in {folder} will take about {_size_text(need)} "
            f"(estimated from samples of the data), and {_size_text(free)} are free there"
        )
        if refuse and free < SPACE_REFUSE * need:
            raise _err(
                "petakit5d:imaris:noSpace",
                f"{text}. Nothing was converted. check_free_space=False converts anyway.",
            )
        if free < SPACE_WARN * need:
            warnings.warn(
                ImarisWarning(
                    f"{text}: it may not fit. A file written to a full disk can be damaged "
                    "without an error: check it (docs/guide/imaris.md, 'Free space')."
                ),
                stacklevel=_caller_level(),
            )


def _size_text(n: float) -> str:
    return f"{n / 1e12:.2f} TB" if n >= 1e12 else f"{n / 1e9:.2f} GB"


# ---------------------------------------------------------------------------------------------
# the dataset wrapper
# ---------------------------------------------------------------------------------------------


def _tries(n: int, call: dict[str, Any], memory: float | None = None) -> dict[str, int]:
    """one try wherever the conversion runs in this process (local mode, or one task with master
    compute on a cluster, if its memory (GB) fits this process's own job): a conversion that fails
    is not run again; Slurm jobs get the framework's tries"""
    from petakit5d.jobs.config import cluster_config_value
    from petakit5d.jobs.coordinator import coordinator_computes, settings_master_fit
    from petakit5d.jobs.tasks import in_job_process

    config, computes = call["config_file"], call["master_compute"]
    if in_job_process():
        computes = coordinator_computes(config)
    else:
        computes = cluster_config_value(config, "masterCompute", computes)
    here = not call["parse_cluster"]
    if not here and n == 1 and bool(computes):
        # (as run_tasks decides it)
        here = settings_master_fit(_run_settings({**call, "mem_allocate": memory})).fits
    return {"max_trial_num": 1} if here else {}


def _raise_failed(failed: Sequence[str], n: int) -> None:
    if failed:
        raise _err(
            "petakit5d:imaris:notConverted",
            f"{len(failed)} of {n} Imaris files were not written: " + "; ".join(failed),
        )


def _matlab_in(kwargs: dict[str, Any]) -> dict[str, Any]:
    """MATLAB's wrapper ignores names it does not know, localWorkerNum among them: without
    taskPerVolume it stays without effect"""
    if not kwargs.get("task_per_volume", False):
        kwargs.pop("local_worker_num", None)
    return kwargs


@register(
    "XR_imaris_conversion_data_wrapper",
    Param("dataPaths", "@(x) ischar(x) || iscell(x)", "Dataset folders (one or several)."),
    Param("resultDirName", "@(x) ischar(x)", "Result folder under each data path."),
    Param("overwrite", "@(x) islogical(x)", "Remove an existing result folder first."),
    Param("channelPatterns", "@iscell", "Channel identifiers: each pattern is one channel."),
    Param("pixelSizes", "@isnumeric", "Voxel sizes (dz, dy, dx) in um.", convert="size_yxz"),
    Param("zarrFile", "@islogical", "The inputs are zarr arrays (else tiff files)."),
    Param(
        "blockSize",
        "@isnumeric",
        "Size (z, y, x) of the blocks handed to the Imaris writer.",
        convert="size_yxz",
    ),
    Param(
        "inputBbox",
        "@isnumeric",
        "Box (z0, y0, x0, z1, y1, x1) every input is cropped to (tiff or zarr).",
        convert="bbox",
    ),
    Param("converterPath", "@ischar", "MATLAB's converter binary: not used, must be empty."),
    Param(
        "parseCluster",
        "@islogical",
        "Run the datasets (one task per volume: their volumes) as Slurm jobs.",
    ),
    Param("masterCompute", "@islogical", "This process converts too."),
    Param("jobLogDir", "@ischar", "Folder of the job logs."),
    Param(
        "cpusPerTask",
        "@isnumeric",
        "CPUs of a Slurm job (a dataset's, or a volume's: then at most 8, unless taskPerVolume is "
        "true or its memory needs more).",
    ),
    Param("uuid", "@ischar", "Id of the temporary names (empty: a new one)."),
    Param("mccMode", "@islogical", "MATLAB's compiled mode (accepted and ignored)."),
    Param("configFile", "@ischar", "Cluster configuration file."),
    Param(
        "processBlockSize",
        None,
        "Size (z, y, x) of the pieces of a time point held in memory (None: a whole time "
        "point; TIFF: along z only).",
        py="process_block_size",
        python_only=True,
    ),
    Param(
        "taskPerVolume",
        "@(x) isempty(x) || islogical(x)",
        "One task per time point and channel, all writing into the one file (uint8 and uint16; "
        "not on Windows). None: as Slurm jobs, a few at once, where the data and storage allow it.",
        python_only=True,
    ),
    Param(
        "localWorkerNum",
        None,
        "With taskPerVolume true and without a cluster, convert up to this many volumes at once.",
        python_only=True,
        mcc="str2num",
    ),
    Param(
        "checkFreeSpace",
        "@islogical",
        "Refuse files that clearly don't fit in the free space (false: only warn).",
        python_only=True,
    ),
    keep_unmatched=True,
    matlab_in=_matlab_in,
    task="B01",
)
def imaris_conversion_dataset(
    data_paths: str | Sequence[str | Sequence[str]],
    *,
    result_dir_name: str = "imaris",
    overwrite: bool | Sequence[bool] = False,
    channel_patterns: Sequence[str] = ("CamA_ch0", "CamA_ch1", "CamB_ch0"),
    pixel_sizes: Sequence[float] = (0.108, 0.108, 0.108),
    zarr_file: bool = False,
    block_size: Sequence[int] = (64, 64, 64),
    input_bbox: Sequence[int] | None = None,
    converter_path: str = "",
    parse_cluster: bool = True,
    master_compute: bool = True,
    job_log_dir: str = "../job_logs",
    cpus_per_task: float = 24,
    uuid: str = "",
    mcc_mode: bool = False,
    config_file: str = "",
    process_block_size: Sequence[int] | None = None,
    task_per_volume: bool | None = None,
    local_worker_num: float = 1,
    check_free_space: bool = True,
) -> None:
    """Convert each dataset to one Imaris file, ``<data path>/<result_dir_name>/<name>.ims``
    (``XR_imaris_conversion_data_wrapper``), through Parallel_Imaris_Writer's Python API (the
    ``imaris`` extra): one job framework task per dataset.

    The files of a dataset are those of its folder (``.tif``, or ``.zarr`` with ``zarr_file``)
    whose names contain a channel pattern; each pattern is one channel (in the order given) and
    its files are the time points. A dataset given as a list of folders takes the files of all
    of them (its result goes into the first). ``pixel_sizes`` and ``block_size`` are (z, y, x),
    ``input_bbox`` (z0, y0, x0, z1, y1, x1), 0-based, end excluded; tiff, MATLAB's zarr and the
    port's zarr give the same file. Imaris X is the image's y and Imaris Y its x (PIW's rule).
    ``process_block_size`` (Python only) bounds the memory of a time point.

    ``task_per_volume`` (Python only) runs one task per time point and channel instead of one
    per dataset; the tasks write into the one file, which is the same. For uint8 and uint16 data
    on Linux and macOS. None (the default): where the tasks are Slurm jobs, there are two volumes
    or more and the result folder takes hard links, with at most 12 jobs of 8 CPUs at once (or as
    much as one job per dataset takes, if that is more), which go on with the next volumes; and
    one task per dataset if that can't run. True: always (what can't be done raises), as Slurm
    jobs of ``cpus_per_task`` CPUs, one per volume, or, without a cluster, on
    ``local_worker_num`` local processes at once. False: one task per dataset (a single one with
    ``master_compute`` in this process).

    ``check_free_space`` (Python only): files that clearly don't fit in the free space of the
    result folder's storage are refused before anything is made; False only warns.
    """
    values = dict(locals())
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.paths import fileparts
    from petakit5d.io.imagesize import ZarrLayoutError
    from petakit5d.jobs import framework
    from petakit5d.jobs.tasks import Task

    if converter_path:
        raise _err(
            "petakit5d:imaris:converterPath",
            "converterPath is not used by the port: the conversion runs Parallel_Imaris_Writer's "
            "Python API (the imaris extra). Leave it empty.",
        )
    voxel = _voxel_size(pixel_sizes)
    block = _sizes3(block_size, "block_size")
    process = (
        None if process_block_size is None else _sizes3(process_block_size, "process_block_size")
    )
    box = _box(input_bbox)
    if isinstance(task_per_volume, (tuple, list)) and not task_per_volume:
        task_per_volume = None  # (MATLAB's [])
    if task_per_volume and _WINDOWS:
        raise _err(
            "petakit5d:imaris:taskPerVolume",
            "task_per_volume does not run on Windows (Parallel_Imaris_Writer's cluster steps for "
            "a time series need Linux or macOS). Convert the datasets without it.",
        )
    if not isinstance(local_worker_num, numbers.Real) or (
        local_worker_num != 1 and not task_per_volume
    ):
        raise _err(
            "petakit5d:imaris:badValue",
            "local_worker_num is the number of volumes converted at once with "
            "task_per_volume=True.",
        )

    if not uuid:
        uuid = get_uuid()
    given = [data_paths] if isinstance(data_paths, (str, os.PathLike)) else list(data_paths)
    datasets: list[list[str]] = []
    for d in given:
        fs = [d] if isinstance(d, (str, os.PathLike)) else list(d)
        fs = [slash_path(f) for f in fs]
        datasets.append([_folder(f) for f in fs])
    ow = _first_flag(overwrite)
    patterns = [str(p) for p in channel_patterns]

    if parse_cluster:
        from petakit5d.jobs.slurm import check_slurm_cluster

        # (MATLAB checks with the last dataset's path)
        last = datasets[-1][0] if datasets else ""
        parse_cluster = bool(check_slurm_cluster(last, job_log_dir).parse_cluster)
    if parse_cluster and not config_file:
        from petakit5d.jobs.config import default_config_file

        config_file = default_config_file()  # (the environment's: it shapes the volumes' jobs)

    call = {
        "cpus_per_task": cpus_per_task,
        "parse_cluster": parse_cluster,
        "master_compute": master_compute,
        "job_log_dir": job_log_dir,
        "mcc_mode": mcc_mode,
        "config_file": config_file,
    }
    # one task per volume without being asked: None once something speaks against it
    settings = None
    if task_per_volume is None and parse_cluster and not _WINDOWS:
        settings = _run_settings(call)
        if not settings["parse_cluster"] or settings["cluster_type"] != "slurm":
            settings = None
    why_whole = ""

    ims_name = result_dir_name or "imaris"
    reader = "zarr" if zarr_file else "tiff"
    # every dataset is checked before anything is made for any of them
    plans = []
    memory = 0.0
    space = []
    piw = None
    for folders in datasets:
        first = folders[0]
        names = _with_pattern(_list(first, zarr_file), patterns)
        if not names:
            warnings.warn(
                ImarisWarning(
                    f"Folder {first if len(folders) == 1 else folders} does not contain any file "
                    "that contains the given channel patterns!"
                ),
                stacklevel=_caller_level(),
            )
            continue
        files = _dataset_files(folders, zarr_file, patterns)
        if zarr_file:
            _check_layouts(files)
        try:
            sizes = check_image_sizes(files, box)
            axes = _types_and_axes(files, zarr_file, box)
        except ZarrLayoutError as e:
            # (a file that _check_layouts passed and that changed since)
            raise _err(_LAYOUT, str(e)) from e
        cls = _volume_task_class(files[0], zarr_file)
        if task_per_volume:
            _check_volume_tasks(files[0], zarr_file)
        elif settings is not None and cls not in _VOLUME_TASK_TYPES:
            settings = None
            why_whole = f"{files[0]} is of class {cls} (one task per volume: uint8 and uint16)"
        if task_per_volume or settings is not None:
            # (with a box the files can differ in size)
            by_size = {tuple(s): f for s, f in zip(sizes, files, strict=False)}
            for f in by_size.values() or files[:1]:
                memory = max(memory, _volume_task_memory(f, zarr_file, box, process, block))
        if piw is None:
            piw = _piw()
        try:
            piw.find_input_files([_expand_home(f) for f in folders], patterns, reader)
        except (OSError, ValueError) as e:
            raise _err(
                "petakit5d:imaris:inputFiles", f"{e} (folders {folders}, patterns {patterns})"
            ) from e
        if not task_per_volume and _box_fault(piw, zarr_file, box, sizes):
            _refuse_box_fault(files, sizes)
        plans.append((folders, names[0], axes, len(files)))
        made = _expand_home(f"{first}{ims_name}/")
        old = os.path.isdir(made)
        if ow or not os.path.exists(f"{made}{fileparts(names[0])[1]}.ims"):
            raw = sum(_raw_bytes(s, cls, box) for s in sizes or [_size_yxz(files[0])])
            gone = _folder_bytes(made) if old and ow else 0
            space.append((made if old else _expand_home(first), gone, raw, files))
    _check_space(space, bool(zarr_file), box, bool(check_free_space))

    folders_made = []
    for folders, name, _, _ in plans:
        ims_path = _expand_home(f"{folders[0]}{ims_name}/")
        if ow and os.path.isdir(ims_path):
            import shutil

            shutil.rmtree(ims_path)
        if not os.path.isdir(ims_path):
            os.makedirs(ims_path, exist_ok=True)
            from petakit5d.io.tiff import group_writable

            group_writable(ims_path)
        folders_made.append((ims_path, os.path.exists(f"{ims_path}{fileparts(name)[1]}.ims")))

    # one task per volume where it wasn't asked for: with two volumes or more to convert
    todo = [
        (path, plan[3])
        for plan, (path, there) in zip(plans, folders_made, strict=True)
        if not there
    ]
    by_volume = bool(task_per_volume)
    n_volumes = sum(n for _, n in todo)
    if settings is not None and n_volumes > len(todo):
        no_links = [path for path, _ in todo if not _takes_hard_links(path)]
        settings = _volume_jobs({**settings, "mem_allocate": memory}, n_volumes, len(todo))
        if no_links:
            why_whole = f"{no_links[0]} takes no hard links"
        elif settings is None:
            why_whole = (
                "only one volume could be converted at a time (the configuration file's maxJobNum, "
                f"or the {memory:.0f} GB of memory a volume needs)"
            )
        else:
            by_volume = True
            print(
                f"Imaris conversion: one task per volume ({n_volumes} volumes, "
                f"{len(todo)} {'dataset' if len(todo) == 1 else 'datasets'}), at most "
                f"{settings['max_job_num']:.0f} jobs at once."
            )
    if why_whole and n_volumes > len(todo):
        print(f"Imaris conversion: one task per dataset, since {why_whole}.")

    inputs, outputs, tasks, errors = [], [], [], []
    volume_datasets = []
    # with one task per volume, a call's working folders, done files and markers are its own, also
    # when calls have the same uuid: what an earlier call converted can be of files changed since,
    # and another call can still be running
    token = secrets.token_hex(4)
    tmp_id = f"{uuid}_{token}" if by_volume else uuid
    for (folders, name, axes, _), (ims_path, there) in zip(plans, folders_made, strict=True):
        first = folders[0]
        stem = fileparts(name)[1]
        # (the parameters say which way was taken: [] for a result that is kept; without a cluster
        # they are MATLAB's unless it was asked for)
        way = None if there else by_volume
        ways = {"taskPerVolume": way} if parse_cluster or by_volume else {}
        _save_parameters(ims_path, values, ways)

        inputs.append(f"{_expand_home(first)}/{name}")
        out = f"{ims_path}{stem}.ims"
        outputs.append(out)
        options = {
            "zarr_file": bool(zarr_file),
            "pixel_sizes": list(voxel),
            "block_size": list(block),
            "input_bbox": None if box is None else [int(v) for v in box],
            "input_axes": axes,
            "process_block_size": None if process is None else list(process),
        }
        if by_volume:
            piw_options = _piw_options(folders, patterns, **options)
            tmp = f"{ims_path}{stem}_{tmp_id}.ims"
            volume_datasets.append(_VolumeDataset(tmp, out, piw_options, len(volume_datasets)))
        tmp = f"{ims_path}{stem}_{uuid}.ims"
        errors.append(_error_file(tmp))
        tasks.append(Task.of(convert_dataset_to_ims, folders, patterns, tmp, out, **options))

    if not tasks:
        return
    n_all = len(outputs)
    failed = []
    if by_volume:
        if settings is None:
            jobs = {**call, "local_worker_num": local_worker_num, "mem_allocate": memory}
            _convert_by_volume(volume_datasets, jobs, config_file)
        else:
            # (the folder of the call's task files, which every job must see)
            from petakit5d.jobs.slurm import check_slurm_cluster

            data_path = fileparts(inputs[-1])[0]
            logs = check_slurm_cluster(data_path, settings["job_log_dir"]).job_log_dir
            settings["job_log_dir"] = logs
            unseen = f"{settings['tmp_dir'] or logs}/imaris_{uuid}_{token}.unseen"
            _convert_by_volume(volume_datasets, settings, config_file, unseen)
        left = []
        for k, d in enumerate(volume_datasets):
            if not d.error and os.path.isfile(d.out):
                continue
            if settings is not None and d.not_data:
                print(
                    f"Imaris conversion: the volume tasks of {d.out} did not work ({d.error}). "
                    "It is converted as one task."
                )
                _save_parameters(folders_made[k][0], values, {"taskPerVolume": False})
                left.append(k)
            else:
                failed.append(f"{d.out}" + (f" ({d.error})" if d.error else ""))
        if not left:
            _raise_failed(failed, n_all)
            return
        inputs, outputs, tasks, errors = (
            [v[k] for k in left] for v in (inputs, outputs, tasks, errors)
        )
    from petakit5d.jobs.config import cluster_config_value

    done = framework.run_tasks(inputs, outputs, tasks, **_tries(len(tasks), call), **call)
    for ok, out, err in zip(done, outputs, errors, strict=True):
        why = ""
        if os.path.isfile(err):
            with open(err, encoding="utf-8") as fh:
                why = fh.read().strip()
            os.remove(err)
        if ok and os.path.isfile(out):
            continue
        # the framework's marker of the task (left when its result is missing), in the result
        # folder or in a cluster config file's tmpDir
        for folder in (os.path.dirname(out), cluster_config_value(config_file, "tmpDir", "")):
            marker = join_path(folder, fileparts(out)[1] + ".tmp") if folder else ""
            if marker and os.path.isfile(marker):
                os.remove(marker)
        failed.append(f"{out}" + (f" ({why})" if why else ""))
    _raise_failed(failed, n_all)
