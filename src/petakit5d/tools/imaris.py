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
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import warnings
from collections.abc import Sequence
from typing import Any

from petakit5d.core.paths import join_path, slash_path
from petakit5d.params import Param, register

__all__ = [
    "MIN_PIW_VERSION",
    "ImarisError",
    "ImarisWarning",
    "convert_dataset_to_ims",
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
_INSTALL = 'pip install "petakit5d[imaris]"'
_SIZE_MISMATCH = "XR_imaris_conversion_data_wrapper:sizeMismatch"
# the classes PIW converts (MATLAB's names)
_TYPES = ("uint8", "uint16", "uint32", "single")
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


def check_image_sizes(files: Sequence[str], box: tuple | None) -> None:
    """MATLAB's check_image_sizes: the files of a dataset have one size, or each contains the
    box (the converter takes the first file's size for every time point and channel)"""
    from petakit5d.core.bbox import box_to_matlab
    from petakit5d.core.text import mat2str

    if len(files) < 2:
        return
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
        return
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


def _save_parameters(path: str, values: dict[str, Any]) -> None:
    """parameters.mat (v7.3) and parameters.json of the call (MATLAB's ``pr``)"""
    from petakit5d.core.textfiles import write_json_file
    from petakit5d.io import write_mat
    from petakit5d.params import matlab_results
    from petakit5d.params.values import to_plain

    pr = {k: to_plain(v) for k, v in matlab_results(imaris_conversion_dataset, values).items()}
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
    reader = "zarr" if zarr_file else "tiff"
    folders = [_expand_home(f) for f in folders]
    patterns = list(channel_patterns)
    # (paths with '/' on every system, parity row F10: the folders reach PIW with '/', and its
    # finder joins a name with '/' on Windows too since 1.3.0; 1.2.0 gave '<folder>/\\<name>')
    files = [[slash_path(f) for f in ch] for ch in piw.find_input_files(folders, patterns, reader)]
    piw.convert_to_ims(
        tmp_fullpath,
        folders=folders,
        channel_patterns=patterns,
        reader=reader,
        voxel_size=tuple(float(v) for v in pixel_sizes),
        block_size=tuple(int(v) for v in block_size),
        input_bbox=None if input_bbox is None else tuple(int(v) for v in input_bbox),
        process_block_size=(
            None if process_block_size is None else tuple(int(v) for v in process_block_size)
        ),
        order="C",
        input_axes=input_axes,
        x_on_imaris_x=False,
        num_threads=resolve_threads(),
    )
    # (written once the file is complete, so that a failed try leaves no lines)
    write_timepoints(os.path.dirname(out_fullpath), folders, patterns, files)
    publish_result(tmp_fullpath, out_fullpath)


# ---------------------------------------------------------------------------------------------
# the dataset wrapper
# ---------------------------------------------------------------------------------------------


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
    Param("parseCluster", "@islogical", "Run the datasets as Slurm jobs."),
    Param("masterCompute", "@islogical", "This process converts too."),
    Param("jobLogDir", "@ischar", "Folder of the job logs."),
    Param("cpusPerTask", "@isnumeric", "CPUs of a dataset's Slurm job."),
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
    keep_unmatched=True,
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

    ims_name = result_dir_name or "imaris"
    reader = "zarr" if zarr_file else "tiff"
    # every dataset is checked before anything is made for any of them
    plans = []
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
            check_image_sizes(files, box)
            axes = _types_and_axes(files, zarr_file, box)
        except ZarrLayoutError as e:
            # (a file that _check_layouts passed and that changed since)
            raise _err(_LAYOUT, str(e)) from e
        if piw is None:
            piw = _piw()
        try:
            piw.find_input_files([_expand_home(f) for f in folders], patterns, reader)
        except (OSError, ValueError) as e:
            raise _err(
                "petakit5d:imaris:inputFiles", f"{e} (folders {folders}, patterns {patterns})"
            ) from e
        plans.append((folders, names[0], axes))

    inputs, outputs, tasks, errors = [], [], [], []
    for folders, name, axes in plans:
        first = folders[0]
        stem = fileparts(name)[1]
        ims_path = _expand_home(f"{first}{ims_name}/")
        if ow and os.path.isdir(ims_path):
            import shutil

            shutil.rmtree(ims_path)
        if not os.path.isdir(ims_path):
            os.makedirs(ims_path, exist_ok=True)
            from petakit5d.io.tiff import group_writable

            group_writable(ims_path)
        _save_parameters(ims_path, values)

        inputs.append(f"{_expand_home(first)}/{name}")
        out = f"{ims_path}{stem}.ims"
        outputs.append(out)
        tmp = f"{ims_path}{stem}_{uuid}.ims"
        errors.append(_error_file(tmp))
        tasks.append(
            Task.of(
                convert_dataset_to_ims,
                folders,
                patterns,
                tmp,
                out,
                zarr_file=bool(zarr_file),
                pixel_sizes=list(voxel),
                block_size=list(block),
                input_bbox=None if box is None else [int(v) for v in box],
                input_axes=axes,
                process_block_size=None if process is None else list(process),
            )
        )

    if not tasks:
        return
    # one try wherever the conversion runs in this process (local mode, or one dataset with
    # master compute on a cluster): a conversion that fails is not run again; Slurm jobs get
    # the framework's tries
    from petakit5d.jobs.config import cluster_config_value
    from petakit5d.jobs.coordinator import coordinator_computes
    from petakit5d.jobs.tasks import in_job_process

    if in_job_process():
        computes = coordinator_computes(config_file)
    else:
        computes = cluster_config_value(config_file, "masterCompute", master_compute)
    here = not parse_cluster or (len(tasks) == 1 and bool(computes))
    tries = {"max_trial_num": 1} if here else {}
    done = framework.run_tasks(
        inputs,
        outputs,
        tasks,
        cpus_per_task=cpus_per_task,
        parse_cluster=parse_cluster,
        master_compute=master_compute,
        job_log_dir=job_log_dir,
        mcc_mode=mcc_mode,
        config_file=config_file,
        **tries,
    )
    failed = []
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
    if failed:
        raise _err(
            "petakit5d:imaris:notConverted",
            f"{len(failed)} of {len(outputs)} Imaris files were not written: " + "; ".join(failed),
        )
