"""ND2 and CZI files to tiff or zarr (``XR_bioformats_to_tiff_or_zarr_wrapper``), without
Bio-Formats.

MATLAB's wrapper reads its files through Bio-Formats' ``bfopen`` (GPL Java), which the
BSD-3-Clause port neither copies nor depends on. The port reads the wrapper's two default
formats with permissive readers, the optional ``formats`` extra (``pip install
petakit5d[formats]``):

- ``.nd2``: ``nd2`` (BSD-3-Clause; with dask, ome-types, pydantic and xsdata: BSD-3 and MIT);
- ``.czi``: ``czifile`` (BSD-3-Clause) with ``imagecodecs`` (BSD-3-Clause; its bundled codec
  libraries under permissive licences), on Python 3.12 and newer: czifile's releases with the API
  used here need it, so on Python 3.11 the extra has ``nd2`` alone and a ``.czi`` raises.
  (``nd2`` decodes the JPEG 2000 frames of ND2 files in the legacy format with imagecodecs too:
  add it there with ``pip install imagecodecs``.)

Other formats raise ``BioformatsError`` naming the supported ones. Each file is one task of the
job framework (in this process by default, as MATLAB converts file after file).

What is converted, as MATLAB does it: each series (an ND2 position ``P``, a CZI scene) is a
stack of planes in Bio-Formats' usual order, channel fastest, then z, then t; the planes are
dealt to the channels in turn (MATLAB's ``reshape(vol, ny, nx, nChannels, [])``), and each
channel's planes, in order, are its z slices:
``<name>_ch<c>`` (``<name>_fov<series, 4 digits>_ch<c>`` for files of several series), as tiff or
as zarr (chunks ``block_size`` capped at the volume, the ``/`` separator above 10,000 chunks),
written under a temporary name and renamed; existing results are kept unless ``over_write``.

The number of channels is each series' own (parity row BF1). MATLAB deals the planes to
``nChannels`` channels, 2 unless given, whatever the file has: of a file of three channels each
result then holds planes of all three, without a word. Here an ``n_channels`` that is not the file's
is an error, and so is an existing result that has another number of slices than its channel (one
that an earlier version or MATLAB made with a wrong number): it would stay beside right ones.
Differences from bfopen: planes come from the readers' axis labels (``T``, ``Z``, ``C``), so a
file whose Bio-Formats dimension order is not XYCZT, an RGB file, or a file with other axes of
more than one element (CZI mosaics, phases, rotations, illuminations) raises instead of being
read in another order; a CZI mosaic is not split into tiles.
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np

from petakit5d.jobs.resume import own_write, same_array, whole_temporary
from petakit5d.params import Param, register

__all__ = [
    "SUPPORTED_FORMATS",
    "BioformatsError",
    "bioformats_to_tiff_or_zarr_dataset",
    "bioformats_to_tiff_or_zarr_file",
    "read_series",
]

SUPPORTED_FORMATS = (".nd2", ".czi")
_PLANE_AXES = ("T", "Z", "C")


class BioformatsError(RuntimeError):
    """An error of the conversion; ``identifier`` is MATLAB's error id where MATLAB has one."""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


def _unsupported(what: str) -> BioformatsError:
    return BioformatsError(
        f"{what}: only {', '.join(SUPPORTED_FORMATS)} files are converted (Bio-Formats is not "
        "part of the port; these are read by nd2 and czifile, the formats extra)",
        "petakit5d:bioformats:unsupportedFormat",
    )


def _import(name: str):
    import importlib

    try:
        return importlib.import_module(name)
    except ImportError as err:
        raise ImportError(
            f"{name} is needed to read this file: pip install petakit5d[formats]"
        ) from err


class _Layout(NamedTuple):
    """what a series holds, from its axes: its channels, its planes (of all channels), their size"""

    channels: int
    planes: int
    ny: int
    nx: int


def _layout(shape: Sequence[int], dims: Sequence[str], what: str) -> _Layout:
    """the layout of a series of the axes ``dims``; axes that are not converted raise"""
    dims = [str(d) for d in dims]
    if len(dims) != len(shape) or "Y" not in dims or "X" not in dims:
        raise BioformatsError(f"{what}: unexpected axes {''.join(dims)}")
    extra = [
        d for d, n in zip(dims, shape, strict=True) if d not in (*_PLANE_AXES, "Y", "X") and n > 1
    ]
    if extra:
        raise BioformatsError(
            f"{what}: axes {''.join(extra)} with more than one element (RGB samples, mosaic "
            "tiles, ...) are not converted",
            "petakit5d:bioformats:unsupportedAxes",
        )
    n = {d: int(k) for d, k in zip(dims, shape, strict=True)}
    return _Layout(n.get("C", 1), math.prod(n.get(d, 1) for d in _PLANE_AXES), n["Y"], n["X"])


def _planes(a: np.ndarray, dims: Sequence[str], what: str) -> np.ndarray:
    """the (plane, y, x) stack of one series: other axes of one element dropped, planes in
    Bio-Formats' XYCZT order (c fastest, then z, then t)"""
    dims = [str(d) for d in dims]
    _layout(a.shape, dims, what)
    keep = [i for i, d in enumerate(dims) if d in (*_PLANE_AXES, "Y", "X")]
    drop = tuple(i for i in range(a.ndim) if i not in keep)
    a = a.reshape([n for i, n in enumerate(a.shape) if i not in drop]) if drop else a
    kd = [dims[i] for i in keep]
    for d in _PLANE_AXES:
        if d not in kd:
            a = a[np.newaxis]
            kd = [d, *kd]
    a = np.transpose(a, [kd.index(d) for d in (*_PLANE_AXES, "Y", "X")])
    return np.ascontiguousarray(a).reshape(-1, a.shape[-2], a.shape[-1])


def _refuse_rgb(f, path: str) -> None:
    if f.is_rgb or f.components_per_channel > 1:
        raise BioformatsError(
            f"{path}: RGB files are not converted", "petakit5d:bioformats:unsupportedAxes"
        )


def _nd2_layouts(path: str) -> list[_Layout]:
    nd2 = _import("nd2")
    with nd2.ND2File(path) as f:
        _refuse_rgb(f, path)
        sizes = {str(d): int(n) for d, n in f.sizes.items()}
    positions = sizes.pop("P", 1)
    return [_layout(list(sizes.values()), list(sizes), path)] * positions


def _nd2_series(path: str) -> Iterator[np.ndarray]:
    nd2 = _import("nd2")
    with nd2.ND2File(path) as f:
        _refuse_rgb(f, path)
        a = np.asarray(f.asarray())
        dims = list(f.sizes)
    if "P" in dims:
        p = dims.index("P")
        rest = dims[:p] + dims[p + 1 :]
        for k in range(a.shape[p]):
            yield _planes(np.take(a, k, axis=p), rest, path)
    else:
        yield _planes(a, dims, path)


def _czifile(path: str):
    if sys.version_info < (3, 12):
        raise ImportError(
            f"{path}: CZI files need Python 3.12 or newer (their reader czifile does; this "
            f"is Python {sys.version_info[0]}.{sys.version_info[1]}). ND2 files can be read here"
        )
    return _import("czifile")


def _czi_layouts(path: str) -> list[_Layout]:
    with _czifile(path).CziFile(path, squeeze=False) as f:
        images = [f.scenes[key] for key in list(f.scenes.keys())]
        return [_layout(img.shape, list(img.dims), path) for img in images]


def _czi_series(path: str) -> Iterator[np.ndarray]:
    with _czifile(path).CziFile(path, squeeze=False) as f:
        for key in list(f.scenes.keys()):
            img = f.scenes[key]
            yield _planes(np.asarray(img.asarray()), list(img.dims), path)


def read_series(path: str) -> Iterator[np.ndarray]:
    """The series of an ND2 or CZI file, each as its ``(plane, y, x)`` stack in Bio-Formats'
    XYCZT plane order."""
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext == ".nd2":
        return _nd2_series(os.fspath(path))
    if ext == ".czi":
        return _czi_series(os.fspath(path))
    raise _unsupported(os.fspath(path))


def _series_layouts(path: str) -> list[_Layout]:
    """the layout of each series of a file (``read_series``'s), without reading its voxels"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".nd2":
        return _nd2_layouts(path)
    if ext == ".czi":
        return _czi_layouts(path)
    raise _unsupported(path)


def _given_channels(n_channels: float | None) -> int | None:
    """the caller's number of channels (None, or MATLAB's []: the file's)"""
    if n_channels is None or np.size(n_channels) == 0:
        return None
    v = float(np.asarray(n_channels, dtype=np.float64).reshape(-1)[0])
    if np.size(n_channels) != 1 or not v.is_integer() or v < 1:
        raise BioformatsError(
            f"n_channels must be a whole number above 0 (or None: the file's), got {n_channels}",
            "petakit5d:bioformats:channelCount",
        )
    return int(v)


def _channel_count(layout: _Layout, n_channels: int | None, what: str) -> int:
    """a series' number of channels; an error if the caller gave another"""
    if n_channels is None or n_channels == layout.channels:
        return layout.channels
    if layout.planes % n_channels:
        raise _not_divisible(layout.planes, layout.ny * layout.nx, n_channels)
    raise BioformatsError(
        f"{what} has {layout.channels} channel{'s' if layout.channels > 1 else ''}, not "
        f"{n_channels}: its planes would be mixed up. Leave n_channels out to take the file's.",
        "petakit5d:bioformats:channelCount",
    )


def _refuse_other_result(fnout: str, slices: int, layout: _Layout) -> None:
    """an error if an existing result isn't of the size of its channel"""
    from petakit5d.io import get_image_size

    try:
        size = [int(n) for n in get_image_size(fnout)]
    except Exception:  # noqa: BLE001 (not to be read: kept, as every existing result)
        return
    have = [1] * (3 - len(size)) + size
    if have != [slices, layout.ny, layout.nx]:
        raise BioformatsError(
            f"The existing result {fnout} has the size {tuple(have)} (z, y, x), its channel "
            f"{(slices, layout.ny, layout.nx)}: it was made with another number of channels, so "
            "that it holds planes of others, or from another file. over_write=True replaces it.",
            "petakit5d:bioformats:otherResult",
        )


def _not_divisible(planes: int, plane_size: int, n_channels: int) -> BioformatsError:
    return BioformatsError(
        f"Product of known dimensions, {plane_size * n_channels}, not "
        f"divisible into total number of elements, {plane_size * planes}.",
        "MATLAB:getReshapeDims:notDivisible",
    )


def _channels(planes: np.ndarray, n_channels: int) -> list[np.ndarray]:
    """MATLAB's ``reshape(vol, ny, nx, nChannels, [])`` and ``squeeze(vol(:, :, c, :))``"""
    n = planes.shape[0]
    if n_channels < 1 or n % n_channels:
        raise _not_divisible(n, planes.shape[1] * planes.shape[2], n_channels)
    out = []
    for c in range(n_channels):
        v = planes[c::n_channels]
        out.append(np.ascontiguousarray(v[0] if v.shape[0] == 1 else v))
    return out


def bioformats_to_tiff_or_zarr_file(
    filename: str,
    result_path: str,
    fsn: str,
    flag_fullname: str,
    *,
    n_channels: int | None = None,
    save_zarr: bool = False,
    block_size: Sequence[int] = (256, 256, 256),
    over_write: bool = False,
    uuid: str = "",
) -> None:
    """One file of ``bioformats_to_tiff_or_zarr_dataset``: every series and channel written as
    tiff or zarr into ``result_path``, then the task's flag. ``n_channels`` None: the file's."""
    from petakit5d.core.ids import get_uuid
    from petakit5d.io import write_tiff, write_zarr
    from petakit5d.jobs.publish import publish_result, replace_result

    uuid = uuid or get_uuid()
    ext = ".zarr" if save_zarr else ".tif"
    given = _given_channels(n_channels)
    layouts = _series_layouts(os.fspath(filename))
    m_num = len(layouts)
    # (all is checked before the voxels are read or anything is written)
    counts = [_channel_count(layout, given, os.fspath(filename)) for layout in layouts]
    names = [f"{fsn}_ch" if m_num == 1 else f"{fsn}_fov{m:04d}_ch" for m in range(1, m_num + 1)]
    if not over_write:
        for layout, nc, name in zip(layouts, counts, names, strict=True):
            for c in range(nc):
                if os.path.lexists(f"{result_path}/{name}{c}{ext}"):
                    _refuse_other_result(
                        f"{result_path}/{name}{c}{ext}", layout.planes // nc, layout
                    )
    for m, planes in enumerate(list(read_series(filename))):
        for c, vc in enumerate(_channels(planes, counts[m])):
            fnout = f"{result_path}/{names[m]}{c}{ext}"
            tmpout = f"{result_path}/{names[m]}{c}_{uuid}{ext}"
            if not over_write and os.path.lexists(fnout):
                continue
            if save_zarr:
                tmpout = whole_temporary(tmpout)
                b = [int(v) for v in block_size]
                if vc.ndim != len(b):
                    raise BioformatsError(
                        "Arrays have incompatible sizes for this operation.",
                        "MATLAB:sizeDimensionsMustMatch",
                    )
                block = [min(s, k) for s, k in zip(vc.shape, b, strict=True)]
                nchunks = math.prod(s / k for s, k in zip(vc.shape, block, strict=True))
                sep = "/" if nchunks > 10000 else "."
                with own_write(tmpout):
                    write_zarr(vc, tmpout, block_size=block, dim_separator=sep)
                if over_write:
                    replace_result(tmpout, fnout, same_array(vc, tmpout))
                else:
                    publish_result(tmpout, fnout)
            else:
                write_tiff(vc, tmpout)
                os.replace(tmpout, fnout)
        # (a result of a channel that the file doesn't have: of a call with a larger number)
        left = f"{result_path}/{names[m]}{counts[m]}{ext}"
        if os.path.lexists(left):
            print(
                f"{left} is not of this conversion: {filename} has {counts[m]} channel"
                f"{'s' if counts[m] > 1 else ''}. It is kept; remove it if it isn't needed.",
                flush=True,
            )
    with open(flag_fullname, "w"):
        pass


@register(
    "XR_bioformats_to_tiff_or_zarr_wrapper",
    Param("dataPaths", "@(x) ischar(x) || iscell(x)", "Dataset folders (one or several)."),
    Param("resultDirName", "@ischar", "Result folder under each data path."),
    Param("channelPatterns", "@iscell", "File name patterns of the files to convert."),
    Param(
        "nChannels",
        "@isnumeric",
        "Channels of a file (None: each file's own; a number that isn't the file's is an error).",
        matlab_default="2",
        differs="MATLAB deals the planes to 2 channels whatever the file has (parity row BF1)",
    ),
    Param("dataFormats", "@iscell", "File formats to convert (.nd2 and .czi are supported)."),
    Param("saveZarr", "@islogical", "Write zarr (else tiff)."),
    Param("blockSize", "@isnumeric", "Zarr chunk size (z, y, x).", convert="size_yxz"),
    Param("overWrite", "@islogical", "Replace existing results.", py="over_write"),
    Param("uuid", "@ischar", "Id of the temporary results (empty: a new one)."),
    Param("parseCluster", None, "Run the files as Slurm jobs.", python_only=True),
    Param("masterCompute", None, "This process converts files too.", python_only=True),
    Param("cpusPerTask", None, "CPUs of a file's job.", python_only=True),
    Param("jobLogDir", None, "Folder of the job logs.", python_only=True),
    Param("configFile", None, "Cluster configuration file.", python_only=True),
    task="B09",
)
def bioformats_to_tiff_or_zarr_dataset(
    data_paths: str | Sequence[str],
    *,
    result_dir_name: str = "tiffs",
    channel_patterns: Sequence[str] = (".nd2", ".czi"),
    n_channels: float | None = None,
    data_formats: Sequence[str] = (".nd2", ".czi"),
    save_zarr: bool = False,
    block_size: Sequence[int] = (256, 256, 256),
    over_write: bool = False,
    uuid: str = "",
    parse_cluster: bool = False,
    master_compute: bool = True,
    cpus_per_task: float = 1,
    job_log_dir: str = "../job_logs",
    config_file: str = "",
) -> None:
    """Convert the ND2 and CZI files of datasets (those that match a channel pattern and a data
    format) to one tiff or zarr per series and channel in ``<data path>/<result_dir_name>/``
    (``XR_bioformats_to_tiff_or_zarr_wrapper``, without Bio-Formats: the readers of the
    ``formats`` extra), one task per file through the job framework (in this process unless
    ``parse_cluster``). The channels are the file's own; a given ``n_channels`` that isn't the
    file's number is an error (parity row BF1)."""
    given = dict(locals())
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.paths import simplify_path
    from petakit5d.io.tiff import group_writable
    from petakit5d.jobs import framework
    from petakit5d.jobs.publish import remove_path
    from petakit5d.jobs.resume import Resumable
    from petakit5d.jobs.tasks import Task
    from petakit5d.pipeline.filenames import parse_image_filenames

    channels = _given_channels(n_channels)
    data_formats = [str(f) for f in data_formats]
    bad = [f for f in data_formats if f.lower() not in SUPPORTED_FORMATS]
    if bad:
        raise _unsupported("data formats " + ", ".join(bad))
    paths = (
        [os.fspath(data_paths)] if isinstance(data_paths, (str, os.PathLike)) else list(data_paths)
    )
    result_paths = []
    for d, p in enumerate(paths):
        p = os.fspath(p)
        if not p.endswith(("/", os.sep)):
            p = p + "/"
        paths[d] = simplify_path(p) + "/"
        rp = f"{paths[d]}/{result_dir_name}/"
        os.makedirs(rp, exist_ok=True)
        group_writable(rp)
        result_paths.append(rp)
    if not uuid:
        uuid = get_uuid()
    # (the flags are of these settings only)
    uuid = Resumable(uuid, "bioformats_to_tiff_or_zarr_dataset", given).id

    info = parse_image_filenames(paths, False, list(channel_patterns), data_formats)
    fnames, fsns, fd_inds = info.fnames, info.fsns, info.fd_inds
    tasks, inputs, outputs = [], [], []
    flag_paths = sorted({f"{result_paths[int(d)]}bioformats_flag_{uuid}" for d in fd_inds})
    for fp in flag_paths:
        os.makedirs(fp, exist_ok=True)
    for f, fname in enumerate(fnames):
        d = int(fd_inds[f])
        fn = f"{paths[d]}/{fname}"
        flag = f"{result_paths[d]}bioformats_flag_{uuid}/{fsns[f]}.flag"
        inputs.append(fn)
        outputs.append(flag)
        tasks.append(
            Task.of(
                bioformats_to_tiff_or_zarr_file,
                fn,
                result_paths[d],
                fsns[f],
                flag,
                n_channels=channels,
                save_zarr=bool(save_zarr),
                block_size=[int(v) for v in block_size],
                over_write=bool(over_write),
                uuid=uuid,
            )
        )
    try:
        if tasks:
            mem = max(os.path.getsize(p) for p in inputs) / 2**30 * 3
            common = {
                "parse_cluster": parse_cluster,
                "master_compute": master_compute,
                "cpus_per_task": cpus_per_task,
                "job_log_dir": job_log_dir,
                "config_file": config_file,
                "mem_allocate": mem,
            }
            done = framework.run_tasks(inputs, outputs, tasks, **common)
            if not all(done):
                common["mem_allocate"] = mem * 2
                done = framework.run_tasks(inputs, outputs, tasks, **common)
            if not all(done):
                raise BioformatsError(f"{sum(not d for d in done)} / {len(done)} files failed!")
    finally:
        for fp in flag_paths:
            remove_path(fp)
