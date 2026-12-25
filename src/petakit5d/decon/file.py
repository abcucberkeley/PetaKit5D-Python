"""Deconvolution of the files of a job (``XR_RLdeconFrame3D``): each file in one piece
(``decon.rl_file.rl_decon_file``) or, when it is large, with the large-file functions
(``decon.large``).

``decon_file`` is XR_RLdeconFrame3D.m at the oracle commit:

- **Files and results**: each file of ``frame_fullpaths`` (missing ones are skipped with a
  warning) goes to ``<decon_path>/<name>.tif`` (``.zarr`` with ``save_zarr``), ``decon_path``
  defaulting to ``<file folder>/matlab_decon``; DSR results to ``<decon_path>/DSR/``. An existing
  result is kept (the file is skipped), or with ``overwrite`` removed with its DSR result first
  (the decon skips existing results).
- **Large files**: a file needs ``10 x 4`` bytes per voxel (with ``edge_fill`` more where its padded
  size does, ``edges.one_piece_memory``; a warning says when that decides); above ``cpu_max_mem``
  GB it, and every later file of the call, goes to the large-file functions (``large_file``), as
  does a file whose one-piece decon wrote neither result. ``large_method`` 'inplace' or 'inmemory'
  then returns from the call, as MATLAB's; another method does nothing. These functions are
  ``petakit5d.decon.decon_large_in_place`` and ``decon_large_in_memory``.
- **First-time-point masks**: with ``edge_erosion`` > 0 and ``save_maskfile``, the mask of the
  file's nonzero voxels (flipped with ``flip_zstack``) eroded by ``edge_erosion`` is saved as
  ``<decon_path>/Masks/<name>_eroded.zarr`` (uint8, replacing an older one) and used as the eroded
  mask file of the decon (and of the files after it). For a file whose result is there without
  that mask only the mask is made; MATLAB skips the file (parity row DC9).
- **GPU jobs** (``gpu_job``): the decon runs with ``use_gpu`` True; a file that doesn't fit on the
  GPU (``GPUOutOfMemoryError`` or another error with one of MATLAB's GPU capacity identifiers) is
  deconvolved on the CPU instead, other errors are raised. With several files and room on the
  GPU for the decon twice over (for uint16 data 26 bytes per voxel for OMW on half spectra, its
  default, 38 on full ones, 34 and 42 for RL; 12 more on half spectra with an odd length of the
  halved axis: ``gpu_has_room``), the next file is read while the
  GPU deconvolves (``overlap_fcn``), if it will be deconvolved in one piece, and handed to its own
  decon.

With ``psf_gen``, the decon reads the decon wrapper's generated PSF
``<decon_path>/psfgen/<psf>_<RLMethod>.tif`` (the method name as given, in any case, as the
wrapper names it), and makes it as the wrapper does if it is missing (``rl_file.rl_decon_file``'s
``task_psf``: ``dz`` as the z step), so that every job deconvolves with the wrapper's PSF and back
projector, whatever the method name's case, the file system and how the job started (parity row
DC1). MATLAB's RLdecon looks for the lower-case name and, without it, generates its own PSF at
``dz sind(angle)`` and saves that under the lower-case name: a job started without the wrapper's
file, and on a case-sensitive file system every job with a method name not in lower case.
``matlab_quirks`` keeps MATLAB's.

The background defaults to 100, the method name is lowercased, and the decon gets
``DSRCombined`` true and the defaults of RLdecon for what this function doesn't pass on.
"""

from __future__ import annotations

import contextvars
import os
import shutil
import subprocess
import time
import warnings
from typing import Any

import numpy as np

from petakit5d.decon.defaults import ITERATIONS_DIFFERS, METHOD_DIFFERS
from petakit5d.decon.defaults import resolve as resolve_method
from petakit5d.decon.edges import EDGE_FILL_PARAM
from petakit5d.decon.padding import FFT_PADDING_PARAM
from petakit5d.decon.spectra import GPU_SPECTRA_PARAM
from petakit5d.gpu.io import is_tile, releases_after
from petakit5d.jobs.resume import own_write, same_array, whole_temporary
from petakit5d.params import Param, register

__all__ = ["decon_file"]

# the files that go on in a ``decon_file`` call of this context after its own ones, which the call
# asks for one at a time, when it could read the next one ahead (the wrapper's local GPU runs,
# ``decon.dataset._NextFiles``: other processes may take the files meanwhile). An object with
# starts(file), next() -> file or None, and left(): how many may still come
NEXT_FILES: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "petakit5d_decon_next_files", default=None
)

# (GB) a file that needs more in one piece is deconvolved in blocks (cpuMaxMem's default)
CPU_MAX_MEM = 500

# MATLAB's GPU capacity errors (memory of an array, of an operation, of an FFT plan; the gpuArray
# size limit), which XR_RLdeconFrame3D catches to deconvolve the file on the CPU instead
GPU_CAPACITY_IDS = (
    "parallel:gpu:array:OOM",
    "parallel:gpu:array:OOMForOperation",
    "parallel:gpu:array:FFTPlanInternalError",
    "parallel:gpu:array:pmaxsize",
)


class DeconFileError(ValueError):
    """An error MATLAB raises, with its identifier ('' where MATLAB's error has none)."""

    def __init__(self, identifier: str, message: str):
        super().__init__(message)
        self.identifier = identifier


def _warn(message: str, identifier: str = "") -> None:
    w = UserWarning(message)
    w.identifier = identifier
    warnings.warn(w, stacklevel=3)


def _exist(path: str) -> bool:
    from petakit5d.jobs.files import exist

    return exist(path)


def _slurm_available() -> bool:
    """MATLAB's ``system('sinfo')`` status is 0"""
    exe = shutil.which("sinfo")
    if exe is None:
        return False
    try:
        r = subprocess.run([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def _mem_required(size) -> float:
    """``prod(imSize) * 4 / 2^30 * 10`` (GB)"""
    return float(np.prod(np.asarray(size, dtype=np.float64))) * 4 / 2**30 * 10


def _warn_memory(size, need: float) -> bool:
    """warns of a file (of ``need`` GB in one piece) that this process's memory may not hold; it is
    not cut into batches, whose values differ where they meet (its size alone in the text, so that
    a dataset's files give one warning)"""
    from petakit5d.jobs.local import _system_memory

    have = _system_memory()
    if not need > have:  # (NaN: unknown)
        return False
    _warn(
        f"A file of {' x '.join(str(int(v)) for v in size)} (z, y, x) needs up to {need:.3g} GB in "
        f"one piece and this process has {have:.3g} GB: it may be killed; large_file=True "
        "deconvolves it in batches."
    )
    return True


def _result_path(decon_path: str, fsname: str, save_zarr: bool) -> str:
    return f"{decon_path}/{fsname}{'.zarr' if save_zarr else '.tif'}"


def is_gpu_capacity_error(err: BaseException) -> bool:
    """the GPU ran out of memory (an array, an operation or an FFT plan) or the data is over the
    gpuArray size limit: the errors a GPU job deconvolves on the CPU instead"""
    try:
        from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError
    except ImportError:  # pragma: no cover (the module is pure Python)
        GPUOutOfMemoryError = ()  # noqa: N806
    if GPUOutOfMemoryError and isinstance(err, GPUOutOfMemoryError):
        return True
    return getattr(err, "identifier", None) in GPU_CAPACITY_IDS


def gpu_free_bytes() -> int | None:
    """free memory of the GPU the job would use (MATLAB's ``gpuDevice().AvailableMemory``), None
    without a usable GPU"""
    try:
        from petakit5d.gpu.device import select_device
        from petakit5d.gpu.memory import available_bytes

        select_device()
        return int(available_bytes())
    except Exception:  # noqa: BLE001 (MATLAB's try/catch around gpuDevice)
        return None


# (voxels: edge_fill's reach in the read-ahead's memory rule, 'mean' along x and 'lines' (z, y, x))
_ROOM_REACH = 128
_ROOM_LINES = (48, 128, 256)


def gpu_has_room(
    im_size,
    method: str,
    fft_padding: str | None = None,
    gpu_spectra: str | None = None,
    edge_fill: str | None = None,
) -> bool:
    """whether the GPU has the memory of a decon of im_size free twice over (MATLAB's loops on the
    GPU take about 38 (OMW) or 42 bytes per voxel; R04's peaks for uint16 data are the same), at
    the size of its FFT domain (``fft_padding``: the data's, or padded, ``decon.padding``); on half
    spectra (``gpu_spectra`` 'half') 26 and 34 (``rl_gpu.memory_need`` for uint16 data), with an odd
    length of the halved axis (``spectra.halved``) 12 more, the FFT's larger work area;
    ``edge_fill`` pads by the PSF's size, not known here (``_ROOM_REACH``, ``_ROOM_LINES``)"""
    from petakit5d.decon import edges, spectra
    from petakit5d.decon.padding import fft_pads, padded_shape, resolve

    half = spectra.resolve(gpu_spectra, method) == "half"
    if half:
        per_voxel = 26 if method == "omw" else 34
    else:
        per_voxel = 38 if method == "omw" else 42
    free = gpu_free_bytes()
    if free is None:
        return False
    pads = fft_pads(im_size, resolve(fft_padding, method))
    fill = edges.resolve(edge_fill)
    if fill != "none":
        reach = edges.Lines(_ROOM_LINES) if fill == "lines" else _ROOM_REACH
        pads = edges.fill_pads(im_size, pads, reach)
    size = padded_shape(im_size, pads)
    if half and spectra.halved(method, size) % 2:
        per_voxel += 12
    return free >= 2 * per_voxel * float(np.prod(np.asarray(size, dtype=np.float64)))


def _filled_mem_required(edge_fill: str, border: Any, method: str, fft_padding: str | None):
    """``_mem_required`` for a call with ``edge_fill`` on: a function of (size, file). ``border``: a
    function that gives the PSF's (``decon.large.border_size``), or raises"""
    from petakit5d.decon import edges
    from petakit5d.io import get_image_dtype

    reach: list[Any] = []

    def need(size, fn: str) -> float:
        if not reach:
            try:
                reach.append(edges.border_reach(edge_fill, border()))
            except Exception:  # noqa: BLE001 (a PSF that can't be used: its decon says why)
                reach.append(None)
        usual = _mem_required(size)
        if reach[0] is None or len(size) != 3:
            return usual
        rule = {"method": method, "fft_padding": fft_padding, "reach": reach[0]}
        return max(usual, edges.one_piece_memory(size, dtype=get_image_dtype(fn), **rule))

    return need


def next_frame_needs_decon(
    fn: str,
    decon_path: str,
    save_zarr: bool,
    overwrite: bool,
    cpu_max_mem: float,
    need: Any = None,
) -> bool:
    """whether the next file of the job will be deconvolved in one piece, as the loop decides
    (it exists, has no result or overwrite, and isn't large by ``need``, ``_mem_required`` for
    None)"""
    from petakit5d.core.paths import fileparts
    from petakit5d.io import get_image_size

    if not _exist(fn):
        return False
    pathstr, fsname, _ = fileparts(fn)
    if not pathstr:
        pathstr = "."
    if not decon_path:
        decon_path = f"{pathstr}/matlab_decon"
    if not overwrite and _exist(_result_path(decon_path, fsname, save_zarr)):
        return False
    size = get_image_size(fn)
    return (_mem_required(size) if need is None else need(size, fn)) <= cpu_max_mem


def read_frame(fn: str, gpu: bool = False) -> Any:
    """the raw data of a file as RLdecon reads it (None if it can't be read: RLdecon then reads it
    itself). ``gpu``: a tiff or zarr file its decon will read into GPU memory is read there
    first, on the read-ahead's stream (``petakit5d.gpu.tiff``, ``petakit5d.gpu.zarr``; a
    ``DeviceTile`` then, None where it can't)."""
    from petakit5d import io

    if gpu:
        from petakit5d.decon.rl_file import _gpu_reader

        reader = _gpu_reader(fn)
        tile = reader(fn, ahead=True) if reader is not None else None
        if tile is not None:
            return tile
    try:
        ext = os.path.splitext(fn.rstrip("/\\"))[1]
        if ext in (".tif", ".tiff"):
            return io.read_tiff(fn)
        if ext == ".zarr":
            return io.read_zarr(fn)
    except Exception as e:  # noqa: BLE001 (MATLAB's catch: disp(ME))
        print(e, flush=True)
    return None


def _remove(path: str) -> None:
    from petakit5d.jobs.publish import remove_path

    if os.path.lexists(path.rstrip("/\\") or path):
        remove_path(path)


def _mask_path(decon_path: str, fsname: str) -> str:
    return f"{decon_path}/Masks/{fsname}_eroded.zarr"


def _save_mask(fn: str, ext: str, decon_path: str, fsname: str, kw: dict) -> str:
    """the eroded mask of the file's nonzero voxels as <decon_path>/Masks/<name>_eroded.zarr"""
    from petakit5d import io
    from petakit5d.decon.erosion import decon_mask_edge_erosion
    from petakit5d.decon.rl_file import _flip_z, _read
    from petakit5d.jobs.publish import replace_result

    print("Create eroded masks using raw data...", flush=True)
    im = _read(fn, None) if ext in (".tif", ".tiff", ".zarr") else None
    if im is None:
        raise DeconFileError(_UNDEFINED, "Unrecognized function or variable 'im_raw'.")
    if kw["flip_zstack"]:
        im = _flip_z(im, True)
    bw = decon_mask_edge_erosion(im > 0, kw["edge_erosion"])
    del im
    mask_path = f"{decon_path}/Masks"
    os.makedirs(mask_path, exist_ok=True)
    final = _mask_path(decon_path, fsname)
    tmp = whole_temporary(f"{mask_path}/{fsname}_eroded_{kw['uuid']}.zarr")
    bw = np.asarray(bw).view(np.uint8) if bw.dtype == np.bool_ else bw.astype(np.uint8)
    with own_write(tmp):
        io.write_zarr(bw, tmp, block_size=kw["block_size"])
    # (an older mask is replaced; another process of this call made the same one, and it or other
    # files' tasks may be reading it)
    replace_result(tmp, final, same_array(bw, tmp))
    return final


_UNDEFINED = "MATLAB:UndefinedFunction"


@register(
    "XR_RLdeconFrame3D",
    Param("frameFullpaths", "@(x) ischar(x) || iscell(x)", "File(s) to deconvolve."),
    Param("xyPixelSize", "@isnumeric", "Pixel size (um)."),
    Param("dz", "@isnumeric", "Scan step (um)."),
    Param(
        "deconPath",
        "@(x) ischar(x) || isempty(x)",
        "Result folder ('': <file folder>/matlab_decon).",
    ),
    Param("PSFfile", "@ischar", "PSF file.", py="psf_file"),
    Param("Overwrite", "@islogical", "Recompute existing results."),
    Param("save16bit", "@islogical", "Results in uint16 (else single).", convert="same"),
    Param("Rotate", "@islogical", "Rotate the result (with the deskew for sample scans)."),
    Param("Deskew", "@islogical", "Deskew the result."),
    Param("SkewAngle", "@isnumeric", "Skew angle (degrees)."),
    Param("flipZstack", "@islogical", "Flip the data in z first."),
    Param("Reverse", "@islogical", "Reverse scan direction."),
    Param("Background", "@isnumeric", "Background ([]: 100).", convert="same"),
    Param("EdgeSoften", "@isnumeric", "Accepted; not used (as in MATLAB)."),
    Param("zEdgeSoften", "@isnumeric", "Accepted; not used (as in MATLAB)."),
    Param("dzPSF", "@isnumeric", "z step of the PSF (um)."),
    Param(
        "DeconIter",
        "@isnumeric",
        "Number of iterations (None: 2 for OMW, 15 for the other methods).",
        matlab_default="15",
        differs=ITERATIONS_DIFFERS,
    ),
    Param("EdgeErosion", "@isnumeric", "Erosion of the edges of the mask of nonzero data."),
    Param("ErodeMaskfile", "@ischar", "Eroded mask zarr used instead of the erosion."),
    Param("SaveMaskfile", "@islogical", "Save the eroded mask (for the other time points)."),
    Param(
        "RLMethod",
        "@ischar",
        "'omw', 'simplified', 'original' or 'cudagen' (any case).",
        matlab_default="'simplified'",
        differs=METHOD_DIFFERS,
    ),
    Param("wienerAlpha", "@isnumeric", "Wiener alpha of the OMW back projector."),
    Param("OTFCumThresh", "@isnumeric", "OTF cumulative sum threshold (OMW)."),
    Param("hannWinBounds", "@isnumeric", "Apodization range of the distance matrix (OMW)."),
    Param("skewed", "@(x) isempty(x) || islogical(x)", "Decon in skewed space (None: automatic)."),
    Param("fixIter", "@islogical", "Fixed number of iterations (saved in the info file)."),
    Param("errThresh", "@isnumeric", "Error threshold (saved in the info file)."),
    Param("CPUMaxMem", "@isnumeric", "Memory (GB) above which a file is decon'd as a large file."),
    Param("batchSize", "@isnumeric", "Batch size (z, y, x) of large files.", convert="size_yxz"),
    Param("blockSize", "@isnumeric", "Block size (z, y, x) of zarr results.", convert="size_yxz"),
    Param("largeFile", "@islogical", "Deconvolve the files as large files."),
    Param("largeMethod", "@ischar", "Large-file method: 'inmemory' or 'inplace'."),
    Param("saveZarr", "@islogical", "Save results as zarr."),
    Param(
        "save3Dstack",
        "@islogical",
        "Save the (decon, DS, DSR) stacks.",
        convert="same",
        py="save_3d_stack",
    ),
    Param("mipAxis", "@isnumeric", "MIP axes (z, y, x).", convert="flags_yxz"),
    Param("dampFactor", "@isnumeric", "Damp factor of the result."),
    Param("scaleFactor", "@isnumeric", "Scale factor of the result ([]: 1)."),
    Param("deconOffset", "@isnumeric", "Offset of the result.", convert="same"),
    Param(
        "maskFullpaths", "@iscell", "2D masks (xy, xz, yz) of the regions to decon (large files)."
    ),
    Param("parseCluster", "@islogical", "Use the Slurm cluster (large files)."),
    Param("parseParfor", "@islogical", "Use parfor (large files)."),
    Param("masterCompute", "@islogical", "The master runs tasks too (large files)."),
    Param("masterCPU", "@islogical", "Accepted; not used (as in MATLAB)."),
    Param("GPUJob", "@islogical", "Deconvolve on a GPU (the CPU for files that don't fit)."),
    Param("jobLogDir", "@ischar", "Job log folder (large files)."),
    Param("cpusPerTask", "@isnumeric", "CPUs per task (large files)."),
    Param("uuid", "@ischar", "uuid of the temporary names."),
    Param("maxTrialNum", "@isnumeric", "Accepted; not used (as in MATLAB)."),
    Param("unitWaitTime", "@isnumeric", "Accepted; not used (as in MATLAB)."),
    Param("debug", "@islogical", "Save the iterations' estimates."),
    Param("saveStep", "@isnumeric", "Save an estimate every saveStep iterations (debug)."),
    Param("psfGen", "@islogical", "Generate the PSF (psf_gen) or use it as it is."),
    Param("mccMode", "@islogical", "Compiled mode (large files)."),
    Param("configFile", "@ischar", "Cluster config file (large files)."),
    Param("GPUConfigFile", "@ischar", "GPU cluster config file (large files)."),
    Param(
        "matlab_quirks",
        None,
        "MATLAB's PSF: the generated PSF looked for under the lower-case method name, and "
        "without it RLdecon's own at dz sind(SkewAngle) instead of the decon wrapper's, and "
        "any OMW back projector in psfgen/ reused (decon.md DC1).",
        python_only=True,
    ),
    FFT_PADDING_PARAM,
    GPU_SPECTRA_PARAM,
    EDGE_FILL_PARAM,
    task="R05",
)
@releases_after  # (cpp-tiff's GPU read buffers given back at the end of the call)
def decon_file(
    frame_fullpaths,
    xy_pixel_size,
    dz,
    decon_path="",
    *,
    psf_file="",
    overwrite=False,
    save_16bit=True,
    rotate=False,
    deskew=False,
    skew_angle=-32.45,
    flip_zstack=False,
    reverse=True,
    background=None,
    edge_soften=5,
    z_edge_soften=2,
    dz_psf=0.1,
    decon_iter=None,
    edge_erosion=8,
    erode_maskfile="",
    save_maskfile=False,
    rl_method="omw",
    wiener_alpha=0.005,
    otf_cum_thresh=0.9,
    hann_win_bounds=(0.8, 1),
    skewed=None,
    fix_iter=False,
    err_thresh=None,
    cpu_max_mem=CPU_MAX_MEM,
    batch_size=(1024, 1024, 1024),
    block_size=(256, 256, 256),
    large_file=False,
    large_method="inmemory",
    save_zarr=False,
    save_3d_stack=(True, True, True),
    mip_axis=(1, 0, 0),
    damp_factor=1,
    scale_factor=None,
    decon_offset=0,
    mask_fullpaths=(),
    parse_cluster=True,
    parse_parfor=False,
    master_compute=True,
    master_cpu=False,
    gpu_job=False,
    job_log_dir="../job_logs",
    cpus_per_task=4,
    uuid="",
    max_trial_num=3,
    unit_wait_time=2,
    debug=False,
    save_step=5,
    psf_gen=True,
    mcc_mode=False,
    config_file="",
    gpu_config_file="",
    matlab_quirks: bool = False,
    fft_padding: str | None = None,
    gpu_spectra: str | None = None,
    edge_fill: str | None = None,
) -> None:
    """Deconvolve each file of a job (XR_RLdeconFrame3D): see the module. Sizes and MIP axes in
    (z, y, x)."""
    # (the method's default and its iterations, DC3; passed on as resolved)
    rl_method, decon_iter = resolve_method(rl_method, decon_iter)
    from petakit5d.core.ids import get_uuid
    from petakit5d.core.paths import fileparts
    from petakit5d.decon import rl_file as F
    from petakit5d.gpu import io as gpu_io
    from petakit5d.io import get_image_dtype, get_image_size

    _ = edge_soften, z_edge_soften, master_cpu, max_trial_num, unit_wait_time
    files = (
        [frame_fullpaths] if isinstance(frame_fullpaths, (str, os.PathLike)) else frame_fullpaths
    )
    files = [os.fspath(f) for f in files]
    if not psf_file:
        raise DeconFileError("", "You should provide a PSF file for the frame...\\n")
    method = str(rl_method).lower()
    from petakit5d.decon import edges, spectra
    from petakit5d.decon.padding import check_fft_padding

    fft_padding = check_fft_padding(fft_padding)
    # (the method's default, DC4; passed on as resolved)
    gpu_spectra = spectra.resolve(gpu_spectra, method)
    edge_fill = edges.check_edge_fill(edge_fill, method)
    # the wrapper's generated PSF, named with the method as given, made by the decon if missing
    # (DC1); MATLAB's (quirks) looks for the lower-case name and makes its own without it
    task_psf: bool | str = False if matlab_quirks else str(rl_method)
    bg = 100 if background is None or np.size(background) == 0 else background
    if not uuid:
        uuid = get_uuid()
    if parse_cluster and not _slurm_available():
        _warn("A slurm-based computing cluster is not exist. Set parseCluster as false.")
        parse_cluster = False
    save3 = [bool(v) for v in np.asarray(save_3d_stack).reshape(-1)]
    if len(save3) == 1:
        save3 = save3 * 3
    save3[1] = save3[1] and bool(deskew)
    save3[2] = save3[2] and bool(rotate)
    mips = [float(v) for v in np.asarray(mip_axis).reshape(-1)]
    if not large_file and not any(save3) and not any(v > 0 for v in mips):
        raise DeconFileError(
            "", "Either the 3D stack or the MIP for at least one axis needs to be saved!"
        )
    large = bool(large_file)
    mask_file = erode_maskfile
    # the read-ahead reads in GPU memory where the next file's decon would (rl_file)
    gpu_read = (
        bool(gpu_job)
        and method in ("omw", "simplified")
        and not flip_zstack
        and F._scalar(decon_iter, 15) >= 1
    )

    def border():
        from petakit5d.decon.large import border_psf, border_size

        gen = {"psf_gen": bool(psf_gen), "dz_psf": dz_psf, "dz": dz}
        return border_size(border_psf(psf_file, None, **gen).shape, erosion)

    # the memory a file needs in one piece, over which it is a large one (with edge_fill the
    # padded sizes count)
    if edges.resolve(edge_fill) == "none":
        need = lambda size, fn: _mem_required(size)  # noqa: E731
    else:
        need = _filled_mem_required(edges.resolve(edge_fill), border, method, fft_padding)
    more = NEXT_FILES.get() if gpu_job else None
    prefetched: tuple[str, Any] | None = None
    told = False
    erosion = float(np.asarray(edge_erosion, dtype=np.float64).reshape(-1)[0])
    mask_kw = {
        "flip_zstack": flip_zstack,
        "edge_erosion": edge_erosion,
        "uuid": uuid,
        "block_size": block_size,
    }
    # (a tile the read-ahead staged in GPU memory is not kept past the call)
    try:
        for f, fn in enumerate(files):  # (``more`` adds to them)
            if more is not None:
                more.starts(fn)
            if not _exist(fn):
                _warn(f"{fn} does not exist! Skip it!")
                continue
            pathstr, fsname, ext = fileparts(fn)
            # a file name without a folder is in the current folder (not the root)
            if not pathstr:
                pathstr = "."
            dpath = decon_path
            if not dpath:
                dpath = f"{pathstr}/matlab_decon"
                os.makedirs(dpath, exist_ok=True)
            dsr_folder = f"{dpath}/DSR/"
            if save3[2]:
                os.makedirs(dsr_folder, exist_ok=True)
            im_size = tuple(int(v) for v in get_image_size(fn))
            if not large and need(im_size, fn) > float(cpu_max_mem):
                large = True
                if _mem_required(im_size) <= float(cpu_max_mem):
                    _warn(
                        f"{fn} needs {need(im_size, fn):.3g} GB in one piece with edge_fill "
                        f"{edge_fill!r} (without it {_mem_required(im_size):.3g}), more than "
                        f"cpuMaxMem ({float(cpu_max_mem):g}): it and the files after it are "
                        "deconvolved as large files, whose values differ where batches meet and "
                        "which get no DSR result."
                    )
            result = _result_path(dpath, fsname, save_zarr)
            dsr_result = f"{dsr_folder}/{fsname}{'.zarr' if save_zarr else '.tif'}"
            if _exist(result):
                if not overwrite:
                    lacks_mask = not os.path.isdir(_mask_path(dpath, fsname))
                    if erosion > 0 and save_maskfile and not large and lacks_mask:
                        _save_mask(fn, ext, dpath, fsname, mask_kw)
                    print("Deconvolution results already exist, skip it!", flush=True)
                    continue
                # the decon functions skip existing results, so remove them
                _remove(result)
                if save3[2]:
                    _remove(dsr_result)
            if not large:
                if not gpu_job and not told:
                    told = _warn_memory(im_size, need(im_size, fn))
                if erosion > 0 and save_maskfile:
                    mask_file = _save_mask(fn, ext, dpath, fsname, mask_kw)
                t0 = time.perf_counter()
                rawdata = None
                if prefetched is not None and prefetched[0] == fn:
                    rawdata = prefetched[1]
                prefetched = None
                F.drop_staged(keep=fn)
                # with several files on the GPU, the next file is read during the decon, if the GPU
                # has room for the decon twice over
                overlap_fcn = None
                next_fn = None
                if (
                    gpu_job
                    and (f < len(files) - 1 or more is not None)
                    and gpu_has_room(
                        im_size,
                        method,
                        fft_padding,
                        # (full spectra where the half ones' kernels don't take the file)
                        gpu_spectra if spectra.takes(get_image_dtype(fn), bg, debug) else "full",
                        edge_fill,
                    )
                ):
                    if f == len(files) - 1 and (coming := more.next()) is not None:
                        files.append(coming)
                    next_fn = files[f + 1] if f < len(files) - 1 else None
                    if next_fn is not None and next_frame_needs_decon(
                        next_fn, decon_path, save_zarr, overwrite, cpu_max_mem, need
                    ):
                        overlap_fcn = lambda p=next_fn: read_frame(p, gpu_read)  # noqa: E731
                args = (fn, result, psf_file, xy_pixel_size, dz, dz_psf)
                kw = {
                    "rawdata": rawdata,
                    "save_16bit": save_16bit,
                    "skew_angle": skew_angle,
                    "deskew": deskew,
                    "rotate": rotate,
                    "dsr_combined": True,
                    "reverse": reverse,
                    "background": bg,
                    "decon_iter": decon_iter,
                    "rl_method": method,
                    "skewed": skewed,
                    "wiener_alpha": wiener_alpha,
                    "otf_cum_thresh": otf_cum_thresh,
                    "hann_win_bounds": hann_win_bounds,
                    "save_zarr": save_zarr,
                    "block_size": block_size,
                    "fix_iter": fix_iter,
                    "damp_factor": damp_factor,
                    "scale_factor": scale_factor,
                    "decon_offset": decon_offset,
                    "edge_erosion": edge_erosion,
                    "erode_maskfile": mask_file,
                    "err_thresh": err_thresh,
                    "save_step": save_step,
                    "psf_gen": psf_gen,
                    "debug": debug,
                    "save_3d_stack": tuple(save3),
                    "mip_axis": mip_axis,
                    "flip_zstack": flip_zstack,
                    "task_psf": task_psf,
                    "fft_padding": fft_padding,
                    "gpu_spectra": gpu_spectra,
                    "edge_fill": edge_fill,
                }
                del rawdata
                next_data = None
                try:
                    # (a result written from GPU memory is not copied back: the call's array is
                    # not used here; auto's write rule counts the files from this one on)
                    n_left = len(files) - f + (more.left() if more is not None else 0)
                    with gpu_io.discard_results(), gpu_io.results_left(n_left):
                        if overlap_fcn is None:
                            F.rl_decon_file(*args, **kw, use_gpu=bool(gpu_job))
                        else:
                            r = F.rl_decon_file(
                                *args, **kw, use_gpu=bool(gpu_job), overlap_fcn=overlap_fcn
                            )
                            next_data = r.overlap_out if r is not None else None
                except Exception as e:
                    # a file that doesn't fit on the GPU (memory or the gpuArray size limit) is
                    # deconvolved on the CPU instead of failing
                    if not (gpu_job and is_gpu_capacity_error(e)):
                        raise
                    _warn(
                        f"{fn} does not fit on the GPU ({e}), deconvolve it on the CPU instead... "
                        "(large_file=True deconvolves it in batches on the GPU)"
                    )
                    # (the next file's staged tile and the libraries' GPU buffers are given back;
                    # the failed call's own tile goes with the error when this block ends)
                    F.drop_staged()
                    gpu_io.release()
                    F.rl_decon_file(*args, **kw, use_gpu=False)
                kw = None
                if is_tile(next_data):
                    # (a tile in GPU memory waits for its own decon, past the registry)
                    F.stage_tile(next_fn, next_data)
                elif next_data is not None:
                    prefetched = (next_fn, next_data)
                next_data = None
                if (save3[0] and _exist(result)) or (save3[2] and _exist(dsr_result)):
                    print(
                        f"Done! Elapsed time is {time.perf_counter() - t0:f} seconds.", flush=True
                    )
                    continue

            # large-file deconvolution: the file is too large, or the decon in one piece wrote no
            # result
            if erosion > 0 and erode_maskfile:
                _warn(
                    f"{fn} is deconvolved as a large file, which takes no common mask: it is "
                    f"eroded by its own edges, not with {erode_maskfile}."
                )
            common = {
                "save_16bit": save_16bit,
                "deskew": deskew,
                "skew_angle": skew_angle,
                "flip_zstack": flip_zstack,
                "background": bg,
                "dz_psf": dz_psf,
                "decon_iter": decon_iter,
                "rl_method": method,
                "skewed": skewed,
                "wiener_alpha": wiener_alpha,
                "otf_cum_thresh": otf_cum_thresh,
                "hann_win_bounds": hann_win_bounds,
                "fix_iter": fix_iter,
                "batch_size": batch_size,
                "block_size": block_size,
                "damp_factor": damp_factor,
                "scale_factor": scale_factor,
                "decon_offset": decon_offset,
                "edge_erosion": edge_erosion,
                "mask_fullpaths": mask_fullpaths,
                "uuid": uuid,
                "debug": debug,
                "psf_gen": psf_gen,
                "matlab_quirks": bool(matlab_quirks),
                "fft_padding": fft_padding,
                "gpu_spectra": gpu_spectra,
                "edge_fill": edge_fill,
            }
            if not matlab_quirks and str(rl_method) != method:
                common["wrapper_method"] = str(rl_method)
            if str(large_method).lower() == "inplace":
                from petakit5d import decon

                decon.decon_large_in_place(
                    frame_fullpaths=fn,
                    pixel_size=xy_pixel_size,
                    dz=dz,
                    decon_path=dpath,
                    psf=psf_file,
                    **common,
                    parse_cluster=parse_cluster,
                    parse_parfor=parse_parfor,
                    master_compute=master_compute,
                    job_log_dir=job_log_dir,
                    cpus_per_task=cpus_per_task,
                    gpu_job=gpu_job,
                    mcc_mode=mcc_mode,
                    config_file=config_file,
                    gpu_config_file=gpu_config_file,
                )
                return
            if str(large_method).lower() == "inmemory":
                from petakit5d import decon

                decon.decon_large_in_memory(
                    frame_fullpaths=fn,
                    psf_fullpath=psf_file,
                    decon_fullpath=result,
                    xy_pixel_size=xy_pixel_size,
                    dz=dz,
                    **common,
                    save_zarr=save_zarr,
                    use_gpu=gpu_job,
                )
                return
    finally:
        F.drop_staged()
