"""The block task of the in-place large-file decon (``RLdecon_for_zarr_block``).

``decon_zarr_block`` deconvolves its batches of a zarr file and writes each batch's region into
the result zarr that ``decon.large.decon_large_in_place`` made (``<result>_<uuid>``), then its
flag ``blocks_<first>_<last>.mat``: with ``mip_batch_size`` the MIPs of its blocks for the MIP
slabs (``tools.mip.save_block_mips``, MATLAB's format), else the time it took (``t``).

As RLdecon_for_zarr_block.m at the oracle commit:

- nothing is done if the flag exists (unless ``overwrite``, which removes it), or if the writer
  of the result has ended (``jobs.writers.orphaned``: its record says so, or its Slurm job is
  gone); the flag's folder, the input and the result must exist;
- a batch whose region is empty in one of the 2D masks (``mask_fullpaths``: xy, xz, yz) is
  written as zeros without a decon; the others are read with their border, deconvolved as
  RLdecon does (``decon.rl_file.rl_decon_file`` with the batch as ``rawdata``, its region as
  ``decon_bbox``, no deskew or rotation, iterations fixed, ``use_gpu`` as given: a GPU job's
  block fails without a usable GPU, so that the framework retries it) and written into the
  result in its class; a GPU task's batch that runs out of GPU memory runs once more on the GPU
  after its memory is given back, and fails the task if it still doesn't fit (never on the CPU);
- every fifth batch of a CPU task looks for its flag, and stops if another job made it.

**Overlap.** A GPU task with two or more batches and CPUs reads the next batch (on a reader
thread) and writes the batch before (on a writer thread) while the GPU deconvolves a batch, and
the batch's decon runs on the task's thread as before. The reader's reads and mask reads and the
writer's writes and block MIPs share the task's CPUs (``_overlap_threads``: the reader the larger
half). This is a split of the I/O, not a cap on the process: the GPU decon's own host work beside
them (its copies, with up to 4 threads of ``rl_gpu``'s copy pool) runs on the task's thread, so
the process can run a few more threads than it has CPUs while a batch's data move to and from the
GPU. At most one batch is read ahead (into the second of two read buffers) and one written
behind; the writes are in the batches' order, one at a time, and a batch's write must have ended
before the next is handed to the writer, so a failed write fails the task before any later batch
is written. A failed read, decon or write fails the task with its error after the other thread's
read or write has ended, the flag unwritten, as in the sequential loop; a write that failed
beside it is attached to that error (a note and its context). A read or write that has started
is waited for, also after a failure: a read that hangs on the storage holds the failed task until
it returns, as it would hold the sequential loop's next read. The outputs are those of the
sequential loop (the same decon of the same data): a CPU task, whose decon uses all its CPUs,
keeps that loop.

With ``psf_gen``, a batch's RLdecon reads the decon wrapper's generated PSF
``<result folder>/psfgen/<psf>_<RLMethod>.tif`` (``wrapper_method``, the wrapper's method name as
given, which the in-place controller passes on; else the method) and makes it as the wrapper does
if it is missing (``rl_file.rl_decon_file``'s ``task_psf``: ``dz`` as the z step), so the block's
PSF and OMW back projector are the wrapper's. MATLAB's block looks for the lower-case name and
without it generates RLdecon's own PSF at ``dz sind(angle)`` in every batch (and an OMW back
projector from it under the wrapper's name); ``matlab_quirks`` keeps that (parity row DC1).

Batch numbers are 0-based (the flag names keep MATLAB's 1-based numbers), boxes are ours
(``(z0, y0, x0, z1, y1, x1)``, 0-based, end-exclusive). ``flip_zstack`` and ``fix_iter`` are
taken and not used, as in MATLAB.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence

import numpy as np

from petakit5d.decon.defaults import ITERATIONS_DIFFERS, METHOD_DIFFERS
from petakit5d.decon.defaults import resolve as resolve_method
from petakit5d.decon.edges import EDGE_FILL_PARAM, EDGE_REACH_PARAM, EDGE_ZEROS_PARAM
from petakit5d.decon.padding import FFT_PADDING_PARAM
from petakit5d.decon.spectra import BLOCK_GPU_SPECTRA_PARAM
from petakit5d.gpu.io import releases_after
from petakit5d.params import Param, register

__all__ = ["decon_zarr_block"]


def _ints(v) -> list[int]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(a)) or np.any(a != np.floor(a)):
        raise ValueError(f"expected integers, got {v!r}")
    return [int(x) for x in a]


def _boxes(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.int64)
    return a.reshape(-1, 6)


def _save_time_flag(flag: str, t: float) -> None:
    """MATLAB's ``save(flagFullname, 't')`` (a temporary name, then moved into place: the flag
    marks the task as done)"""
    from petakit5d.core.ids import get_uuid
    from petakit5d.io import write_mat

    tmp = f"{flag[:-4]}_{get_uuid()}.mat"
    write_mat(tmp, {"t": float(t)}, version="7")
    os.replace(tmp, flag)


def _overlap_threads(use_gpu: bool) -> tuple[int, int] | None:
    """The thread counts (reader, writer) of a loop that reads the next batch and writes the one
    before during a decon, or None for the sequential loop. On a GPU the task's CPUs wait for
    the GPU, and are split between the reader and the writer (the reader, whose batches carry
    the border, gets the larger half); on the CPU the decon uses them all, and so does each read
    and write between two decons."""
    from petakit5d.core.threads import resolve_threads

    n = resolve_threads(None)
    if not use_gpu or n < 2:
        return None
    return n - n // 2, n // 2


def _free_gpu() -> None:
    """give back the GPU memory a decon keeps for the next one: the OTFs, the FFT plans (batches of
    other sizes may have left theirs) and the pool's cached blocks"""
    from petakit5d.decon.rl_gpu import clear_otf_cache
    from petakit5d.gpu import fft
    from petakit5d.gpu import io as gpu_io

    clear_otf_cache()
    fft.clear_plan_cache()
    gpu_io._free_pool()


def _no_fit(
    bi: int, ob, err: BaseException, beside: bool, try_half: bool, fill: bool
) -> BaseException:
    """the error of a GPU task's batch that ran out of GPU memory again after the retry: the task
    fails, as MATLAB's RLdecon_for_zarr_block (a GPU task's batch is never deconvolved on the
    CPU); a ``GPUOutOfMemoryError`` with the original's identifier, so that it is still a GPU
    capacity error. ``try_half``: the decon could run on half spectra and doesn't"""
    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    size = " x ".join(str(int(ob[q + 3]) - int(ob[q])) for q in range(3))
    freed = "the memory kept from earlier batches" + (
        " and the GPU reads' and writes' buffers" if beside else ""
    )
    ident = getattr(err, "identifier", None) or "parallel:gpu:array:OOM"
    return GPUOutOfMemoryError(
        ident,
        f"Batch {bi + 1} ({size} voxels, z, y, x) does not fit on the GPU even with {freed} "
        "freed: use "
        + ("gpu_spectra='half' (about two thirds of the memory, DC4), " if try_half else "")
        + "a smaller batch_size or a GPU with more memory, or "
        + (
            # (fft_padding='none' leaves x padded then)
            "edge_fill='none' (it pads the batch, and can take x as one batch, DC5)"
            if fill
            else "fft_padding='none' (MATLAB's FFT domain; the padded one can need more memory, "
            "parity row DC2)"
        )
        + f" ({err})",
    )


class _GPUIO:
    """A GPU block task's reads into GPU memory and writes from it (``gpu.zarr``): its batches
    read on the GPU (the read ahead on the read-ahead's stream, when the GPU has room for the batch
    and the read's buffers beside the running decon), its results left on the GPU (``gpu.io``'s
    result sink) and written into the result zarr on a writer stream of their own, with their
    block MIPs taken there. Each batch falls back to the host path where the GPU's can't run.
    Off for CPU tasks, methods the GPU doesn't run, no iterations, single results."""

    batches = 0  # (the task's batch count, set by decon_zarr_block: auto's block rule)

    def __init__(self, use_gpu: bool, method: str, decon_iter, uint16: bool):
        self.reads = self.writes = False
        self.dev = None
        self.stream = None
        self.refuse = None
        if not use_gpu or method.lower() not in ("omw", "simplified"):
            return
        from petakit5d.gpu import io as gpu_io

        try:
            n_iter = float(np.asarray(decon_iter, dtype=np.float64).reshape(-1)[0])
        except (TypeError, ValueError, IndexError):
            return
        if n_iter < 1 or gpu_io.mode() == "off" or gpu_io.forked() or not gpu_io.select():
            return
        cp = gpu_io.cupy()
        self.dev = cp.cuda.Device().id
        self.reads = True
        if not uint16 or not gpu_io.writes_on():
            return
        from petakit5d.gpu import zarr as gpu_zarr

        ok, why, failure = gpu_zarr.write_usable()
        if ok:
            self.writes = True
            self.stream = cp.cuda.Stream(non_blocking=True)
        elif failure and gpu_io.mode() == "required":
            self.refuse = why
        elif failure:
            gpu_io._say_write(why)

    def use_device(self) -> None:
        """make the task's GPU current in this thread (the reader's and the writer's jobs)"""
        if self.dev is not None:
            from petakit5d.gpu import io as gpu_io

            gpu_io.cupy().cuda.Device(self.dev).use()

    def read(self, path: str, box, ahead: bool, nt: int | None):
        if not self.reads:
            return None
        from petakit5d.gpu import io as gpu_io
        from petakit5d.gpu import zarr as gpu_zarr

        if ahead and not self.room(path, box):
            return None
        del gpu_io
        return gpu_zarr.read_box(path, box, ahead=ahead, num_threads=nt)

    def room(self, path: str, box) -> bool:
        """whether the GPU has room for a read-ahead of the box beside the running decon: the
        driver's free memory (not CuPy's cached blocks, which the decon is about to reuse)
        against the tile and cpp-zarr's read buffers (about 3.6 times the tile,
        measured; 5 times and 256 MiB here, 6 times for MATLAB's layout, whose tile is read
        and then transposed into a second one); else the CPU read, never a failed task"""
        from petakit5d.gpu import io as gpu_io
        from petakit5d.gpu import zarr as gpu_zarr

        rule = gpu_zarr._file_rule(path, box)
        if rule is None:
            return True  # (the read itself declines it)
        nbytes = int(np.prod(rule[0])) * np.dtype(rule[1]).itemsize
        k = 6 if rule[3] == "yxz" else 5
        try:
            free, _ = gpu_io.cupy().cuda.runtime.memGetInfo()
        except Exception:  # noqa: BLE001
            return False
        return int(free) >= k * nbytes + (256 << 20)

    def off(self) -> None:
        """GPU reads and writes off for the rest of the task (after a capacity error)"""
        self.reads = self.writes = False
        self.refuse = None

    def sink(self, nbytes: int | None = None, left: int = 1, threads: int | None = None):
        """around a batch's decon: its uint16 result left in GPU memory when it is written from
        there (under ``auto``, when the write rule of ``gpu.io_rule`` expects a gain for a result
        of ``nbytes`` with ``left`` batches left, this one included, written with ``threads``
        threads). Under ``required``, a write that should run but can't raises before the decon
        when the batch's result (``nbytes``) is one the rule takes."""
        from contextlib import nullcontext

        from petakit5d.core.threads import resolve_threads
        from petakit5d.gpu import io as gpu_io

        if self.writes and self._writes_on():
            if gpu_io.mode() == "auto" and (
                nbytes is None
                or nbytes < gpu_io.min_bytes()
                or not gpu_io.plan_write(
                    "cppzarr",
                    nbytes,
                    resolve_threads(threads),
                    left,
                    beside=True,
                    batches=self.batches,
                )
            ):
                return nullcontext()
            return gpu_io.result_sink("batch")
        if self.refuse is not None:
            text = (
                f"a batch is not written from GPU memory: {self.refuse} (PETAKIT5D_GPU_IO=required)"
            )
            if nbytes is not None and nbytes >= gpu_io.min_bytes():
                raise gpu_io.GPUWriteError(text)

            def refuse(shape, dtype, nbytes):
                raise gpu_io.GPUWriteError(text)

            return gpu_io.result_sink("batch", refuse)
        return nullcontext()

    def _writes_on(self) -> bool:
        """GPU writes still on (off for the process after a failed one, and after work that
        may still run on the writer stream: the stream is not used again)"""
        from petakit5d.gpu import zarr as gpu_zarr

        return not gpu_zarr._write_off

    def write(self, result, path: str, box, nt: int | None) -> bool:
        from petakit5d.core.threads import resolve_threads
        from petakit5d.gpu import io as gpu_io

        if not self._writes_on():
            return False

        # (untimed where auto writes the batches by this GPU's measured rate: no host wait for the
        # batch's kernel beside the next decon)
        timed = not gpu_io.beside_by_prior("cppzarr", self.batches)
        return gpu_io.write_region(result, path, box, resolve_threads(nt), self.stream, timed)

    def mips(self, result, box, mbs) -> list[np.ndarray]:
        """the block MIPs of a result in GPU memory, taken there; out of GPU memory, the
        libraries' buffers and the pool's blocks are given back and it is tried once more, then
        from the host copy (``tools.mip.block_mips``): never a failed task"""
        from petakit5d.gpu import io as gpu_io

        for attempt in (0, 1):
            try:
                return gpu_io.block_mips(result.array, box, mbs, self.stream)
            except MemoryError:  # (CuPy's OutOfMemoryError)
                if attempt == 0:
                    gpu_io.release()
                    gpu_io._free_pool()
        from petakit5d.tools.mip import block_mips

        return block_mips(self.host(result), box, mbs, "uint16")

    def host(self, result) -> np.ndarray:
        """the result on the host (the writer thread's fallback): its kernel waited for by
        polling, as gpu.io's write timing does (a blocking wait beside the next batch's decon
        slowed that decon on an A100)"""
        from petakit5d.gpu import io as gpu_io

        if result.done is not None:
            gpu_io._wait_done(result.done)
        return result.host()


@register(
    "RLdecon_for_zarr_block",
    Param("batchInds", "@isnumeric", "Batch numbers (0-based).", convert="index1"),
    Param("zarrFullpath", "@(x) ischar(x)", "Input zarr."),
    Param("psfFullpath", "@(x) ischar(x)", "PSF file."),
    Param("deconFullpath", "@(x) ischar(x)", "Result zarr (made before), written into."),
    Param("flagFullname", "@(x) ischar(x)", "Flag file written when all batches are done."),
    Param(
        "BatchBBoxes",
        "@isnumeric",
        "Box of each batch (with its border) in the input.",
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
    Param("xyPixelSize", "@isnumeric", "Pixel size (um)."),
    Param("dz", "@isnumeric", "Scan step (um)."),
    Param("save16bit", "@islogical", "Result in uint16 (else single).", convert="same"),
    Param("Overwrite", "@islogical", "Redo batches whose flag exists."),
    Param("SkewAngle", "@isnumeric", "Skew angle (degrees)."),
    Param("flipZstack", "@islogical", "Accepted; not used (as in MATLAB)."),
    Param("Background", "@isnumeric", "Background.", convert="same"),
    Param("dzPSF", "@isnumeric", "z step of the PSF (um)."),
    Param(
        "DeconIter",
        "@isnumeric",
        "Number of iterations (None: 2 for OMW, 15 for the other methods).",
        matlab_default="15",
        differs=ITERATIONS_DIFFERS,
    ),
    Param("dampFactor", "@isnumeric", "Damp factor of the result."),
    Param("scaleFactor", "@isnumeric", "Scale factor of the result ([]: 1)."),
    Param("deconOffset", "@isnumeric", "Offset of the result.", convert="same"),
    Param("EdgeErosion", "@isnumeric", "Erosion of the edges of each batch's mask."),
    Param("maskFullpaths", "@iscell", "2D masks (xy, xz, yz) of the regions to decon."),
    Param(
        "RLMethod",
        "@ischar",
        "'omw', 'simplified', 'original' or 'cudagen'.",
        matlab_default="'simplified'",
        differs=METHOD_DIFFERS,
    ),
    Param("wienerAlpha", "@isnumeric", "Wiener alpha of the OMW back projector."),
    Param("OTFCumThresh", "@isnumeric", "OTF cumulative sum threshold (OMW)."),
    Param("hannWinBounds", "@isnumeric", "Apodization range of the distance matrix (OMW)."),
    Param("skewed", "@(x) isempty(x) || islogical(x)", "Decon in skewed space (None: automatic)."),
    Param("fixIter", "@islogical", "Accepted; the blocks fix the iterations (as in MATLAB)."),
    Param("useGPU", "@islogical", "Deconvolve on a GPU (an error if none is usable)."),
    Param(
        "mipBatchSize",
        "@isnumeric",
        "Save the MIPs of the blocks in the flag, for MIP slabs of this batch size (z, y, x).",
        convert="size_yxz",
    ),
    Param("uuid", "@ischar", "Id of the call."),
    Param("debug", "@islogical", "Not used."),
    Param("psfGen", "@islogical", "Generate the PSF (psf_gen) or use it as it is."),
    Param(
        "matlab_quirks",
        None,
        "MATLAB's PSF: the generated PSF looked for under the lower-case method name and, "
        "without it, RLdecon's own at dz sind(SkewAngle) in every batch instead of the decon "
        "wrapper's, and any OMW back projector in psfgen/ reused (decon.md DC1).",
        python_only=True,
    ),
    Param(
        "wrapper_method",
        None,
        "The decon wrapper's RLMethod as given (any case), which names its generated PSF "
        "psfgen/<psf>_<RLMethod>.tif that the batches read (None: RLMethod; equal to RLMethod "
        "but for the case, else petakit5d:decon:wrapperMethod); the in-place controller passes "
        "it; checked, then not used with matlab_quirks (decon.md DC1).",
        python_only=True,
    ),
    Param(
        "file_shapes",
        None,
        "The (z, y, x) sizes of all batches of the file (the in-place controller passes them; "
        "None: these batches'): an OMW back projector in psfgen/ is reused only for the PSF as "
        "it is or cropped to one of them (decon.md DC1).",
        python_only=True,
    ),
    FFT_PADDING_PARAM,
    BLOCK_GPU_SPECTRA_PARAM,
    EDGE_FILL_PARAM,
    EDGE_REACH_PARAM,
    EDGE_ZEROS_PARAM,
    task="R07",
)
@releases_after  # (the libraries' GPU buffers given back once, at the end of an outermost task)
def decon_zarr_block(
    batch_inds: Sequence[int],
    zarr_fullpath: str,
    psf_fullpath: str,
    decon_fullpath: str,
    flag_fullname: str,
    batch_bboxes: Sequence[Sequence[int]],
    region_bboxes: Sequence[Sequence[int]],
    xy_pixel_size,
    dz,
    *,
    save_16bit: bool = True,
    overwrite: bool = False,
    skew_angle=-32.45,
    flip_zstack: bool = False,
    background=None,
    dz_psf=0.1,
    decon_iter=None,
    damp_factor=1,
    scale_factor=1.0,
    decon_offset=0,
    edge_erosion=0,
    mask_fullpaths: Sequence[str] = (),
    rl_method: str = "omw",
    wiener_alpha=0.005,
    otf_cum_thresh=0.9,
    hann_win_bounds=(0.8, 1),
    skewed=None,
    fix_iter: bool = False,
    use_gpu: bool = False,
    mip_batch_size: Sequence[int] | None = None,
    uuid: str = "",
    debug: bool = False,
    psf_gen: bool = True,
    matlab_quirks: bool = False,
    wrapper_method: str | None = None,
    file_shapes: Sequence[Sequence[int]] | None = None,
    fft_padding: str | None = None,
    gpu_spectra: str | None = None,
    edge_fill: str | None = None,
    edge_reach: int | Sequence[int] | None = None,
    edge_zeros: str | None = None,
) -> list[bool] | None:
    """``RLdecon_for_zarr_block``: deconvolve the batches of a large zarr file into the result
    zarr and write the task's flag (see the module). Returns the batches' done flags (None if
    nothing was done)."""
    # (the method's default and its iterations, DC3)
    rl_method, decon_iter = resolve_method(rl_method, decon_iter)
    from petakit5d.core.arrays import numpy_dtype
    from petakit5d.decon.file import is_gpu_capacity_error
    from petakit5d.decon.large import (
        DeconLargeError,
        _local_box,
        _rl_batch,
        _use_masks,
        batch_shapes,
        check_wrapper_method,
        masks_empty,
    )
    from petakit5d.gpu.io import is_result, is_tile
    from petakit5d.io import ReadBuffer, get_image_dtype, get_image_size, read_zarr, write_zarr
    from petakit5d.jobs import writers
    from petakit5d.jobs.files import exist
    from petakit5d.tools.mip import block_mips, save_block_mips

    del flip_zstack, fix_iter, uuid, debug
    check_wrapper_method(wrapper_method, rl_method)
    from petakit5d.decon import edges
    from petakit5d.decon.padding import check_fft_padding
    from petakit5d.decon.spectra import check_gpu_spectra

    fft_padding = check_fft_padding(fft_padding)
    # (None: MATLAB's, for every method. The controller names what it runs; a record without the
    # option is one of a file whose other batches ran, or run, on full spectra)
    gpu_spectra = check_gpu_spectra(gpu_spectra, rl_method) or "full"
    edge_fill = edges.check_edge_fill(edge_fill, rl_method)
    t0 = time.perf_counter()
    zarr_fullpath = os.fspath(zarr_fullpath)
    decon_fullpath = os.fspath(decon_fullpath)
    flag_fullname = os.fspath(flag_fullname)
    # the flag's folder must exist (else all blocks were done and it was removed)
    flag_path = os.path.dirname(flag_fullname)
    if not os.path.isdir(flag_path):
        raise DeconLargeError(
            f"The block directory {flag_path} does not exist, skip the processing!"
        )
    inds = _ints(batch_inds)
    if exist(flag_fullname):
        if overwrite:
            os.remove(flag_fullname)
        else:
            print(
                f"The batch files ({inds[0] + 1} - {inds[-1] + 1}) already exist, skip them!",
                flush=True,
            )
            return None
    # a block of a task whose job ended (e.g., was cancelled): nothing would use it
    if writers.orphaned(flag_fullname):
        return None
    if not os.path.isdir(zarr_fullpath):
        raise DeconLargeError(f"The input zarr file {zarr_fullpath} doesnot exist!")
    if not os.path.isdir(decon_fullpath):
        raise DeconLargeError(f"The output zarr file {decon_fullpath} doesnot exist!")

    dtype = get_image_dtype(decon_fullpath, True)
    ndtype = numpy_dtype(dtype)
    in_boxes = _boxes(batch_bboxes)
    out_boxes = _boxes(region_bboxes)
    # (half spectra take no double data and no background per voxel: ``half_on_gpu``)
    can_half = (
        str(rl_method) in ("omw", "simplified")
        and get_image_dtype(zarr_fullpath, True) in ("uint16", "single")
        and np.size(background) <= 1
    )
    half = gpu_spectra == "half" and can_half
    try_half = can_half and not half  # (what an error of the GPU's memory advises)
    fill = edges.resolve(edge_fill) != "none"
    if use_gpu and half:
        # (the job log's record)
        print("The GPU decon's FFTs run on half spectra (gpu_spectra 'half').", flush=True)
    mbs = None if mip_batch_size is None or len(mip_batch_size) == 0 else _ints(mip_batch_size)
    masks = _use_masks(mask_fullpaths)
    kw = {
        "save_16bit": bool(save_16bit),
        "skew_angle": skew_angle,
        "deskew": False,
        "rotate": False,
        "background": background,
        "decon_iter": decon_iter,
        "rl_method": str(rl_method),
        "skewed": skewed,
        "wiener_alpha": wiener_alpha,
        "otf_cum_thresh": otf_cum_thresh,
        "hann_win_bounds": hann_win_bounds,
        "fix_iter": True,
        "damp_factor": damp_factor,
        "scale_factor": scale_factor,
        "decon_offset": decon_offset,
        "edge_erosion": edge_erosion,
        "use_gpu": bool(use_gpu),
        "psf_gen": bool(psf_gen),
        "task_psf": False if matlab_quirks else str(wrapper_method or rl_method),
        "fft_padding": fft_padding,
        "gpu_spectra": gpu_spectra,
        "edge_fill": edge_fill,
        "edge_reach": edge_reach,
        "edge_zeros": edge_zeros,
    }
    # (with 'lines' a batch is padded where it holds an end of the volume)
    size = get_image_size(zarr_fullpath) if edges.resolve(edge_fill) == "lines" else None
    if not matlab_quirks:
        # (the shapes of the file's batches, the controller's or these; DC1)
        kw["file_shapes"] = (
            [list(s) for s in file_shapes] if file_shapes else batch_shapes(in_boxes)
        )

    n_b = len(inds)
    gpu = _GPUIO(bool(use_gpu), str(rl_method), decon_iter, bool(save_16bit) and dtype == "uint16")
    gpu.batches = n_b  # (the task's batches: auto's block rule, gpu.io.beside_by_prior)
    mips: list[list[np.ndarray] | None] = [None] * n_b
    done = [False] * n_b
    # the overlapped loop's reader and writer threads (None: MATLAB's sequential loop)
    io_threads = _overlap_threads(bool(use_gpu)) if n_b > 1 else None
    # one buffer for the batches' reads, two when the next batch is read during a decon
    bufs = [ReadBuffer() for _ in range(1 if io_threads is None else 2)]

    def is_empty(i: int, nt: int | None) -> bool:
        ob = [int(v) for v in out_boxes[i]]
        return bool(masks) and masks_empty(masks, ob, num_threads=nt)

    def read(i: int, nt: int | None, ahead: bool = False) -> np.ndarray:
        ib = [int(v) for v in in_boxes[i]]
        # (into GPU memory where gpu.zarr reads it: a DeviceTile)
        tile = gpu.read(zarr_fullpath, ib, ahead, nt)
        if tile is not None:
            return tile
        return read_zarr(zarr_fullpath, input_bbox=ib, out=bufs[i % len(bufs)], num_threads=nt)

    # (the reader's and the writer's jobs make the task's GPU current themselves: an error in a
    # pool's initializer would fail the task without its cause)
    def read_ahead(i: int, nt: int) -> tuple[bool, np.ndarray | None]:
        gpu.use_device()
        if is_empty(i, nt):
            return True, None
        return False, read(i, nt, True)

    def write(i: int, out: np.ndarray, nt: int | None, timed: bool = True) -> None:
        ob = [int(v) for v in out_boxes[i]]
        if is_result(out):
            # a result in GPU memory: written from there (its MIPs taken there), else from a
            # host copy by the CPU writer
            try:
                gpu.use_device()
                if gpu.write(out, decon_fullpath, ob, nt):
                    if mbs is not None:
                        mips[i] = gpu.mips(out, ob, mbs)
                    done[i] = True
                    return
                out = gpu.host(out)
            finally:
                if is_result(out):
                    out.drop()
        tw = time.perf_counter()
        write_zarr(out, decon_fullpath, bbox=ob, create=False, num_threads=nt)
        if use_gpu and timed:
            # (the CPU writer's time: a timing for auto's write rule; not an empty batch's
            # zeros, which write faster than data)
            from petakit5d.core.threads import resolve_threads
            from petakit5d.gpu import io as gpu_io

            gpu_io.note_cpu_write("cppzarr", out, time.perf_counter() - tw, resolve_threads(nt))
        if mbs is not None:
            mips[i] = block_mips(out, ob, mbs, dtype, num_threads=nt)
        done[i] = True

    reader = writer = None
    if io_threads is not None:
        from concurrent.futures import ThreadPoolExecutor

        reader = ThreadPoolExecutor(1, thread_name_prefix="pk5d-decon-read")
        writer = ThreadPoolExecutor(1, thread_name_prefix="pk5d-decon-write")
    rt, wt = io_threads if io_threads is not None else (None, None)
    ahead = None  # (batch, future) of the read ahead
    behind = None  # future of the write behind
    behind_bi = 0  # (its batch number)
    try:
        for i, bi in enumerate(inds):
            print(f"Process Batch {bi + 1}... ", end="", flush=True)
            tb = time.perf_counter()
            in_batch = None
            # (all the CPUs, unless a write is still running)
            nt = rt if behind is not None and not behind.done() else None
            if ahead is not None and ahead[0] == i:
                empty, in_batch = ahead[1].result()
                ahead = None
            else:
                empty = is_empty(i, nt)
            ob = [int(v) for v in out_boxes[i]]
            if empty:
                out = np.zeros(tuple(ob[q + 3] - ob[q] for q in range(3)), dtype=ndtype)
            else:
                if in_batch is None:
                    in_batch = read(i, nt)
                # the next batch is read while this one is deconvolved
                if reader is not None and i + 1 < n_b:
                    ahead = (i + 1, reader.submit(read_ahead, i + 1, rt))
                ib = [int(v) for v in in_boxes[i]]
                if size is not None:
                    kw["edge_ends"] = edges.batch_ends(ib, size)
                # (whether this batch's decon runs beside the GPU I/O)
                io_on = gpu.reads or (gpu.writes and gpu._writes_on())
                args = (decon_fullpath, psf_fullpath, xy_pixel_size, dz, dz_psf, _local_box(ob, ib))
                fell = None  # (the capacity error of the batch's first decon)
                try:
                    nbytes = 2 * int(np.prod([ob[q + 3] - ob[q] for q in range(3)]))
                    with gpu.sink(nbytes, n_b - i, wt):
                        out = _rl_batch(in_batch, *args, kw)
                except Exception as e:
                    if not (use_gpu and is_gpu_capacity_error(e)):
                        raise
                    fell = e
                if fell is not None and not io_on:
                    # no GPU I/O beside it (off for the task, or the switch off), the switch off's
                    # path: the batch, on the host already, runs again on the GPU once the kept
                    # OTFs and FFT plans and the pool's cached blocks are given back; if it still
                    # doesn't fit, the task fails (as MATLAB's): a GPU task's batch never runs
                    # on the CPU
                    if is_tile(in_batch):
                        in_batch.drop()
                        in_batch = read(i, nt)
                    _free_gpu()
                    try:
                        out = _rl_batch(in_batch, *args, kw)
                    except Exception as e2:
                        if not is_gpu_capacity_error(e2):
                            raise
                        raise _no_fit(
                            bi, ob, e2, beside=False, try_half=try_half, fill=fill
                        ) from e2
                elif fell is not None:
                    # the batch doesn't fit beside the GPU I/O's memory: the write behind ends,
                    # the read ahead is dropped, the libraries' buffers, the kept OTFs and FFT
                    # plans and the pool's blocks are given back, and the batch runs again on the
                    # GPU with the GPU I/O off for the rest of the task; if it still doesn't
                    # fit, the task fails
                    print(
                        f"Batch {bi + 1} does not fit on the GPU beside the GPU reads and writes "
                        f"({fell}); run it again without them...",
                        flush=True,
                    )
                    if behind is not None:
                        behind.result()
                    if ahead is not None:
                        # (a tile read ahead is dropped and read again on the CPU; a batch read
                        # ahead on the CPU is kept)
                        _, nxt = ahead[1].result()
                        if is_tile(nxt):
                            nxt.drop()
                            ahead = None
                    if is_tile(in_batch):
                        in_batch.drop()
                    in_batch = None
                    gpu.off()
                    from petakit5d.gpu import io as gpu_io

                    gpu_io.release()
                    _free_gpu()
                    in_batch = read(i, nt)
                    try:
                        out = _rl_batch(in_batch, *args, kw)
                    except Exception as e2:
                        if not is_gpu_capacity_error(e2):
                            raise
                        raise _no_fit(bi, ob, e2, beside=True, try_half=try_half, fill=fill) from e2
                    if ahead is None and reader is not None and i + 1 < n_b:
                        ahead = (i + 1, reader.submit(read_ahead, i + 1, rt))
                if not is_result(out):
                    out = np.asarray(out)
                # a result on the read buffer would be written from a copy: the buffer gets the
                # batch after next while it is written
                if (
                    writer is not None
                    and not is_tile(in_batch)
                    and not is_result(out)
                    and np.may_share_memory(out, in_batch)
                ):
                    out = out.copy()
                del in_batch
            if writer is None:
                write(i, out, None, not empty)
            else:
                # the batch before is written first (a failed write fails the task here)
                if behind is not None:
                    behind.result()
                behind, behind_bi = writer.submit(write, i, out, wt, not empty), bi
            del out
            print(f"Elapsed time is {time.perf_counter() - tb:f} seconds.", flush=True)
            # the task may have been finished by another job: look for the flag every five
            # batches (not on GPUs, not after a batch outside the masks)
            if not empty and not use_gpu and (i + 1) % 5 == 0 and exist(flag_fullname):
                break
        if behind is not None:
            behind.result()
    except BaseException as err:
        # a write behind that failed too is not lost: it is attached to the error that stops the
        # task (the sequential loop would have stopped at the write)
        if behind is not None:
            werr = None if behind.cancelled() else behind.exception()
            if werr is not None and werr is not err:
                err.add_note(f"The write of batch {behind_bi + 1} before it failed too: {werr!r}")
                if err.__context__ is None:
                    err.__context__ = werr
        raise
    finally:
        # the threads end with their read or write (one that the error made useless included);
        # a write handed over is done, as the sequential loop has written the batch before
        if reader is not None:
            reader.shutdown(wait=True, cancel_futures=True)
        if writer is not None:
            writer.shutdown(wait=True)
        for b in bufs:
            b.release()

    if all(done):
        t = time.perf_counter() - t0
        if mbs is None:
            _save_time_flag(flag_fullname, t)
        else:
            save_block_mips(flag_fullname, [list(map(int, r)) for r in out_boxes], mips, mbs, t)
    return done
