"""The batches of a large-file deskew/rotation on a GPU (``deskew_rotate_block`` with ``use_gpu``).

Private: ``deskew_rotate.zarr`` uses it. The voxels, MIPs, metadata and chunk-file set are those of
the CPU path; a chunk written from GPU memory holds the GPU compressor's bytes.

``open_batches`` gives a ``GPUBatches`` when all of the task's batches can run on the GPU, else None
and the reason: uint16 input and result, linear interpolation in skewed space (an x step above the
threshold), no resampling, no flip along z (``kernels.deskew_gpu`` has no other kernel); a usable
GPU, cpp-zarr's GPU path with nvCOMP, ``PETAKIT5D_GPU_IO`` not ``off``; room in GPU memory.

For each batch (``GPUBatches.batch``): its input box is read into GPU memory (``gpu.zarr.read_box``;
the next batch's on the reader thread meanwhile), the kernel computes the result a part of its rows
at a time (whole chunks, at most ``_PART`` bytes), and ``_WRITERS`` writer threads write the parts
into the result zarr from GPU memory (``gpu.io.write_region``) and take their block MIPs there. The
reader and the writers each use all the task's threads.
Unlike the decon's results, ``auto`` writes them from GPU memory without asking its write rule: this
option is asked for. ``read`` keeps the CPU writer (from a host copy).

**Fallbacks.** Everything ends in the CPU path, with the same result, and a printed line. A CUDA
error of the set-up is a reason of ``open_batches``. A batch that isn't read into GPU memory (as one
below the size bound of the GPU reads, 64 MiB) is the CPU path's (``batch`` returns False). A part
whose GPU write fails is written by the CPU writer from a host copy (``gpu.io``'s rules: such a
failure keeps the process on it).
Out of GPU memory, or after a CUDA or compile error, the GPU is off for the rest of the task, and
the batches it did not finish are done again by the CPU path (``batch``, ``finish``), over their
whole regions. ``PETAKIT5D_GPU_IO=required`` raises instead, but for batches below the size
bound: it raises (before any work) only when all of the task's are. An error of the storage
or of a write from the host fails the task, as on the CPU path. A CUDA error while the memory is
given back at the end (``close``) fails nothing: the batches are done.

**Threads.** The pools have no initializers: an error there would end the thread without running
what was handed to it, and whoever waits for a slot or a result would wait for ever. Each job makes
the device current itself (a writer also its stream), inside what catches its errors.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["GPUBatches", "merge_part_mips", "open_batches"]

_PART = 4 << 30  # a part's result, bytes (the GPU write's own buffers have a limit near this)
_WRITERS = 2  # writer threads


def _reason(
    dtype: str,
    out_dtype: str,
    save_16bit: bool,
    flip_zstack: bool,
    interp_method: Any,
    resample_factor: Any,
    batch_rows: Any,
) -> str:
    """why the options have no GPU kernel ('' if they have)"""
    if dtype != "uint16" or out_dtype != "uint16" or not save_16bit:
        return "the GPU kernel is for uint16 data and results"
    if not isinstance(interp_method, str) or interp_method.lower() != "linear":
        return "the GPU kernel interpolates linearly"
    rs = None if resample_factor is None else np.asarray(resample_factor, dtype=np.float64)
    if batch_rows is not None or (rs is not None and np.any(rs != 1)):
        return "the GPU kernel does not resample"
    if flip_zstack:
        return "the GPU kernel does not flip the z stack"
    return ""


def _unusable() -> str:
    """why this process can't run the batches on a GPU ('' if it can: the GPU is selected then)"""
    from petakit5d.gpu import io as gio
    from petakit5d.gpu import zarr as gzarr
    from petakit5d.gpu.device import GPUUnavailableError, select_device

    if gio.mode() == "off":
        return "PETAKIT5D_GPU_IO=off"
    if gio.forked():
        return "CUDA does not run in a forked child"
    try:
        select_device()
    except GPUUnavailableError as e:
        return str(e)
    ok, why = gzarr.usable()
    if not ok:
        return why
    version, why = gzarr.nvcomp()
    return f"cpp-zarr has no nvCOMP: {why}" if version is None else ""


def _gpu_errors() -> tuple[type[BaseException], ...]:
    """the errors after which the CPU does the work: memory (CuPy's is a MemoryError), CUDA's, the
    kernel's compile"""
    from petakit5d.gpu import io as gio
    from petakit5d.gpu.kernels import KernelCompileError

    cp = gio.cupy()
    return (
        MemoryError,
        KernelCompileError,
        cp.cuda.runtime.CUDARuntimeError,
        cp.cuda.driver.CUDADriverError,
    )


def _free_kept() -> None:
    """give back the GPU memory this process keeps for later calls: a decon's OTFs and FFT plans,
    the pool's cached blocks, the buffers of cpp-tiff and cpp-zarr"""
    from petakit5d.decon.rl_gpu import clear_otf_cache
    from petakit5d.gpu.memory import release_cached

    clear_otf_cache()
    release_cached(plans=True)


def _small(box: Sequence[int]) -> str:
    """why ``gpu.zarr`` leaves a uint16 box to the CPU read by its size ('' if it does not)"""
    from petakit5d.gpu import zarr as gzarr

    bound = gzarr._min_bytes()
    if 2 * math.prod(int(box[q + 3]) - int(box[q]) for q in range(3)) >= bound:
        return ""
    return f"the batch's input is below the {bound / 2**20:g} MiB of a GPU read"


def _text(e: BaseException) -> str:
    return f"{type(e).__name__}: {' '.join(str(e).split())}"


def open_batches(
    zarr_fullpath: str,
    dsr_fullpath: str,
    in_boxes: Sequence[Sequence[int]],
    dsr_boxes: Sequence[Sequence[int]],
    regions: Sequence[Sequence[int]],
    *,
    angle: float,
    dz: float,
    xy_pixel_size: float,
    reverse: bool,
    mip_batch_size: Sequence[int] | None,
    num_threads: int,
    sparse: bool,
    dtype: str,
    out_dtype: str,
    save_16bit: bool,
    flip_zstack: bool,
    interp_method: Any,
    resample_factor: Any,
    batch_rows: Any,
) -> tuple[GPUBatches | None, str]:
    """(the batches' GPU path, '') or (None, why the CPU path runs). Each batch: its box in the
    input, the output box its input rows are deskewed and rotated on, and its region in the
    result. ``sparse``: all-zero chunks left out. Under ``PETAKIT5D_GPU_IO=required``, batches the
    kernel takes that can't run on the GPU raise."""
    from petakit5d.deskew_rotate.geometry import deskew_rotate_geometry

    why = _reason(
        dtype, out_dtype, save_16bit, flip_zstack, interp_method, resample_factor, batch_rows
    )
    if why or not len(in_boxes):
        return None, why or "no batches"
    geometries = []
    for b in in_boxes:
        shape = tuple(int(b[q + 3]) - int(b[q]) for q in range(3))
        g = deskew_rotate_geometry(
            shape, float(angle), float(dz), float(xy_pixel_size), reverse=reverse
        )
        if not (g.use_fast_method and g.do_interp):
            return None, "the GPU kernel is for the interpolation in skewed space (a large x step)"
        # (one slice is read as an image; narrow inputs run MATLAB's code)
        if shape[0] < 2 or shape[2] < math.ceil(g.x_step) + 2:
            return None, "the input is too small for the GPU kernel"
        geometries.append(g)
    from petakit5d.gpu import io as gio

    why = "" if any(not _small(b) for b in in_boxes) else _small(in_boxes[0])
    why = why or _unusable()
    if not why:
        try:
            gpu = GPUBatches(
                zarr_fullpath,
                dsr_fullpath,
                in_boxes,
                dsr_boxes,
                regions,
                geometries,
                reverse,
                mip_batch_size,
                num_threads,
                sparse,
            )
            if gpu.planned:
                return gpu, ""
            need, free = (v / 2**30 for v in (gpu.need, gpu.free))
            why = f"a batch needs {need:.1f} GiB of GPU memory, {free:.1f} free"
        except _gpu_errors() as e:
            why = _text(e)
    if gio.mode() == "required":
        raise gio.GPUIORequiredError(
            f"{zarr_fullpath} is not deskewed and rotated on the GPU: {why} "
            "(PETAKIT5D_GPU_IO=required)"
        )
    return None, why


def merge_part_mips(
    boxes: Sequence[Sequence[int]], mips: Sequence[Sequence[np.ndarray]], batch_y: int
) -> list[np.ndarray]:
    """``tools.mip.block_mips`` of a block from those of its parts along y (``boxes``, in order):
    the z and x MIPs one after another, the y MIPs of the parts within one MIP batch (``batch_y``
    rows) as their maximum"""
    planes: dict[int, np.ndarray] = {}
    for b, m in zip(boxes, mips, strict=True):
        for j, k in enumerate(range(int(b[1]) // batch_y, (int(b[4]) - 1) // batch_y + 1)):
            p = m[1][:, j : j + 1]
            planes[k] = np.maximum(planes[k], p) if k in planes else p
    return [
        np.concatenate([m[0] for m in mips], axis=1),
        np.concatenate([planes[k] for k in sorted(planes)], axis=1),
        np.concatenate([m[2] for m in mips], axis=1),
    ]


class GPUBatches:
    """The batches of a block task on the current GPU (see the module): ``batch(i)`` in order,
    then ``finish()``, then ``mips(i)``; ``close()`` always. ``planned`` is False when the GPU has
    no room (``need`` and ``free`` bytes)."""

    def __init__(
        self,
        zarr_fullpath: str,
        dsr_fullpath: str,
        in_boxes: Sequence[Sequence[int]],
        dsr_boxes: Sequence[Sequence[int]],
        regions: Sequence[Sequence[int]],
        geometries: Sequence[Any],
        reverse: bool,
        mip_batch_size: Sequence[int] | None,
        num_threads: int,
        sparse: bool = False,
    ) -> None:
        from petakit5d.gpu import io as gio
        from petakit5d.gpu import zarr as gzarr
        from petakit5d.io import get_zarr_info

        self._src, self._dst = zarr_fullpath, dsr_fullpath
        self._in = [[int(v) for v in b] for b in in_boxes]
        self._box = [[int(v) for v in b] for b in dsr_boxes]
        self._region = [[int(v) for v in b] for b in regions]
        self._geo = list(geometries)
        self._reverse = bool(reverse)
        self._mbs = None if mip_batch_size is None else [int(v) for v in mip_batch_size]
        self._n = int(num_threads)
        self._sparse = bool(sparse)
        self._chunk = int(get_zarr_info(dsr_fullpath).block_size[1])
        cp = gio.cupy()
        self._errors = _gpu_errors()
        self._writes = False
        if gio.writes_on():
            self._writes, why, _ = gzarr.write_usable()
            if not self._writes:
                if gio.mode() == "required":
                    raise gio.GPUWriteError(
                        f"the batches are not written from GPU memory: {why} "
                        "(PETAKIT5D_GPU_IO=required)"
                    )
                gio._say_write(why)
        self._kernel: Any = None
        self._reader: Any = None
        self._ahead: tuple[int, Any] | None = None  # (batch, future) of the read ahead
        self._pending: list[Any] = []  # the parts' writes
        self._parts: dict[int, list[Any]] = {}  # batch -> (box, block MIPs) of its parts
        self._redo: set[int] = set()  # batches whose parts were not all written
        self._said = False  # (that a batch was not read)
        self._off = ""  # why the GPU is off for the rest of the task
        self._ended = False  # (its memory was given back)
        self.need = self.free = 0
        self.planned = self._plan()
        if not self.planned:
            # (what earlier work of this process keeps, as a decon in local mode, is not in use)
            _free_kept()
            self.planned = self._plan()
        if not self.planned:
            return
        from concurrent.futures import ThreadPoolExecutor

        self._slots = threading.Semaphore(self._n_slots)
        self._cp = cp
        self._device = cp.cuda.Device(cp.cuda.Device().id)
        self._local = threading.local()  # (each writer's stream)
        # (no initializers: see the module)
        self._reader = ThreadPoolExecutor(1, "pk5d-dsr-read")
        self._writer = ThreadPoolExecutor(self._n_writers, "pk5d-dsr-write")
        if self._read_ahead:
            self._start_read(0)

    # -- memory ---------------------------------------------------------------------------------

    def _plan(self) -> bool:
        """The rows of a part, the writers, the results held at once and whether to read ahead,
        for the free GPU memory: the read's tile and buffers (``decon.block``'s measured bound:
        5 times the tile, 6 in MATLAB's layout, and 256 MiB), the tile in use beside a
        read-ahead, the parts, the GPU write's buffers. False when a part of one chunk's rows
        does not fit."""
        from petakit5d.gpu import io as gio
        from petakit5d.gpu import zarr as gzarr
        from petakit5d.gpu.memory import available_bytes

        tile = 2 * max(math.prod(b[q + 3] - b[q] for q in range(3)) for b in self._in)
        rule = gzarr._file_rule(self._src, self._in[0])
        read = (6 if rule is not None and rule[3] == "yxz" else 5) * tile + (256 << 20)
        row = 2 * max((r[3] - r[0]) * (r[5] - r[2]) for r in self._region)
        most = max(r[4] - r[1] for r in self._region)
        c = self._chunk
        self.free = available_bytes()
        several = len(self._in) > 1
        # (the parts held: one a writer and the next one)
        plans = [(several, n, n + 1) for n in range(_WRITERS, 0, -1)] + [(False, 1, 1)]
        for ahead, writers, slots in plans:
            rows = max(1, min(-(-most // c), _PART // max(1, row * c))) * c
            while True:
                part = row * min(rows, most)
                write = gio.write_need("cppzarr", part) if self._writes else 0
                self.need = read + ahead * tile + slots * part + writers * write
                if self.need <= self.free:
                    self._rows, self._n_slots, self._read_ahead = rows, slots, ahead
                    self._n_writers = writers
                    return True
                if rows == c:
                    break
                rows = max(1, rows // c // 2) * c
        return False

    # -- the batches ----------------------------------------------------------------------------

    def batch(self, i: int) -> bool:
        """Read and compute batch ``i`` and hand its parts to the writer threads; False: the CPU
        path does this batch (no write of this object runs any more then). Raises a failed
        write's error."""
        failed = ""
        if not self._off:
            try:
                tile = self._read(i)
                if tile is not None:
                    self._compute(i, tile.take())
                    return True
                self._unread(i)
            except self._errors as e:
                self._refuse(e)
                failed = _text(e)
        # (after the except clause: the error's frames no longer hold the arrays)
        self._off = self._off or failed
        self._drain()
        self._parts.pop(i, None)
        self._redo.discard(i)
        return False

    def finish(self) -> list[int]:
        """Wait for the writes; the batches the CPU path has to do again"""
        self._drain()
        return sorted(self._redo)

    def mips(self, i: int) -> list[np.ndarray]:
        """the block MIPs ``[z, y, x]`` of batch ``i``"""
        parts = sorted(self._parts.pop(i), key=lambda p: p[0][1])
        return merge_part_mips([b for b, _ in parts], [m for _, m in parts], self._mbs[1])

    def close(self) -> None:
        """end the threads (what they have started is waited for) and give the GPU memory back"""
        if self._reader is None:
            return
        self._reader.shutdown(wait=True, cancel_futures=True)
        self._writer.shutdown(wait=True, cancel_futures=True)
        self._ahead = self._kernel = None
        from petakit5d.gpu.memory import release_cached

        try:
            release_cached()
        except self._errors as e:
            # (the batches are done, or another error is on its way)
            print(f"The GPU memory of the batches was not given back ({_text(e)}).", flush=True)

    def _start_read(self, i: int) -> None:
        self._ahead = (i, self._reader.submit(self._read_ahead_of, i))

    def _read_ahead_of(self, i: int) -> Any:
        """(the reader thread) batch ``i``'s input in GPU memory, or None"""
        from petakit5d.gpu import zarr as gzarr

        self._device.use()
        return gzarr.read_box(self._src, self._in[i], ahead=True, num_threads=self._n)

    def _read(self, i: int) -> Any:
        """batch ``i``'s input in GPU memory (None: it can't be read there), and the next one's
        read started"""
        from petakit5d.gpu import zarr as gzarr

        tile = None
        if self._ahead is not None:
            (k, future), self._ahead = self._ahead, None
            tile = future.result() if k == i else None
        if tile is None:
            tile = gzarr.read_box(self._src, self._in[i], num_threads=self._n)
        if tile is not None and self._read_ahead and i + 1 < len(self._in):
            self._start_read(i + 1)
        return tile

    def _unread(self, i: int) -> None:
        """a batch that was not read into GPU memory: a line (once); under ``required`` an error,
        unless the batch is below the size bound"""
        from petakit5d.gpu import io as gio

        small = _small(self._in[i])
        why = small or "the batch's input was not read into GPU memory"
        if gio.mode() == "required" and not small:
            raise gio.GPUIORequiredError(
                f"a batch of {self._src} is not deskewed and rotated on the GPU: {why} "
                "(PETAKIT5D_GPU_IO=required)"
            )
        if not self._said:
            self._said = True
            print(
                f"A batch is deskewed and rotated on the CPU ({why}); the results are the same.",
                flush=True,
            )

    def _compute(self, i: int, vol: Any) -> None:
        from petakit5d.gpu import io as gio
        from petakit5d.kernels.deskew_gpu import SkewedWarp

        g, r = self._geo[i], self._region[i]
        kernel = self._kernel = SkewedWarp(
            vol.shape,
            g.x_step,
            g.int_stepsize,
            self._reverse,
            g.tmat,
            self._box[i],
            like=self._kernel,
        )
        if kernel.out_shape != tuple(r[q + 3] - r[q] for q in range(3)):
            raise ValueError(f"batch {i}: a result of {kernel.out_shape} for the region {r}")
        y = r[1]
        while y < r[4]:
            # (parts end at the result's chunks)
            end = min((y // self._chunk) * self._chunk + self._rows, r[4])
            self._slots.acquire()
            try:
                self._check()
                result = gio.device_result(kernel(vol, (y - r[1], end - r[1])))
                box = [r[0], y, r[2], r[3], end, r[5]]
                self._pending.append(self._writer.submit(self._write, i, result, box))
            except BaseException:
                self._slots.release()
                raise
            del result
            y = end
        # (the next read-ahead waits on the GPU for the kernels before it takes the memory)
        gio.retire(vol)

    # -- the writer threads ---------------------------------------------------------------------

    def _write(self, i: int, result: Any, box: list[int]) -> None:
        try:
            if i not in self._redo:
                self._device.use()
                if getattr(self._local, "stream", None) is None:
                    self._local.stream = self._cp.cuda.Stream(non_blocking=True)
                self._parts.setdefault(i, []).append((box, self._write_part(result, box)))
        except self._errors as e:
            self._redo.add(i)
            self._off = self._off or _text(e)
            self._refuse(e)
        finally:
            result.drop()
            self._slots.release()

    def _write_part(self, result: Any, box: list[int]) -> list[np.ndarray] | None:
        """a part's voxels into the result zarr (``sparse``: without its all-zero chunks, the
        files of earlier ones removed); its block MIPs"""
        from petakit5d.gpu import io as gio
        from petakit5d.io import write_zarr
        from petakit5d.tools.mip import block_mips

        if self._writes and gio.write_region(
            result, self._dst, box, self._n, self._local.stream, timed=False, sparse=self._sparse
        ):
            if self._mbs is None:
                return None
            try:
                return gio.block_mips(result.array, box, self._mbs, self._local.stream)
            except MemoryError:
                pass  # (from the host copy)
        else:
            write_zarr(
                result.host(),
                self._dst,
                bbox=box,
                create=False,
                sparse_data=self._sparse,
                num_threads=self._n,
            )
        if self._mbs is None:
            return None
        return block_mips(result.host(), box, self._mbs, "uint16", num_threads=self._n)

    # -- failures -------------------------------------------------------------------------------

    def _refuse(self, e: BaseException) -> None:
        """``required``: the error instead of the CPU path"""
        from petakit5d.gpu import io as gio

        if gio.mode() == "required":
            raise gio.GPUIORequiredError(
                f"the deskew and rotation on the GPU failed: {e} (PETAKIT5D_GPU_IO=required)"
            ) from e

    def _check(self) -> None:
        """raise the error of a write that has failed"""
        while self._pending and self._pending[0].done():
            self._pending.pop(0).result()

    def _drain(self) -> None:
        """wait for the writes (raises the first one's error, after all have ended); with the GPU
        off, its memory is given back, once"""
        pending, self._pending = self._pending, []
        errors = [e for e in (f.exception() for f in pending) if e is not None]
        if errors:
            raise errors[0]
        if not self._off or self._ended:
            return
        from petakit5d.gpu import io as gio

        self._ended = True
        if self._ahead is not None:
            self._ahead[1].exception()
        self._ahead = self._kernel = None
        print(
            f"This task's other batches are deskewed and rotated on the CPU ({self._off}); the "
            "results are the same.",
            flush=True,
        )
        gio.release()
        gio._free_pool()
