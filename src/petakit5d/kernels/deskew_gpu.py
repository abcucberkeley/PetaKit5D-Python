"""The fused deskew/rotate kernel on an NVIDIA GPU: ``kernels.deskew``'s
``skewed_space_interp_volume_deskew_rotate_warp`` of a uint16 volume with a uint16 result, for a
volume that is in GPU memory already.

``SkewedWarp(shape, xstep, stepsize, reverse, tmat, box)`` holds the kernel's tables for an input of
``shape``; calling it with the volume (a CuPy uint16 array) gives the result, bit for bit the CPU
kernel's: the coordinates and the interpolation grid are computed here in double as
``cpp/deskew/ml/skewed_warp.hpp`` does, the sums on the GPU in single without fused multiply-adds
(``cpp/cuda/deskew/skewed_warp.cu``, compiled at run time by ``gpu.kernels``).

The CPU kernel adds the four terms of a voxel in pairs or from left to right by the row's number in
the lines it gets (its SIMD blocks of 16 rows). So a call for some rows of the result, or with a
slab that holds only some rows of the input, says which they are (``rows``, ``first_row``), and
gives the voxels of the whole call.

Imports nothing heavy: CuPy is imported by the first object made. Another class, a single result
and the warp without the interpolation have no GPU kernel.
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["SkewedWarp", "warp_tables"]

# struct Slice of skewed_warp.cu
_GRID = np.dtype(
    [(n, "<i4") for n in ("zorg", "original", "s", "t")]
    + [(n, "<f4") for n in ("c00", "c01", "c10", "c11")]
)
_THREADS = 128
_GRID_MAX = 65535  # (the launch grid's axes; the slices beyond it by the kernel's loop)

_modules: dict[tuple[int, str], Any] = {}
_modules_lock = threading.Lock()


def _module(cp: Any) -> Any:
    key = (cp.cuda.Device().id, os.environ.get("PETAKIT5D_GPU_TARGET", ""))
    with _modules_lock:
        m = _modules.get(key)
        if m is None:
            from petakit5d.gpu import kernels

            m = kernels.load_module(kernels.cuda_source("deskew", "skewed_warp.cu"))
            _modules[key] = m
        return m


def _grid_slices(nz: int, xstep: float, stepsize: float, reverse: bool) -> np.ndarray:
    """the slices of the interpolation grid (determine_interpolation_indexing and
    skewed_space_interp_slices)"""
    from petakit5d.kernels.deskew import interp_grid_size

    n = interp_grid_size(nz, stepsize)
    g = np.zeros(n, dtype=_GRID)
    zout = np.arange(n, dtype=np.float64) * stepsize
    near = np.floor(zout + 0.5)  # (C's round of values >= 0)
    original = np.abs(zout - near) < 1e-3
    zw = zout - np.floor(zout)
    xa = float(math.ceil(xstep))
    if reverse:
        s, t = xa - xstep * zw, xstep * (1 - zw)
    else:
        s, t = xstep * zw, xa - xstep * (1 - zw)
    # (distances in single, weights in double, stored in single)
    sw, tw, zf = ((v - np.floor(v)).astype(np.float32) for v in (s, t, zout))
    dsw, dtw, dzf = (v.astype(np.float64) for v in (sw, tw, zf))
    g["zorg"] = np.where(original, near, np.floor(zout))
    g["original"] = original
    g["s"], g["t"] = np.floor(s), np.floor(t)
    g["c00"] = (1.0 - dsw) * (1.0 - dzf)
    g["c01"] = dsw * (1.0 - dzf)
    g["c10"] = (1.0 - dtw) * dzf
    g["c11"] = tw * zf
    return g


def _nudged(v: float, n: int) -> float:
    """a coordinate on the last voxel moved below it (the mex's steps)"""
    k = 1
    while math.floor(v) + 1 == n:
        v -= 1e-9 * k
        k *= 2
    return v


def _coordinates(v: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """the voxel below each coordinate (-1: outside) and the distance to it in single"""
    v = v.copy()
    bad = (v < 0) | (v + 1 >= n)
    if n > 1:
        for k in np.argwhere(bad & (v + 1 == n)):
            v[tuple(k)] = _nudged(float(v[tuple(k)]), n)
            bad[tuple(k)] = False
    lo = np.floor(v)
    w = (v - lo).astype(np.float32)
    lo[bad] = -1
    return lo.astype(np.int32), w


def warp_tables(
    nz: int,
    nx: int,
    xstep: float,
    stepsize: float,
    reverse: bool,
    tmat: np.ndarray,
    start_xz: tuple[float, float],
    out_xz: tuple[int, int],
) -> dict[str, np.ndarray]:
    """The kernel's tables (NumPy), the same for every row: ``grid`` (the slices of the
    interpolation grid), ``cols`` and ``wy`` (the input column and weight of each output slice),
    ``z0`` and ``wz`` (the grid slice and weight of each output slice and column); -1 outside.
    ``start_xz``, ``out_xz``: the output box's start and size along x and z."""
    grid = _grid_slices(nz, xstep, stepsize, reverse)
    (x0, z0), (ox, oz) = start_xz, out_xz
    # (the indices are added in single, then used in double)
    z = (np.arange(oz, dtype=np.float32) + np.float32(z0)).astype(np.float64)
    x = (np.arange(ox, dtype=np.float32) + np.float32(x0)).astype(np.float64)
    cols, wy = _coordinates(tmat[1, 2] * z + tmat[1, 3], nx)
    zi, wz = _coordinates(tmat[2, 1] * x[None, :] + tmat[2, 2] * z[:, None] + tmat[2, 3], len(grid))
    return {"grid": grid, "cols": cols, "wy": wy, "z0": zi, "wz": wz}


class SkewedWarp:
    """The fused kernel for uint16 volumes of ``shape`` ``(nz, ny, nx)`` (what the CPU kernel would
    get, for a batch with its border rows) and the output box ``box`` ``(z0, y0, x0, z1, y1,
    x1)``; ``xstep``, ``stepsize``, ``reverse`` and ``tmat`` as
    ``kernels.deskew.skewed_space_interp_volume_deskew_rotate_warp`` takes them, with its argument
    errors. ``shape`` of the result: ``out_shape``. The tables are on the GPU that is current when
    it is made."""

    def __init__(
        self,
        shape: Sequence[int],
        xstep: float,
        stepsize: float,
        reverse: bool,
        tmat: Any,
        box: Sequence[int],
        *,
        like: SkewedWarp | None = None,
    ) -> None:
        """``like``: another object whose tables are taken where they are the same (the
        batches of a volume differ in their rows only)"""
        from petakit5d.gpu._cupy import import_cupy
        from petakit5d.kernels import deskew as K

        xstep, stepsize = K._scalars(xstep, stepsize)
        K._check_steps(xstep, stepsize)
        self.shape = nz, ny, nx = tuple(int(v) for v in shape)
        if nx < math.ceil(xstep) + 2:
            raise K._error("The second dimension of the input must be at least ceil(xstep) + 2")
        t = K._tmat(tmat)
        start, self.out_shape, self.rows = K._box(box, ny)
        self.first = math.floor(start[0])
        self.reverse = K._logical_true(reverse)
        self.xa = math.ceil(xstep)
        oz, _, ox = self.out_shape
        self._cp = cp = import_cupy()
        self.device = cp.cuda.Device().id
        coefficients = (t[1, 2], t[1, 3], t[2, 1], t[2, 2], t[2, 3])
        self._key = (nz, nx, xstep, stepsize, self.reverse, coefficients, start[1:], (ox, oz))
        if like is not None and (like._key, like.device) == (self._key, self.device):
            self._tables = like._tables
        else:
            host = warp_tables(nz, nx, xstep, stepsize, self.reverse, t, start[1:], (ox, oz))
            host["grid"] = host["grid"].view(np.int32)
            self._tables = {k: cp.asarray(v) for k, v in host.items()}
            # (the uploads are done: calls may be on any stream)
            cp.cuda.get_current_stream().synchronize()

    def __call__(
        self, vol: Any, rows: Sequence[int] | None = None, *, first_row: int = 0, out: Any = None
    ) -> Any:
        """The result of ``vol`` as a new CuPy array ``(z, y, x)`` (or in ``out``), queued on the
        current stream. ``rows``: ``(start, stop)`` of the box's rows to compute (None: all).
        ``vol``: a CuPy uint16 array ``(z, y, x)``, any strides (a view of a larger slab, or of
        MATLAB's layout), with the input's rows from ``first_row`` on; it must hold those that
        the rows asked for read (row ``y`` of the box reads row ``box[1] + y``)."""
        cp = self._cp
        nz, ny, nx = self.shape
        oz, oy, ox = self.out_shape
        r0, r1 = (0, oy) if rows is None else (int(v) for v in rows)
        if not 0 <= r0 <= r1 <= oy:
            raise ValueError(f"rows {(r0, r1)} are not in the box's {oy}")
        if not isinstance(vol, cp.ndarray) or vol.dtype != np.uint16 or vol.ndim != 3:
            raise TypeError("vol must be a CuPy uint16 array (z, y, x)")
        if vol.shape[0] != nz or vol.shape[2] != nx or first_row < 0:
            raise ValueError(
                f"vol {vol.shape} does not hold rows of an input of shape {self.shape}"
            )
        need = self.first + r0, self.first + min(r1, self.rows)
        if need[1] > need[0] and not (
            first_row <= need[0] and need[1] <= first_row + vol.shape[1] <= ny
        ):
            raise ValueError(
                f"vol holds the input rows {first_row} to {first_row + vol.shape[1]}, not {need}"
            )
        shape = (oz, r1 - r0, ox)
        if out is None:
            out = cp.empty(shape, dtype=np.uint16)
        elif out.shape != shape or out.dtype != np.uint16:
            raise ValueError(f"out must be a uint16 array of shape {shape}")
        if out.size == 0:
            return out
        fn = _module(cp)["pk5d_skewed_warp_u16"]
        i32, i64, t = np.int32, np.int64, self._tables
        sz, sy, sx = (i64(s // 2) for s in vol.strides)
        o = [i64(s // 2) for s in out.strides]
        in0 = self.first
        # (rows past the input are not read, wherever vol ends)
        im = vol[:, need[0] - first_row :] if need[1] > need[0] else vol
        for y0 in range(0, shape[1], _GRID_MAX):
            m = min(_GRID_MAX, shape[1] - y0)
            args = (
                im[:, y0:] if need[1] > need[0] + y0 else vol,
                sz, sy, sx, i32(nx), i32(self.xa), i32(self.reverse),
                t["grid"], t["cols"], t["wy"], t["z0"], t["wz"],
                out[:, y0:], *o, i32(oz), i32(m), i32(ox),
                i32(r0 + y0), i32(in0), i32(ny - ny % 16),
                i32(self.rows - self.rows % 16), i32(self.rows),
            )  # fmt: skip
            fn((m, min(oz, _GRID_MAX)), _THREADS, args)
        return out
