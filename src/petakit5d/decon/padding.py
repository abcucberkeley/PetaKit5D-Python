"""The deconvolution's FFT domain padded to 7-smooth sizes (``fft_padding``, Python-only; parity
row DC2).

``'mirror'``: the data are padded at the high end of each axis whose size has a prime factor above
``PAD_PRIME_ABOVE`` (13) to the next size whose only prime factors are 2, 3, 5 and 7, with their
mirror image (NumPy's ``'symmetric'``: the edge voxel
repeated, then the voxels before it); the OTFs (the PSF's and the OMW back projector's) are made
at that size, the iterations run on it, and the result is cropped back to the data's size before
the post-processing. The all-zero check, the background, the mask of nonzero voxels
(``deconOffset``, ``EdgeErosion``) and the box of the result are the data's own, as without
padding. FFTs of sizes with large prime factors take less time when padded and, on MATLAB's GPU
loop 0.80-1.28 times the memory (cuFFT's plan work areas decide), a few percent more on the
half-spectrum path, up to about 1.65 times where the padded y and x are both odd: a block batch
close to the GPU's memory can fail (parity row DC2).
The iterations' circular convolution joins the data's ends through the mirrored voxels instead of
directly, which changes the result near the ends of each axis that is padded (farther in with RL
and many iterations). Axes without a prime factor above 13, calls without iterations and a PSF
larger than the data are not padded (MATLAB's result, or its error).

``'none'``: MATLAB's FFTs at the data's own size (MATLAB's result).

None (the default everywhere): ``'mirror'`` for the methods in ``MIRROR_BY_DEFAULT`` (OMW, the
user's decision of 2026-12-17), ``'none'`` for the others (RL).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from petakit5d.params import Param

__all__ = [
    "FFT_PADDING_PARAM",
    "MIRROR_BY_DEFAULT",
    "MODES",
    "check_fft_padding",
    "resolve",
    "crop",
    "fft_pads",
    "pad",
    "PAD_PRIME_ABOVE",
    "largest_prime_factor",
    "pads_axis",
    "padded_shape",
    "smooth_size",
]

MODES = ("mirror", "none")
# THE DEFAULT (fft_padding None, in every function that takes it): 'mirror' for the methods listed
# here, 'none' (MATLAB's FFT domain) for the others: OMW only (the user, 2026-12-17); RL keeps
# MATLAB's result unless fft_padding='mirror' is given.
MIRROR_BY_DEFAULT: tuple[str, ...] = ("omw",)
_PRIMES = (2, 3, 5, 7)
_BAD = "petakit5d:decon:fftPadding"

Pads = tuple[tuple[int, int], ...]

# 'mirror' pads an axis only when its size has a prime factor above this: FFTs of sizes whose
# prime factors are at most this are about as fast as at the 7-smooth size (measured on GPUs and
# both CPU backends; parity/decon.md, DC2), so padding them would only cost
PAD_PRIME_ABOVE = 13

# the registry's declaration, the same in every decon function that takes it
FFT_PADDING_PARAM = Param(
    "fftPadding",
    None,
    "The FFT domain of the deconvolution: 'mirror' pads each axis whose size has a prime factor "
    "above 13 to the next 7-smooth size with the data's mirror image (faster on an A100 and the "
    "CPU, about even on a Titan V; the GPU memory check up to 1.30 times (median 1.01), with "
    "gpuSpectra 'half' up to about 1.65 times where the padded y and x are both odd, so a "
    "block batch near the GPU's limit can fail; the result changes near the "
    "data's ends, more with many iterations: parity row DC2); 'none': MATLAB's, the data's own "
    "size; None: the method's default, 'mirror' for OMW and 'none' for RL.",
    python_only=True,
)


class FFTPaddingError(ValueError):
    def __init__(self, message: str):
        super().__init__(message)
        self.identifier = _BAD


def check_fft_padding(v: Any) -> str | None:
    """the mode in lower case: 'mirror' or 'none' (any case), or None (the method's default);
    else FFTPaddingError"""
    if v is None:
        return None
    if isinstance(v, str) and v.lower() in MODES:
        return v.lower()
    raise FFTPaddingError(f"fft_padding must be 'mirror', 'none' or None, not {v!r}")


def resolve(v: Any, method: str) -> str:
    """the mode a decon with ``method`` ('omw', 'simplified') runs: ``v``, or for None the
    default of ``MIRROR_BY_DEFAULT``"""
    v = check_fft_padding(v)
    if v is None:
        return "mirror" if str(method).lower() in MIRROR_BY_DEFAULT else "none"
    return v


def smooth_size(n: int) -> int:
    """the smallest size >= n whose only prime factors are 2, 3, 5 and 7"""
    m = max(1, int(n))
    while True:
        k = m
        for p in _PRIMES:
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


def largest_prime_factor(n: int) -> int:
    """the largest prime factor of n (1 for n <= 1)"""
    n, best, p = int(n), 1, 2
    while p * p <= n:
        while n % p == 0:
            best, n = p, n // p
        p += 1
    return max(best, n) if n > 1 else best


def pads_axis(n: int) -> bool:
    """whether 'mirror' pads an axis of size n: when n has a prime factor above
    ``PAD_PRIME_ABOVE`` (a fixed rule: the result never depends on the machine)"""
    return largest_prime_factor(n) > PAD_PRIME_ABOVE


def fft_pads(shape: Sequence[int], mode: str) -> Pads | None:
    """((0, extra), ...) per axis of an array of ``shape`` for ``mode``: an axis whose size has a
    prime factor above ``PAD_PRIME_ABOVE`` is padded to the next 7-smooth size, the others not;
    None where nothing is padded ('none', or no such axis)"""
    if check_fft_padding(mode) == "none":
        return None
    pads = tuple((0, smooth_size(n) - int(n) if pads_axis(n) else 0) for n in shape)
    return pads if any(hi for _, hi in pads) else None


def padded_shape(shape: Sequence[int], pads: Pads | None) -> tuple[int, ...]:
    if pads is None:
        return tuple(int(v) for v in shape)
    return tuple(int(n) + lo + hi for n, (lo, hi) in zip(shape, pads, strict=True))


def pad(a: Any, pads: Pads, threads: int | None = None, fill: Any = None) -> Any:
    """``a`` padded with its mirror image (NumPy's or CuPy's ``'symmetric'``), C-contiguous: the
    data copied into place, then each axis's mirror copied from the planes before it (the edge
    voxel first); on the host in threads (pieces along the first axis), on the GPU as a few
    copies (``cupy.pad`` took 0.1 s for a 500 x 1100 x 1100 single volume in MATLAB's layout).
    ``fill(out, z0, z1, x0)`` changes the data in ``out`` (they begin at x0; ``decon.edges``) in
    the planes z0 .. z1 before they are mirrored."""
    host = isinstance(a, np.ndarray)
    xp = np if host else _array_module(a)
    if any(lo for lo, _ in pads[:-1]) or any(
        max(p) > n for n, p in zip(a.shape, pads, strict=True)
    ):
        if fill is not None:
            a = xp.array(a, order="C")
            v = a.reshape((-1, *a.shape[-2:]))
            fill(v, 0, v.shape[0], 0)
        return xp.ascontiguousarray(xp.pad(a, pads, mode="symmetric"))
    v = a.reshape((1, *a.shape)) if a.ndim == 2 else a
    p = ((0, 0), *pads) if a.ndim == 2 else tuple(pads)
    nz, ny, nx = v.shape
    (_, pz), (_, py), (lx, px) = p
    hx = lx + nx
    out = xp.empty((nz + pz, ny + py, hx + px), dtype=a.dtype)

    def planes(z0: int, z1: int) -> None:
        # the data, then x's mirror, then y's over the padded rows
        o = out[z0:z1]
        o[:, :ny, lx:hx] = v[z0:z1]
        if fill is not None:
            fill(out, z0, z1, lx)
        if lx:
            o[:, :ny, :lx] = o[:, :ny, lx : 2 * lx][:, :, ::-1]
        if px:
            o[:, :ny, hx:] = _mirror(o[:, :ny, lx:hx], px, 2)
        if py:
            o[:, ny:, :] = _mirror(o[:, :ny, :], py, 1)

    if host:
        _slabs(planes, nz, threads)
    else:
        planes(0, nz)
    if pz:
        if host:

            def zplanes(k0: int, k1: int) -> None:
                for k in range(k0, k1):
                    out[nz + k] = out[nz - 1 - k]

            _slabs(zplanes, pz, threads)
        else:
            out[nz:] = _mirror(out[:nz], pz, 0)
    return out.reshape(out.shape[1:]) if a.ndim == 2 else out


def _mirror(a: Any, k: int, axis: int) -> Any:
    """the last ``k`` planes of ``a`` along ``axis``, reversed (the edge one first)"""
    n = a.shape[axis]
    sl = [slice(None)] * a.ndim
    sl[axis] = slice(n - 1, n - 1 - k, -1) if n - 1 - k >= 0 else slice(n - 1, None, -1)
    return a[tuple(sl)]


def crop(a: Any, shape: Sequence[int], pads: Pads, threads: int | None = None) -> Any:
    """the data's part of a padded array (C-contiguous; on the host in threads)"""
    sl = tuple(slice(lo, lo + int(n)) for n, (lo, _) in zip(shape, pads, strict=True))
    if not isinstance(a, np.ndarray):
        return _array_module(a).ascontiguousarray(a[sl])
    src = a[sl]
    out = np.empty(src.shape, dtype=a.dtype)
    if out.ndim < 3:
        np.copyto(out, src)
        return out

    def planes(z0: int, z1: int) -> None:
        np.copyto(out[z0:z1], src[z0:z1])

    _slabs(planes, out.shape[0], threads)
    return out


def _slabs(fn: Any, n: int, threads: int | None) -> None:
    """fn(start, stop) over pieces of 0 .. n in threads (NumPy's copies release the GIL)"""
    from petakit5d.core.threads import resolve_threads

    t = min(resolve_threads(threads), n)
    if t <= 1:
        fn(0, n)
        return
    from concurrent.futures import ThreadPoolExecutor

    step = -(-n // t)
    with ThreadPoolExecutor(t) as ex:
        list(ex.map(lambda s: fn(s, min(n, s + step)), range(0, n, step)))


def _array_module(a: Any) -> Any:
    import cupy

    return cupy.get_array_module(a)
