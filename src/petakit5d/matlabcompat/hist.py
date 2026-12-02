"""MATLAB's ``hist(y, x)`` with bin centers, as measured from MATLAB R2024b (task C05; black-box
probes, no MathWorks source read).

The bins' edges are the midpoints of adjacent centers, ``e(k) = x(k) + (x(k+1) - x(k))/2`` (not
``(x(k) + x(k+1))/2``: the two differ in the last bit where the subtraction is inexact); a value
counts in the lower bin when it is below ``e(k) + eps(e(k))``, so a value on an edge counts there,
and so does the one double above a negative edge that ``eps`` reaches (bin k holds the values in
``[e(k-1) + eps(e(k-1)), e(k) + eps(e(k)))``; release review RV2, 300 of 300 random calls, and
the oracle cases of ``tests/matlabcompat/test_hist.py``); the first and last bins are open
(``-Inf`` and ``Inf`` count there); NaN is left out. A vector gives a row of counts (double), a
matrix one column of counts per column (an ``n x numel(x)`` result in MATLAB's layout:
``P[i - 1, j - 1] = N(i, j)``). Integer and logical data count as their values with centers;
with a bin count, integer data are MATLAB's ``MATLAB:mixedClasses`` (empty integer data give
zeros); integer centers ``MATLAB:eps:invalidClassName``.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["HistError", "hist"]


def _edges(x: np.ndarray) -> np.ndarray:
    """the edges between centers, ``x(k) + (x(k+1) - x(k))/2``"""
    with np.errstate(over="ignore", invalid="ignore"):
        return x[:-1] + np.diff(x) / 2


def _bounds(e: np.ndarray) -> np.ndarray:
    """the values below which a value counts in the lower bin: each edge plus its ``eps``
    (``eps`` of its magnitude: one double up from a positive edge, two from a negative power
    of 2)"""
    return e + np.spacing(np.abs(e))


def _counts(y: np.ndarray, edges: np.ndarray, n: int) -> np.ndarray:
    v = y[~np.isnan(y)] if y.dtype.kind == "f" else y
    # bin of each value: the number of bounds at or below it
    b = np.searchsorted(edges, v, side="right")
    return np.bincount(b, minlength=n).astype(np.float64)[:n]


def hist(y, x, *, matlab_layout: bool = False) -> np.ndarray:
    """MATLAB's ``N = hist(y, x)`` for bin centers ``x`` (a vector whose edges do not decrease;
    module docstring), or for a bin count ``x`` (a scalar or one element, as MATLAB reads it:
    ``_nbins_edges``). ``y``: a vector (1-D, or a MATLAB row or column), giving a 1-D array of
    counts, or with ``matlab_layout=True`` a matrix whose columns are counted separately, giving
    the ``numel(x)``-row matrix of counts. MATLAB's errors raise ``HistError`` with its
    identifier; forms not measured (single data with a bin count, single centers, a range whose
    bin bounds overflow) raise ``NotImplementedError``."""
    xa = np.asarray(x)
    if xa.dtype == np.float32:
        raise NotImplementedError("hist with single centers or a single bin count is not ported")
    c = xa.astype(np.float64).ravel()
    if c.size == 0:
        raise ValueError("hist needs at least one bin center")
    # Python numbers and lists of them are MATLAB's double literals; NumPy arrays keep their class
    a = np.asarray(y) if isinstance(y, np.ndarray | np.generic) else np.asarray(y, dtype=np.float64)
    if a.dtype.kind not in "biuf":
        raise TypeError("hist counts numeric or logical data")
    matrix = matlab_layout and a.ndim == 2 and min(a.shape) > 1
    if c.size == 1:
        if matrix:
            raise NotImplementedError("hist of a matrix with a bin count is not ported")
        if a.dtype.kind in "iu" and a.size:
            # MATLAB's arithmetic of an integer class with the double limits (measured: int8 to
            # int64, uint8, uint16); empty integer data give zeros
            raise HistError(
                "Integers can only be combined with integers of the same class, or scalar doubles.",
                "MATLAB:mixedClasses",
            )
        if a.dtype == np.float32:
            raise NotImplementedError("hist of single data with a bin count is not ported")
        a = a.astype(np.float64).ravel()
        raw = float(c[0])
        n = _nbins(raw, a.size > 0)
        if n == 0:
            return np.zeros(0)
        return _counts(a, _nbins_edges(a, raw, n), n)
    if xa.dtype.kind in "iu":
        # (measured: int32 centers)
        raise HistError("hist: integer bin centers", "MATLAB:eps:invalidClassName")
    mid = _edges(c)
    if not np.all(np.isfinite(mid)) or np.any(np.diff(mid) < 0):
        # edges that are not finite (infinite or NaN centers, a distance that overflows) or that
        # decrease (centers out of order; two centers in any order give one edge): measured
        raise HistError("hist: the bin edges must be finite and nondecreasing", _BAD_CENTERS)
    a = a.astype(np.float64)
    e = _bounds(mid)
    if matrix:
        return np.column_stack([_counts(a[:, j], e, c.size) for j in range(a.shape[1])])
    return _counts(a.ravel(), e, c.size)


_BAD_CENTERS = "MATLAB:histc:InvalidInput"


class HistError(ValueError):
    """an error MATLAB's hist raises; ``identifier`` is its error id"""

    def __init__(self, message: str, identifier: str):
        super().__init__(message)
        self.identifier = identifier


def _power_below(v: float) -> bool:
    """v is the double just below a power of two (0.9999999999999999, 1.9999999999999998, ...)"""
    up = math.nextafter(v, math.inf)
    return up >= 1 and math.frexp(up)[0] == 0.5 and up != math.floor(v)


def _nbins(v: float, data: bool = True) -> int:
    """a bin count as MATLAB's hist takes it (measured): rounded down (2.5 gives 2 bins), but with
    data the double just below a power of two counts as the power (measured at 1, 2, 4, 16 and
    2^20; two doubles below, or one below 3, 5, 7, 10, 100 or 1000, rounds down); 0 gives no
    bins; Inf is ``MATLAB:pmaxsize``; other counts below 1 (0.5, -1, -Inf) and NaN are
    ``MATLAB:badsubscript``"""
    if v == np.inf:
        raise HistError("hist: Maximum variable size allowed is exceeded.", "MATLAB:pmaxsize")
    if v == 0:
        return 0
    if data and _power_below(v):
        return int(math.nextafter(v, math.inf))
    if not v >= 1:
        raise HistError(f"hist: {v!r} bins", "MATLAB:badsubscript")
    return int(np.floor(v))


def _nbins_edges(y: np.ndarray, raw: float, n: int) -> np.ndarray:
    """the bounds of ``hist(y, raw)``'s ``n = floor(raw)`` bins (task Y06's 134 calls and
    release review Y06's 1,588): the finite values' limits, for constant data
    ``v - floor(raw/2) - 1/2`` and ``v + ceil(raw/2) - 1/2`` (the count as given); the edges
    ``min + (k*(max - min))/n`` for k = 1 .. n-1 (the product first), each plus its ``eps`` (a
    value on an edge counts in the lower bin, as with centers). Data without a finite value: no
    bounds (-Inf counts in the first bin, Inf in the last); one bin likewise. Where
    ``(n-1)*(max - min)`` overflows, or the width ``(max - min)/n`` is subnormal, MATLAB's rule
    was not found: ``NotImplementedError``. MATLAB's second output, the
    centers, is not reproduced bit for bit (it is not ported)."""
    f = y[np.isfinite(y)]
    if f.size == 0 or n == 1:
        # no finite value, or one bin: no edge to place
        return np.full(n - 1, np.inf)
    lo, hi = float(f.min()), float(f.max())
    if lo == hi:
        if _power_below(raw):
            # the constant data's limits from such a count were not measured
            raise NotImplementedError("hist of constant data with a count just below a power of 2")
        lo = lo - math.floor(raw / 2) - 0.5
        hi = hi + math.ceil(raw / 2) - 0.5
    with np.errstate(over="ignore", invalid="ignore"):
        d = hi - lo
        if not np.isfinite(d * (n - 1)):
            raise NotImplementedError("hist with a bin count of data whose range overflows")
        if d / n < _REALMIN:
            # subnormal bin widths: MATLAB's edges differ from the product rule (3 of 308 probed)
            raise NotImplementedError("hist with a bin count of a subnormal bin width")
        e = lo + (np.arange(1, n, dtype=np.float64) * d) / n
    return _bounds(e)


_REALMIN = 2.2250738585072014e-308
