"""MATLAB's ``histcounts`` (with a bin count), ``findpeaks`` (with ``'MinPeakProminence'``) and
``medfilt1`` (order 3) in the forms the point detection calls them (R2024b), written from
MATLAB's documentation and black-box measurements of their outputs (task C02; no MathWorks
source was read): bit for bit on every recorded call of the detection's bad-point filter (136
histograms, 149 peak searches). ``histcounts`` of data with one finite value or none, and with
NaN or infinities beside it, as measured on 712 designed calls (task C02c: equal on 640, the
other 72, bins near the value's resolution, refused); of data whose range is at most sqrt(eps)
of its largest magnitude, which takes the constant data's limits (task Y06: the switch found by
bisection on 96 series, 600 of 600 random calls of release review RV2 equal).
"""

from __future__ import annotations

import math

import numpy as np

from petakit5d.matlabcompat import elementary as _el

__all__ = ["findpeaks", "histcounts", "histcounts_edges", "medfilt1"]


def _pow10(k: int) -> float:
    """MATLAB's ``10^k`` (fdlibm's pow: ``10^-5`` is 9.999999999999999e-06, not the nearest
    double)"""
    return float(_el.power(np.array(10.0), np.array(float(k))))


# data whose range is at most this times its largest magnitude, or at most realmin, take the
# constant data's limits (measured by bisection; realmin: release review of Y06, 11 bases)
_SQRT_EPS = 2.0**-26
_REALMIN = 2.2250738585072014e-308


def _constant_edges(lo: float, hi: float, nbins: int) -> np.ndarray:
    """the edges of ``histcounts`` for one finite value ``lo == hi`` (task C02c, probes hc1 and
    hc2, 512 calls), or for values ``lo`` to ``hi`` within ``sqrt(eps)`` of their largest
    magnitude (release review RV2 and task Y06): ``floor(2*(lo - 1/4))/2`` and
    ``ceil(2*(hi + 1/4))/2``, ``lo - 0.5`` and ``hi + 0.5`` to the nearest multiple of 0.5 with a
    tie toward the data (so 2.814 gives [2.5, 3.5], 6.36 [6, 7], 0.25 [0, 0.5], and -0.3 [-1, -0]:
    MATLAB's ceil keeps the sign of a negative value), and ``nbins`` equal bins between them
    (``left + k * ((right - left) / nbins)``, the last edge ``right``)"""
    if not 1.0 / nbins >= 1024.0 * math.ulp(max(abs(lo), abs(hi), 0.5)):
        # MATLAB widens the limits when the bins come near the values' resolution (by about
        # nbins*eps(max|x|)/4: v = 1e15 + 0.25 with 13 bins, 2^50 with 10 bins, 1e14 with 341;
        # release review of Y06); its rule was not measured, so the port refuses on the bin count
        raise NotImplementedError("histcounts of near-constant data this large is not ported")
    left = float(np.floor(2.0 * (lo - 0.25))) / 2.0
    right = float(np.ceil(2.0 * (hi + 0.25))) / 2.0
    w = (right - left) / nbins
    e = left + np.arange(nbins + 1, dtype=np.float64) * w
    e[-1] = right
    return e


def histcounts_edges(x, nbins: int) -> np.ndarray:
    """the bin edges of ``histcounts(x, nbins)``, from the finite values of ``x`` (NaN and Inf
    neither set the edges nor are counted). Data with more than one value: the left edge is
    ``min(x)`` rounded down to a multiple of the raw width ``(max - min)/nbins`` truncated to one
    significant digit; the width is the smallest multiple of the largest power of ten not above
    ``ul - ll`` that is at least ``ll``, with ``ll = (max - left)/nbins`` and
    ``ul = (max - left)/(nbins - 1)``; the last edge is at least ``max(x)``. One value, or a
    range of at most ``max(sqrt(eps)*max|x|, realmin)``: see ``_constant_edges``. No finite
    value: the edges ``0, 1, ..., nbins`` (measured, task C02c)."""
    v = np.asarray(x, dtype=np.float64).ravel()
    nbins = int(nbins)
    if nbins < 1:
        raise ValueError("nbins must be a positive integer")
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.arange(nbins + 1, dtype=np.float64)
    xmin, xmax = float(v.min()), float(v.max())
    if xmax - xmin <= max(_SQRT_EPS * max(abs(xmin), abs(xmax)), _REALMIN):
        return _constant_edges(xmin, xmax, nbins)
    if not math.isfinite(xmax - xmin):
        # a range that overflows (MATLAB gives min:(max/n - min/n):max there; not measured further)
        raise NotImplementedError("histcounts of data whose range overflows is not ported")
    raw = (xmax - xmin) / nbins
    p = _pow10(math.floor(math.log10(raw)))
    u = p * math.floor(raw / p)
    left = min(u * math.floor(xmin / u), xmin)
    if nbins > 1:
        ll = (xmax - left) / nbins
        ul = (xmax - left) / (nbins - 1)
        p10 = _pow10(math.floor(math.log10(ul - ll)))
        w = p10 * math.ceil(ll / p10)
    else:
        w = u
    e = left + np.arange(nbins + 1, dtype=np.float64) * w
    e[-1] = max(e[-1], xmax)
    return e


def histcounts(x, nbins: int) -> tuple[np.ndarray, np.ndarray]:
    """``[N, edges] = histcounts(x, nbins)``: counts (double) of the finite values in the bins
    ``[e_k, e_k+1)``, the last one closed, and the edges (``histcounts_edges``)"""
    v = np.asarray(x, dtype=np.float64).ravel()
    e = histcounts_edges(v, nbins)
    v = v[np.isfinite(v)]
    idx = np.clip(np.searchsorted(e, v, side="right") - 1, 0, int(nbins) - 1)
    return np.bincount(idx, minlength=int(nbins)).astype(np.float64), e


def findpeaks(y, min_prominence: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """``[pks, locs] = findpeaks(y, 'MinPeakProminence', m)`` of a finite vector: a peak is a
    sample above its left neighbour and above the next sample that differs from it (a flat top
    counts once, at its first sample; the ends are not peaks). Its prominence: from the peak,
    left and right until a sample higher than the peak (equal ones do not stop) or the end; the
    larger of the two intervals' minima is the reference. Peaks with prominence at least ``m``
    are kept; ``locs`` are 1-based (double)."""
    v = np.asarray(y, dtype=np.float64).ravel()
    n = v.size
    locs = []
    i = 1
    while i < n - 1:
        if v[i] > v[i - 1]:
            j = i
            while j + 1 < n and v[j + 1] == v[i]:
                j += 1
            if j + 1 < n and v[j + 1] < v[i]:
                locs.append(i)
            i = j + 1
        else:
            i += 1
    keep = []
    for i in locs:
        h = v[i]
        a, lmin = i - 1, h
        while a >= 0 and v[a] <= h:
            lmin = min(lmin, v[a])
            a -= 1
        b, rmin = i + 1, h
        while b < n and v[b] <= h:
            rmin = min(rmin, v[b])
            b += 1
        if h - max(lmin, rmin) >= min_prominence:
            keep.append(i)
    k = np.asarray(keep, dtype=np.int64)
    return v[k], k.astype(np.float64) + 1


def medfilt1(y) -> np.ndarray:
    """``medfilt1(y)``: the median of 3, zeros beyond the ends"""
    v = np.asarray(y, dtype=np.float64).ravel()
    p = np.concatenate([[0.0], v, [0.0]])
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]]), axis=0)
