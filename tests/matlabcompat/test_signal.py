"""MATLAB's histcounts with a bin count (matlabcompat.signal) on data whose range is small beside
its values: oracle cases of designed and random calls, and of the range where MATLAB leaves the
constant data's limits for the general rule, found by bisection on both sides."""

import numpy as np
import pytest

from petakit5d.matlabcompat import signal
from petakit5d.testing import oracle, synth
from petakit5d.testing.cases import Case, In, Value, mcell

LOOP = (
    "c = in{1}; out1 = cell(numel(c), 1); out2 = out1; "
    "for i = 1 : numel(c), a = c{i}; [out2{i}, out1{i}] = histcounts(a{:}); end; "
    "out = {out1, out2};"
)


def _loop(calls):
    edges, counts = [], []
    for x, n in calls:
        c, e = signal.histcounts(x, int(n))
        edges.append(e[None, :])
        counts.append(c[None, :])
    return edges, counts


def _case(cid, calls):
    return Case(
        cid,
        code=LOOP,
        args=[In("c")],
        nargout=2,
        python=_loop,
        py_args=[calls],
        inputs={"c": Value(lambda: mcell(*[mcell(np.asarray(x)[None, :], n) for x, n in calls]))},
    )


def designed_calls() -> list:
    """the review's calls, both sides of the threshold at several scales and signs, NaN and Inf
    beside near-constant data, and ranges of 0 against values of 0"""
    inf, nan = np.inf, np.nan
    return [
        ([5.0, 5.0 + 1e-9], 10.0),
        ([1000.0, 1000.0000001, 1000.00000005], 4.0),
        ([1e6, 1e6 + 1e-4], 8.0),
        ([0.0, 1e-200], 5.0),
        ([1.0, 1.0 + 2.0**-52], 3.0),
        ([100.0, 100.0 + 1e-6], 32.0),
        ([-7.25, -7.25 + 1e-8], 6.0),
        ([-7.25, -7.25 + 2e-7], 6.0),
        ([0.001, 0.001 * (1 + 1e-9)], 13.0),
        ([0.001, 0.001 * (1 + 1e-7)], 13.0),
        ([123456.789, 123456.789 + 1e-4], 3.0),
        ([123456.789, 123456.789 + 1e-2], 3.0),
        ([2.75, 2.75 + 3e-9, nan, inf], 5.0),
        ([-0.25, -0.25 - 1e-12, -inf], 1.0),
        ([6.36, 6.36 * (1 + 1.4e-8)], 17.0),
        ([6.36, 6.36 * (1 + 1.6e-8)], 17.0),
        ([0.75, 0.75 + 1e-12, 0.75 - 1e-12], 2.0),
        ([3.0, 3.0 + 1e-10, 3.0 + 2e-10, 3.0 + 3e-10], 341.0),
    ]


REL = (1e-13, 3e-12, 1e-10, 1e-9, 5e-9, 1e-8, 1.4e-8, 1.5e-8, 1.6e-8, 2e-8, 5e-8, 1e-7, 1e-6)
BASES = (1.0, 5.0, -7.25, 1000.0, 123456.789, 0.001, -0.3, 2.0**20, 6.36, -1e5)
NBINS = (1.0, 2.0, 3.0, 5.0, 10.0, 13.0, 17.0, 60.0, 341.0)


def random_calls(n: int = 400) -> list:
    """near-constant data: a base times 1 + r u, r from 1e-13 to 1e-6 (exact arithmetic on
    bit-stable random numbers)"""
    rng = synth.CounterRNG(2026, "histcounts/near_constant")
    calls = []
    for _ in range(n):
        u = rng.uniform(4)
        m = 2 + int(u[0] * 30)
        base = BASES[int(u[1] * len(BASES))]
        r = REL[int(u[2] * len(REL))]
        nb = NBINS[int(u[3] * len(NBINS))]
        x = base * (1.0 + r * rng.uniform(m))
        calls.append((x, nb))
    return calls


SWITCH_BASES = (1.0, 5.0, -7.25, 1000.0, 0.001, 123456.789, -3.0, 2.0**20, 1e-5, -0.5, 3.3, 7e4)
SWITCH_NBINS = (1.0, 2.0, 10.0, 341.0)

SWITCH_CODE = (
    "B = in{1}; N = in{2}; S = in{3}; out1 = zeros(numel(B), 1); out2 = out1; "
    "for i = 1 : numel(B), a = B(i); "
    "lo = a; hi = a + S(i) * abs(a) * 4e-8; "
    "[~, e] = histcounts([a lo], N(i)); out2(i) = e(end) - e(1) >= 0.25; "
    "[~, e] = histcounts([a hi], N(i)); out2(i) = out2(i) + 2 * (e(end) - e(1) < 0.25); "
    "while true, m = lo + (hi - lo) / 2; if m == lo || m == hi, break; end; "
    "[~, e] = histcounts([a m], N(i)); "
    "if e(end) - e(1) >= 0.25, lo = m; else, hi = m; end; end; "
    "out1(i) = hi; end; out = {out1, out2};"
)


def switch_points(B, N, S):
    """for each base a: the value m nearest to a for which histcounts([a m], n) takes the general
    rule (its edges span less than 0.25), by bisection between a (constant data) and
    a + s |a| 4e-8; and whether the two ends are on their sides (3: both)"""
    B, N, S = (np.asarray(v, dtype=np.float64).ravel() for v in (B, N, S))
    out1 = np.zeros((B.size, 1))
    out2 = np.zeros((B.size, 1))

    def span(x, n):
        e = signal.histcounts_edges(np.array(x), int(n))
        return e[-1] - e[0]

    for i, (a, n, s) in enumerate(zip(B, N, S, strict=True)):
        lo, hi = a, a + s * abs(a) * 4e-8
        out2[i] = float(span([a, lo], n) >= 0.25) + 2.0 * float(span([a, hi], n) < 0.25)
        while True:
            m = lo + (hi - lo) / 2
            if m == lo or m == hi:
                break
            if span([a, m], n) >= 0.25:
                lo = m
            else:
                hi = m
        out1[i] = hi
    return out1, out2


def _switch_args():
    b, n, s = [], [], []
    for a in SWITCH_BASES:
        for nb in SWITCH_NBINS:
            for sg in (1.0, -1.0):
                b.append(a)
                n.append(nb)
                s.append(sg)
    return [np.array(b)[:, None], np.array(n)[:, None], np.array(s)[:, None]]


CASES = [
    _case("histcounts.near_constant.designed", designed_calls()),
    _case("histcounts.near_constant.random", random_calls()),
    Case(
        "histcounts.near_constant.switch",
        code=SWITCH_CODE,
        args=_switch_args(),
        nargout=2,
        python=switch_points,
    ),
]


def range_calls() -> list:
    """ranges at and around realmin (MATLAB takes the constant limits up to realmin whatever the
    values' magnitude: release review of task Y06)"""
    rm = 2.2250738585072014e-308
    return [
        ([0.0, 1e-310], 5.0),
        ([0.0, rm], 3.0),
        ([0.0, float(np.nextafter(rm, 1.0))], 3.0),
        ([-1e-309, 1e-309], 4.0),
        ([1e-300, 1e-300 + 1e-310], 2.0),
        ([0.0, 5e-324], 1.0),
        ([0.0, 5e-324], 5.0),
    ]


CASES.append(_case("histcounts.near_constant.realmin", range_calls()))


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    oracle.check(case, tmp_path)


def test_large_near_constant_data_is_refused():
    """MATLAB widens the constant limits where the bins come near the values' resolution (rule
    not measured): refused on the bin count, never other edges"""
    for x, nb in (([1e14, 1e14 * (1 + 1.4e-8)], 341), ([2.0**50, 2.0**50 * (1 + 1.4e-8)], 10),
                  ([1e17, 1e17 * (1 + 1.4e-8)], 10), ([1e15 + 0.25], 13),
                  # the margin: refused from nbins*ulp(max|x|) > 2^-10 (MATLAB's widening was
                  # seen from about 1, never below 2^-10)
                  ([1e12, 1e12 * (1 + 1e-8)], 341)):  # fmt: skip
        with pytest.raises(NotImplementedError):
            signal.histcounts_edges(np.array(x), nb)
    # below that: MATLAB's constant limits
    e = signal.histcounts_edges(np.array([1e6, 1e6 * (1 + 1e-9)]), 60)
    assert (e[0], e[-1]) == (999999.5, 1000000.5)


def test_near_constant_takes_the_constant_limits():
    """a range at most sqrt(eps) of the largest magnitude: the limits of constant data, from the
    smallest and the largest value (the review's case: MATLAB's edges 4.5:0.1:5.5)"""
    c, e = signal.histcounts([5.0, 5.0 + 1e-9], 10)
    assert e.tolist() == [4.5 + k * 0.1 for k in range(10)] + [5.5]
    assert c.tolist() == [0, 0, 0, 0, 0, 2, 0, 0, 0, 0]
    e = signal.histcounts_edges([1000.0, 1000.0000001, 1000.00000005], 4)
    assert e.tolist() == [999.5, 999.75, 1000.0, 1000.25, 1000.5]
    # beyond the bound the general rule, as before
    e = signal.histcounts_edges([0.001, 0.001 * (1 + 1e-7)], 13)
    assert e[-1] - e[0] < 1e-9


@pytest.mark.parametrize("a", [1.0, -7.25, 0.001, 123456.789])
def test_the_switch_is_at_sqrt_eps_of_the_largest_magnitude(a):
    s = 2.0**-26
    big = max(abs(a), abs(np.nextafter(a, np.inf)))
    for b in (a + s * abs(a) * 0.999, a - s * abs(a) * 0.999):
        e = signal.histcounts_edges([a, b], 5)
        assert e[-1] - e[0] >= 0.5, (a, b)
    for b in (a + s * big * 1.001, a - s * big * 1.001):
        e = signal.histcounts_edges([a, b], 5)
        assert e[-1] - e[0] < 0.25, (a, b)


def test_a_range_that_overflows_is_refused():
    with pytest.raises(NotImplementedError):
        signal.histcounts(np.array([-1e308, 1e308]), 5)
