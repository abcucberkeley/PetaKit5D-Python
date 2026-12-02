"""MATLAB's hist (matlabcompat.hist): oracle cases of the edges between centers that are not
evenly spaced or have opposite signs, values on and next to them, negative edges, random
centers and values, and a scalar second argument (a bin count)."""

import numpy as np
import pytest

from petakit5d.matlabcompat import hist as mhist
from petakit5d.testing import oracle, synth
from petakit5d.testing.cases import Case, In, Value, mcell, mtyped

LOOP = (
    "c = in{1}; out1 = cell(numel(c), 1); "
    "for i = 1 : numel(c), a = c{i}; out1{i} = hist(a{:}); end; out = {out1};"
)


def _loop(calls):
    return [mhist.hist(y, x)[None, :] for y, x in calls]


def _case(cid, calls):
    return Case(
        cid,
        code=LOOP,
        args=[In("c")],
        python=_loop,
        py_args=[calls],
        inputs={
            "c": Value(
                lambda: mcell(
                    *[mcell(np.asarray(y)[None, :], np.asarray(x)[None, :]) for y, x in calls]
                )
            )
        },
    )


def _around(e: float) -> list:
    """e and its neighbours two doubles either way"""
    out = [e]
    lo = hi = e
    for _ in range(2):
        lo, hi = np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)
        out += [lo, hi]
    return out


def designed_calls() -> list:
    """the review's calls, and values on and next to both forms of the edge between two centers
    (their sum halved, the first plus half the difference) and next to negative edges"""
    calls = [([3.0900000000000003], [1.7, 4.48]), ([-0.99999999999999989], [-1.5, -0.5])]
    for a, b in ((1.7, 4.48), (3.35, 9.98), (-0.55, 1.87), (-1.5, -0.5), (-3.0, 7.0),
                 (0.1, 0.7), (-10.3, -0.2), (1e-3, 2.5e5), (-2.5, -2.25)):  # fmt: skip
        y = _around((a + b) / 2) + _around(a + (b - a) / 2)
        calls.append((y, [a, b]))
    y = _around(-1.0) + _around(-2.0) + _around(-0.5) + [-1.25, -0.75]
    calls.append((y, [-2.5, -1.5, -0.5, 0.5]))
    calls.append((_around(0.0) + [-0.0], [-1.0, 1.0]))
    return calls


def random_calls() -> list:
    """uneven, evenly spaced (k times a frame rate, the lifetime analysis' form) and rounded
    centers; random values and values on and next to both edge forms"""
    rng = synth.CounterRNG(2026, "hist/random")
    calls = []
    for i in range(300):
        u = rng.uniform(4)
        m = 2 + int(u[0] * 38)
        n = 1 + int(u[1] * 119)
        if i % 3 == 0:
            c = (u[2] * 6 - 3) + (0.01 + u[3] * 4) * np.arange(m)
        elif i % 3 == 1:
            c = np.floor(1 + u[2] * 19) / 10 * np.arange(1, m + 1)
        else:
            c = np.unique(np.floor(rng.uniform(m + 1) * 4000 - 2000) / 100)
            if c.size < 2:
                c = np.array([-1.0, 1.0])
        y = (c[0] - 2) + (c[-1] - c[0] + 4) * rng.uniform(n)
        k = np.floor(rng.uniform(8) * (c.size - 1)).astype(np.int64)
        e1 = (c[k] + c[k + 1]) / 2
        e2 = c[k] + (c[k + 1] - c[k]) / 2
        y = np.concatenate([y, e1, e2, np.nextafter(e1, np.inf), np.nextafter(e1, -np.inf),
                            np.nextafter(e2, np.inf), np.nextafter(e2, -np.inf), c])  # fmt: skip
        calls.append((y, c))
    return calls


def nbins_calls() -> list:
    """a scalar second argument: a bin count (whole or not), on random, integer, constant,
    negative data and data with NaN and Inf"""
    rng = synth.CounterRNG(2026, "hist/nbins")
    inf, nan = np.inf, np.nan
    calls = [
        ([1.0, 2.0, 3.0, 4.0, 10.0], 2.0),
        ([1.0, 2.0, 3.0, 4.0, 10.0], 3.0),
        ([1.0, 2.0, 3.0, 4.0, 10.0], 2.5),
        ([1.0, 2.0, 3.0, 4.0, 10.0], 1.0),
        ([3.0, 3.0, 3.0], 4.0),
        ([3.0], 1.0),
        ([-0.5, -0.5], 3.0),
        ([0.0, 0.0], 5.0),
        ([1.0, nan, 2.0, 5.0], 4.0),
        ([1.0, inf, 2.0, 5.0], 4.0),
        ([-inf, 1.0, 2.0, 5.0], 4.0),
        ([2.0, 7.0], 1.0),
        ([0.1, 0.2, 0.3, 0.7, 1.3], 10.0),
        ([1.0, 2.0, 3.0, 4.0, 10.0], 3.7),
    ]
    for i in range(120):
        u = rng.uniform(4)
        n = 1 + int(u[0] * 80)
        nb = float(1 + int(u[1] * 25))
        if i % 4 == 3:
            nb += 0.5
        if i % 3 == 0:
            y = np.floor(rng.uniform(n) * 21) - 5
        elif i % 3 == 1:
            y = (u[2] * 200 - 100) + (u[3] * 10) * rng.uniform(n)
        else:
            y = np.floor(rng.uniform(n) * 1000) / 64 - 3
        calls.append((y, nb))
    return calls


def nbins_step_calls() -> list:
    """a bin count on data of steps (k*step, k/d and an offset), whose values sit on the edges
    the product min + (k*(max - min))/n gives; constant data with fractional counts; data without
    a finite value (release review of task Y06)"""
    inf, nan = np.inf, np.nan
    calls = [
        (0.1 * np.arange(11.0), 5.0),
        (0.1 * np.arange(11.0), 10.0),
        (np.arange(61.0) / 10, 10.0),
        ([3.0, 3.0, 3.0], 2.5),
        ([], 5.0),
        ([nan], 5.0),
        ([inf, inf], 3.0),
        ([-inf, inf], 4.0),
        ([-inf, nan, inf, inf], 1.0),
    ]
    for step in (0.1, 0.3, 0.7, 1.1, 0.05, 2.5e-3):
        for m in (7, 12, 31):
            for nb in (3.0, 4.0, 6.0, 7.0, 10.0):
                calls.append((step * np.arange(float(m)), nb))
    for d in (3.0, 7.0, 9.0, 11.0):
        for nb in (3.0, 5.0, 7.0, 9.0):
            calls.append((np.arange(25.0) / d, nb))
    for off in (-2.5, 1.25, 100.0):
        for nb in (4.0, 5.0, 9.0):
            calls.append((off + 0.1 * np.arange(20.0), nb))
    for v in (3.0, -0.5, 0.0, 2.75, -7.3):
        for nb in (1.5, 2.5, 3.5, 4.25, 5.9, 7.5):
            calls.append(([v, v], nb))
    return calls


def _nbins_loop(calls):
    return [mhist.hist(y, nb)[None, :] for y, nb in calls]


CASES = [
    _case("hist.edges.designed", designed_calls()),
    _case("hist.edges.random", random_calls()),
    Case(
        "hist.nbins",
        code=LOOP,
        args=[In("c")],
        python=_nbins_loop,
        py_args=[nbins_calls()],
        inputs={
            "c": Value(
                lambda: mcell(*[mcell(np.asarray(y)[None, :], nb) for y, nb in nbins_calls()])
            )
        },
    ),
]

CASES.append(
    Case(
        "hist.nbins.steps",
        code=LOOP,
        args=[In("c")],
        python=_nbins_loop,
        py_args=[nbins_step_calls()],
        inputs={
            "c": Value(
                lambda: mcell(
                    *[
                        mcell(np.asarray(y, dtype=np.float64)[None, :], nb)
                        for y, nb in nbins_step_calls()
                    ]
                )
            )
        },
    )
)
CASES += [
    # centers out of order whose edges do not decrease (two centers give one edge): taken
    Case(
        "hist.centers_two_descending",
        matlab="hist",
        args=[[0.0, 1.0], [3.0, 1.0]],
        python=mhist.hist,
    ),
    Case(
        "hist.centers_unsorted",
        matlab="hist",
        args=[[0.0, 1.0, 2.25, 2.5, 4.0], [1.0, 3.0, 2.0]],
        python=mhist.hist,
    ),
]


def nbins_power_calls() -> list:
    """counts one double below a power of two (MATLAB takes the power with data, rounds down
    without), two doubles below and one below other whole numbers (rounded down); one bin of a
    range that overflows (release review 2 of task Y06)"""
    y = [1.0, 2.0, 3.0, 7.5, -4.0]
    calls = []
    for p in (1.0, 2.0, 4.0, 16.0, 64.0):
        below = float(np.nextafter(p, 0.0))
        calls.append((y, below))
        if p > 1:  # (with fewer than one bin MATLAB raises)
            calls += [([], below), (y, float(np.nextafter(below, 0.0)))]
    for w in (3.0, 5.0, 10.0):
        calls.append((y, float(np.nextafter(w, 0.0))))
    calls += [([-1e308, 1e308, 0.0], 1.0), ([np.inf, -np.inf, 5.0], 1.0)]
    return calls


CASES.append(
    Case(
        "hist.nbins.powers",
        code=LOOP,
        args=[In("c")],
        python=_nbins_loop,
        py_args=[nbins_power_calls()],
        inputs={
            "c": Value(
                lambda: mcell(
                    *[
                        mcell(np.asarray(y, dtype=np.float64)[None, :], nb)
                        for y, nb in nbins_power_calls()
                    ]
                )
            )
        },
    )
)
CASES += [
    Case(
        f"hist.nbins.empty_{cls}",
        matlab="hist",
        args=[mtyped(np.zeros((1, 0)), cls), 3.0],
        py_args=[np.zeros(0, dtype=cls), 3.0],
        python=mhist.hist,
    )
    for cls in ("int8", "uint16", "int64")
]
CASES.append(
    Case(
        "hist.nbins.kernel_pin",  # the bin-count sub-case of the kernel pin hist.hist
        matlab="hist",
        args=[In("y"), 3.0],
        python=mhist.hist,
        inputs={
            "y": Value(lambda: synth.CounterRNG(0, "e04/hin").normal(300)[None, :] * 4.0 + 5.0)
        },
    )
)
CASES += [
    Case(
        f"hist.error.{name}",
        matlab="hist",
        args=[y, x],
        py_args=[np.asarray(v.data).ravel() if hasattr(v, "mclass") else v for v in (y, x)],
        python=mhist.hist,
        expect_error=ident,
        py_error=mhist.HistError,
    )
    for name, y, x, ident in (
        ("count_nan", [1.0, 2.0, 3.0], np.nan, "MATLAB:badsubscript"),
        ("count_minus_inf", [1.0, 2.0, 3.0], -np.inf, "MATLAB:badsubscript"),
        ("count_inf", [1.0, 2.0, 3.0], np.inf, "MATLAB:pmaxsize"),
        ("int32_with_count", mtyped([1, 2, 7], "int32"), 3.0, "MATLAB:mixedClasses"),
        ("uint8_with_count", mtyped([1, 2, 7], "uint8"), 2.0, "MATLAB:mixedClasses"),
        ("centers_overflow", [0.0, 1.0], [-1e308, 1e308], "MATLAB:histc:InvalidInput"),
        ("centers_inf", [0.0, 1.0], [1.0, np.inf], "MATLAB:histc:InvalidInput"),
        ("centers_nan", [0.0, 1.0], [1.0, np.nan], "MATLAB:histc:InvalidInput"),
        ("centers_descending", [0.0, 1.0, 2.5], [3.0, 2.0, 1.0], "MATLAB:histc:InvalidInput"),
        (
            "int32_centers",
            [0.0, 1.0, 2.5],
            mtyped([1, 2, 3], "int32"),
            "MATLAB:eps:invalidClassName",
        ),
    )
]
CASES += [
    Case(
        f"hist.nbins.error.{name}",
        matlab="hist",
        args=[[1.0, 2.0, 3.0, 4.0, 10.0], nb],
        python=mhist.hist,
        expect_error="MATLAB:badsubscript",
        py_error=mhist.HistError,
    )
    for name, nb in (("half", 0.5), ("negative", -1.0))
]
CASES.append(
    Case(
        "hist.nbins.zero", matlab="hist", args=[[1.0, 2.0, 3.0, 4.0, 10.0], 0.0], python=mhist.hist
    )
)


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    oracle.check(case, tmp_path)


def test_the_review_cases():
    # the edge is x(k) + (x(k+1) - x(k))/2, not (x(k) + x(k+1))/2
    assert mhist.hist([3.0900000000000003], [1.7, 4.48]).tolist() == [0, 1]
    # a value below a negative edge's eps counts in the lower bin
    assert mhist.hist([-0.99999999999999989], [-1.5, -0.5]).tolist() == [1, 0]
    # a scalar is a bin count
    assert mhist.hist([1, 2, 3, 4, 10], 2).tolist() == [4, 1]
    assert mhist.hist([1, 2, 3, 4, 10], [2.0]).tolist() == [4, 1]


def test_bad_bin_counts():
    assert mhist.hist([1.0, 2.0], 0.0).size == 0
    for nb in (0.5, -1.0):
        with pytest.raises(mhist.HistError) as e:
            mhist.hist([1.0, 2.0], nb)
        assert e.value.identifier == "MATLAB:badsubscript"


def test_a_13_frame_movie_has_one_histogram_time():
    """the lifetime analysis of a 13-frame movie: one histogram time, so hist reads it as a bin
    count (as MATLAB does); a category without tracks gives zeros, not an error"""
    from petakit5d.detection import lifetime as lt

    L, w = lt.hist_weights(13)
    t = L * 2.5
    assert t.tolist() == [7.5]
    assert lt.hist(np.zeros(0), t).tolist() == [0.0] * 7
    assert lt.hist(np.array([2.5, 5.0, 7.5]), t).tolist() == [1, 0, 0, 1, 0, 0, 1]
    # no finite value: -Inf in the first bin, Inf in the last (MATLAB's)
    assert mhist.hist([np.nan], 5.0).tolist() == [0] * 5
    assert mhist.hist([-np.inf, np.inf, np.inf], 4.0).tolist() == [1, 0, 0, 2]


def test_steps_on_the_products_edges():
    """the review's calls: the edges min + (k*(max - min))/n, and constant data's limits from the
    count as given"""
    assert mhist.hist(0.1 * np.arange(11.0), 5.0).tolist() == [3, 2, 1, 3, 2]
    assert mhist.hist(0.1 * np.arange(11.0), 10.0).tolist() == [2, 1, 0, 2, 1, 0, 1, 2, 1, 1]
    assert mhist.hist(np.arange(61.0) / 10, 10.0).tolist() == [7, 6, 6, 6, 6, 6, 6, 6, 6, 6]
    assert mhist.hist([3.0, 3.0, 3.0], 2.5).tolist() == [3, 0]
    for y, nb in (([-1e308, 1e308, 0.0], 4.0), ([0.0, 1.7e308], 3.0)):
        # the range, or (n-1) times it, overflows: MATLAB's rule not found
        with pytest.raises(NotImplementedError):
            mhist.hist(y, nb)
    assert mhist.hist([0.0, 1.7e308], 2.0).tolist() == [1, 1]


def test_subnormal_widths_are_refused():
    """3 of 308 probed subnormal bin widths differ from the product rule: refused"""
    for y, nb in (([-5e-324, 5e-324], 4.0), ([-5e-324, 5e-324], 5.0), ([0.0, 3e-308], 4.0)):
        with pytest.raises(NotImplementedError):
            mhist.hist(y, nb)
    assert mhist.hist([0.0, 1e-300], 4.0).tolist() == [1, 0, 0, 1]
