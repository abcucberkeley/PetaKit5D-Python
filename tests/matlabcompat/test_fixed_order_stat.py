"""MATLAB's FixedOrderStatTest on the port: fixed_order_stat (MATLAB's sum, mean, var and std of
all elements in its order at one thread, at any thread count) is petakit5d.matlabcompat's
``sum``, ``mean``, ``var`` and ``std``, which add in that order at every thread count.

Oracle cases (MATLAB runs its own functions on ``x(:)`` at one thread, ``maxNumCompThreads(1)``):

- fos.<class>.<stat>.<data>: isMatlabsAtOneThread's arrays (around MATLAB's switches: 44
  elements, lanes; 89,000, blocks of 4,096; with a last block that isn't full and a last group of
  four lanes that isn't either; and a volume) of each class, call and kind of data: values over
  a wide range of exponents, and large values with a small spread, whose single sums cancel;
- fos.zeros.<class>: signedZerosAndNonFiniteValues (a sum of -0s, a +0 among them, NaN and Inf);
- fos.other: otherArraysAndOptionsAreMatlabs (integer and logical data, 'native').

The data is made from integers times powers of two, exact in the class, so that every order of
additions gives its own result.
"""

import warnings

import numpy as np
import pytest

from petakit5d.core import dtypes
from petakit5d.core.arrays import from_matlab
from petakit5d.matlabcompat import reduce as R
from petakit5d.matlabcompat import stats as S
from petakit5d.testing import oracle
from petakit5d.testing.cases import Case, In, Value

THREADS = (1, 2, 4, 24)
# MATLAB's test's sizes: a scalar n is an n x 1 column
SIZES = (1, 43, 44, 88999, 89000, 89001, 4096 * 30, 4096 * 30 + 3, (61, 47, 89))
# FixedOrderStatTest's statCall: (MATLAB's function, its options)
STAT_CALLS = {
    "sum": ("sum",),
    "sumDouble": ("sum", "double"),
    "mean": ("mean",),
    "meanDouble": ("mean", "double"),
    "var": ("var",),
    "var0": ("var", 0),
    "var1": ("var", 1),
    "std": ("std",),
    "std1": ("std", 1),
}
CLASSES = ("single", "double")
KINDS = ("wideRange", "offset")

_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_GOLD = np.uint64(0x9E3779B97F4A7C15)


def _bits64(seed: int, n: int) -> np.ndarray:
    """splitmix64 outputs"""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * _GOLD
        z = (z ^ (z >> np.uint64(30))) * _C1
        z = (z ^ (z >> np.uint64(27))) * _C2
        return z ^ (z >> np.uint64(31))


def data(kind: str, size, cls: str, seed: int) -> np.ndarray:
    """FixedOrderStatTest.data in MATLAB's form (a column for a scalar size), exact in the class:
    'wideRange' m * 2^e (m of 24 or 53 bits below 2, both signs, e from -40 to 40), 'offset'
    1e7 plus an integer from -64 to 64"""
    shape = (size, 1) if np.isscalar(size) else tuple(size)
    n = int(np.prod(shape))
    b = _bits64(seed, n)
    if kind == "wideRange":
        bits = 24 if cls == "single" else 53
        m = (b >> np.uint64(64 - bits)).astype(np.float64)
        e = ((b >> np.uint64(3)) % np.uint64(81)).astype(np.int64) - 40
        s = np.where(b & np.uint64(1), -1.0, 1.0)
        v = np.ldexp(s * m, e - (bits - 1))
    else:
        v = 1e7 + ((b % np.uint64(129)).astype(np.int64) - 64).astype(np.float64)
    return v.astype(np.float32 if cls == "single" else np.float64).reshape(shape, order="F")


def arrays(cls: str, kind: str) -> list[np.ndarray]:
    """the arrays of isMatlabsAtOneThread (MATLAB's form), one seed per array"""
    base = (CLASSES.index(cls) * len(KINDS) + KINDS.index(kind)) * 100
    return [data(kind, sz, cls, base + i) for i, sz in enumerate(SIZES)]


def port_stat(x: np.ndarray, fun: str, *opts, num_threads=None):
    """the port's fixed_order_stat(fun, x, opts{:}) of all elements: x (z, y, x) or an image"""
    if fun in ("sum", "mean"):
        kw = {"outtype": opts[0]} if opts else {}
        return (R.sum if fun == "sum" else R.mean)(x, num_threads=num_threads, **kw)
    return (S.var if fun == "var" else S.std)(x, *opts, num_threads=num_threads)


def py_stats(xs, fun, *opts):
    return tuple(port_stat(from_matlab(x), fun, *opts) for x in xs)


def _one_thread(body: str, nout: int) -> str:
    return f"t__ = maxNumCompThreads(1); out = cell(1, {nout}); {body} maxNumCompThreads(t__);"


_STAT_CODE = _one_thread(
    "for i__ = 1 : numel(in{1}), x = in{1}{i__}; out{i__} = feval(in{2}, x(:), in{3 : end}); end;",
    len(SIZES),
)

CASES = [
    Case(
        f"fos.{cls}.{name}.{kind}",
        code=_STAT_CODE,
        args=[In("xs"), *call],
        nargout=len(SIZES),
        python=py_stats,
        inputs={"xs": Value(lambda c=cls, k=kind: arrays(c, k))},
    )
    for cls in CLASSES
    for name, call in STAT_CALLS.items()
    for kind in KINDS
]


# signedZerosAndNonFiniteValues
N_ZEROS = 250047


def zeros_inputs(cls: str) -> list[np.ndarray]:
    """-0s; -0s with a +0 at 4097; wide data with NaN at 5000, and with Inf there"""
    dt = np.float32 if cls == "single" else np.float64
    z = np.full((N_ZEROS, 1), -0.0, dt)
    p = z.copy()
    p[4096] = 0
    x = data("wideRange", N_ZEROS, cls, 7 + CLASSES.index(cls))
    xn, xi = x.copy(), x.copy()
    xn[4999] = np.nan
    xi[4999] = np.inf
    return [z, p, xn, xi]


ZEROS_CALLS = [
    (0, "sum"),
    (0, "sum", "double"),
    (0, "mean"),
    (0, "var"),
    (1, "sum"),
    (1, "std", 1),
    (2, "sum"),
    (2, "mean"),
    (2, "var"),
    (2, "std"),
    (3, "sum"),
    (3, "var"),
]


def py_zeros(xs):
    return tuple(port_stat(from_matlab(xs[i]), f, *o) for i, f, *o in ZEROS_CALLS)


def _zeros_code() -> str:
    calls = []
    for k, (i, f, *o) in enumerate(ZEROS_CALLS):
        opts = "".join(f", {o_!r}" if isinstance(o_, str) else f", {o_}" for o_ in o)
        calls.append(f"out{{{k + 1}}} = {f}(in{{1}}{{{i + 1}}}(:){opts});")
    return _one_thread(" ".join(calls), len(ZEROS_CALLS))


CASES += [
    Case(
        f"fos.zeros.{cls}",
        code=_zeros_code(),
        args=[In("xs")],
        nargout=len(ZEROS_CALLS),
        python=py_zeros,
        inputs={"xs": Value(lambda c=cls: zeros_inputs(c))},
    )
    for cls in CLASSES
]


# otherArraysAndOptionsAreMatlabs: integer (exact in double) and logical data, 'native'
def other_inputs() -> list[np.ndarray]:
    u = (_bits64(31, 61 * 41 * 100) % np.uint64(65536)).astype(np.uint16)
    b = (_bits64(32, N_ZEROS) & np.uint64(1)).astype(bool)
    x = (np.ldexp((_bits64(33, N_ZEROS) >> np.uint64(40)).astype(np.float64), -24)).astype(
        np.float32
    )
    return [u.reshape((61, 41, 100), order="F"), b.reshape((-1, 1)), x.reshape((-1, 1))]


def py_other(xs):
    u, b, x = (from_matlab(a) for a in xs)
    return R.mean(u), R.sum(u), R.sum(b), R.sum(x, outtype="native")


CASES.append(
    Case(
        "fos.other",
        code=_one_thread(
            "u = in{1}{1}; out{1} = mean(u(:)); out{2} = sum(u(:)); out{3} = sum(in{1}{2}); "
            "out{4} = sum(in{1}{3}, 'native');",
            4,
        ),
        args=[In("xs")],
        nargout=4,
        python=py_other,
        inputs={"xs": Value(other_inputs)},
    )
)


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    oracle.check(case, tmp_path)


# -- rules (no MATLAB) ---------------------------------------------------------------------------


def _bits(v) -> bytes:
    """the bits of a result, to compare -0 (and NaN payloads) too"""
    return np.asarray(v).tobytes()


@pytest.fixture
def kernel_threads(monkeypatch):
    """the thread counts asked for run as asked, more than the job's CPUs too (the port limits a
    count to the CPUs it may use, so a small job would compare one thread with itself), and the
    counts the sum kernels ran with are recorded: a list, cleared by the test"""
    from petakit5d.core import threads
    from petakit5d.kernels import ops

    monkeypatch.setattr(threads, "_AVAILABLE", max(THREADS))
    seen: list[int] = []
    for fn in ("sum_ordered", "sum_double"):
        orig = getattr(ops, fn)

        def spy(*args, _orig=orig, **kw):
            seen.append(kw.get("num_threads"))
            return _orig(*args, **kw)

        monkeypatch.setattr(ops, fn, spy)
    return seen


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", list(STAT_CALLS))
@pytest.mark.parametrize("cls", CLASSES)
def test_is_matlabs_at_one_thread_at_any_thread_count(cls, name, kind, kernel_threads):
    """isMatlabsAtOneThread: the same bits at 1, 2, 4 and 24 threads (the sum kernels run with
    that many), in MATLAB's class (MATLAB's own values at one thread: the oracle cases fos.*)"""
    fun, *opts = STAT_CALLS[name]
    for size, x in zip(SIZES, arrays(cls, kind), strict=True):
        a = from_matlab(x)
        ref = port_stat(a, fun, *opts, num_threads=1)
        want = np.float64 if (fun in ("sum", "mean") and opts) or cls == "double" else np.float32
        assert np.asarray(ref).dtype == want, (name, size)
        for t in THREADS[1:]:
            kernel_threads.clear()
            assert _bits(port_stat(a, fun, *opts, num_threads=t)) == _bits(ref), (name, size, t)
            assert kernel_threads and set(kernel_threads) == {t}, (name, size, t)


@pytest.mark.parametrize("cls", CLASSES)
def test_signed_zeros_and_non_finite_values(cls, kernel_threads):
    """signedZerosAndNonFiniteValues: a sum of -0s is -0 (also the mean), a +0 among them +0;
    NaN and Inf give NaN or Inf (above 89,000 elements), at 1 and 24 threads"""
    dt = np.float32 if cls == "single" else np.float64
    z, p, xn, xi = (from_matlab(a) for a in zeros_inputs(cls))
    for t in (1, 24):
        kernel_threads.clear()
        assert _bits(port_stat(z, "sum", num_threads=t)) == _bits(dt(-0.0))
        assert _bits(port_stat(z, "sum", "double", num_threads=t)) == _bits(np.float64(-0.0))
        assert _bits(port_stat(z, "mean", num_threads=t)) == _bits(dt(-0.0))
        assert _bits(port_stat(z, "var", num_threads=t)) == _bits(dt(0.0))
        assert _bits(port_stat(p, "sum", num_threads=t)) == _bits(dt(0.0))
        for f in ("sum", "mean", "var", "std"):
            assert np.isnan(port_stat(xn, f, num_threads=t)), f"{f} with NaN"
        assert port_stat(xi, "sum", num_threads=t) == dt(np.inf)
        assert np.isnan(port_stat(xi, "var", num_threads=t)), "var with Inf"
        assert set(kernel_threads) == {t}


@pytest.mark.parametrize("dt", [np.float32, np.float64])
def test_non_finite_values_give_no_warning(dt):
    """var and std of Inf data and of values whose squares, sum of squares or mean overflow,
    also with omitnan (NumPy's sums there), without NumPy's RuntimeWarning (MATLAB gives none)"""
    big = dt(np.finfo(dt).max / 2)
    # (squares that are finite, whose sum of 4 overflows)
    a = dt(np.sqrt(np.finfo(dt).max) * 0.75)
    x = np.array([[1, np.inf, 2], [3, 4, 5]], dt)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for f in (S.var, S.std):
            assert np.isnan(f(x))
            f(x, omitnan=True)
            assert np.isnan(f(x, 0, 1))[0] and not np.isnan(f(x, 0, 1))[1]
            assert f(np.array([big, -big, dtypes.NAN], dt), omitnan=True) == dt(np.inf)
            assert f(np.array([big, -big], dt)) == dt(np.inf)
            for omitnan in (False, True):
                f(np.array([np.inf, -np.inf], dt), omitnan=omitnan)
                assert f(np.array([a, -a, a, -a], dt), omitnan=omitnan) == dt(np.inf)
                f(np.array([big * 1.9, big * 1.9], dt), omitnan=omitnan)


@pytest.mark.parametrize("dt", [np.float32, np.float64])
def test_non_finite_values_give_no_warning_in_threads(dt, kernel_threads):
    """the same with omitnan for data that is summed in threads (more than 1,048,576 values at
    4 threads): NumPy's error state is per thread, and the pool's threads keep the caller's"""
    a = dt(np.sqrt(np.finfo(dt).max) * 0.75)
    x = np.zeros(1_100_000, dt)
    x[:2] = [np.inf, -np.inf]
    y = np.zeros(1_100_000, dt)
    y[:4] = [a, -a, a, -a]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for f in (S.var, S.std):
            f(x, omitnan=True, num_threads=4)
            assert f(y, omitnan=True, num_threads=4) == dt(np.inf)


def test_other_arrays_and_options():
    """otherArraysAndOptionsAreMatlabs, as far as the port takes them: integer data is summed
    in double (exact), logical data too, 'native' keeps single; fixed_order_stat's pass-through
    of complex data, weight vectors and other functions to MATLAB's own has no counterpart (the
    port's functions refuse them)"""
    u, b, x = (from_matlab(a) for a in other_inputs())
    assert np.asarray(R.mean(u)).dtype == np.float64
    assert R.sum(u) == float(np.sum(u, dtype=np.int64))
    assert np.asarray(R.sum(u)).dtype == np.float64
    assert R.sum(b) == float(np.count_nonzero(b))
    assert np.asarray(R.sum(x, outtype="native")).dtype == np.float32
    with pytest.raises(TypeError):
        R.sum(np.ones(5, np.complex64))
    for w in (np.ones(x.size), np.ones(x.size, np.float32), 2):
        with pytest.raises(ValueError, match="weight vectors"):
            S.var(x, w)
