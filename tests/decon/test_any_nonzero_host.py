"""The decon's all-zero check of data in host memory (``decon.rl_file._any_nonzero``, MATLAB's
``any(a, 'all')`` before ``XR_RLdeconFrame3D`` deconvolves): Inf and subnormals count; -0 and NaN
don't (MATLAB R2024b's ``any`` ignores NaN; a complex element with a NaN part is NaN), on every
class, for C- and F-ordered arrays and views. It runs by pieces in memory order
(the first 65536 elements, then growing pieces) and returns at the first nonzero one, with no
full-size temporary (it was ``np.any(a != 0)`` over the whole array once the first 65536 elements
were zero: 0.31 s for a 1.96 GB batch on the host, 2026-12-17).
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from petakit5d.decon import rl_file as F

INTS = ["bool", "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64"]
FLOATS = ["float16", "float32", "float64"]
COMPLEX = ["complex64", "complex128"]


def _reference(a: np.ndarray) -> bool:
    """any(a, 'all'), element by element in Python (MATLAB R2024b's, measured: subnormals and
    Inf count; -0 and NaN don't; complex(NaN, 1) and complex(1, NaN) don't)"""
    for v in np.asarray(a).reshape(-1).tolist():
        if isinstance(v, complex):
            if (v.real != 0 or v.imag != 0) and v.real == v.real and v.imag == v.imag:
                return True
        elif v != 0 and v == v:
            return True
    return False


def _cases(cls: str, shape=(4, 5, 6)) -> list[tuple[str, np.ndarray]]:
    dt = np.dtype(cls)
    out = [("empty", np.zeros((0, *shape[1:]), dt)), ("zeros", np.zeros(shape, dt))]
    one = True if dt.kind == "b" else 1
    for name, idx in (("first", (0, 0, 0)), ("last", (-1, -1, -1)), ("middle", (2, 3, 1))):
        a = np.zeros(shape, dt)
        a[idx] = one
        out.append((name, a))
    if dt.kind in "iu":
        info = np.iinfo(dt)
        for name, v in (("max", info.max), ("min", info.min)):
            if v != 0:
                a = np.zeros(shape, dt)
                a[-1, -1, -1] = v
                out.append((name, a))
    if dt.kind in "fc":
        ft = np.dtype(dt.char.lower() if dt.kind == "f" else {"F": "f", "D": "d"}[dt.char])
        tiny = np.finfo(ft).smallest_subnormal
        for name, v in (
            ("nan", np.nan),
            ("-nan", -np.float64(np.nan)),
            ("inf", np.inf),
            ("-inf", -np.inf),
            ("subnormal", tiny),
            ("-subnormal", -tiny),
            ("-0", -0.0),
        ):
            a = np.zeros(shape, dt)
            a[-1, -1, -1] = v
            out.append((name, a))
            if dt.kind == "c":
                b = np.zeros(shape, dt)
                b[-1, -1, -1] = complex(0.0, float(v)) if name != "-0" else complex(-0.0, -0.0)
                out.append((name + " imag", b))
        a = np.zeros(shape, dt)
        a[0, 0, 0], a[-1, -1, -1] = np.nan, 1
        out.append(("nan and one", a))
        a = np.zeros(shape, dt)
        a.reshape(-1)[::3] = np.nan
        out.append(("zeros and nan", a))
        if dt.kind == "c":
            for name, v in (("nan+1j", complex(np.nan, 1)), ("1+nanj", complex(1, np.nan))):
                b = np.zeros(shape, dt)
                b[-1, -1, -1] = v
                out.append((name, b))
    return out


def _layouts(a: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """the array as it is, F-ordered, transposed, a strided view, a box, a reversed view"""
    return [
        ("c", a),
        ("f", np.asfortranarray(a)),
        ("transposed", a.transpose(2, 0, 1)),
        ("strided", np.repeat(a, 2, axis=2)[:, :, ::2]),
        ("reversed", a[::-1, :, ::-1]),
    ]


@pytest.mark.parametrize("cls", INTS + FLOATS + COMPLEX)
def test_semantics_on_every_class_and_layout(cls):
    for name, a in _cases(cls):
        for lay, v in _layouts(a):
            assert F._any_nonzero(v) == _reference(v), (cls, name, lay)


def test_zero_dimensional_and_one_dimensional():
    assert F._any_nonzero(np.full((), np.nan, np.float32)) is False  # (MATLAB ignores NaN)
    assert F._any_nonzero(np.full((), np.inf, np.float32)) is True
    assert F._any_nonzero(np.full((), -0.0)) is False
    a = np.zeros(300_000, np.uint16)
    assert F._any_nonzero(a[::3]) is False
    a[-3] = 1
    assert F._any_nonzero(a[::3]) is True and F._any_nonzero(a[1::3]) is False


@pytest.mark.parametrize(
    "pos",
    [
        0,
        F._ANY_HEAD - 1,
        F._ANY_HEAD,
        3 * F._ANY_HEAD - 1,
        3 * F._ANY_HEAD,
        F._ANY_STEP - 1,
        F._ANY_STEP,
        5 * F._ANY_STEP + 17,
        -1,
    ],
)
@pytest.mark.parametrize("order", ["C", "F"])
def test_every_piece_is_checked(pos, order):
    """one nonzero element at the pieces' edges (the head, the doubling pieces, the largest
    pieces) and at the last element; the array's size not a multiple of any piece"""
    n = 6 * F._ANY_STEP + 12345
    a = np.zeros((3, 5, n // 15 + 1), np.float32, order=order)
    flat = a.ravel(order="K")
    assert F._any_nonzero(a) is False
    flat[pos] = np.float32(1e-45)  # (a subnormal)
    assert F._any_nonzero(a) is True, pos
    flat[pos] = -0.0
    assert F._any_nonzero(a) is False, pos
    flat[pos] = np.nan  # (MATLAB's any ignores NaN)
    assert F._any_nonzero(a) is False, pos


class _Counted(np.ndarray):
    calls = 0

    def any(self, *a, **kw):
        type(self).calls += 1
        return np.asarray(self).any(*a, **kw)


def test_returns_at_the_first_nonzero_piece():
    """pieces of 65536, 131072, 262144 ... elements: data in the third piece takes 3 calls (the
    check before 2026-12-17 made 2 whatever the data: the head, then the whole array)"""
    a = np.zeros((40, 512, 512), np.uint16).view(_Counted)
    a.ravel()[3 * F._ANY_HEAD + 5] = 3
    _Counted.calls = 0
    assert F._any_nonzero(a) is True and _Counted.calls == 3
    a.ravel()[:] = 0
    a.ravel()[F._ANY_HEAD + 5] = 3
    _Counted.calls = 0
    assert F._any_nonzero(a) is True and _Counted.calls == 2
    a.ravel()[:] = 0
    a.ravel()[7] = 3
    _Counted.calls = 0
    assert F._any_nonzero(a) is True and _Counted.calls == 1


@pytest.mark.parametrize("order", ["C", "F"])
def test_no_full_size_temporary(order):
    """an all-zero 64 MiB array (the worst case: every piece read) allocates less than a piece's
    bool temporary or so, never the array's size (nor a copy of an F-ordered one)"""
    a = np.zeros((128, 512, 512), np.uint16, order=order)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        assert F._any_nonzero(a) is False
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * F._ANY_STEP, peak


@pytest.mark.parametrize("z", [0, 7, 8, 15, 16, 39])
def test_views_are_checked_by_slabs(z):
    """a view of 40 planes of 131072 elements: slabs of 8 planes; one nonzero element in the
    first, last and edge planes of the slabs, at a plane's last element; no copy of the view"""
    big = np.zeros((40, 512, 1024), np.float32)
    v = big[:, :, ::2]
    assert not (v.flags.c_contiguous or v.flags.f_contiguous)
    assert F._any_nonzero(v) is False
    big[z, -1, -2] = np.nan
    assert F._any_nonzero(v) is False  # (MATLAB's any ignores NaN)
    big[z, -1, -2] = np.float32(-1e-45)
    big[z, -1, -1] = 1  # (outside the view)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        assert F._any_nonzero(v) is True
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * F._ANY_STEP, peak
    big[z, -1, -2] = 0
    assert F._any_nonzero(v) is False
