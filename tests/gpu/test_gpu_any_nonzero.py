"""The all-zero check of a tile in GPU memory (``gpu.io.any_nonzero``, MATLAB's ``any(a, 'all')``).

On the elements' bits, MATLAB's semantics (R2024b, measured): Inf and subnormals count; -0 and
NaN don't (MATLAB's ``any`` ignores NaN; a complex element with a NaN part is NaN), on every
class. It was a
``cp.ReductionKernel`` to one value, which CuPy runs in a single block (0.45 s for the demo tile
on an A100, 2026-12-09); it is a kernel over a grid of blocks now. Without a GPU, the dispatch
(the first elements first, the launch grids, the strides of views) runs with NumPy arrays in
place of CuPy's and the kernels done in NumPy, and the host fallback on its own; ``-m gpu`` runs
the kernels on every class and edge, views without a copy, the out-of-memory fallbacks and a
loose time bound on a 0.9 GB array.
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_io_helpers as H  # noqa: E402

from petakit5d.gpu import io as gio  # noqa: E402

INTS = ["bool", "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64"]
FLOATS = ["float16", "float32", "float64"]
COMPLEX = ["complex64", "complex128"]


def _reference(a: np.ndarray) -> bool:
    """MATLAB's any(a, 'all'), by NumPy on the host: nonzero and not NaN (MATLAB R2024b:
    any(NaN) is 0, any(complex(NaN, 1)) is 0, subnormals and Inf are 1, -0 is 0)"""
    if a.dtype.kind in "fc":
        with np.errstate(invalid="ignore"):  # (NumPy warns on complex NaN compared)
            return bool(np.any((a != 0) & (a == a)))
    return bool(np.any(a != 0))


def _edge_cases(cls: str, shape=(4, 5, 6)) -> list[tuple[str, np.ndarray]]:
    """(name, array): empty, all zero, one element at the end, one bit at the end, the class's
    extremes; NaN, Inf, subnormals and -0 for the floating-point classes"""
    dt = np.dtype(cls)
    out = [("empty", np.zeros((0, *shape[1:]), dt)), ("zeros", np.zeros(shape, dt))]
    if dt.kind == "b":
        a = np.zeros(shape, dt)
        a[-1, -1, -1] = True
        return [*out, ("last", a)]
    a = np.zeros(shape, dt)
    a[-1, -1, -1] = 1
    out.append(("last", a))
    if dt.kind in "iu":
        info = np.iinfo(dt)
        for name, v in (("max", info.max), ("min", info.min)):
            if v != 0:
                a = np.zeros(shape, dt)
                a[-1, -1, -1] = v
                out.append((name, a))
        # (the top bit alone: int's minimum, uint's half)
        b = np.zeros(shape, dt)
        b.view(f"u{dt.itemsize}")[-1, -1, -1] = 1 << (8 * dt.itemsize - 1)
        out.append(("top bit", b))
        return out
    real = np.dtype(f"f{dt.itemsize // 2}") if dt.kind == "c" else dt
    info = np.finfo(real)
    values = {
        "nan": np.nan,
        "inf": np.inf,
        "-inf": -np.inf,
        "-0": -0.0,
        "subnormal": info.smallest_subnormal,
        "-subnormal": -info.smallest_subnormal,
        "tiny": info.tiny,
        "max": info.max,
    }
    for name, v in values.items():
        a = np.zeros(shape, dt)
        a[-1, -1, -1] = v
        out.append((name, a))
        if dt.kind == "c":
            b = np.zeros(shape, dt)
            b[-1, -1, -1] = complex(0.0, v) if not np.isnan(v) else complex(0.0, np.nan)
            out.append((name + "j", b))
    a = np.full(shape, -0.0, dt)
    out.append(("all -0", a))
    # NaN beside data and NaN payloads: only the data count (MATLAB ignores NaN)
    a = np.zeros(shape, dt)
    a[0, 0, 0], a[-1, -1, -1] = np.nan, 1
    out.append(("nan and one", a))
    a = np.zeros(shape, dt)
    a.reshape(-1)[::7] = np.nan
    out.append(("many nan", a))
    ut = f"u{real.itemsize}"
    a = np.zeros(shape, dt)
    parts = a.view(real) if dt.kind == "c" else a
    bits = parts.view(ut)
    top = 1 << (8 * real.itemsize - 1)
    inf_bits = int(np.array(np.inf, real).view(ut))
    bits.reshape(-1)[-1] = inf_bits | 1  # (a NaN with the smallest payload)
    bits.reshape(-1)[0] = top | inf_bits | (inf_bits >> 1 & ~inf_bits)  # (-NaN, quiet)
    out.append(("nan payloads", a))
    if dt.kind == "c":
        for name, v in (("nan+1j", complex(np.nan, 1)), ("1+nanj", complex(1, np.nan))):
            b = np.zeros(shape, dt)
            b[-1, -1, -1] = v
            out.append((name, b))
    return out


# ---------------------------------------------------------------------------------------------
# without a GPU: the dispatch with NumPy in place of CuPy
# ---------------------------------------------------------------------------------------------


class _Launches:
    """the stand-in module's kernels, done in NumPy; each launch recorded"""

    def __init__(self):
        self.calls: list[tuple[str, int, int, int]] = []

    def __getitem__(self, name: str):
        kind = name.split("<")[0]

        pairs = 2 if name.endswith(", 2>") else 1

        def run(grid, block, args):
            if kind == "pk5d_any_bits":
                x, n, m, lim, flag = args
                flat = np.asarray(x).reshape(-1, order="A")  # (memory order of C or F arrays)
                bits = flat.view(m.dtype)[: pairs * int(n)]
                self.calls.append((kind, int(grid), int(block), int(n)))
            else:
                x, n1, n2, n, s0, s1, s2, m, lim, flag = args
                k = x.dtype.itemsize
                shape = (int(n) // (int(n1) * int(n2)) if int(n) else 0, int(n1), int(n2))
                view = np.lib.stride_tricks.as_strided(
                    x, shape=shape, strides=(int(s0) * k, int(s1) * k, int(s2) * k)
                )
                bits = np.ascontiguousarray(view).view(m.dtype)
                self.calls.append((kind, int(grid), int(block), int(n)))
            v = (bits & m).reshape(-1, pairs)
            if np.any((v != 0).any(axis=1) & (v <= lim).all(axis=1)):
                flag[0] = 1

        return run


@pytest.fixture
def host_kernels(monkeypatch):
    launches = _Launches()
    fake = types.SimpleNamespace(
        zeros=lambda n, dtype: np.zeros(n, dtype),
        int32=np.int32,
        ascontiguousarray=np.ascontiguousarray,
    )
    monkeypatch.setattr(gio, "cupy", lambda: fake)
    monkeypatch.setattr(gio, "_any_module", lambda: launches)
    return launches


def test_launch_grid_has_many_blocks_for_a_large_array():
    """a tile's check runs over a grid of blocks (CuPy's reduction to one value used one)"""
    assert gio._any_grid(0) == 1
    assert gio._any_grid(1) == 1
    assert gio._any_grid(gio._ANY_THREADS) == 1
    assert gio._any_grid(gio._ANY_THREADS + 1) == 2
    n = 500 * 1800 * 512  # (the demo tile)
    assert gio._any_grid(n) == gio._ANY_MAX_BLOCKS
    assert gio._ANY_MAX_BLOCKS * gio._ANY_THREADS >= 1 << 20


@pytest.mark.parametrize("cls", INTS + FLOATS + COMPLEX)
def test_mask_keeps_every_bit_but_the_sign_of_a_float(cls):
    """the mask and the limit of a part (a complex element's real or imaginary part): every bit
    but a float's sign; a float counts up to Inf's bits (above them: NaN, ignored)"""
    dt = np.dtype(cls)
    part = np.dtype(f"f{dt.itemsize // 2}") if dt.kind == "c" else dt
    n = 8 * part.itemsize
    want = (1 << n) - 1 if part.kind != "f" else (1 << (n - 1)) - 1
    assert gio._any_mask(dt) == want
    if part.kind == "f":
        inf = int(np.array(np.inf, part).view(f"u{part.itemsize}"))
        assert gio._any_lim(dt) == inf
        nan = int(np.array(np.nan, part).view(f"u{part.itemsize}")) & want
        assert nan > inf
    else:
        assert gio._any_lim(dt) == want


@pytest.mark.parametrize("cls", INTS + FLOATS + COMPLEX)
def test_dispatch_semantics_on_every_class(host_kernels, cls):
    for name, a in _edge_cases(cls):
        if a.size:  # (an empty array never reaches the kernels)
            assert gio._any_bits(a) == _reference(a), (cls, name)


def test_dispatch_checks_the_first_elements_first(host_kernels):
    a = np.zeros((4, 200, 300), np.uint16)  # (240000 elements: more than the head)
    a[0, 0, 5] = 3
    assert gio._any_bits(a)
    assert [c[0] for c in host_kernels.calls] == ["pk5d_any_bits"]
    assert host_kernels.calls[0][3] == gio._ANY_HEAD
    host_kernels.calls.clear()
    a[0, 0, 5] = 0
    a[-1, -1, -1] = 1
    assert gio._any_bits(a)
    assert [c[3] for c in host_kernels.calls] == [gio._ANY_HEAD, a.size]
    assert host_kernels.calls[1][1] > 1  # (a grid of blocks)
    host_kernels.calls.clear()
    small = np.zeros((2, 3, 4), np.float32)
    assert not gio._any_bits(small)
    assert [c[3] for c in host_kernels.calls] == [small.size]  # (one launch below the head)


@pytest.mark.parametrize("cls", ["uint16", "float32", "float64", "int8", "complex64"])
def test_dispatch_of_views_walks_their_strides(host_kernels, cls):
    """C and F order as one run of elements; other views by their strides, never copied"""
    base = np.zeros((6, 10, 12), cls)
    views = {
        "F order": base.T,
        "transposed": base.transpose(2, 0, 1),
        "every other plane": base[::2],
        "reversed": base[::-1, :, ::-1],
        "a box": base[1:5, 2:9, 3:11],
        "4 axes": base.reshape(2, 3, 10, 12)[:, :, ::3],
        "5 axes": base.reshape(2, 3, 2, 5, 12)[..., 1:],
        "one row": base[2, 3, ::5],
    }
    for name, v in views.items():
        host_kernels.calls.clear()
        assert not gio._any_bits(v), name
        # (the view's last element set through the view: the base changes)
        idx = tuple(s - 1 for s in v.shape)
        v[idx] = 1
        assert gio._any_bits(v), name
        v[idx] = 0
        if not (v.flags.c_contiguous or v.flags.f_contiguous):
            assert all(c[0] == "pk5d_any_bits3" for c in host_kernels.calls), name
        # (an element outside the view doesn't count)
        outside = np.ones_like(base)
        outside_view = {
            "every other plane": outside[::2],
            "a box": outside[1:5, 2:9, 3:11],
        }.get(name)
        if outside_view is not None:
            outside_view[...] = 0
            assert not gio._any_bits(outside_view), name


@pytest.mark.parametrize("cls", INTS + FLOATS + COMPLEX)
def test_host_fallback_semantics(cls):
    """the check by pieces on the host (out of GPU memory twice) gives the same answers"""

    class Dev:
        def __init__(self, a):
            self.a = a
            self.ndim, self.shape, self.size, self.dtype = a.ndim, a.shape, a.size, a.dtype

        def __getitem__(self, k):
            return Dev(self.a[k])

        def get(self):
            return np.array(self.a)

    for name, a in _edge_cases(cls):
        assert gio._any_host(Dev(a)) == _reference(a), (cls, name)
        assert gio._any_host(Dev(a[::-1, :, ::2])) == _reference(a[::-1, :, ::2]), (cls, name)


def test_views3_cover_every_element():
    a = np.arange(2 * 3 * 4 * 5 * 6).reshape(2, 3, 4, 5, 6)
    parts = list(gio._any_views3(a[:, ::2]))
    assert all(p.ndim == 3 for p in parts)
    assert sorted(np.concatenate([p.reshape(-1) for p in parts])) == sorted(a[:, ::2].reshape(-1))


# ---------------------------------------------------------------------------------------------
# on a GPU
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def gpu(monkeypatch):
    H.fresh_state(monkeypatch)
    return H.gpu_setup(monkeypatch, lambda: (True, ""))


@pytest.mark.gpu
@pytest.mark.parametrize("cls", INTS + FLOATS + COMPLEX)
@pytest.mark.parametrize("shape", [(4, 5, 6), (3, 170, 150)], ids=["small", "past the head"])
def test_any_nonzero_semantics_on_every_class(gpu, cls, shape):
    cp = gpu
    for name, a in _edge_cases(cls, shape):
        assert gio.any_nonzero(cp.asarray(a)) == _reference(a), (cls, name)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", ["uint16", "float32", "float64", "int16", "complex64"])
def test_any_nonzero_of_views_makes_no_copy(gpu, cls):
    """C and F order, transposes, steps, reversed axes and boxes of 3 to 5 axes: the right
    answer, and nothing of the view's size allocated"""
    cp = gpu
    from petakit5d.gpu import memory

    base = cp.zeros((32, 256, 256), dtype=cls)
    views = {
        "F order": base.T,  # (an F-contiguous view; cp.asfortranarray needs cuBLAS)
        "transposed": base.transpose(2, 0, 1),
        "every other plane": base[::2],
        "reversed": base[::-1, :, ::-1],
        "a box": base[1:30, 2:250, 3:251],
        "4 axes": base.reshape(4, 8, 256, 256)[:, ::3],
        "5 axes": base.reshape(2, 16, 16, 16, 256)[..., 1:],
    }
    for name, v in views.items():
        with memory.track_peak() as p:
            assert not gio.any_nonzero(v), name
        assert p.peak_above_start < (1 << 20), (name, p.peak_above_start)
        idx = tuple(s - 1 for s in v.shape)
        v[idx] = 1
        with memory.track_peak() as p:
            assert gio.any_nonzero(v), name
        assert p.peak_above_start < (1 << 20), (name, p.peak_above_start)
        v[idx] = 0
    # (an element of the base outside the view doesn't count)
    base[1, 0, 0] = 7
    assert not gio.any_nonzero(base[::2])
    assert not gio.any_nonzero(base[2:, :, :])
    assert gio.any_nonzero(base[1:2])


@pytest.mark.gpu
def test_any_nonzero_of_a_large_tile_is_fast(gpu):
    """a loose bound, not a benchmark: a 0.9 GB uint16 tile that is zero but its last element is
    checked in under 50 ms (the reduction to one value took 446 ms on an A100); the first
    elements answer at once"""
    cp = gpu
    try:
        a = cp.zeros((500, 1800, 512), dtype=cp.uint16)
    except cp.cuda.memory.OutOfMemoryError:
        pytest.skip("no room for a 0.9 GB array on this GPU")
    try:
        assert not gio.any_nonzero(a)  # (the first call loads the kernels)
        a[-1, -1, -1] = 1
        cp.cuda.Device().synchronize()
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            assert gio.any_nonzero(a)  # (the flag's read waits for the kernel)
            times.append(time.perf_counter() - t0)
        assert min(times) < 0.05, times
        a[-1, -1, -1] = 0
        a[0, 0, 3] = 1
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        assert gio.any_nonzero(a)
        assert time.perf_counter() - t0 < 0.05
    finally:
        del a
        cp.get_default_memory_pool().free_all_blocks()
