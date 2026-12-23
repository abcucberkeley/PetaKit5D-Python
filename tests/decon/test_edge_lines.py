"""The decon's line fill (``edge_fill='lines'``, ``petakit5d.decon.edges``; parity row DC5): the
kernel against its rules written out voxel by voxel, the pads, the PSF's slope, the guard against
real zeros, that it brings the known truth back at cuts, gaps and the volume's ends, batches, and
where each decon function passes it. On a GPU: ``tests/gpu/test_gpu_edge_lines.py``.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_io_helpers as H  # noqa: E402
import test_edge_fill as C  # noqa: E402

from petakit5d.decon import edges as E  # noqa: E402
from petakit5d.decon import large as L  # noqa: E402
from petakit5d.decon import padding as FP  # noqa: E402
from petakit5d.decon import rl  # noqa: E402
from petakit5d.kernels import decon as K  # noqa: E402
from petakit5d.testing.synth import CounterRNG  # noqa: E402

BG = C.BG
SLOPES = (0.0, 0.58, 0.882, 2.33, 4.45, -0.54, -2.1)


# ---------------------------------------------------------------------------------------------
# the kernel by its rules
# ---------------------------------------------------------------------------------------------


def plain(data, pads, reach, slope, bg, real, y_end=False):
    """(the padded and filled array, the voxels filled inside the data), voxel by voxel"""
    a = np.pad(data, pads)
    bg = bg or 1e-30  # (without a background a value of 0 must stay a value for the lines after it)
    n, lo = a.shape, [p[0] for p in pads]
    is_data = np.pad(np.ones(data.shape, bool) if real else data != 0, pads)
    inside = np.pad(np.ones(data.shape, bool), pads)
    ring = [sum(p) > 0 for p in pads]
    ring[1] &= not y_end
    count = 0

    def moved(k):
        return int(np.floor(slope * k + 0.5))

    for ax in range(3):
        if ax == 0 and n[0] == 1:
            continue
        have, before = (a != 0) | is_data, a.copy()

        def at(p, s, ax=ax):
            """the voxel s steps along the line from p, or None"""
            q, k = list(p), p[ax] + s
            if not ring[ax] and not 0 <= k < n[ax]:
                return None
            q[ax] = k % n[ax]
            if ax == 0:
                q[2] = p[2] - moved(p[0]) + moved(k)
                if not 0 <= q[2] < n[2]:
                    return None
            return tuple(q)

        def value(q, before=before):
            if not is_data[q]:
                return max(float(before[q]) - bg, 0.0)
            z, y, x = (int(c) - o for c, o in zip(q, lo, strict=True))
            box = data[z, max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
            v = box.ravel() if real else box[box != 0]
            t = 0.0
            for u in v:
                d = float(u) - bg
                t += d if d > 0 else 0.0
            return t / v.size

        def side(p, sign, ax=ax, have=have, at=at, value=value):
            """(distance, mean) of the nearest run of voxels with a value, or None"""
            for s in range(1, reach[ax] + 1):
                q = at(p, sign * s)
                if q is not None and have[q]:
                    t = m = 0
                    while m < 3 and q is not None and have[q]:
                        t, m = t + value(q), m + 1
                        q = at(p, sign * (s + m))
                    return s, t / m
            return None

        for p in zip(*np.nonzero(~have), strict=True):
            u, w = side(p, -1), side(p, 1)
            if u and w:
                v = (u[1] * w[0] + w[1] * u[0]) / (u[0] + w[0])
            elif u or w:
                v = (u or w)[1]
            else:
                continue
            a[p] = np.floor(bg + 0.5 + v) if a.dtype == np.uint16 else bg + v
            count += bool(inside[p])
    return a, count


def small(k, dtype=np.uint16):
    """random data with boxes, columns and single voxels cut out (runs of 1 and 2, empty lines),
    and the call's other arguments"""
    rng = CounterRNG(k, "edge_lines")
    n = tuple(int(v) for v in rng.integers(4, 13, 3))
    a = rng.integers(1, 1000, n).astype(dtype)
    if dtype != np.uint16:
        a = (a + 0.37).astype(dtype)
    cut = np.zeros(n, bool)
    for _ in range(int(rng.integers(1, 6, 1)[0])):
        lo = [int(rng.integers(0, v - 1, 1)[0]) for v in n]
        size = [int(rng.integers(1, v, 1)[0]) for v in n]
        cut[tuple(slice(i, i + j) for i, j in zip(lo, size, strict=True))] = True
    if k % 3 == 0:
        cut |= rng.uniform(n) < 0.4
    if k % 5 == 0:
        cut[:, int(rng.integers(0, n[1] - 1, 1)[0])] = True
    a[cut] = 0
    pads = rng.integers(0, 6, 6).reshape(3, 2) * rng.integers(0, 1, (3, 1))
    return a, {
        "pads": tuple((int(i), int(j)) for i, j in pads),
        "reach": tuple(int(v) for v in rng.integers(1, 12, 3)),
        "slope": SLOPES[int(rng.integers(0, len(SLOPES) - 1, 1)[0])],
        "bg": (1, 100)[k % 2] if dtype == np.uint16 else (1.25, 100.0, 0.0)[k % 3],
        "real": k % 4 == 3,
        "y_end": k % 7 < 3,
    }


def compiled(a, q, threads=1):
    lines = E.Lines(q["reach"], (True, q["y_end"], True), q["slope"])
    return E.pad_lines(a, q["pads"], lines, q["bg"], q["real"], threads)


@pytest.mark.parametrize("dtype, n", [(np.uint16, 200), (np.float32, 60), (np.float64, 60)])
def test_the_kernel_by_its_rules(dtype, n):
    filled = 0
    for k in range(n):
        a, q = small(k, dtype)
        keep = a.copy()
        want, count = plain(a, **q)
        got, any_filled = compiled(a, q)
        assert got.dtype == a.dtype and got.shape == want.shape
        assert got.tobytes() == want.tobytes(), (k, q, int((got != want).sum()))
        assert any_filled == (count > 0) and compiled(a, q, 8)[0].tobytes() == got.tobytes()
        assert a.tobytes() == keep.tobytes()
        box = tuple(slice(lo, lo + s) for (lo, _), s in zip(q["pads"], a.shape, strict=True))
        mask = np.ones(a.shape, bool) if q["real"] else a != 0
        np.testing.assert_array_equal(got[box][mask], a[mask])
        filled += int((got != 0).sum() - (a != 0).sum())
    assert filled > 100 * n


def test_images_and_volumes_of_one_plane():
    a, q = small(4)
    v = a[:1].copy()
    v[0, 2:4, 2:4] = 7
    pads = ((0, 0), (2, 3), (1, 0))
    lines = E.Lines((5, 5, 5), (True, False, True), 2.0)
    want, _ = plain(v, pads, (5, 5, 5), 2.0, 1, False)
    np.testing.assert_array_equal(E.pad_lines(v, pads, lines, 1, False)[0], want)
    got = E.pad_lines(v[0], pads[1:], lines, 1, False)[0]
    assert got.ndim == 2
    np.testing.assert_array_equal(got, want[0])


def test_nan_is_a_value_without_light():
    a = np.full((3, 5, 9), 5.0, np.float32)
    a[:, :, 4:] = 0
    a[1, 2, 3] = np.nan
    f, _ = E.pad_lines(a, ((0, 0),) * 3, E.Lines((9, 9, 9)), 1.0, False, 1)
    assert np.isfinite(f[a == 0]).all() and np.isnan(f[1, 2, 3]) and (f[a == 0] < 5).any()


# ---------------------------------------------------------------------------------------------
# the slope, the reach and the pads
# ---------------------------------------------------------------------------------------------


def slanted(slope, shape=(15, 11, 61), tail=0.0):
    """a PSF moved in x by ``slope`` voxels a plane, sharp at the centre; ``tail``: faint light of
    this share of the peak that is not moved"""
    z, y, x = np.ogrid[tuple(slice(-(n // 2), n - n // 2) for n in shape)]
    p = np.exp(-(z**2) / 12 - y**2 / 4 - (x - slope * z) ** 2 / 4) + tail
    return (p / p.sum()).astype(np.float32)


def test_the_psfs_slope():
    for s in (0.0, 0.58, 2.33, -2.33):
        assert E.psf_slope(slanted(s)) == pytest.approx(s, abs=0.02)
        # (light below 2 % of the peak, far from the centre, does not count)
        assert E.psf_slope(slanted(s, tail=0.015)) == pytest.approx(s, abs=0.05)
    assert abs(E.psf_slope(C._psf())) < 1e-6
    for p in (np.ones((5, 7)), np.ones((1, 5, 7)), np.zeros((3, 5, 7))):
        assert E.psf_slope(p) == 0


def test_the_reach_is_the_large_file_decons_border_per_axis():
    p = slanted(2.33)
    r = E.reach_of("lines", None, p, 4)
    assert r.reach == L.border_size(p.shape, 4) and r.ends == (True,) * 3
    assert r.slope == pytest.approx(2.33, abs=0.02)
    assert E.reach_of("Lines", 9, p).reach == (9, 9, 9)
    r = E.reach_of("lines", [4, 5, 6], p, 0, [True, False, True])
    assert r.reach == (4, 5, 6) and r.ends == (True, False, True)
    assert E.reach_of("lines", r, p) is r
    assert E.reach_of("mean", [4, 5, 6], p) == 6  # ('mean' is for x)
    assert (
        E.border_reach("lines", (4, 5, 6)) == [4, 5, 6] and E.border_reach("mean", (4, 5, 6)) == 6
    )
    for bad in (0, -1, 2.5, [1, 2], [1, 2, 0]):
        with pytest.raises(E.EdgeFillError):
            E.reach_of("lines", bad, p)
    with pytest.raises(E.EdgeFillError):
        E.reach_of("lines", 5, p, 0, [True, False])


def test_the_pads():
    r = E.Lines((34, 30, 119))
    n = (767, 1054, 1441)
    want = [FP.smooth_size(k) for k in (767 + 9, 1054 + 30, 1441 + 60)]
    pads = E.line_pads(n, None, r)
    assert [a + lo + hi for a, (lo, hi) in zip(n, pads, strict=True)] == want
    assert all(hi - lo in (0, 1) for lo, hi in pads)
    # no end of the volume: fft_padding's
    r = E.Lines((34, 30, 119), (False, True, False))
    assert E.line_pads(n, ((0, 1), (0, 9), (0, 28)), r) == ((0, 1), pads[1], (14, 14))
    assert E.line_pads(n, None, r) == ((0, 0), pads[1], (0, 0))
    # an image, and one plane
    r = E.Lines((34, 30, 119))
    assert E.line_pads(n[1:], None, r) == pads[1:]
    assert E.line_pads((1, *n[1:]), None, r) == ((0, 0), *pads[1:])


def test_the_pad_along_z_is_a_quarter_of_the_reach():
    """(where the next 7-smooth sizes tell a quarter from a half: 90 or 98 planes)"""
    pads = E.line_pads((80, 512, 1800), None, E.Lines((34, 30, 119)))
    assert FP.padded_shape((80, 512, 1800), pads) == (90, 560, 1875)


def test_the_ends_of_a_batch():
    im = (100, 200, 300)
    assert E.batch_ends((0, 10, 20, 50, 200, 90), im) == [True, True, False]
    assert E.batch_ends((10, 0, 20, 100, 20, 300), im) == [True, True, True]


# ---------------------------------------------------------------------------------------------
# the guard
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("share", [0.04, 0.21, 0.73])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_real_zeros_are_never_filled(share, dtype):
    a = np.maximum(C.scene((20, 34, 60)), BG + 1).astype(dtype)
    a[CounterRNG(7, "zeros").uniform(a.shape) < share] = 0
    pads = E.line_pads(a.shape, None, E.Lines((9, 9, 9)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got, filled = E.padded_and_filled(a, pads, E.Lines((9, 9, 9)), BG)
    assert not filled and len(w) == 1
    assert w[0].message.identifier == "petakit5d:decon:edgeFillRealZeros"
    assert "not filled" in str(w[0].message)
    box = tuple(slice(lo, lo + n) for (lo, _), n in zip(pads, a.shape, strict=True))
    np.testing.assert_array_equal(got[box], a)
    outside = np.ones(got.shape, bool)
    outside[box] = False
    assert (got[outside] >= BG).all()  # (the pads are)


def test_the_guard_decides_for_a_file(capsys):
    a = C.rows_data()
    for zeros in (np.zeros(a.shape, bool), CounterRNG(3, "z").uniform(a.shape) < 0.0005):
        got = E.file_zeros(np.where(zeros, 0, a).astype(np.uint16), mode="lines")
        assert got.zeros == "empty" and got.edge > 0
    # also without a single one: the volume's ends are padded, and a gap elsewhere is filled
    assert E.file_zeros(np.maximum(a, 1), mode="lines")[:3] == ("empty", 0.0, 0)
    assert "edge_fill 'lines'" in capsys.readouterr().out
    with pytest.warns(UserWarning, match="only the volume's ends"):
        many = np.where(CounterRNG(3, "z").uniform(a.shape) < 0.01, 0, a).astype(np.uint16)
        assert E.file_zeros(many, mode="lines").zeros == "real"


def _with_defects(kind, shape=(20, 34, 300)):
    """data with a gap along y, and a camera's defects: 0 in every plane"""
    a = np.maximum(C.scene(shape), BG + 1)
    a[:, 12:16] = 0
    u = CounterRNG(5, "defects").uniform(shape[1:])
    if kind == "a column":
        a[:, :, 140] = 0
    elif kind == "pixels":
        a[:, u < 0.004] = 0
    elif kind == "too many pixels":
        a[:, u < 0.03] = 0
    elif kind == "a column in all planes but one":
        a[1:, :, 140] = 0
    elif kind == "scattered beside a column":
        a[:, :, 140] = 0
        a[CounterRNG(6, "defects").uniform(shape) < 0.004] = 0
    return a


def _slow_defects(a):
    """``_defect_zeros`` by its rule"""
    n = 0
    dead = (a == 0).all(axis=0)
    for plane in a:
        for y, row in enumerate(plane):
            at = np.flatnonzero(row)
            for i, j in zip(at[:-1], at[1:], strict=True):
                n += int(dead[y, i + 1 : j].sum()) if j - i - 1 < E.GAP else 0
    return n


@pytest.mark.parametrize(
    "kind, fill",
    [
        ("a column", True),
        ("pixels", True),
        ("too many pixels", False),
        ("a column in all planes but one", False),
        ("scattered beside a column", False),
    ],
)
def test_a_cameras_defects_are_no_real_zeros(kind, fill):
    a = _with_defects(kind)
    count, short = E._scan_host(a, 2)[2:4]
    assert short / (count + short) > E.MAX_SCATTERED  # (the guard alone would trip)
    assert E._defect_zeros(a, 1) == E._defect_zeros(a, 3) == _slow_defects(a)
    lines = E.Lines((9, 9, 9))
    pads = E.line_pads(a.shape, None, lines)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, filled = E.padded_and_filled(a, pads, lines, BG)
        assert E.file_zeros(a, mode="lines").zeros == ("empty" if fill else "real")
    assert filled is fill and len(w) == (0 if fill else 2)
    assert E._scan_host(a, 2)[2:4] == (count, short)  # (the guard of 'mean' counts as before)


def test_the_log_says_what_was_taken_for_defects(capsys):
    a = _with_defects("a column")
    lines = E.Lines((9, 9, 9))
    for run in (
        lambda: E.file_zeros(a, mode="lines"),
        lambda: E.padded_and_filled(a, E.line_pads(a.shape, None, lines), lines, BG),
    ):
        run()
        assert f"{E._defect_zeros(a)} are at a (y, x) that is 0" in capsys.readouterr().out


@pytest.mark.parametrize("nx", [3, 9, 17, 18, 40])
def test_rows_without_data_have_no_defects(nx):
    """also where the whole row is shorter than a gap"""
    a = np.full((20, 12, nx), 7, np.uint16)
    a[:, 4:6] = 0
    assert E._defect_zeros(a) == _slow_defects(a) == 0
    a[:, :, nx // 2] = 0
    assert E._defect_zeros(a) == _slow_defects(a) == 200


@pytest.mark.parametrize("width, defects", [(E.GAP - 1, True), (E.GAP, False)])
def test_a_gap_in_every_plane_is_no_defect(width, defects):
    a = np.full((20, 12, 60), 7, np.uint16)
    a[:, :, 20 : 20 + width] = 0
    assert E._defect_zeros(a) == _slow_defects(a) == (20 * 12 * width if defects else 0)


@pytest.mark.parametrize("zeros", ["real", "empty"])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_a_zero_in_the_pads_stays(dtype, zeros):
    """without a background a pad's value can be 0: the lines after it must not fill it from the
    light beside it. The same data one count higher, with a background of 1, are filled alike"""
    z, y, x = np.ogrid[:20, :50, :60]
    a = np.where((z - 4) ** 2 / 30 + (y - 20) ** 2 / 50 + (x - 30) ** 2 / 50 < 1, 500, 0)
    a[18:, 40:, 50:] = 80
    a[0, 20, 30] = 65535  # (saturated: stays)
    lines = E.Lines((8, 16, 24), slope=1.5)
    pads = E.line_pads(a.shape, None, lines)
    one = np.where(a == 0, 1 if zeros == "real" else 0, a + 1).astype(np.float64)
    want = np.maximum(E.padded_and_filled(one, pads, lines, 1, 2, zeros)[0] - 1, 0)
    got, _ = E.padded_and_filled(a.astype(dtype), pads, lines, 0, 2, zeros)
    assert got.dtype == dtype
    inner = tuple(slice(lo, lo + n) for (lo, _), n in zip(pads, a.shape, strict=True))
    data = a > 0
    assert (got[inner][data] == a[data]).all()
    assert np.abs(got - want).max() <= (1.01 if dtype == np.uint16 else 0.01)
    if zeros == "real":
        assert not got[inner][~data].any()
        light = got.sum(dtype=np.float64) - a.sum()
        assert 0 < light < a.sum() / 2  # (several times the data's before)


def test_few_planes_have_no_defects():
    a = _with_defects("a column", (E.DEFECT_PLANES, 34, 300))
    assert E._defect_zeros(a) == _slow_defects(a) > 0
    assert E._defect_zeros(a[1:]) == 0
    with pytest.warns(UserWarning, match="only the volume's ends"):
        assert E.file_zeros(a[1:], mode="lines").zeros == "real"


@pytest.mark.parametrize("background", [0, 0.0, -1, np.array([0]), np.uint16(0)])
def test_without_a_background_zeros_are_real(background, capsys):
    a = C.rows_data()
    with pytest.warns(E.EdgeFillWarning, match="No background is subtracted"):
        assert E.file_zeros(a, 1, "lines", background).zeros == "real"
    for other in (1, BG, None):
        assert E.file_zeros(a, 1, "lines", other).zeros == "empty"
    # (no zero seen: no warning, and one that no sample saw stays)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert E.file_zeros(np.maximum(a, 1), 1, "lines", background).zeros == "real"
        lines = E.Lines((9, 9, 9))
        E.padded_and_filled(np.maximum(a, 1), E.line_pads(a.shape, None, lines), lines, 0)
    assert "zeros would be real" in capsys.readouterr().out
    assert E.file_zeros(a, 1, "mean", background).zeros == "empty"  # ('mean': as before)


# ---------------------------------------------------------------------------------------------
# the decon
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("background", [0, None])
def test_an_object_in_exact_zeros_comes_out_as_without_the_option(method, background):
    """one bright ball in a volume that is 0 around it: nothing is missing there"""
    z, y, x = np.ogrid[:30, :50, :60]
    ball = (z - 15) ** 2 / 64 + (y - 25) ** 2 / 200 + (x - 30) ** 2 / 200 < 1
    a = np.where(ball, C.scene((30, 50, 60)), 0).astype(np.uint16)
    kw = {"save_16bit": False, "background": background}
    want = C._run(np.pad(a, 12), method, **kw)[12:-12, 12:-12, 12:-12]
    with pytest.warns(E.EdgeFillWarning, match="No background is subtracted"):
        got = C._run(a, method, edge_fill="lines", **kw)
    assert error(got, want, ball) < 0.002
    # (told otherwise, or with a background above 0, they are filled)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert error(C._run(a, method, edge_fill="lines", edge_zeros="empty", **kw), want, ball) > (
            0.05
        )
        C._run(a, method, edge_fill="lines", save_16bit=False, background=1)
        C._run(a, method, **kw)


def error(got, want, where):
    return np.abs(got - want)[where].sum() / want[where].sum()


@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_cuts_gaps_holes_and_ends_come_back(method, dtype):
    """known truth: the decon of a larger volume, of which the data are the middle"""
    full = C.scene((44, 80, 170)).astype(dtype)
    box = np.s_[10:34, 20:60, 20:150]
    want = C._run(full, method, save_16bit=False)[box]
    a = full[box].copy()
    a[:, :, :12] = 0  # (an x edge)
    a[:, 18:24, 60:] = 0  # (a gap along y)
    a[:4, :, 90:] = 0  # (a step along z)
    a[10:16, 4:9, 30:50] = 0  # (a hole)
    off = C._run(a, method, save_16bit=False)
    on = C._run(a, method, save_16bit=False, edge_fill="lines")
    m = a != 0
    assert on.shape == a.shape and on.dtype == off.dtype and not on[~m].any()
    from scipy import ndimage as ndi

    near = m & (ndi.distance_transform_cdt(np.pad(m, 1), "chessboard")[1:-1, 1:-1, 1:-1] <= 4)
    e_off, e_on = error(off, want, near), error(on, want, near)
    assert e_on < 0.6 * e_off, (e_off, e_on)


@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_data_without_empty_voxels_get_their_ends_repaired(method):
    full = C.scene((44, 80, 120))
    box = np.s_[10:34, 20:60, 20:100]
    want = C._run(full, method, save_16bit=False)[box]
    a = full[box].copy()
    assert a.all()
    off = C._run(a, method, save_16bit=False)
    on = C._run(a, method, save_16bit=False, edge_fill="lines")
    ends = np.ones(a.shape, bool)
    ends[3:-3, 3:-3, 3:-3] = False
    assert error(on, want, ends) < 0.7 * error(off, want, ends)


@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_kernels_loop_threads_and_erosion(method):
    a = C.scene((20, 34, 60))
    a[:, :, :9] = a[4:9, 10:14, 30:50] = 0
    kw = {"edge_fill": "lines", "save_16bit": False}
    x = C._run(a, method, **kw)
    y = C._run(a, method, use_mex=False, **kw)
    assert np.linalg.norm(x - y) < 1e-5 * np.linalg.norm(y)
    from petakit5d.decon.erosion import decon_mask_edge_erosion

    # what is eroded is the raw data's border, not the filled data's
    on = C._run(a, method, edge_erosion=3, **kw)
    mask = decon_mask_edge_erosion(a != 0, 3)
    assert not on[~mask].any() and on[mask].all()


def test_no_iterations_values_and_errors():
    a = C.scene((20, 34, 60))
    a[:, :, :9] = 0
    p = C._psf()
    x = rl.lucy_omw(a, p, p, 0, background=BG, edge_fill="lines").decon
    assert x.tobytes() == rl.lucy_omw(a, p, p, 0, background=BG).decon.tobytes()
    with pytest.raises(E.EdgeFillError, match="'lines' takes a scalar background"):
        rl.lucy(a, p, 2, background=np.ones(a.shape), edge_fill="lines")
    for m in ("original", "cudagen"):
        with pytest.raises(E.EdgeFillError, match=f"'lines'.*{m}"):
            E.check_edge_fill("lines", m)
    assert E.check_edge_fill("LINES", "OMW") == "lines"


def test_an_image():
    a = C.scene((20, 40, 90))[8]
    a[:, :14] = 0
    p = C._psf()[7]
    on = rl.lucy(a, p, 3, background=BG, edge_fill="lines").decon
    assert on.shape == a.shape and on[a != 0].any() and not on[a == 0].any()


def test_the_matlab_name_layer_takes_it():
    """(sizes and flags there are (y, x, z))"""
    from petakit5d import matlab
    from petakit5d.core.arrays import from_matlab, to_matlab

    a = C.scene((20, 34, 60))
    a[:, :, :9] = 0
    p = to_matlab(C._psf())
    got = matlab.decon_lucy_omw_function(
        to_matlab(a), p, p, 2, "useGPU", False, "Background", BG, "edgeFill", "lines",
        "edgeReach", np.array([7.0, 9.0, 5.0]), "edgeEnds", np.array([True, True, False]),
    )[0]  # fmt: skip
    want = C._run(a, edge_fill="lines", edge_reach=(5, 7, 9), edge_ends=(False, True, True))
    assert np.ascontiguousarray(from_matlab(got)).tobytes() == want.tobytes()


# ---------------------------------------------------------------------------------------------
# large files
# ---------------------------------------------------------------------------------------------


def test_the_batches_by_the_voxels_of_their_ffts():
    im, border = (767, 7147, 1441), (34, 30, 119)
    got, _ = L.filled_batches(im, (1024,) * 3, (256,) * 3, border, method="omw", edge_fill="lines")
    assert np.unique(got[:, 2]).size == 1
    voxels = 0
    for b in got.tolist():
        shape = [b[k + 3] - b[k] for k in range(3)]
        r = E.Lines(border, tuple(E.batch_ends(b, im)))
        p = E.line_pads(shape, FP.fft_pads(shape, "mirror"), r)
        voxels = max(voxels, int(np.prod(FP.padded_shape(shape, p))))
    for gpu, n in ((False, 40), (True, E.GPU_BYTES_PER_VOXEL)):
        need = E.batch_memory(got, dtype="uint16", method="omw", reach=list(border), gpu=gpu)
        assert need == pytest.approx(E.PROCESS_GB + voxels * n / 2**30)


@pytest.fixture
def spy(monkeypatch):
    """(edge_fill, edge_reach, edge_ends, edge_zeros, the data's size) of each decon call"""
    seen = []
    for name in ("lucy", "lucy_omw"):
        real = getattr(rl, name)

        def wrapped(im, *a, _real=real, **k):
            keys = ("edge_fill", "edge_reach", "edge_ends", "edge_zeros")
            seen.append((*(k.get(q) for q in keys), im.shape))
            return _real(im, *a, **k)

        monkeypatch.setattr(rl, name, wrapped)
    return seen


@pytest.mark.parametrize("large", [None, "inmemory", "inplace"])
@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_decon_file_passes_it_on(spy, tmp_path, monkeypatch, large, method):
    from petakit5d.decon.block import decon_zarr_block  # noqa: F401 (its registry entry)
    from petakit5d.io import read_tiff, read_zarr

    monkeypatch.setattr(E, "one_x_batch", lambda *a, **k: False)
    (fn,), _ = C._files(tmp_path, large == "inplace", shape=(30, 60, 40))
    kw = {} if large is None else {
        "large_file": True, "large_method": large, "batch_size": (32, 32, 40),
        "block_size": (16, 16, 16), "save_zarr": large == "inplace",
    }  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H.decon_file([fn], str(tmp_path / "out"), str(tmp_path), gpu_job=False, rl_method=method,
                     decon_iter=2, edge_erosion=0, edge_fill="lines", **kw)  # fmt: skip
    assert spy and {s[0] for s in spy} == {"lines"}
    if large:
        b = C._border(tmp_path, tmp_path / "check")
        assert all(list(s[1]) == list(b) and s[3] == "empty" for s in spy)
        ends = {tuple(s[2]) for s in spy}
        assert (True, True, True) in ends
        # (exactly the batches that hold none of an axis' ends say so)
        assert all(all(s[2]) for s in spy if s[4] == (30, 60, 40))
    out = tmp_path / "out" / os.path.basename(fn)
    got = np.asarray((read_zarr if large == "inplace" else read_tiff)(str(out)))
    assert got.any() and not got[C._data(0, (30, 60, 40)) == 0].any()


def _stitched(k, shape):
    a = np.maximum(H.frame(k, shape), 1)
    a[:, : shape[1] // 2, :9] = 0
    a[:, shape[1] // 2 :, -7:] = 0
    a[:3, 70:110] = 0
    a[:, 60:66, 100:] = 0
    return a


@pytest.mark.parametrize("large", ["inplace", "inmemory"])
def test_the_result_hardly_depends_on_the_batches(spy, tmp_path, large):
    """'simplified' without its acceleration (2 iterations), whose step is one number for a batch;
    not 'omw': this small PSF's back projector rings to its array's end, past the y pads"""
    from petakit5d.io import read_zarr

    shape = (24, 640, 150)
    (fn,), psf = C._files(tmp_path, large == "inplace", shape=shape, data=_stitched)
    got, ends = [], []
    for k, ny in enumerate((700, 400, 270)):
        spy.clear()
        kw = {"rl_method": "simplified", "decon_iter": 2, "edge_erosion": 0, "edge_fill": "lines",
              "batch_size": (64, ny, 256), "block_size": (16, 32, 32)}  # fmt: skip
        if large == "inplace":
            L.decon_large_in_place(
                fn, H.XY, H.DZ, str(tmp_path / f"b{k}"), psf, dz_psf=H.DZ, background=H.BG,
                parse_cluster=False, **kw,
            )  # fmt: skip
        else:
            H.decon_file([fn], str(tmp_path / f"b{k}"), str(tmp_path), large_file=True,
                         large_method="inmemory", save_zarr=True, **kw)  # fmt: skip
        out = np.asarray(read_zarr(str(tmp_path / f"b{k}" / f"{Path(fn).stem}.zarr")))
        got.append(out.astype(int))
        ends.append([s[2][1] for s in spy])
    assert len(ends[0]) == 1 and len(ends[1]) >= 2 and len(ends[2]) >= 3
    assert False in ends[2] and ends[2].count(True) == 2
    for g in got[1:]:
        assert np.abs(g - got[0]).sum() < 1e-4 * got[0].sum()


@pytest.mark.parametrize("large", ["inplace", "inmemory"])
def test_a_large_file_without_empty_x_edges_is_filled_too(spy, tmp_path, large):
    """(the look at the file, which switches 'mean' off for it, must not switch 'lines' off)"""

    def data(k, shape):
        a = np.maximum(H.frame(k, shape), 1)
        a[:, 20:26] = 0
        return a

    (fn,), _ = C._files(tmp_path, large == "inplace", shape=(24, 60, 40), data=data)
    H.decon_file([fn], str(tmp_path / "out"), str(tmp_path), large_file=True, large_method=large,
                 save_zarr=True, batch_size=(32, 32, 40), block_size=(16, 16, 16),
                 edge_fill="lines")  # fmt: skip
    assert spy and {(s[0], s[3]) for s in spy} == {("lines", "empty")}


@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("use_mex", [None, False])
def test_the_decon_pads_the_ends_it_is_told(method, use_mex, capsys):
    """'omw' too, whose result the test of the batches doesn't look at"""
    a = C.scene((20, 34, 60))
    lines = E.reach_of("lines", None, C._psf())
    for ends in ((True, True, True), (True, False, True), (False, False, False)):
        capsys.readouterr()
        C._run(a, method, edge_fill="lines", edge_ends=ends, fft_padding="none", use_mex=use_mex)
        size = FP.padded_shape(a.shape, E.line_pads(a.shape, None, lines._replace(ends=ends)))
        assert f"{a.shape} -> {tuple(size)}" in capsys.readouterr().out


@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("use_mex", [None, False])
def test_the_decon_takes_the_files_word_for_its_zeros(method, use_mex):
    a = C.scene((20, 34, 60))
    a[:, :, :9] = 0
    a[::2, ::3, 20::7] = 0  # (scattered ones: by itself the decon leaves these data as they are)
    kw = {"edge_fill": "lines", "use_mex": use_mex}
    with pytest.warns(E.EdgeFillWarning):
        own = C._run(a, method, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", E.EdgeFillWarning)
        real = C._run(a, method, edge_zeros="real", **kw)
        empty = C._run(a, method, edge_zeros="empty", **kw)
    assert own.tobytes() == real.tobytes() != empty.tobytes()


def test_the_block_tasks_records(monkeypatch, tmp_path):
    from petakit5d.decon import dataset as D
    from petakit5d.io import get_image_size
    from petakit5d.jobs import framework

    (fn,), psf = C._files(tmp_path, True)
    tasks = []

    def fake(inputs, outputs, ts, **k):
        tasks.extend(ts)
        return [False] * len(list(outputs))

    modes = []
    batches = L.filled_batches

    def spied(*a, **k):
        modes.append(k.get("edge_fill"))
        return batches(*a, **k)

    monkeypatch.setattr(L, "filled_batches", spied)
    monkeypatch.setattr(framework, "run_tasks", fake)
    with pytest.raises(L.DeconLargeError):
        L.decon_large_in_place(fn, H.XY, H.DZ, str(tmp_path / "d"), psf, dz_psf=H.DZ,
                               batch_size=(16, 24, 24), block_size=(16, 16, 16),
                               parse_cluster=False, edge_fill="Lines")  # fmt: skip
    b = C._border(tmp_path, tmp_path / "check")
    keys = ("edge_fill", "edge_reach", "edge_zeros")
    for t in tasks:
        r = t.record()["kwargs"]
        assert [r[k] for k in keys] == ["lines", list(b), "empty"]
    assert tasks

    # (the memory that the job of a dataset's file asks for: that of these batches)
    s = {"large_file": True, "in_place": True, "edge_fill": "lines", "psfs": [psf],
         "channels": ["tile"], "edge_erosion": 0, "method": "omw", "fft_padding": None,
         "static": {"psf_gen": True, "dz_psf": H.DZ, "dz": H.DZ}, "gpu_job": False,
         "batch_size": (16, 24, 24), "block_size": (16, 16, 16)}  # fmt: skip
    size = get_image_size(fn)[:3]
    got = D._Loop(n_files=1, max_trial_num=1, parse_cluster=True)._filled_batch_memory(s, fn, size)
    boxes, _ = batches(size, (16, 24, 24), (16, 16, 16), b, method="omw", edge_fill="lines")
    assert got == E.batch_memory(boxes, dtype="uint16", method="omw", reach=list(b), gpu=False)
    assert modes == ["lines", "lines"]


@pytest.mark.parametrize("large", ["inplace", "inmemory"])
@pytest.mark.parametrize("background, zeros", [(0, "real"), (1, "empty"), (None, "empty")])
def test_a_large_file_without_a_background_has_real_zeros(spy, tmp_path, large, background, zeros):
    (fn,), _ = C._files(tmp_path, large == "inplace", shape=(30, 60, 40))
    H.decon_file([fn], str(tmp_path / "out"), str(tmp_path), large_file=True, large_method=large,
                 save_zarr=large == "inplace", batch_size=(32, 32, 40), block_size=(16, 16, 16),
                 edge_fill="lines", background=background)  # fmt: skip
    assert spy and {s[3] for s in spy} == {zeros}


def test_the_in_memory_decon_on_its_own_subtracts_100(tmp_path, spy):
    (fn,), psf = C._files(tmp_path, False, shape=(30, 60, 40))
    kw = {"dz_psf": H.DZ, "batch_size": (32, 32, 40), "edge_fill": "lines"}
    for background, zeros in ((None, "empty"), ([], "empty"), (0, "real")):
        spy.clear()
        out = str(tmp_path / f"o{background}.tif")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            L.decon_large_in_memory(fn, psf, out, H.XY, H.DZ, background=background, **kw)
        assert spy and {s[3] for s in spy} == {zeros}, background


def test_the_memory_a_file_in_one_piece_asks_for(tmp_path, monkeypatch):
    """the padded size counts where it needs more than MATLAB's 40 bytes per voxel of the data"""
    from petakit5d.decon import dataset as D
    from petakit5d.decon import file as FR

    shape = (30, 60, 40)
    (fn,), psf = C._files(tmp_path, False, shape=shape)
    b = list(C._border(tmp_path, tmp_path / "check"))
    usual = np.prod(shape) * 40 / 2**30
    s = {"large_file": False, "in_place": False, "psfs": [psf], "channels": ["tile"],
         "edge_erosion": 0, "fft_padding": None, "config_file": "", "gpu_config_file": "",
         "static": {"psf_gen": True, "dz_psf": H.DZ, "dz": H.DZ}, "gpu_job": False,
         "cpus_per_task": 4, "fd_inds": [0], "decon_paths": [str(tmp_path)]}  # fmt: skip
    for method, bytes_ in (("omw", 32), ("simplified", 38)):
        pads = E.line_pads(shape, FP.fft_pads(shape, FP.resolve(None, method)), E.Lines(tuple(b)))
        need = np.prod(FP.padded_shape(shape, pads)) * bytes_ / 2**30
        assert need > 1.2 * usual
        for cluster, fill, want in ((True, "lines", need), (True, None, usual),
                                    (True, "none", usual), (False, "lines", usual)):  # fmt: skip
            loop = D._Loop(n_files=1, max_trial_num=1, parse_cluster=cluster)
            for gpu in (False, True):  # (a GPU job runs a file too large for the GPU on the CPU)
                v = {**s, "method": method, "edge_fill": fill, "gpu_job": gpu}
                c = loop._candidate(v, 0, fn, "", 1, "", None)
                assert c["mem"] == pytest.approx(want), (method, cluster, fill, gpu)

        # decon_file takes a file for a large one from the same figure
        for fill, limit, large in (
            ("lines", 1.01 * need, False),
            ("lines", 0.99 * need, True),
            (None, 0.99 * need, False),
            (None, 0.99 * usual, True),
        ):
            called = []
            with monkeypatch.context() as m:
                stub = lambda *a, seen=called, **k: seen.append(1)  # noqa: E731
                m.setattr(L, "decon_large_in_memory", stub)
                m.setattr("petakit5d.decon.decon_large_in_memory", stub)
                H.decon_file([fn], str(tmp_path / f"o{method}{fill}{large}"), str(tmp_path),
                             rl_method=method, cpu_max_mem=limit, edge_fill=fill)  # fmt: skip
            assert bool(called) is large, (method, fill, limit)
        rule = FR._filled_mem_required("lines", lambda: b, method, None)
        assert FR.next_frame_needs_decon(fn, str(tmp_path / "no"), False, False, 1.01 * need, rule)
        assert not FR.next_frame_needs_decon(
            fn, str(tmp_path / "no"), False, False, 0.99 * need, rule
        )


def test_a_file_that_is_large_only_with_the_fill_says_so(tmp_path, monkeypatch):
    from petakit5d.decon import file as FR

    shape = (30, 60, 40)
    fns, _ = C._files(tmp_path, False, n=2, shape=shape)
    usual = np.prod(shape) * 40 / 2**30
    for fill, limit, large, said in (
        ("lines", 1.05 * usual, 2, 1),  # (once: the files after it are large too)
        ("lines", 0.9 * usual, 2, 0),
        ("lines", 10 * usual, 0, 0),
        (None, 0.9 * usual, 2, 0),
        (None, 1.05 * usual, 0, 0),
    ):
        called, warned = [], []
        with monkeypatch.context() as m:
            stub = lambda *a, seen=called, **k: seen.append(1)  # noqa: E731
            m.setattr(L, "decon_large_in_memory", stub)
            m.setattr("petakit5d.decon.decon_large_in_memory", stub)
            m.setattr(FR, "_warn", lambda text, *a, seen=warned: seen.append(text))
            H.decon_file(fns, str(tmp_path / f"o{fill}{limit}"), str(tmp_path), cpu_max_mem=limit,
                         edge_fill=fill)  # fmt: skip
        assert bool(called) is bool(large), (fill, limit)
        assert [("cpuMaxMem" in t) for t in warned] == [True] * said, (fill, limit, warned)


@pytest.mark.parametrize("method", ["OMW", "Simplified"])
def test_the_memory_with_the_methods_name_in_any_case(method):
    rule = {"dtype": "uint16", "reach": [21, 32, 63]}
    want = E.one_piece_memory((80, 512, 1800), method=method.lower(), **rule)
    assert E.one_piece_memory((80, 512, 1800), method=method, **rule) == want


def test_the_usual_tile_asks_for_more_only_with_simplified():
    """a tile of 80 x 512 x 1800 with a PSF of 31 x 53 x 115: OMW's 34 bytes per voxel of the data
    are within the usual 40, simplified's 45 are not (uint16; measured)"""
    size, rule = (80, 512, 1800), {"dtype": "uint16", "reach": [21, 32, 63]}
    n = np.prod(size) / 2**30
    assert 34.3 < E.one_piece_memory(size, method="omw", **rule) / n
    assert 44.6 < E.one_piece_memory(size, method="simplified", **rule) / n < 52
    double = {**rule, "dtype": "double"}
    assert 145.5 < E.one_piece_memory(size, method="omw", **double) / n


def test_a_gap_that_no_sample_saw_is_filled(tmp_path, spy):
    """'mean' leaves a file without empty edges as it is; here every batch is filled"""
    a = np.maximum(C.scene((20, 34, 60)), 1)
    kw = {"edge_fill": "lines", "save_16bit": False}
    assert C._run(a, edge_zeros="empty", **kw).tobytes() == C._run(a, **kw).tobytes()
    a[:, 10:14] = 0
    assert C._run(a, edge_zeros="empty", **kw).tobytes() == C._run(a, **kw).tobytes()


@pytest.mark.parametrize("spectra, per_voxel", [(None, 26), ("half", 26), ("full", 38)])
def test_the_read_aheads_room_counts_the_padding(monkeypatch, spectra, per_voxel):
    from petakit5d.decon import file as FR

    im = (10, 10, 100)
    n = np.prod(FP.padded_shape(im, E.line_pads(im, None, E.Lines(FR._ROOM_LINES))))
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 2 * per_voxel * n - 1)
    assert not FR.gpu_has_room(im, "omw", gpu_spectra=spectra, edge_fill="lines")
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 2 * per_voxel * n)
    assert FR.gpu_has_room(im, "omw", gpu_spectra=spectra, edge_fill="lines")


def test_offsets_round_halves_up():
    np.testing.assert_array_equal(K.line_offsets(0.5, 3, 1)[4:], np.array([0, 1, 1, 2, 2, 3, 3]))
    assert K.line_offsets(-0.5, 3, 1)[4:].tolist() == [0, 0, -1, -1, -2, -2, -3]
