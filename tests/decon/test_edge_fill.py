"""The empty x edges of the decon (``edge_fill``, ``petakit5d.decon.edges``; parity row DC5): the
fill's values, the padding, the guard against real zeros, that off is the decon without the
option, that on brings the known truth back at a cut, one x batch, and where each decon
function passes it. On a GPU: ``tests/gpu/test_gpu_edge_fill.py``.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))

import gpu_io_helpers as H  # noqa: E402

from petakit5d.decon import edges as E  # noqa: E402
from petakit5d.decon import large as L  # noqa: E402
from petakit5d.decon import padding as FP  # noqa: E402
from petakit5d.decon import rl  # noqa: E402
from petakit5d.testing.synth import CounterRNG, beads, decon_psf  # noqa: E402

BG = 100
SHAPE = (20, 34, 29)
LONG = (20, 640, 200)


def rows_data(dtype=np.uint16, seed=0):
    """(z, y, x) data above BG whose rows start and end at other columns: empty edges of 0 .. 30
    voxels, rows narrower than the mean's 16 voxels, and rows without data"""
    rng = CounterRNG(seed, "edge_fill")
    nz, ny, nx = 6, 24, 90
    a = np.floor(BG + 1 + 60 * rng.uniform((nz, ny, nx))).astype(dtype)
    lo = np.floor(31 * rng.uniform((nz, ny))).astype(int)
    hi = nx - np.floor(31 * rng.uniform((nz, ny))).astype(int)
    lo[0, :4], hi[0, :4] = (40, 41, 50, 0), (41, 45, 65, nx)  # (1, 4 and 15 voxels; no edge)
    x = np.arange(nx)
    a[(x < lo[..., None]) | (x >= hi[..., None])] = 0
    a[1, 3] = a[5] = 0  # (rows without data)
    return a


def expected(a, reach, bg):
    """the fill by its definition, voxel by voxel: (value or None)"""
    out = a.copy()
    integer = a.dtype == np.uint16
    rev = [int(f"{k:04b}"[::-1], 2) for k in range(16)]
    for z, y in np.ndindex(a.shape[:2]):
        r = a[z, y]
        d = np.flatnonzero(r)
        if d.size == 0:
            continue
        f, e = d[0], d[-1]
        n = min(16, e - f + 1)
        left = (r[f : f + n], range(f - 1, -1, -1))
        right = (r[f : e + 1][::-1][:n], range(e + 1, a.shape[2]))
        for vals, xs in (left, right):
            s = 0
            for v in vals:
                s += max(int(v) - bg, 0) if integer else max(float(v) - bg, 0.0)
            for k, x in enumerate(xs):
                if k >= reach:
                    break
                t = (rev[(k + 7 * y + 3 * z) % 16] * n) >> 4
                out[z, y, x] = bg + (s + t) // n if integer else s / n + bg
    return out


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("reach", [7, 40])
def test_the_filled_and_padded_data_by_their_definition(dtype, reach):
    a = rows_data(dtype)
    r = E.scan(a, 3)
    assert r.fill
    pads = E.x_pads(a.shape, ((0, 2), (0, 3), (0, 0)), reach)
    got = E.pad_filled(a, pads, r, reach, BG, 3)
    want = np.pad(expected(a, reach, BG), pads, mode="symmetric")
    assert got.dtype == a.dtype and got.flags.c_contiguous
    np.testing.assert_array_equal(got, want)
    # one thread, a 2-D slice and pads wider than the data (NumPy's path) give the same
    np.testing.assert_array_equal(E.pad_filled(a, pads, r, reach, BG, 1), got)
    p = ((0, 0), (0, 0), (a.shape[2] + 5, 3))
    np.testing.assert_array_equal(
        E.pad_filled(a, p, r, reach, BG), np.pad(expected(a, reach, BG), p, mode="symmetric")
    )
    one = E.pad_filled(a[0], pads[1:], E.scan(a[0]), reach, BG)
    np.testing.assert_array_equal(
        one, np.pad(expected(a[:1], reach, BG)[0], pads[1:], mode="symmetric")
    )


def test_uint16_filling_keeps_the_rows_mean_exactly():
    # dim data: 1 or 2 counts above the background; a rounded mean would be off by up to 0.5
    a = np.full((3, 5, 80), BG + 1, np.uint16)
    a[:, :, 40:45] = BG + 2
    a[..., :40] = 0
    f = E.pad_filled(a, ((0, 0),) * 3, E.scan(a), 40, BG)
    mean = a[0, 0, 40:56].astype(float).mean()
    assert mean == BG + 1 + 5 / 16
    for x in range(24):
        np.testing.assert_array_equal(f[..., x : x + 16].mean(-1), mean)
    # rows of fewer than 16 data voxels: exactly for 1, 2, 4 and 8, else within 1/16 count
    for n in range(1, 16):
        b = a.copy()
        b[..., 40 + n :] = 0
        mean = b[0, 0, 40 : 40 + n].astype(float).mean()
        f = E.pad_filled(b, ((0, 0),) * 3, E.scan(b), 40, BG)
        off = max(np.abs(f[..., x : x + 16].mean(-1) - mean).max() for x in range(24))
        assert off < 1e-12 if n in (1, 2, 4, 8) else off < 1 / 16, (n, off)


def test_the_background_of_uint16_data_is_the_kernels():
    a = np.full((1, 1, 60), 5, np.uint16)
    a[..., :20] = 0
    for bg in (0, 2.5, 3.4, 9, -4, float("nan"), 70000):
        f = E.pad_filled(a, ((0, 0),) * 3, E.scan(a), 20, bg)
        from petakit5d.kernels.decon_gpu import background_uint16

        assert (f[..., :20] == max(5, background_uint16(bg))).all()


def test_the_x_padding():
    for n in (29, 703, 1441):
        ((_, _), (_, hy), (lo, hi)) = E.x_pads((5, 7, n), ((0, 1), (0, 2), (0, 9)), 119)
        assert hy == 2 and n + lo + hi == FP.smooth_size(n + 119) and hi - lo in (0, 1)
    assert E.x_pads((5, 7, 1441), None, 119) == ((0, 0), (0, 0), (63, 64))


# ---------------------------------------------------------------------------------------------
# the guard
# ---------------------------------------------------------------------------------------------


def _scan(a):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = E.scan(a)
    return r, [v.message for v in w]


def test_the_guard_no_zeros_inside():
    r, w = _scan(rows_data())
    assert r.fill and not w


def test_the_guard_scattered_zeros():
    a = rows_data()
    u = CounterRNG(3, "zeros").uniform(a.shape)
    few, many = a.copy(), a.copy()
    few[u < 0.0005] = 0
    many[u < 0.004] = 0
    assert _scan(few)[0].fill and not _scan(few)[1]
    r, w = _scan(many)
    assert not r.fill and len(w) == 1
    assert w[0].identifier == "petakit5d:decon:edgeFillRealZeros" and "padded" in str(w[0])
    # the data are then padded only
    pads = E.x_pads(a.shape, None, 40)
    np.testing.assert_array_equal(
        E.pad_filled(many, pads, r, 40, BG), np.pad(many, pads, mode="symmetric")
    )


def test_the_guard_clipped_data_with_runs_of_zeros():
    # a clipped background: half of the voxels 0, in runs of any length
    a = np.maximum(rows_data().astype(int) - BG - 30, 0).astype(np.uint16)
    assert not _scan(a)[0].fill


def test_the_guard_a_gap_inside_the_volume():
    # a gap between tiles is no real zero, whatever its share; its edge is not filled
    a = rows_data()
    a[:, :, 40:56] = 0  # (inside every row of the planes looked at)
    r, w = _scan(a)
    assert r.fill and not w
    f = E.pad_filled(a, ((0, 0),) * 3, r, 40, BG)
    assert not f[2:5, :, 40:56].any() and f[2:5, :, 31:40].all()
    # a gap and scattered zeros
    a[:, :, 58:60] = 0
    assert not _scan(a)[0].fill


def test_the_guard_does_not_see_a_solid_band():
    # the documented limit: real zeros in a solid band at the edge look like an empty edge
    a = rows_data()
    a[:, :, :35] = 0
    assert _scan(a)[0].fill


def test_nothing_to_fill_no_warning():
    a = rows_data()[2:3, :, 31:59]
    a = np.where(a == 0, BG + 1, a).astype(np.uint16)
    u = CounterRNG(3, "zeros").uniform(a.shape)
    a[:, :, 1:-1][u[:, :, 1:-1] < 0.1] = 0
    r, w = _scan(a)
    assert not r.fill and not w  # (no empty edge: nothing is said)
    r, w = _scan(np.zeros((2, 3, 4), np.uint16))
    assert not r.fill and not w


# ---------------------------------------------------------------------------------------------
# the decon
# ---------------------------------------------------------------------------------------------


def _psf():
    return decon_psf((15, 11, 11), (1.6, 1.3))


def scene(shape=(24, 40, 150)):
    rng = CounterRNG(11, "edge_scene")
    pos = np.array(shape) * rng.uniform((60, 3))
    im = beads(shape, pos, (2.0, 1.6), 400.0, BG + 40.0) + 4 * rng.uniform(shape)
    return np.floor(im).astype(np.uint16)


def _run(im, method="omw", **kw):
    p = _psf()
    kw = {"background": BG, **kw}
    if method == "omw":
        return rl.lucy_omw(im, p, p, 2, **kw).decon
    return rl.lucy(im, p, 5, **kw).decon


@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_a_cut_through_data_comes_back(method, dtype):
    """known truth: the decon of the uncut data; with the fill the cut's border is several times
    nearer to it, and the filled voxels are 0 in the result"""
    full = scene().astype(dtype)
    cut = full.copy()
    cut[:, :, :30] = 0
    want = _run(full, method, save_16bit=False)
    off = _run(cut, method, save_16bit=False)
    on = _run(cut, method, save_16bit=False, edge_fill="mean")
    assert on.shape == cut.shape and on.dtype == off.dtype
    assert not on[cut == 0].any() and not off[cut == 0].any()
    b = np.s_[:, :, 30:42]
    e_off = np.abs(off[b] - want[b]).sum() / want[b].sum()
    e_on = np.abs(on[b] - want[b]).sum() / want[b].sum()
    assert e_off > 0.04 and e_on < 0.2 * e_off, (e_off, e_on)


@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("use_mex", [None, False])
@pytest.mark.parametrize("erosion", [0, 3])
def test_off_is_the_decon_without_the_option(method, use_mex, erosion):
    a = scene((20, 34, 60))
    a[:, :, :9] = 0
    kw = {"use_mex": use_mex, "edge_erosion": erosion, "save_16bit": False}
    want = _run(a, method, **kw)
    for v in (None, "none", "NONE"):
        got = _run(a, method, edge_fill=v, edge_reach=30, **kw)
        assert got.tobytes() == want.tobytes()
    on = _run(a, method, edge_fill="mean", **kw)
    assert on.tobytes() != want.tobytes()
    # what is eroded is the raw data's border, not the filled data's
    from petakit5d.decon.erosion import decon_mask_edge_erosion

    mask = decon_mask_edge_erosion(a != 0, erosion) if erosion else a != 0
    assert not on[~mask].any() and on[mask].all() and not want[~mask].any()


def test_the_kernels_and_the_loop_agree_on_filled_data():
    a = scene((20, 34, 60))
    a[:, :, :9] = 0
    for m in ("omw", "simplified"):
        x = _run(a, m, edge_fill="mean", save_16bit=False)
        y = _run(a, m, edge_fill="mean", save_16bit=False, use_mex=False)
        assert np.linalg.norm(x - y) < 1e-5 * np.linalg.norm(y)


def test_the_reach_is_the_large_file_decons_border():
    p = _psf()
    assert E.reach_of("mean", None, p, 4) == L.border_size(p.shape, 4)[2]
    assert E.reach_of("mean", 33, p, 4) == 33
    assert E.reach_of(None, 33, p) is None and E.reach_of("none", None, p) is None
    for bad in (0, -1, 2.5, np.inf, -np.inf, np.nan, "wide", True, np.True_, [4, True, 6],
                [4, None, 6], [[4], [5, 6]], 5j, {"x": 5}, 10**400, [4, 10**400, 6]):  # fmt: skip
        with pytest.raises(E.EdgeFillError, match="edge_reach must be a positive integer"):
            E.reach_of("mean", bad, p)


def test_no_iterations_and_errors():
    a = scene((20, 34, 60))
    a[:, :, :9] = 0
    p = _psf()
    x = rl.lucy_omw(a, p, p, 0, background=BG, edge_fill="mean").decon
    assert x.tobytes() == rl.lucy_omw(a, p, p, 0, background=BG).decon.tobytes()
    for bad in ("", "mirror", 1, True):
        with pytest.raises(E.EdgeFillError) as e:
            rl.lucy(a, p, 2, edge_fill=bad)
        assert e.value.identifier == "petakit5d:decon:edgeFill"
    with pytest.raises(E.EdgeFillError, match="scalar background"):
        rl.lucy(a, p, 2, background=np.ones(a.shape), edge_fill="mean")
    for m in ("original", "cudagen"):
        with pytest.raises(E.EdgeFillError, match=m):
            E.check_edge_fill("mean", m)
        assert E.check_edge_fill("none", m) == "none"
    assert E.check_edge_fill("MEAN", "OMW") == "mean" and E.DEFAULT == "none"


def test_the_matlab_name_layer_takes_it():
    from petakit5d import matlab
    from petakit5d.core.arrays import from_matlab, to_matlab

    a = scene((20, 34, 60))
    a[:, :, :9] = 0
    p = to_matlab(_psf())
    got = matlab.decon_lucy_omw_function(
        to_matlab(a), p, p, 2, "useGPU", False, "Background", BG, "edgeFill", "mean"
    )[0]
    want = _run(a, edge_fill="mean")
    assert np.ascontiguousarray(from_matlab(got)).tobytes() == want.tobytes()


# ---------------------------------------------------------------------------------------------
# one x batch
# ---------------------------------------------------------------------------------------------


def _boxes(im, batch, border):
    return L.in_place_batches(im, batch, (256, 256, 256), border)[0]


def _factor(im, batch, border, fft_padding=None):
    """(a batch with all of x, the largest usual batch) in voxels of their FFTs, by definition"""
    boxes = _boxes(im, batch, border)
    size = (boxes[:, 3:] - boxes[:, :3]).tolist()
    mode = FP.resolve(fft_padding, "omw")
    usual = max(np.prod(FP.padded_shape(v, FP.fft_pads(v, mode))) for v in size)
    whole = 0
    for v in ((z, y, im[2]) for z, y, _ in size):
        p = E.x_pads(v, FP.fft_pads(v, mode), border[2])
        whole = max(whole, int(np.prod(FP.padded_shape(v, p))))
    return whole, int(usual)


@pytest.mark.parametrize(
    "im, batch, border, factor, one",
    [
        # (x's FFT sizes; those of y and z are the same in both)
        ((767, 7147, 1441), 1024, (34, 30, 119), 1568 / 1152, True),  # (the usual large volume)
        ((200, 7000, 6000), 1024, (34, 30, 119), 6125 / 1280, False),  # (thin and wide)
        ((767, 7147, 1441), 512, (34, 30, 119), 1568 / 750, False),
        ((767, 7147, 1609), 1024, (34, 30, 119), 1728 / 1152, True),  # (just at the limit)
        ((767, 7147, 1610), 1024, (34, 30, 119), 1750 / 1152, False),  # (just over it)
        # (y of 1056 and 1054 voxels, the second padded to 1080: by the first alone 1.485)
        ((300, 2050, 1610), 1024, (34, 30, 119), 1750 / 1152, False),
        ((512, 7147, 1441), 2048, (34, 30, 119), None, False),  # (x is not cut)
    ],
)
def test_one_x_batch_by_its_voxels(im, batch, border, factor, one):
    batch = (batch,) * 3
    if factor is not None:
        whole, usual = _factor(im, batch, border)
        assert whole / usual == pytest.approx(factor)
        assert one == (whole <= E.ONE_X_BATCH * usual)
    boxes = _boxes(im, batch, border)
    assert E.one_x_batch(boxes, im, method="omw", reach=border[2]) == one
    for block in ((256,) * 3, None):
        got, _ = L.filled_batches(im, batch, block, border, method="omw")
        assert (np.unique(got[:, 2]).size == 1) == (one or im[2] <= batch[2])


def test_one_x_batch_is_the_calls_batch_at_its_limits(monkeypatch):
    im, batch, border = (767, 7147, 1441), (1024,) * 3, (34, 30, 119)
    boxes, rule = _boxes(im, batch, border), {"method": "omw", "reach": 119}
    whole, usual = _factor(im, batch, border)
    monkeypatch.setattr(E, "ONE_X_BATCH", whole / usual * (1 + 1e-9))
    assert E.one_x_batch(boxes, im, **rule)
    monkeypatch.setattr(E, "ONE_X_BATCH", whole / usual * (1 - 1e-9))
    assert not E.one_x_batch(boxes, im, **rule)
    # (the FFTs' limit, whatever the factor)
    monkeypatch.setattr(E, "ONE_X_BATCH", 1e9)
    monkeypatch.setattr(E, "_MAX_VOXELS", whole)
    assert E.one_x_batch(boxes, im, **rule)
    monkeypatch.setattr(E, "_MAX_VOXELS", whole - 1)
    assert not E.one_x_batch(boxes, im, **rule)


def _machine(m, gb, gpus):
    """a machine (or job) with ``gb`` GB of memory, free also on its ``gpus`` GPUs"""
    from petakit5d.core import memory
    from petakit5d.gpu import device
    from petakit5d.gpu import memory as gpu_memory

    m.setattr(memory, "get_system_memory", lambda *a, **k: gb)
    m.setattr(gpu_memory, "available_bytes", lambda *a, **k: int(gb * 2**30))
    m.setattr(device, "usable_gpu_count", lambda *a, **k: (gpus, []))
    m.setenv("SLURM_MEM_PER_NODE", str(int(gb * 1024)))


def test_the_batches_do_not_depend_on_the_machine(tmp_path, monkeypatch):
    """the same boxes and tasks, whatever memory and GPU there are, for the CPU and a GPU"""
    from petakit5d.jobs import framework

    im, border = (767, 7147, 1441), (34, 30, 119)
    (fn,), psf = _files(tmp_path, True, shape=LONG)
    runs, boxes = [], []

    def fake(inputs, outputs, tasks, **k):
        runs.append([(o, t.record()["args"], t.record()["kwargs"])
                     for o, t in zip(outputs, tasks, strict=True)])  # fmt: skip
        return [False] * len(tasks)

    monkeypatch.setattr(framework, "run_tasks", fake)
    for gb, gpus in ((0.001, 0), (16, 1), (1e6, 8), (float("nan"), 0)):
        with monkeypatch.context() as m:
            if gb == gb:
                _machine(m, gb, gpus)
            boxes.append(L.filled_batches(im, (1024,) * 3, (256,) * 3, border, method="omw"))
            for gpu in (False, True):
                with pytest.raises(L.DeconLargeError):
                    _in_place(tmp_path, "out", fn, psf, edge_fill="mean", uuid="u1", gpu_job=gpu)
    assert all(b[0].tobytes() == boxes[0][0].tobytes() for b in boxes)
    cpu, gpu = runs[0], runs[2]
    assert len(runs) == 16 and len(cpu) > 1  # (two passes each)
    assert all(r == (cpu if i % 4 < 2 else gpu) for i, r in enumerate(runs))
    # (the GPU's tasks hold more batches each: the same batches)
    kw = ("edge_fill", "edge_reach", "edge_zeros", "file_shapes")
    assert {str([t[2][k] for k in kw]) for t in cpu + gpu} == {str([cpu[0][2][k] for k in kw])}


def test_three_files_after_a_large_allocation_are_each_alone(tmp_path, monkeypatch):
    fns, psf = _files(tmp_path, True, n=3, shape=(20, 60, 200))
    alone = [_in_place(tmp_path, f"a{k}", f, psf, edge_fill="mean") for k, f in enumerate(fns)]
    held = np.ones(200 << 20, np.uint8)
    for k, f in enumerate(fns):
        with monkeypatch.context() as m:
            _machine(m, (1e6, 0.001, 4)[k], k)
            got = _in_place(tmp_path, "series", f, psf, edge_fill="mean")
        assert got.tobytes() == alone[k].tobytes()
    assert held.all()


@pytest.mark.parametrize("dtype, cpu_bytes", [("uint16", 40), ("float64", 120)])
def test_the_memory_asked_covers_the_largest_batch(tmp_path, monkeypatch, dtype, cpu_bytes):
    """by the blocks' jobs, and by the jobs of a dataset's files that compute blocks themselves"""
    from petakit5d.decon import dataset as D
    from petakit5d.io import get_zarr_info
    from petakit5d.jobs import framework

    def data(k, shape=LONG):
        return _data(k, shape).astype(dtype)

    (fn,), psf = _files(tmp_path, True, shape=LONG, data=data)
    assert get_zarr_info(fn).dtype == {"uint16": "uint16", "float64": "double"}[dtype]
    asked = []
    monkeypatch.setattr(
        framework, "run_tasks", lambda i, o, t, **k: asked.append(k["mem_allocate"]) or [False]
    )
    border = _border(tmp_path, tmp_path / "check")
    for gpu, bytes_ in ((False, cpu_bytes), (True, E.GPU_BYTES_PER_VOXEL)):
        for factor in (1e9, 0):
            monkeypatch.setattr(E, "ONE_X_BATCH", factor)
            asked.clear()
            for mode in ("mean", None):
                with pytest.raises(L.DeconLargeError):
                    _in_place(tmp_path, "out", fn, psf, edge_fill=mode, gpu_job=gpu)
            boxes, _ = L.filled_batches(LONG, (64, 64, 128), (16, 32, 32), border, method="omw")
            assert (np.unique(boxes[:, 2]).size == 1) == (factor > 0)
            voxels = 0
            for v in np.unique(boxes[:, 3:] - boxes[:, :3], axis=0).tolist():
                p = E.x_pads(v, FP.fft_pads(v, FP.resolve(None, "omw")), border[2])
                voxels = max(voxels, int(np.prod(FP.padded_shape(v, p))))
            need = E.PROCESS_GB + voxels * bytes_ / 2**30
            # (without the option: a CPU block's memory of the usual batches, parity row DC10)
            boxes, _ = L.in_place_batches(LONG, (64, 64, 128), (16, 32, 32), border)
            kw = {"dtype": {"uint16": dtype}.get(dtype, "double"), "method": "omw", "gpu": False}
            plain = None if gpu else pytest.approx(E.batch_memory(boxes, reach=None, **kw))
            assert asked == [pytest.approx(need)] * 2 + [plain] * 2

            for method in ("inplace", "inmemory"):
                s = {
                    "large_file": True, "in_place": method == "inplace", "edge_fill": "mean",
                    "psfs": [psf], "channels": ["tile"], "edge_erosion": 0, "method": "omw",
                    "static": {"psf_gen": True, "dz_psf": H.DZ, "dz": H.DZ}, "fft_padding": None,
                    "block_size": (16, 32, 32), "batch_size": (64, 64, 128), "gpu_job": gpu,
                    "config_file": "", "gpu_config_file": "", "cpus_per_task": 4,
                    "fd_inds": [0], "decon_paths": [str(tmp_path)],
                }  # fmt: skip
                loop = D._Loop(n_files=1, max_trial_num=1, parse_cluster=True)
                opts = {"gpu_job": gpu, "cpus_per_task": 4}
                control = {"batch_size": s["batch_size"], "block_size": s["block_size"],
                           "opts": opts} if s["in_place"] else None  # fmt: skip
                c = loop._candidate(s, 0, fn, "", 1, "", control)
                usual = loop._candidate({**s, "edge_fill": None}, 0, fn, "", 1, "", control)
                if s["in_place"] and gpu:  # (it computes no blocks)
                    assert c == usual
                else:
                    assert c["mem"] >= max(need, usual["mem"]) and c["cpus"] == usual["cpus"]


def test_the_memory_of_a_usual_default_batch():
    """parity row DC10: of the measured peaks (docs/parity/decon.md) none is above it, and a default
    OMW batch fits 2 CPUs of 20.9 GB"""
    for method, shape, peak in (
        ("omw", (1054, 1054, 1068), 32.9), ("omw", (1108, 1108, 1108), 31.5),
        ("simplified", (1054, 1054, 1068), 35.5),
    ):  # fmt: skip
        kw = {"dtype": "uint16", "method": method, "reach": None, "gpu": False}
        got = E.batch_memory([[0, 0, 0, *shape]], **kw)
        assert peak < got < 1.25 * peak and got < 2 * 20.9


@pytest.mark.parametrize("dtype", ["logical", "uint8", "uint16", "single", "double"])
def test_the_memory_asked_for_every_class_of_file(dtype):
    """(a 1-bit tiff is 'logical', which is no numpy dtype)"""
    boxes = np.array([[1, 1, 1, 40, 60, 80]])
    asked = [
        E.batch_memory(boxes, dtype=d, method="omw", reach=20, gpu=False) - E.PROCESS_GB
        for d in (dtype, "uint16")
    ]
    assert asked[0] == pytest.approx(asked[1] * (3 if dtype == "double" else 1))


@pytest.mark.parametrize("try_half", [False, True])
@pytest.mark.parametrize("fill", [False, True])
def test_the_advice_without_gpu_memory(try_half, fill):
    """half spectra first, where off and possible; not fft_padding with the fill, which pads x"""
    from petakit5d.decon.block import _no_fit

    msg = str(
        _no_fit(
            0, (0, 0, 0, 4, 5, 6), MemoryError("full"), beside=False, try_half=try_half, fill=fill
        )
    )
    assert ("gpu_spectra='half'" in msg) == try_half and "a smaller batch_size" in msg
    assert not try_half or msg.index("gpu_spectra") < msg.index("batch_size")
    assert ("edge_fill='none'" in msg) == fill == ("fft_padding" not in msg)


# ---------------------------------------------------------------------------------------------
# who passes it on
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def spy(monkeypatch):
    """(edge_fill, edge_reach, the data's x size) of each decon call"""
    seen = []
    for name in ("lucy", "lucy_omw"):
        real = getattr(rl, name)

        def wrapped(im, *a, _real=real, **k):
            seen.append((k.get("edge_fill"), k.get("edge_reach"), im.shape[-1]))
            return _real(im, *a, **k)

        monkeypatch.setattr(rl, name, wrapped)
    return seen


def _data(k, shape=SHAPE):
    a = H.frame(k, shape)
    a[:, :, :5] = 0
    a[:, 10:, -4:] = 0
    return a


def _files(tmp_path, zarr, n=1, shape=SHAPE, data=_data):
    """files, and a PSF wider along x than along y"""
    from petakit5d.io import write_tiff

    fns = H.make(tmp_path, n, lambda k: data(k, shape), ext=".zarr" if zarr else ".tif",
                 block=(16, 16, 16))  # fmt: skip
    psf = tmp_path / "psf" / "psf.tif"
    p = beads(
        (21, 21, 21), np.array([[10.0, 10.0, 8.7], [10.0, 10.0, 11.3]]), (1.5, 1.2), 3000.0, 100.0
    )
    os.remove(psf)
    write_tiff(np.floor(p).astype(np.uint16), str(psf))
    return fns, str(psf)


def _border(tmp_path, folder, erosion=0):
    psf = L.border_psf(str(tmp_path / "psf" / "psf.tif"), str(folder), dz_psf=H.DZ, dz=H.DZ)
    return L.border_size(psf.shape, erosion)


@pytest.mark.parametrize("large", [None, "inmemory", "inplace"])
@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("mode", [None, "none", "mean"])
def test_decon_file_passes_it_on(spy, tmp_path, monkeypatch, large, method, mode):
    from petakit5d.decon.block import decon_zarr_block  # noqa: F401 (its registry entry)
    from petakit5d.io import read_tiff, read_zarr

    monkeypatch.setattr(E, "one_x_batch", lambda *a, **k: False)
    (fn,), _ = _files(tmp_path, large == "inplace")
    kw = {} if large is None else {
        "large_file": True, "large_method": large, "batch_size": (16, 24, 24),
        "block_size": (16, 16, 16), "save_zarr": large == "inplace",
    }  # fmt: skip
    kw |= {} if mode is None else {"edge_fill": mode}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H.decon_file([fn], str(tmp_path / "out"), str(tmp_path), gpu_job=False, rl_method=method,
                     decon_iter=2, edge_erosion=0, **kw)  # fmt: skip
    assert spy
    on = mode == "mean"
    assert {s[0] == "mean" for s in spy} == {on}
    if large and on:
        # (the file's border along x, not y's nor each batch's guess)
        b = _border(tmp_path, tmp_path / "check")
        assert b[2] != b[1] and {s[1] for s in spy} == {b[2]}
    out = tmp_path / "out" / os.path.basename(fn)
    got = np.asarray((read_zarr if large == "inplace" else read_tiff)(str(out)))
    assert got.any() and not got[_data(0) == 0].any()


def _in_place(tmp_path, name, fn, psf, batch=(64, 64, 128), **kw):
    from petakit5d.io import read_zarr

    out = tmp_path / name
    L.decon_large_in_place(
        fn, H.XY, H.DZ, str(out), psf, dz_psf=H.DZ, decon_iter=2, rl_method="omw", background=H.BG,
        edge_erosion=0, batch_size=batch, block_size=(16, 32, 32), parse_cluster=False,
        **kw,
    )  # fmt: skip
    return np.asarray(read_zarr(str(out / os.path.basename(fn))))


def test_the_in_place_decon_takes_one_x_batch(spy, tmp_path, monkeypatch, capsys):
    shape = (20, 40, 200)
    (fn,), psf = _files(tmp_path, True, shape=shape)
    today = _in_place(tmp_path, "off", fn, psf)
    n = len(spy)
    assert n > 1 and all(s[2] < 200 for s in spy)
    spy.clear()
    one = _in_place(tmp_path, "one", fn, psf, edge_fill="mean")
    assert len(spy) == 1 and spy[0][2] == 200
    assert "x in 1 batch, filled" in capsys.readouterr().out
    # above the limit: the usual batches, each filled and padded; nearly the same result
    with monkeypatch.context() as m:
        m.setattr(E, "ONE_X_BATCH", 1.1)
        spy.clear()
        cut = _in_place(tmp_path, "cut", fn, psf, edge_fill="mean")
    assert len(spy) == n and {s[0] for s in spy} == {"mean"}
    assert f"x in {n} batches, filled" in capsys.readouterr().out
    d = np.abs(one.astype(int) - cut)
    assert d.sum() < 2e-3 * one.sum() and d.sum() < 0.1 * np.abs(one.astype(int) - today).sum()
    # without the fill the batches stay
    spy.clear()
    again = _in_place(tmp_path, "off2", fn, psf, edge_fill="none")
    assert len(spy) == n and again.tobytes() == today.tobytes()


def test_the_block_tasks_records(monkeypatch, tmp_path):
    """on: the record holds the mode, the reach and the batches; off: a record as before"""
    from petakit5d.jobs import framework

    (fn,), psf = _files(tmp_path, True)
    tasks = []

    def fake(inputs, outputs, ts, **k):
        tasks.extend(ts)
        return [False] * len(list(outputs))

    monkeypatch.setattr(framework, "run_tasks", fake)
    got = {}
    for mode in (None, "none", "mean"):
        tasks.clear()
        with pytest.raises(L.DeconLargeError):
            L.decon_large_in_place(fn, H.XY, H.DZ, str(tmp_path / f"d{mode}"), psf, dz_psf=H.DZ,
                                   batch_size=(16, 24, 24), block_size=(16, 16, 16),
                                   parse_cluster=False, edge_fill=mode)  # fmt: skip
        got[mode] = [t.record()["kwargs"] for t in tasks]
    keys = {"edge_fill", "edge_reach", "edge_zeros"}
    assert all(not keys & set(r) for r in got[None] + got["none"])
    assert len(got[None]) == len(got["none"]) > 0
    x = _border(tmp_path, tmp_path / "check")[2]
    want = ("mean", x, "empty")
    assert all((r["edge_fill"], r["edge_reach"], r["edge_zeros"]) == want for r in got["mean"])


@pytest.mark.parametrize("mode", [None, "none", "mean", "lines"])
def test_the_datasets_function_strings_carry_it(tmp_path, monkeypatch, mode):
    from petakit5d.decon import dataset as D

    (fn,), psf = _files(tmp_path, False)
    seen = []
    real = D._Loop._func_str
    monkeypatch.setattr(
        D._Loop, "_func_str", lambda self, *a, **k: seen.append(real(self, *a, **k)) or seen[-1]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset([os.path.dirname(fn) + "/"], channel_patterns=["tile"], psf_fullpaths=[psf],
                        dz=H.DZ, dz_psf=H.DZ, parse_cluster=False, edge_fill=mode,
                        gpu_job=False)  # fmt: skip
    assert seen
    for s in seen:
        assert s.endswith(f",'edgeFill','{mode}')") == ("'edgeFill'" in s) == (mode is not None)
        assert D.frame_task(s).kwargs.get("edge_fill") == mode


def test_a_dataset_resumed_with_the_other_setting(tmp_path):
    """files finished before the switch are kept as they are, the others are made with the new
    setting, and none is mixed: also one of which a run with the first setting left its
    temporary zarr and the flags of its finished blocks behind"""
    from petakit5d.decon.dataset import decon_dataset
    from petakit5d.io import read_zarr

    fns, psf = _files(tmp_path, True, n=3)
    d = os.path.dirname(fns[0]) + "/"

    def run(name, mode, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            decon_dataset([d], result_dir_name=name, channel_patterns=["tile"],
                          psf_fullpaths=[psf], dz=H.DZ, dz_psf=H.DZ, background=H.BG,
                          rl_method="omw", decon_iter=2, edge_erosion=0, large_file=True,
                          large_method="inplace", zarr_file=True, save_zarr=True,
                          batch_size=(16, 24, 24), block_size=(16, 16, 16), parse_cluster=False,
                          edge_fill=mode, gpu_job=False, **kw)  # fmt: skip
        return [Path(d) / name / os.path.basename(f) for f in fns]

    def voxels(paths):
        return [np.asarray(read_zarr(str(p))).tobytes() for p in paths]

    off, on = voxels(run("off", None)), voxels(run("on", "mean"))
    assert all(a != b for a, b in zip(off, on, strict=True))
    for first, second, a, b in ((None, "mean", off, on), ("mean", None, on, off)):
        out = run(f"mix{first}", first)
        import shutil

        # (as a dead run leaves them: another uuid's)
        shutil.move(out[1], f"{out[1]}_dead")
        flags = out[1].parent / "zarr_flag" / f"{out[1].stem}_dead"
        flags.mkdir(parents=True)
        for k in range(60):
            (flags / f"blocks_{k + 1}_{min(k + 5, 60)}.mat").write_bytes(b"")
        kept = {p: os.stat(p / ".zarray").st_mtime_ns for p in (out[0], out[2])}
        run(f"mix{first}", second)
        assert voxels(out) == [a[0], b[1], a[2]]
        assert all(os.stat(p / ".zarray").st_mtime_ns == t for p, t in kept.items())


# ---------------------------------------------------------------------------------------------
# data without empty edges, and the decision for a whole file
# ---------------------------------------------------------------------------------------------


def _full(k, shape=SHAPE):
    a = H.frame(k, shape)
    return np.maximum(a, 1).astype(a.dtype)


@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_data_without_empty_edges_are_deconvolved_as_without_the_option(method, dtype):
    a = np.maximum(scene((20, 34, 60)), 1).astype(dtype)
    a[3:5, 4:9, 20:40] = 0  # (zeros inside are no edge)
    a[7] = a[:, 11] = 0  # (nor are rows without data)
    assert not E.has_empty_edges(a)
    kw = {"save_16bit": False, "edge_erosion": 2}
    assert _run(a, method, edge_fill="mean", **kw).tobytes() == _run(a, method, **kw).tobytes()
    # what the file has counts, not the batch: a batch of a filled file is padded all the same
    padded = _run(a, method, edge_fill="mean", edge_zeros="empty", **kw)
    assert padded.tobytes() != _run(a, method, **kw).tobytes()
    for x in (0, -1):
        b = a.copy()
        b[2, 3, x] = 0
        assert E.has_empty_edges(b) and E.has_empty_edges(b[2]) and not E.has_empty_edges(b[1])
    with pytest.raises(E.EdgeFillError):
        _run(a, method, edge_fill="mean", edge_zeros="none")


@pytest.mark.parametrize("large", [None, "inmemory", "inplace"])
def test_a_tile_without_empty_edges_stays_as_it_is(spy, tmp_path, monkeypatch, capsys, large):
    from petakit5d.decon.block import decon_zarr_block  # noqa: F401 (its registry entry)

    (fn,), _ = _files(tmp_path, large == "inplace", data=_full, shape=(20, 34, 70))
    monkeypatch.setattr(E, "ONE_X_BATCH", 1e9)
    kw = {} if large is None else {
        "large_file": True, "large_method": large, "batch_size": (32, 48, 48),
        "block_size": (16, 16, 16), "save_zarr": True,
    }  # fmt: skip
    from petakit5d.io import read_tiff, read_zarr

    got, sizes = [], []
    for mode in ("none", "mean"):
        spy.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            H.decon_file([fn], str(tmp_path / mode), str(tmp_path), gpu_job=False, rl_method="omw",
                         decon_iter=2, edge_erosion=0, edge_fill=mode, **kw)  # fmt: skip
        out = tmp_path / mode / f"{Path(fn).stem}{'.tif' if large is None else '.zarr'}"
        got.append(np.asarray((read_tiff if large is None else read_zarr)(str(out))).tobytes())
        sizes.append([s[2] for s in spy])
    assert got[0] == got[1] and sizes[0] == sizes[1]
    assert large is None or (len(sizes[0]) > 1 and "off for this file" in capsys.readouterr().out)


@pytest.mark.parametrize("nz", [1, 2, 3, 4, 7, 8, 15, 16, 17, 40])
@pytest.mark.parametrize("ny", [1, 2, 5, 8, 16, 17, 28, 32, 33])
def test_the_places_are_spread_over_z_and_y(nz, ny):
    _spread((nz * 256 - 100, ny * 256 - 7, 90), nz, ny)


@pytest.mark.parametrize("im", [(512, 4096, 90), (1000, 8000, 90), (2000, 8100, 90)])
def test_the_places_of_an_even_number_of_z_chunks(im):
    _spread(im, -(-im[0] // 256), -(-im[1] // 256))


def _spread(im, nz, ny):
    """every chunk along z is looked at (of more than 16, 16 evenly spaced), and along y"""
    b = E.sample_places(im, (256, 256, 256), 2)
    assert len(b) == len(set(b)) == min(E.SAMPLES, nz * ny)
    for axis, n in ((0, nz), (1, ny)):
        got = sorted({q[axis] // 256 for q in b})
        if n <= E.SAMPLES:
            assert got == list(range(n))
        else:
            assert len(got) == E.SAMPLES and got[0] <= n / E.SAMPLES
            assert got[-1] >= n - 1 - n / E.SAMPLES
            assert max(np.diff(got)) - min(np.diff(got)) <= 1
    y = np.unique([q[1] for q in b], return_counts=True)[1]
    assert max(y) - min(y) <= 1  # (each y as often)


def test_the_places_looked_at():
    # a stitched volume's: 16 of 84 chunk columns, over all of y and z, all of x
    im = (767, 7147, 1441)
    b = E.sample_places(im, (256, 256, 256), 2)
    assert len(b) == len(set(b)) == E.SAMPLES and all((q[2], q[5]) == (0, 1441) for q in b)
    assert {q[0] for q in b} == {0, 256, 512} and min(q[1] for q in b) < 700
    assert max(q[4] for q in b) > 6400 and all(q[3] <= 767 and q[4] <= 7147 for q in b)
    assert sum((q[3] - q[0]) * (q[4] - q[1]) for q in b) < 0.2 * im[0] * im[1]
    # a small file: everything, once
    im = (150, 300, 90)
    seen = np.zeros(im[:2], int)
    for z0, y0, _, z1, y1, _ in E.sample_places(im, (16, 100, 16), 2):
        seen[z0:z1, y0:y1] += 1
    assert (seen == 1).all()
    # a wide one: no more memory than SAMPLE_BYTES a place
    for q in E.sample_places((349, 5312, 22202), (256, 256, 256), 2):
        assert (q[3] - q[0]) * (q[4] - q[1]) * 22202 * 2 <= E.SAMPLE_BYTES


@pytest.mark.parametrize("large", ["inplace", "inmemory"])
def test_the_file_decides_for_all_its_batches(spy, tmp_path, monkeypatch, large):
    """scattered zeros in one part of the file only: the batches' own shares lie on both sides of
    the limit, and every batch still does the same"""
    monkeypatch.setattr(E, "one_x_batch", lambda *a, **k: False)
    shape = (20, 128, 70)

    def some(share):
        def data(k, shape=shape):
            a = _full(k, shape)
            a[:, 64:, 1:-1][CounterRNG(5, "z").uniform((20, 64, 68)) < share] = 0
            a[:, :, :5] = 0
            return a

        return data

    asked = []
    real = E.scan
    monkeypatch.setattr(
        E, "scan", lambda d, t=None, zeros=None: asked.append((zeros, r := real(d, t, zeros)))
        or r
    )  # fmt: skip
    warned = []  # (the helper of the in-memory run hides the warnings)
    warn = E._warn_real
    monkeypatch.setattr(E, "_warn_real", lambda *a: warned.append(a) or warn(*a))
    for share, zeros in ((0.0015, "empty"), (0.02, "real")):
        d = tmp_path / zeros
        d.mkdir()
        (fn,), psf = _files(d, large == "inplace", shape=shape, data=some(share))
        a = some(share)(0)
        own = {real(v).fill for v in (a[:, :50], a[:, 70:])}
        assert own == {True, False}  # (by themselves they would differ)
        asked.clear()
        warned.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if large == "inplace":
                _in_place(d, "out", fn, psf, edge_fill="mean")
            else:
                H.decon_file([fn], str(d / "out"), str(d), gpu_job=False, rl_method="omw",
                             decon_iter=2, edge_erosion=0, edge_fill="mean", large_file=True,
                             large_method="inmemory", batch_size=(64, 64, 64),
                             block_size=(16, 32, 32), save_zarr=True)  # fmt: skip
        assert len(asked) > 1 and {q[0] for q in asked} == {zeros}
        assert {q[1].fill for q in asked} == {zeros == "empty"}
        assert len(warned) == (zeros == "real")


# ---------------------------------------------------------------------------------------------
# a controller that runs again
# ---------------------------------------------------------------------------------------------


def _dying(monkeypatch, after):
    """each batch's decon counted; the job dies after ``after`` of them (None: never)"""
    real, n = L._rl_batch, [0]

    def rb(*a, **k):
        n[0] += 1
        if after is not None and n[0] > after:
            raise RuntimeError("the job died")
        return real(*a, **k)

    monkeypatch.setattr(L, "_rl_batch", rb)
    return n


def _once(monkeypatch):
    """the framework's tasks run once, in this process, and a failed one stays failed (as in a
    controller whose job ends)"""
    from petakit5d.jobs import framework
    from petakit5d.jobs.tasks import run_record

    def run(inputs, outputs, tasks, **k):
        for o, t in zip(outputs, tasks, strict=True):
            if not os.path.exists(o):
                try:
                    run_record(t.record())
                except RuntimeError:
                    break
        return [os.path.exists(o) for o in outputs]

    monkeypatch.setattr(framework, "run_tasks", run)


def test_a_controller_that_runs_again_makes_the_same_batches(tmp_path, monkeypatch):
    """finished blocks are known by their numbers only: a later try on another machine takes the
    same batches, so no block of the result is left out"""
    (fn,), psf = _files(tmp_path, True, shape=LONG)
    _once(monkeypatch)
    want = _in_place(tmp_path, "ref", fn, psf, edge_fill="mean")
    with monkeypatch.context() as m:
        _machine(m, 0.001, 0)
        _dying(m, 7)
        with pytest.raises(L.DeconLargeError):
            _in_place(tmp_path, "out", fn, psf, edge_fill="mean", uuid="u1")
    flags = tmp_path / "out" / "zarr_flag"
    assert list(flags.glob(f"{Path(fn).stem}_u1_????????/blocks_*.mat"))
    with monkeypatch.context() as m:
        _machine(m, 1e6, 8)
        n = _dying(m, None)
        got = _in_place(tmp_path, "out", fn, psf, edge_fill="mean", uuid="u1")
    assert got.tobytes() == want.tobytes() and 0 < n[0]
    assert not list(flags.glob("*_u1_*"))


def test_the_in_memory_decon_takes_one_x_batch_or_the_usual_ones(spy, tmp_path, monkeypatch):
    """all of x or not by the rule; a batch that runs out of GPU memory is the usual error"""
    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    (fn,), _ = _files(tmp_path, False, shape=(20, 100, 200))

    def run(name):
        spy.clear()
        H.decon_file([fn], str(tmp_path / name), str(tmp_path), gpu_job=False, rl_method="omw",
                     decon_iter=2, edge_erosion=0, edge_fill="mean", large_file=True,
                     large_method="inmemory", batch_size=(64, 64, 128), block_size=(16, 16, 16),
                     save_zarr=True)  # fmt: skip
        return [s[2] for s in spy]

    one = run("one")
    assert set(one) == {200} and len(one) > 1
    with monkeypatch.context() as m:
        m.setattr(E, "ONE_X_BATCH", 1.1)
        assert max(run("cut")) < 200

    def full(*a, **k):
        raise GPUOutOfMemoryError("parallel:gpu:array:OOM", "no room")

    monkeypatch.setattr(L, "_rl_batch", full)
    with pytest.raises(GPUOutOfMemoryError):
        run("full")
    assert not (tmp_path / "full" / f"{Path(fn).stem}.zarr").exists()


def test_the_read_aheads_room_counts_the_padding(monkeypatch):
    from petakit5d.decon import file as FR

    im = (10, 10, 100)
    n = np.prod(FP.padded_shape(im, E.x_pads(im, None, 128)))
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 2 * 38 * n - 1)

    def room(edge_fill, gpu_spectra="full"):
        return FR.gpu_has_room(im, "omw", None, gpu_spectra, edge_fill)

    assert room(None) and room("none") and not room("mean")
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 2 * 38 * n)
    assert room("mean")
