"""The empty x edges of the decon (``edge_fill``, ``petakit5d.decon.edges``; parity row DC5) on a
GPU: the CPU's fill and guard voxel for voxel, the decon with and without it, and the large-file
decon's one x batch. Without a GPU: ``tests/decon/test_edge_fill.py``."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import gpu_io_helpers as H
import numpy as np
import pytest

from petakit5d import io
from petakit5d.decon import edges as E
from petakit5d.decon import rl_gpu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decon"))

import test_edge_fill as C  # noqa: E402

BIG = (64, 150, 200)


@pytest.fixture
def gpu(monkeypatch):
    from petakit5d.decon import rl
    from petakit5d.gpu import memory

    yield H.gpu_setup(monkeypatch, H.zarr_usable)
    # (the decon keeps its OTFs and FFT plans between tasks: not for the next test files)
    rl.clear_otf_cache()
    rl_gpu.clear_otf_cache()
    memory.release_cached(plans=True)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("reach", [7, 40])
@pytest.mark.parametrize("bg", [C.BG, 2.5, 0, 131.0])
def test_the_fill_is_the_cpus(gpu, dtype, reach, bg):
    """rows without data, rows narrower than the mean's voxels and wider edges than the reach
    included (rows_data)"""
    import cupy as cp

    a = C.rows_data(dtype)
    if dtype != np.uint16:
        a = np.where(a > 0, a + dtype(0.37), a).astype(dtype)
        a[2, 5, 50] = np.nan
    r, g = E.scan(a), E.scan(cp.asarray(a))
    assert r.fill and g.fill
    np.testing.assert_array_equal(g.first.get(), r.first)
    np.testing.assert_array_equal(g.last.get(), r.last)
    for pads in (E.x_pads(a.shape, ((0, 2), (0, 3), (0, 0)), reach), ((0, 0), (0, 1), (95, 3))):
        x = E.pad_filled(a, pads, r, reach, bg)
        y = E.pad_filled(cp.asarray(a), pads, g, reach, bg)
        assert y.flags.c_contiguous and y.get().tobytes() == x.tobytes()
    x = E.pad_filled(a[0], ((0, 1), (4, 9)), E.scan(a[0]), reach, bg)
    y = E.pad_filled(cp.asarray(a[0]), ((0, 1), (4, 9)), E.scan(cp.asarray(a[0])), reach, bg)
    assert y.get().tobytes() == x.tobytes()


@pytest.mark.gpu
def test_the_guard_is_the_cpus(gpu):
    import cupy as cp

    a = C.rows_data()
    u = C.CounterRNG(3, "zeros").uniform(a.shape)
    gap = a.copy()
    gap[:, :, 40:56] = 0
    few, many, clipped = a.copy(), a.copy(), np.maximum(a.astype(int) - 130, 0).astype(np.uint16)
    few[u < 0.0005] = many[u < 0.004] = 0
    for v, fill in ((gap, True), (few, True), (many, False), (clipped, False)):
        got = [E._scan_host(v, 2)[2:], E._scan_gpu(cp.asarray(v))[2:]]
        assert got[0] == got[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert E.scan(cp.asarray(v)).fill is fill


def _gpu(im, method, **kw):
    p = C._psf()
    kw = {"background": C.BG, "save_16bit": False, **kw}
    if method == "omw":
        return rl_gpu.decon_lucy_omw(im, p, p, 2, **kw).decon
    return rl_gpu.decon_lucy(im, p, 5, **kw).decon


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("use_mex", [None, True])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_the_decon_is_the_cpus(gpu, method, use_mex, dtype):
    a = C.scene().astype(dtype)
    a[:, :, :30] = 0
    off = _gpu(a, method, use_mex=use_mex)
    assert off.tobytes() == _gpu(a, method, use_mex=use_mex, edge_fill="none").tobytes()
    for ero in (0, 3):
        on = _gpu(a, method, use_mex=use_mex, edge_fill="mean", edge_erosion=ero)
        want = C._run(a, method, save_16bit=False, edge_fill="mean", edge_erosion=ero)
        assert np.linalg.norm(on - want) < 1e-5 * np.linalg.norm(want)
        assert not on[a == 0].any() and on.tobytes() != off.tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("large", ["inplace", "inmemory"])
@pytest.mark.parametrize("spectra", ["full", "half"])
def test_the_large_file_decon(gpu, tmp_path, monkeypatch, large, spectra):
    """one x batch and today's batches, filled: within a count or two of the CPU's"""

    def data(k):
        a = H.frame(k, BIG)
        a[:, :, :17] = 0
        a[:, 80:, -9:] = 0
        return a

    (fn,) = H.make(tmp_path, 1, data)
    seen = []
    real = rl_gpu._decon

    def decon(method, im, psfs, n_iter, kw):
        seen.append((im.shape[-1], kw.get("edge_fill"), kw.get("use_mex")))
        return real(method, im, psfs, n_iter, kw)

    monkeypatch.setattr(rl_gpu, "_decon", decon)

    def run(name, gpu_job, **kw):
        seen.clear()
        H.decon_file([fn], str(tmp_path / name), str(tmp_path), gpu_job=gpu_job, large_file=True,
                     large_method=large, save_zarr=True, batch_size=(64, 128, 160),
                     block_size=(16, 32, 32), rl_method="omw", edge_erosion=2, **kw)  # fmt: skip
        return io.read_zarr(str(tmp_path / name / os.path.basename(fn))).astype(int)

    on = {"edge_fill": "mean", "gpu_spectra": spectra}
    cpu = run("cpu", False, edge_fill="mean")
    one = run("one", True, **on)
    assert seen and {s[0] for s in seen} == {200} and {s[1] for s in seen} == {"mean"}
    assert {s[2] for s in seen} == {True if spectra == "half" else None}
    assert cpu.any() and np.abs(one - cpu).max() <= 1 and np.mean(one != cpu) < 1e-3
    monkeypatch.setattr(E, "ONE_X_BATCH", 0)
    cut = run("cut", True, **on)
    assert max(s[0] for s in seen) < 200
    assert np.abs(cut - one).sum() < 5e-3 * one.sum()


@pytest.mark.gpu
def test_tiles_without_empty_edges_stay_as_they_are(gpu):
    import cupy as cp

    a = np.maximum(C.scene((20, 34, 60)), 1).astype(np.uint16)
    assert not E.has_empty_edges(cp.asarray(a))
    for m in ("omw", "simplified"):
        assert _gpu(a, m, edge_fill="mean").tobytes() == _gpu(a, m).tobytes()
        assert _gpu(a, m, edge_fill="mean", edge_zeros="empty").tobytes() != _gpu(a, m).tobytes()
    a[3, 4, -1] = 0
    assert E.has_empty_edges(cp.asarray(a))


def _large(tmp_path, name, fn):
    H.decon_file([fn], str(tmp_path / name), str(tmp_path), gpu_job=True, large_file=True,
                 large_method="inplace", save_zarr=True, batch_size=(64, 128, 160),
                 block_size=(16, 32, 32), rl_method="omw", edge_erosion=2,
                 edge_fill="mean", gpu_spectra="full")  # fmt: skip
    return io.read_zarr(str(tmp_path / name / os.path.basename(fn)))


def _stitched(k):
    a = H.frame(k, BIG)
    a[:, :, :17] = 0
    return a


@pytest.mark.gpu
def test_three_files_after_a_large_allocation_are_each_alone(gpu, tmp_path):
    """most of the GPU's memory held by this process's pool, half of it in use: the batches and the
    voxels stay"""
    import cupy as cp

    from petakit5d.gpu import memory

    fns = H.make(tmp_path, 3, _stitched)
    alone = []
    for k, f in enumerate(fns):
        memory.release_cached(plans=True)
        alone.append(_large(tmp_path, f"a{k}", f).tobytes())
    n = int(memory.available_bytes() * 0.4)
    held, cached = cp.zeros(n, cp.uint8), cp.zeros(n, cp.uint8)
    del cached
    assert [_large(tmp_path, "series", f).tobytes() for f in fns] == alone
    assert held.size == n


@pytest.mark.gpu
def test_a_batch_that_does_not_fit_is_the_usual_error(gpu, tmp_path, monkeypatch):
    """no other batches: the error of a usual batch, with half spectra in its advice"""
    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    (fn,) = H.make(tmp_path, 1, _stitched)
    sizes = []

    def decon(method, im, psfs, n_iter, kw):
        sizes.append(im.shape[-1])
        raise GPUOutOfMemoryError("parallel:gpu:array:OOM", "no room")

    monkeypatch.setattr(rl_gpu, "_decon", decon)
    with pytest.raises(GPUOutOfMemoryError, match=r"gpu_spectra='half'.*smaller batch_size"):
        _large(tmp_path, "out", fn)
    assert set(sizes) == {200}
    assert not (tmp_path / "out" / os.path.basename(fn)).exists()


@pytest.mark.gpu
def test_the_read_ahead_asks_for_the_filled_decons_room(gpu, tmp_path, monkeypatch):
    from petakit5d.decon import file as FR

    fns = H.make(tmp_path, 2, lambda k: H.frame(k, (20, 40, 48)))
    asked = []
    monkeypatch.setattr(FR, "gpu_has_room", lambda *a: asked.append(a) is not None)
    H.decon_file(fns, str(tmp_path / "out"), str(tmp_path), gpu_job=True, rl_method="omw",
                 edge_fill="mean", gpu_spectra="half")  # fmt: skip
    assert len(asked) == 1 and asked[0][-2:] == ("half", "mean")
