"""The decon's line fill (``edge_fill='lines'``; parity row DC5) on a GPU: the CPU's bytes, the
decon beside the CPU's, the large-file decon and its memory rule. Without a GPU:
``tests/decon/test_edge_lines.py``."""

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
import test_edge_lines as T  # noqa: E402
from test_gpu_edge_fill import _gpu, gpu  # noqa: E402, F401 (the fixture)

BIG = (64, 150, 200)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype, n", [(np.uint16, 200), (np.float32, 60), (np.float64, 60)])
def test_the_fill_is_the_cpus(gpu, dtype, n):  # noqa: F811
    import cupy as cp

    for k in range(n):
        a, q = T.small(k, dtype)
        want, filled = T.compiled(a, q)
        got, on = T.compiled(cp.asarray(a), q)
        assert got.flags.c_contiguous and got.get().tobytes() == want.tobytes(), (k, q)
        assert on == filled


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("slope", [0.0, 2.33, -0.54])
@pytest.mark.parametrize("real", [False, True])
def test_the_fill_of_a_volume_is_the_cpus(gpu, dtype, slope, real):  # noqa: F811
    import cupy as cp

    a = T._stitched(1, BIG).astype(dtype)
    lines = E.Lines((20, 25, 40), slope=slope)
    pads = E.line_pads(BIG, None, lines)
    want, _ = E.pad_lines(a, pads, lines, C.BG, real)
    got, _ = E.pad_lines(cp.asarray(a), pads, lines, C.BG, real)
    assert got.get().tobytes() == want.tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("use_mex", [None, True])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_the_decon_is_the_cpus(gpu, method, use_mex, dtype):  # noqa: F811
    a = C.scene().astype(dtype)
    a[:, :, :30] = a[5:9, 20:26, 80:] = 0
    off = _gpu(a, method, use_mex=use_mex)
    for ero in (0, 3):
        on = _gpu(a, method, use_mex=use_mex, edge_fill="lines", edge_erosion=ero)
        want = C._run(a, method, save_16bit=False, edge_fill="lines", edge_erosion=ero)
        assert np.linalg.norm(on - want) < 1e-5 * np.linalg.norm(want)
        assert not on[a == 0].any() and on.tobytes() != off.tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("share", [0.04, 0.73])
def test_real_zeros_are_never_filled(gpu, share):  # noqa: F811
    import cupy as cp

    a = np.maximum(C.scene((20, 34, 60)), C.BG + 1).astype(np.uint16)
    a[C.CounterRNG(7, "zeros").uniform(a.shape) < share] = 0
    lines = E.Lines((9, 9, 9))
    pads = E.line_pads(a.shape, None, lines)
    with pytest.warns(UserWarning, match="not filled"):
        got, filled = E.padded_and_filled(cp.asarray(a), pads, lines, C.BG)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want, _ = E.padded_and_filled(a, pads, lines, C.BG)
    assert not filled and got.get().tobytes() == want.tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_a_cameras_defects_are_those_of_the_cpu(gpu, dtype):  # noqa: F811
    import cupy as cp

    for kind in ("a column", "pixels", "too many pixels", "scattered beside a column"):
        a = T._with_defects(kind).astype(dtype)
        assert E._defect_zeros(cp.asarray(a)) == E._defect_zeros(a) > 0
        assert E._defect_zeros(cp.asarray(a[:15])) == 0
    a = T._with_defects("a column").astype(dtype)
    lines = E.Lines((9, 9, 9))
    pads = E.line_pads(a.shape, None, lines)
    got, filled = E.padded_and_filled(cp.asarray(a), pads, lines, C.BG)
    assert filled and got.get().tobytes() == E.padded_and_filled(a, pads, lines, C.BG)[0].tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("zeros", ["real", "empty"])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_without_a_background_the_pads_are_those_of_the_cpu(gpu, dtype, zeros):  # noqa: F811
    import cupy as cp

    a = C.scene((20, 34, 60)).astype(dtype)
    a[:, 12:20] = a[:, :, 41:] = 0
    a[3, 4, 5] = 65535
    lines = E.Lines((8, 16, 24), slope=1.5)
    pads = E.line_pads(a.shape, None, lines)
    want = E.padded_and_filled(a, pads, lines, 0, 2, zeros)
    got = E.padded_and_filled(cp.asarray(a), pads, lines, 0, None, zeros)
    assert got[1] == want[1] and got[0].get().tobytes() == want[0].tobytes()
    for nx in (3, 17, 18):  # (rows without data are no defects)
        b = np.full((20, 12, nx), 7, dtype)
        b[:, 4:6] = b[:, :, nx // 2] = 0
        assert E._defect_zeros(cp.asarray(b)) == E._defect_zeros(b) == 200


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_without_a_background_zeros_are_real(gpu, method):  # noqa: F811
    a = C.scene((20, 34, 60))
    a[:, 12:20] = 0
    for background in (0, None):
        with pytest.warns(E.EdgeFillWarning, match="No background is subtracted"):
            got = _gpu(a, method, edge_fill="lines", background=background)
        real = _gpu(a, method, edge_fill="lines", background=background, edge_zeros="real")
        assert got.tobytes() == real.tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("large", ["inplace", "inmemory"])
@pytest.mark.parametrize("spectra", ["full", "half"])
def test_the_large_file_decon(gpu, tmp_path, monkeypatch, large, spectra):  # noqa: F811
    """within a count of the CPU's, in one batch along x and in more"""
    (fn,) = H.make(tmp_path, 1, lambda k: T._stitched(k, BIG))

    def run(name, gpu_job, **kw):
        H.decon_file([fn], str(tmp_path / name), str(tmp_path), gpu_job=gpu_job, large_file=True,
                     large_method=large, save_zarr=True, batch_size=(64, 128, 160),
                     block_size=(16, 32, 32), rl_method="omw", edge_erosion=2,
                     edge_fill="lines", **kw)  # fmt: skip
        return io.read_zarr(str(tmp_path / name / os.path.basename(fn))).astype(int)

    cpu = run("cpu", False)
    one = run("one", True, gpu_spectra=spectra)
    assert cpu.any() and np.abs(one - cpu).max() <= 1 and np.mean(one != cpu) < 1e-3
    monkeypatch.setattr(E, "ONE_X_BATCH", 0)
    cut = run("cut", True, gpu_spectra=spectra)
    assert np.abs(cut - one).sum() < 5e-3 * one.sum()


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["omw", "simplified"])
def test_the_fill_needs_no_more_memory_than_the_decon(gpu, method):  # noqa: F811
    """the peak of the pool with 'lines' is that of a decon of the padded size without it"""
    import cupy as cp

    from petakit5d.gpu import memory

    a = np.maximum(C.scene((60, 200, 260)), 1).astype(np.uint16)
    lines = E.reach_of("lines", None, C._psf())
    big = np.pad(a, E.line_pads(a.shape, None, lines), mode="symmetric")

    def peak(im, **kw):
        memory.release_cached(plans=True)
        rl_gpu.clear_otf_cache()
        _gpu(im, method, **kw)
        return cp.get_default_memory_pool().total_bytes()

    _gpu(a, method, edge_fill="lines")
    assert peak(a, edge_fill="lines") <= 1.1 * peak(big, fft_padding="none")
