"""The spectra of the GPU decon's FFTs (``gpu_spectra``, parity row DC4) on a GPU: what each
default runs, that 'full' is the decon without the option bit for bit, and the size of half
spectra's difference. Without a GPU: ``tests/decon/test_gpu_spectra.py``."""

from __future__ import annotations

import os

import gpu_io_helpers as H
import numpy as np
import pytest

from petakit5d import io
from petakit5d.decon import rl_gpu

BIG = (64, 150, 130)


@pytest.fixture
def gpu(monkeypatch):
    return H.gpu_setup(monkeypatch, H.zarr_usable)


@pytest.fixture
def paths(monkeypatch):
    """use_mex of each decon that ran on the GPU"""
    seen = []
    real = rl_gpu._decon

    def decon(method, im, psfs, n_iter, kw):
        seen.append(kw.get("use_mex"))
        return real(method, im, psfs, n_iter, kw)

    monkeypatch.setattr(rl_gpu, "_decon", decon)
    return seen


def _run(tmp_path, name, fn, large, **kw):
    out = str(tmp_path / name)
    if large:
        kw = {"large_file": True, "large_method": large, "save_zarr": True,
              "batch_size": (32, 64, 64), "block_size": (16, 32, 32), **kw}  # fmt: skip
    H.decon_file([fn], out, str(tmp_path), gpu_job=True, **kw)
    base = os.path.join(out, os.path.basename(fn))
    return io.read_zarr(base) if large else io.read_tiff(base)


@pytest.mark.gpu
@pytest.mark.parametrize("save_16bit", [True, False], ids=["uint16", "single"])
@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("large", ["inplace", "inmemory", None])
def test_the_defaults_and_the_size_of_the_difference(gpu, tmp_path, paths, large, method,
                                                     save_16bit):  # fmt: skip
    (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, BIG), ext=".zarr" if large else ".tif")
    kw = {"rl_method": method, "save_16bit": save_16bit}
    got, ran = {}, {}
    for mode in (None, "half", "full"):
        paths.clear()
        got[mode] = _run(tmp_path, str(mode), fn, large, gpu_spectra=mode, **kw)
        ran[mode] = set(paths)
    default = "half" if method == "omw" else "full"
    assert ran == {None: {True if default == "half" else None}, "half": {True}, "full": {None}}
    assert got[None].any() and got[None].tobytes() == got[default].tobytes()
    a, b = got["half"], got["full"]
    d = np.abs(a.astype(np.float64) - b)
    if save_16bit:
        assert a.dtype == np.uint16 and d.max() <= 1 and np.mean(d > 0) < 1e-4
    else:
        assert 0 < np.linalg.norm(d) < 1e-5 * np.linalg.norm(b.astype(np.float64))


@pytest.mark.gpu
def test_data_the_half_spectrum_kernels_do_not_take_run_on_full_spectra(gpu, tmp_path, paths):
    # double data: 'half' falls back to the loop instead of failing
    (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, BIG).astype(np.float64))
    a = _run(tmp_path, "half", fn, "inplace", gpu_spectra="half")
    b = _run(tmp_path, "full", fn, "inplace", gpu_spectra="full")
    assert set(paths) == {None} and a.any() and a.tobytes() == b.tobytes()
