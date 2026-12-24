"""The spectra of the GPU decon's FFTs (``gpu_spectra``, parity row DC4) on a GPU: what each
default runs, that 'full' is the decon without the option bit for bit, and the size of half
spectra's difference; and which axis they are halved along, by the size. Without a GPU:
``tests/decon/test_gpu_spectra.py``, ``test_gpu_memory_check.py``."""

from __future__ import annotations

import os

import gpu_io_helpers as H
import numpy as np
import pytest

from petakit5d import io
from petakit5d.decon import rl_gpu
from petakit5d.decon import spectra as SP
from petakit5d.gpu import io as gio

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


@pytest.fixture
def layouts(monkeypatch):
    """each decon that ran on the GPU: its FFT domain, whether its result is each layout's (bit for
    bit; the same call made directly on the host's data), and whether the two layouts differ"""
    seen = []
    real = rl_gpu._decon

    def bits(r):
        return (r.decon.host() if gio.is_result(r.decon) else r.decon).tobytes()

    def decon(method, im, psfs, n_iter, kw):
        host = im.array.get() if gio.is_tile(im) else np.array(im)
        r = real(method, im, psfs, n_iter, dict(kw))
        got, kw = bits(r), {**kw, "overlap_fcn": None}
        if kw["use_mex"]:
            a, b = (
                bits(real(method, host, psfs, n_iter, {**kw, "layout": v}))
                for v in ("matlab", "native")
            )
        else:
            a, b = bits(real(method, host, psfs, n_iter, {**kw, "layout": "matlab"})), None
        seen.append((host.shape, kw["use_mex"], got == a, got == b, a != b))
        return r

    monkeypatch.setattr(rl_gpu, "_decon", decon)
    return seen


@pytest.mark.gpu
@pytest.mark.parametrize("save_16bit", [True, False], ids=["uint16", "single"])
@pytest.mark.parametrize("ext", [".zarr", ".tif", "2d"])
@pytest.mark.parametrize(
    ("ny", "nx", "native"), [(125, 130, True), (126, 130, False), (126, 125, False),
                             (125, 135, False)],
)  # fmt: skip
def test_a_files_half_spectra_by_the_size(gpu, tmp_path, layouts, ext, save_16bit, ny, nx, native):
    """halved along x where y is odd and x even (layout 'native', bit for bit), else along y"""
    if ext == "2d":
        # (an image as rl_file's decon call asks for it: a file's decon makes no 2D back projector)
        f, args, kw = _direct((24, ny, nx), use_mex=True, save_16bit=save_16bit)
        with SP.by_size():
            assert f(args[0][12], args[1][10], args[2][10], 2, **kw).decon.any()
    else:
        (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, (48, ny, nx)), ext=ext)
        zarr = ext == ".zarr"
        H.decon_file([fn], str(tmp_path / "o"), str(tmp_path), gpu_job=True, save_zarr=zarr,
                     save_16bit=save_16bit)  # fmt: skip
        out = str(tmp_path / "o" / os.path.basename(fn))
        assert (io.read_zarr if zarr else io.read_tiff)(out).any()
    ((shape, use_mex, matlab_bits, native_bits, differ),) = layouts
    assert shape[-2:] == (ny, nx) and use_mex is True
    assert native_bits if native else matlab_bits
    if not save_16bit:  # (rounded to uint16, a small volume can be the same in both)
        assert differ and native_bits is native and matlab_bits is not native


@pytest.mark.gpu
@pytest.mark.parametrize("large", ["inplace", "inmemory"])
def test_a_large_files_batches_by_their_sizes(gpu, tmp_path, layouts, large):
    (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, (48, 125, 150)))
    out = _run(tmp_path, "o", fn, large, save_16bit=False, fft_padding="none",
               batch_size=(48, 150, 64), block_size=(16, 32, 32))  # fmt: skip
    assert out.any() and len(layouts) > 1
    for shape, use_mex, matlab_bits, native_bits, differ in layouts:
        native = SP.layout_by_size("omw", shape) == "native"
        assert use_mex is True and differ
        assert native_bits is native and matlab_bits is not native
    assert any(SP.layout_by_size("omw", s[0]) == "native" for s in layouts)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "kw", [{"gpu_spectra": "full"}, {"rl_method": "simplified"},
           {"rl_method": "simplified", "gpu_spectra": "half"}],
)  # fmt: skip
def test_full_spectra_and_rl_stay_as_they_are_at_an_odd_length(gpu, tmp_path, layouts, kw):
    (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, (48, 125, 130)), ext=".tif")
    assert _run(tmp_path, "o", fn, None, save_16bit=False, **kw).any()
    ((_, use_mex, matlab_bits, native_bits, _),) = layouts
    assert use_mex is (True if kw.get("gpu_spectra") == "half" else None)
    assert matlab_bits and not native_bits


def _direct(shape, **kw):
    """rl.decon_lucy_omw, its arguments and its keywords"""
    from petakit5d.decon import rl

    p = H.psf().astype(np.float32)
    kw = {"background": 100, "use_gpu": True, "fft_padding": "none", **kw}
    return rl.decon_lucy_omw, (H.frame(1, shape), p, p, 2), kw


@pytest.mark.gpu
def test_a_direct_call_keeps_the_mexs_layout_at_an_odd_length(gpu):
    f, args, kw = _direct((48, 125, 130), use_mex=True, save_16bit=False)
    a = f(*args, **kw).decon.tobytes()
    g = rl_gpu.decon_lucy_omw
    assert a == g(*args, layout="matlab", **kw).decon.tobytes()
    assert a != g(*args, layout="native", **kw).decon.tobytes()
    assert g(*args, layout="auto", **kw).decon.tobytes() != a


@pytest.mark.gpu
@pytest.mark.parametrize(
    "kw", [{}, {"edge_erosion": 3, "decon_offset": 2, "damp_factor": 2}, {"save_16bit": False}],
    ids=["plain", "all steps after it", "single"],
)  # fmt: skip
@pytest.mark.parametrize("shape", [(96, 225, 256), (96, 225, 245)], ids=["y odd", "y and x odd"])
def test_the_peak_memory_is_at_most_the_checks_figure(gpu, monkeypatch, shape, kw):
    from petakit5d.gpu import fft, memory

    f, args, call = _direct(shape, use_mex=True, **kw)
    needs, real = [], rl_gpu._check_memory
    monkeypatch.setattr(rl_gpu, "_check_memory", lambda n, c: needs.append(n) or real(n, c))
    rl_gpu.clear_otf_cache()
    fft.clear_plan_cache()
    memory.release_cached(plans=True)
    with memory.track_peak() as p, SP.by_size():
        f(*args, **call)
    layout = SP.layout_by_size("omw", shape)
    assert p.peak_above_start <= needs[0].total + (1 << 20)
    # (and the figure without the plan, what the choice of the GPU counts, is not lower)
    rule = {"use_mex": True, "mask": "edge_erosion" in kw, "layout": layout}
    assert needs[0].total <= rl_gpu.memory_need("omw", shape, **rule).total
    if shape[2] % 2 == 0:
        assert layout == "native" and needs[0].per_voxel < 28


@pytest.mark.gpu
def test_a_direct_call_in_the_overlap_function_keeps_the_mexs_layout(gpu, tmp_path, layouts):
    (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, (48, 125, 130)), ext=".tif")
    f, args, kw = _direct((48, 125, 130), use_mex=True, save_16bit=False)
    out = H.rl_decon_file(fn, "", str(tmp_path), use_gpu=True, save_16bit=False,
                          overlap_fcn=lambda: f(*args, **kw).decon)  # fmt: skip
    (_, _, *inner), (_, _, *outer) = layouts  # (matlab's bits, native's, whether they differ)
    assert inner == [True, False, True] and outer == [False, True, True]
    assert out.overlap_out.tobytes() == f(*args, **kw).decon.tobytes()


@pytest.mark.gpu
def test_a_dataset_with_an_odd_length_along_y(gpu, tmp_path, layouts):
    """decon_dataset: y 125, and y 123, which is padded to 125"""
    from petakit5d.decon import decon_dataset

    fns = H.make(tmp_path, 2, lambda k: H.frame(k, (48, 125 if k == 1 else 123, 130)), ext=".tif")
    folder = os.path.dirname(fns[0]) + "/"
    decon_dataset([folder], channel_patterns=["tile"], dz=H.DZ, dz_psf=H.DZ, xy_pixel_size=H.XY,
                  psf_fullpaths=[str(tmp_path / "psf" / "psf.tif")], background=H.BG, gpu_job=True,
                  parse_cluster=False, save_16bit=False, result_dir_name="decon")  # fmt: skip
    assert sorted(s[0][1] for s in layouts) == [123, 125]
    assert [s[1:] for s in layouts] == [(True, False, True, True)] * 2
    assert all(io.read_tiff(f"{folder}decon/{os.path.basename(f)}").any() for f in fns)


@pytest.mark.gpu
def test_calls_of_both_layouts_after_each_other_are_those_of_fresh_caches(gpu):
    """the kept OTFs and FFT plans of one layout or size are never taken for another's"""
    from petakit5d.gpu import fft

    y_odd, both, even, image = (24, 75, 80), (24, 75, 81), (24, 80, 75), (75, 80)
    p = H.psf().astype(np.float32)

    def call(shape, layout):
        q = p[10] if len(shape) == 2 else p
        im = H.frame(1, (24, *shape[-2:]))
        return rl_gpu.decon_lucy_omw(im[12] if len(shape) == 2 else im, q, q, 2, use_mex=True,
                                     background=100, use_gpu=True, fft_padding="none",
                                     save_16bit=False, layout=layout).decon.tobytes()  # fmt: skip

    def fresh(*c):
        rl_gpu.clear_otf_cache()
        fft.clear_plan_cache()
        return call(*c)

    kinds = [(s, v) for s in (y_odd, both, even, image) for v in ("matlab", "native")]
    want = {c: fresh(*c) for c in kinds}
    assert len(set(want.values())) == len(kinds)
    # (each kind twice in a row, then back and forth between the layouts and the sizes; 'auto' too)
    a, b = (y_odd, "matlab"), (y_odd, "native")
    order = [c for c in kinds for _ in (0, 1)] + [a, b, a, b, *kinds[::-1], *kinds[::3], b, a]
    fresh(*a)
    for c in order:
        assert call(*c) == want[c], c
        shape = c[0]
        assert call(shape, "auto") == want[shape, SP.layout_by_size("omw", shape)], shape
