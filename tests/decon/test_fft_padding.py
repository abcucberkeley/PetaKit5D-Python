"""The deconvolution's FFT domain padded to 7-smooth sizes (``fft_padding``,
petakit5d.decon.padding; parity row DC2).

'mirror' (the default) is defined as: the data padded at the high end of each axis with their
mirror image, the decon of the padded data at that size (OTFs, iterations), its result cropped to
the data, the post-processing on the data's own mask and box. The tests check that definition
against the 'none' decon (MATLAB's) of the padded data, bit for bit, on every CPU path (the
half-spectrum kernels, MATLAB's loop) and method, and that each wrapper passes the switch on to its
decon calls (the dataset's function strings and the in-place block tasks included). How much the
result changes is a behaviour (near the padded ends), not an identity; GPU paths are in
tests/gpu/test_decon_gpu.py.
"""

from __future__ import annotations

import math
import os
import warnings

import numpy as np
import pytest

from petakit5d.decon import padding as FP
from petakit5d.decon import rl
from petakit5d.testing.synth import CounterRNG, beads, decon_psf

SHAPE = (23, 38, 29)  # (z, y, x): each with a prime factor above 13; padded by 1, 2, 1
PADDED = (24, 40, 30)


def _smooth(n: int) -> bool:
    for p in (2, 3, 5, 7):
        while n % p == 0:
            n //= p
    return n == 1


def _data(shape=SHAPE, seed=3, cls="uint16"):
    rng = CounterRNG(seed, "fftpad")
    n = max(3, round(math.prod(shape) / 3000))
    pos = rng.uniform((n, len(shape))) * (np.array(shape, np.float64) - 1)
    im = beads(shape, pos, (2.0, 1.5) if len(shape) == 3 else 1.5, 1000.0, 100.0)
    im = im + np.float32(5) * rng.uniform(shape, np.float32)
    u = np.floor(im + np.float32(0.5)).astype(np.uint16)
    return u if cls == "uint16" else (u.astype(np.float32) + np.float32(0.37))


def _psfs(two_d=False):
    f = decon_psf((15, 15, 15), (2.0, 1.5))
    b = decon_psf((15, 15, 15), (1.2, 0.9))
    if two_d:
        return np.ascontiguousarray(f[7]), np.ascontiguousarray(b[7])
    return f, b


def _run(method, im, n, **kw):
    """the CPU decon; 'mirror' unless fft_padding is given (the default depends on the method:
    test_the_default_depends_on_the_method)"""
    pf, pb = _psfs(im.ndim == 2)
    kw.setdefault("use_gpu", False)
    kw.setdefault("fft_padding", "mirror")
    if method == "omw":
        return rl.lucy_omw(im, pf, pb, n, **kw)
    return rl.lucy(im, pf, n, **kw)


def same_bits(a, b) -> None:
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, a.shape, b.dtype, b.shape)
    assert a.tobytes() == b.tobytes()


# ---------------------------------------------------------------------------------------------
# sizes, pads, the crop
# ---------------------------------------------------------------------------------------------


def test_smooth_size_is_the_next_7_smooth_size():
    for n in range(1, 3001):
        m = FP.smooth_size(n)
        assert m >= n and _smooth(m), n
        assert all(not _smooth(k) for k in range(n, m)), n
    # a batch of a real timepoint (z, y, x)
    assert [FP.smooth_size(n) for n in (767, 1072, 1120, 1143)] == [768, 1080, 1120, 1152]


def test_only_sizes_with_a_prime_factor_above_the_threshold_are_padded():
    # (a fixed rule, so results never depend on the machine: decon.padding.PAD_PRIME_ABOVE)
    assert FP.PAD_PRIME_ABOVE == 13
    for n in range(1, 2000):
        k, big = n, 1
        for p in range(2, n + 1):
            while k % p == 0:
                k //= p
                big = p
            if k == 1:
                break
        assert FP.largest_prime_factor(n) == big, n
        assert FP.pads_axis(n) == (big > 13), n
    # 1100 = 4 x 25 x 11, 1144 = 8 x 11 x 13, 936 = 8 x 9 x 13: as they are; 1088 = 64 x 17,
    # 1143 = 9 x 127: padded
    assert FP.fft_pads((1100, 1144, 936), "mirror") is None
    assert FP.fft_pads((1100, 1088, 1143), "mirror") == ((0, 0), (0, 32), (0, 9))


def test_fft_pads_pad_the_high_end_of_each_axis():
    assert FP.fft_pads((767, 1072, 1143), "mirror") == ((0, 1), (0, 8), (0, 9))
    assert FP.padded_shape((767, 1072, 1143), ((0, 1), (0, 8), (0, 9))) == (768, 1080, 1152)
    assert FP.fft_pads((767, 1120, 1143), "Mirror") == ((0, 1), (0, 0), (0, 9))
    assert FP.fft_pads((34, 29), "mirror") == ((0, 1), (0, 1))
    # nothing to pad: 'none', or every size 7-smooth already
    assert FP.fft_pads((767, 1072, 1143), "none") is None
    assert FP.fft_pads((768, 1080, 1152), "mirror") is None
    assert FP.padded_shape((5, 6, 7), None) == (5, 6, 7)


def test_the_switch_takes_mirror_and_none_in_any_case():
    assert FP.check_fft_padding("NONE") == "none" and FP.check_fft_padding("mirror") == "mirror"
    assert FP.check_fft_padding(None) is None  # (the method's default)
    for bad in ("zero", "", True, 1, ["none"]):
        with pytest.raises(ValueError) as e:
            FP.check_fft_padding(bad)
        assert e.value.identifier == "petakit5d:decon:fftPadding"
    im = _data()
    with pytest.raises(ValueError) as e:
        _run("omw", im, 2, fft_padding="edge")
    assert e.value.identifier == "petakit5d:decon:fftPadding"


@pytest.mark.parametrize("mirror_by_default", [("omw",), ("omw", "simplified")])
def test_the_default_depends_on_the_method(monkeypatch, mirror_by_default):
    # (one constant decides the default: MIRROR_BY_DEFAULT; both settings)
    monkeypatch.setattr(FP, "MIRROR_BY_DEFAULT", mirror_by_default)
    for method in ("omw", "simplified", "OMW"):
        want = "mirror" if method.lower() in mirror_by_default else "none"
        assert FP.resolve(None, method) == want
        assert FP.resolve("NONE", method) == "none" and FP.resolve("mirror", method) == "mirror"
    im = _data()
    for method in ("omw", "simplified"):
        want = FP.resolve(None, method)
        for use_mex in (None, False):
            kw = {"background": 100.0, "use_mex": use_mex, "save_16bit": False}
            a = _run(method, im, 3, fft_padding=None, **kw).decon
            same_bits(a, _run(method, im, 3, fft_padding=want, **kw).decon)
    from petakit5d.decon import file as Fi

    monkeypatch.setattr(Fi, "gpu_free_bytes", lambda: 2 * 42 * math.prod(SHAPE))
    assert Fi.gpu_has_room(SHAPE, "simplified") == (FP.resolve(None, "simplified") == "none")


def test_a_psf_larger_than_the_data_is_refused_as_without_padding():
    # (MATLAB's error: the PSF is checked against the data's own size, not the padded one)
    from petakit5d.decon.rl import DeconError

    # (y: the PSF's 35 is above the data's 34, not above the padded 35)
    im = _data((20, 34, 29))
    pf = decon_psf((15, 35, 15), (2.0, 1.5))
    assert FP.padded_shape(im.shape, FP.fft_pads(im.shape, "mirror"))[1] == 35
    for use_mex in (None, False):
        errs = []
        for mode in ("none", "mirror"):
            with pytest.raises(Exception) as e:
                rl.lucy(im, pf, 2, use_gpu=False, use_mex=use_mex, fft_padding=mode)
            errs.append((type(e.value), getattr(e.value, "identifier", None), str(e.value)))
        assert errs[0] == errs[1]
    assert issubclass(errs[0][0], (DeconError, ValueError))


def test_the_pad_is_the_mirror_image_and_the_crop_takes_it_back():
    a = np.arange(2 * 5 * 7, dtype=np.float32).reshape(2, 5, 7)
    pads = ((0, 1), (0, 2), (0, 3))
    p = FP.pad(a, pads)
    assert p.shape == (3, 7, 10) and p.flags.c_contiguous
    same_bits(p[:2, :5, :7], a)
    # the edge voxel repeated, then the voxels before it (NumPy's 'symmetric')
    same_bits(p[:2, :5, 7:], a[:, :, [6, 5, 4]])
    same_bits(p[:2, 5:, :7], a[:, [4, 3], :])
    same_bits(p[2, :5, :7], a[1])
    same_bits(FP.crop(p, a.shape, pads), a)


@pytest.mark.parametrize("threads", [1, 3, 8])
def test_the_threaded_pad_and_crop_are_numpys(threads):
    rng = np.random.default_rng(4)
    for shape in ((5, 7, 9), (1, 3, 4), (3, 2, 2), (7, 11), (13, 1, 17), (2, 3, 5)):
        a = rng.integers(0, 1000, shape).astype(np.uint16)
        for ks in ((1, 2, 3), (0, 1, 0), (2, 2, 2), (3, 0, 1), (2, 3, 5)):
            pads = tuple((0, k) for k in ks)[-len(shape) :]
            p = FP.pad(a, pads, threads)
            same_bits(p, np.pad(a, pads, mode="symmetric"))
            same_bits(FP.crop(p, shape, pads, threads), a)


# ---------------------------------------------------------------------------------------------
# the definition, on every CPU path: the 'none' decon of the mirrored data, cropped
# ---------------------------------------------------------------------------------------------

OPTIONS = {
    "plain": {"save_16bit": False},
    "uint16": {},
    "post": {"damp_factor": 1.5, "scale_factor": 2.0, "decon_offset": 3, "save_16bit": False},
    "bbox": {"bbox": (2, 3, 4, 19, 30, 25)},
}


@pytest.mark.parametrize("method", ["simplified", "omw"])
@pytest.mark.parametrize("use_mex", [None, False])
@pytest.mark.parametrize("cls", ["uint16", "single"])
@pytest.mark.parametrize("opt", list(OPTIONS))
def test_mirror_is_the_decon_of_the_mirrored_data_cropped(method, use_mex, cls, opt):
    im = _data(cls=cls)
    kw = {"background": 100.0, "use_mex": use_mex, **OPTIONS[opt]}
    pads = FP.fft_pads(im.shape, "mirror")
    got = _run(method, im, 4, **kw).decon
    # (the box is the same in the padded data: they are padded at the high end)
    ref = _run(method, FP.pad(im, pads), 4, fft_padding="none", **kw).decon
    if "bbox" not in kw:
        ref = FP.crop(ref, im.shape, pads)
        assert got.shape == im.shape
    same_bits(got, ref)
    # (and not MATLAB's result: the data were padded)
    assert not np.array_equal(got, _run(method, im, 4, fft_padding="none", **kw).decon)


@pytest.mark.parametrize("method", ["simplified", "omw"])
def test_the_otfs_are_made_at_the_padded_size(method):
    rl.clear_otf_cache()
    im = _data()
    _run(method, im, 2, background=100.0)
    e = rl._CACHE["simplified" if method == "simplified" else "omw"]
    assert e.key[0] == PADDED
    _run(method, im, 2, background=100.0, use_mex=False)
    e = rl._CACHE["simplified" if method == "simplified" else "omw"]
    assert e.key[0] == PADDED and all(o.shape == PADDED for o in e.otfs)
    _run(method, im, 2, background=100.0, fft_padding="none", use_mex=False)
    assert rl._CACHE["simplified" if method == "simplified" else "omw"].key[0] == SHAPE
    rl.clear_otf_cache()


@pytest.mark.parametrize("method", ["simplified", "omw"])
def test_smooth_data_and_no_iterations_are_not_padded(method):
    im = _data((20, 35, 30))
    a = _run(method, im, 3, background=100.0, save_16bit=False).decon
    same_bits(a, _run(method, im, 3, background=100.0, save_16bit=False, fft_padding="none").decon)
    im = _data()
    for n in (0, np.float64(0)):
        a = _run(method, im, n, background=100.0).decon
        same_bits(a, _run(method, im, n, background=100.0, fft_padding="none").decon)


@pytest.mark.parametrize("method", ["simplified", "omw"])
@pytest.mark.parametrize("use_mex", [None, False])
def test_sizes_with_prime_factors_up_to_13_give_none_s_result(method, use_mex):
    # (22 = 2 x 11, 26 = 2 x 13, 33 = 3 x 11, 39 = 3 x 13, 52 = 4 x 13: not padded under P = 13)
    for shape in ((22, 26, 33), (39, 44, 52), (26, 33)):
        im = _data(shape)
        assert FP.fft_pads(shape, "mirror") is None
        kw = {"background": 100.0, "save_16bit": False, "use_mex": use_mex}
        same_bits(
            _run(method, im, 3, **kw).decon, _run(method, im, 3, fft_padding="none", **kw).decon
        )


@pytest.mark.parametrize("method", ["simplified", "omw"])
@pytest.mark.parametrize("use_mex", [None, False])
@pytest.mark.parametrize("cls", ["uint16", "single"])
def test_an_unpadded_non_smooth_axis_beside_padded_ones(method, use_mex, cls):
    # (22 = 2 x 11 and 26 = 2 x 13 stay; 38 = 2 x 19, 29, 31 are padded): the definition holds
    for shape, want in (
        ((22, 38, 29), ((0, 0), (0, 2), (0, 1))),
        ((26, 34, 31), ((0, 0), (0, 1), (0, 1))),
        ((26, 31), ((0, 0), (0, 1))),
    ):
        im = _data(shape, cls=cls)
        pads = FP.fft_pads(shape, "mirror")
        assert pads == want
        kw = {"background": 100.0, "save_16bit": False, "use_mex": use_mex}
        got = _run(method, im, 3, **kw).decon
        ref = _run(method, FP.pad(im, pads), 3, fft_padding="none", **kw).decon
        same_bits(got, FP.crop(ref, im.shape, pads))
        assert not np.array_equal(got, _run(method, im, 3, fft_padding="none", **kw).decon)


@pytest.mark.parametrize("method", ["simplified", "omw"])
def test_the_job_log_says_padded_only_when_an_axis_is_padded(method, capsys, tmp_path):
    # (the mode is not in parameters.json: the line is the record of a padded decon)
    im = _data((20, 36, 30))  # 7-smooth: not padded
    _run(method, im, 2, background=100.0)
    assert "FFT domain padded" not in capsys.readouterr().out
    im = _data()
    _run(method, im, 2, background=100.0)
    out = capsys.readouterr().out
    assert f"FFT domain padded (fft_padding 'mirror'): {SHAPE} -> {PADDED} (z, y, x)" in out
    _run(method, im, 2, background=100.0, fft_padding="none")
    assert "FFT domain padded" not in capsys.readouterr().out
    # (through RLdecon, as a job runs it: the cell demo's tiles are 7-smooth)
    from petakit5d.decon.rl_file import rl_decon_file

    d, fn, psf, name = _files(tmp_path)
    for shape, padded in (((20, 36, 30), False), ((20, 34, 29), True)):
        from petakit5d.testing.synth import write_tiff

        write_tiff(fn, _data(shape, seed=5))
        rl_decon_file(
            fn, d + f"out{padded}/" + name + ".tif", psf, 0.108, 0.3, 0.3, decon_iter=2,
            rl_method="omw", psf_gen=False, use_gpu=False, background=100,
        )  # fmt: skip
        assert ("FFT domain padded" in capsys.readouterr().out) == padded


@pytest.mark.parametrize("method", ["simplified", "omw"])
@pytest.mark.parametrize("use_mex", [None, False])
def test_the_edge_erosion_uses_the_datas_own_mask(method, use_mex):
    # (the mask of nonzero voxels is the data's, as without padding: the result with erosion is
    # the result without it where the data's eroded mask is set, +0 elsewhere)
    from petakit5d.decon.erosion import decon_mask_edge_erosion

    im = _data()
    nz, _, nx = im.shape
    z = np.arange(nz).reshape(-1, 1, 1)
    x = np.arange(nx).reshape(1, 1, -1)
    im = np.where((x > 0.6 * z + 2) & (x < 0.6 * z + nx - 3), im, np.uint16(0))
    mask = decon_mask_edge_erosion(im > 0, 3)
    assert mask.any() and not np.array_equal(mask, im > 0)
    kw = {"background": 100.0, "save_16bit": False, "use_mex": use_mex}
    plain = _run(method, im, 3, **kw).decon
    eroded = _run(method, im, 3, edge_erosion=3, **kw).decon
    same_bits(eroded, np.where(mask, plain, np.float32(0)))


@pytest.mark.parametrize("method", ["simplified", "omw"])
def test_a_background_per_voxel_is_padded_with_the_data(method):
    im = _data()
    bg = np.broadcast_to(
        (90 + np.arange(im.shape[2], dtype=np.float64) % 7).astype(np.float32), im.shape
    ).copy()
    pads = FP.fft_pads(im.shape, "mirror")
    got = _run(method, im, 3, background=bg, save_16bit=False).decon
    ref = _run(
        method,
        FP.pad(im, pads),
        3,
        background=FP.pad(bg, pads),
        fft_padding="none",
        save_16bit=False,
    ).decon
    same_bits(got, FP.crop(ref, im.shape, pads))


@pytest.mark.parametrize("method", ["simplified", "omw"])
def test_a_2d_image_is_padded_along_y_and_x(method):
    im = _data((34, 29))
    pads = FP.fft_pads(im.shape, "mirror")
    got = _run(method, im, 3, background=100.0, save_16bit=False).decon
    ref = _run(method, FP.pad(im, pads), 3, background=100.0, fft_padding="none", save_16bit=False)
    assert got.shape == im.shape
    same_bits(got, FP.crop(ref.decon, im.shape, pads))


@pytest.mark.parametrize("method", ["simplified", "omw"])
@pytest.mark.parametrize("use_mex", [None, False])
def test_debug_outputs_are_of_the_datas_part(method, use_mex, tmp_path):
    from petakit5d.io import read_tiff

    im = _data()
    folder = str(tmp_path / "dbg") + "/"
    r = _run(
        method,
        im,
        4,
        background=100.0,
        debug=True,
        debug_folder=folder,
        save_step=2,
        use_mex=use_mex,
    )
    plain = _run(method, im, 4, background=100.0, use_mex=use_mex).decon
    est = read_tiff(folder + "Iter_0004.tif")
    assert est.shape == im.shape
    same_bits(est, plain)
    same_bits(r.decon, plain)
    # err_mat: the mean squared difference of the data's part of J_k and of the data (k = 1, 2;
    # J_k of a call of k iterations, single results)
    assert r.err_mat.shape == (2, 4)
    data = np.maximum(im.astype(np.float64) - 100.0, 0).astype(np.float32).astype(np.float64)
    for k in (1, 2):
        jk = _run(method, im, k, background=100.0, use_mex=use_mex, save_16bit=False).decon
        mse = np.mean((jk.astype(np.float64) - data) ** 2)
        assert r.err_mat[k - 1, 0] == k
        assert abs(r.err_mat[k - 1, 1] - mse) <= 1e-6 * mse, (k, r.err_mat[k - 1, 1], mse)


# ---------------------------------------------------------------------------------------------
# the behaviour: what changes, and where
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["simplified", "omw"])
def test_mirror_changes_the_result_near_the_padded_ends(method):
    # (the circular convolution joins the data's ends through the mirrored voxels instead of
    # directly; far from the ends the result is close to MATLAB's)
    shape = (24, 61, 67)  # (y 61 -> 63, x 67 -> 70)
    im = _data(shape, seed=11)
    kw = {"background": 100.0, "save_16bit": False}
    m = _run(method, im, 6, **kw).decon.astype(np.float64)
    n = _run(method, im, 6, fft_padding="none", **kw).decon.astype(np.float64)
    d = np.abs(m - n)
    scale = np.percentile(n, 99.9)
    near = np.zeros(shape, bool)
    near[:, :8, :] = near[:, -8:, :] = near[:, :, :8] = near[:, :, -8:] = True
    inner = np.zeros(shape, bool)
    inner[:, 16:-16, 16:-16] = True
    assert d[near].mean() > 0
    assert d[inner].mean() < 0.2 * d[near].mean()
    assert d[inner].max() < 0.02 * scale


# ---------------------------------------------------------------------------------------------
# the switch reaches the decon calls of every path
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def spy(monkeypatch):
    """the fft_padding of each decon call (CPU)"""
    seen: list[str] = []
    for name in ("lucy", "lucy_omw"):
        real = getattr(rl, name)

        def wrapped(*a, _real=real, **k):
            seen.append(k.get("fft_padding", "<default>"))
            return _real(*a, **k)

        monkeypatch.setattr(rl, name, wrapped)
    return seen


def _files(tmp_path, zarr=False):
    from petakit5d.testing.synth import write_tiff, write_zarr

    d = tmp_path / "data"
    d.mkdir()
    name = (
        "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_"
        "000x_000y_000z_0000t"
    )
    fn = str(d / (name + (".zarr" if zarr else ".tif")))
    im = _data((20, 34, 29), seed=5)
    if zarr:
        write_zarr(fn, im, (16, 16, 16), "matlab")
    else:
        write_tiff(fn, im)
    psf = str(tmp_path / "PSF.tif")
    write_tiff(psf, decon_psf((21, 15, 15), (2.0, 1.5)).astype(np.float32))
    return str(d) + "/", fn, psf, name


@pytest.mark.parametrize("mode", [None, "none", "mirror"])
def test_rl_decon_file_passes_the_switch_on(spy, tmp_path, mode):
    from petakit5d.decon.rl_file import rl_decon_file

    d, fn, psf, name = _files(tmp_path)
    kw = {} if mode is None else {"fft_padding": mode}
    rl_decon_file(
        fn,
        d + "out/" + name + ".tif",
        psf,
        0.108,
        0.3,
        0.3,
        decon_iter=2,
        rl_method="omw",
        psf_gen=False,
        use_gpu=False,
        background=100,
        **kw,
    )
    assert spy == [mode]


@pytest.mark.parametrize("large", [None, "inmemory", "inplace"])
@pytest.mark.parametrize("mode", [None, "none"])
def test_decon_file_passes_the_switch_on(spy, tmp_path, large, mode):
    from petakit5d.decon.file import decon_file

    d, fn, psf, _ = _files(tmp_path, zarr=large == "inplace")
    kw = {} if mode is None else {"fft_padding": mode}
    if large is not None:
        kw.update(
            large_file=True,
            large_method=large,
            batch_size=(16, 24, 24),
            block_size=(16, 16, 16),
            save_zarr=large == "inplace",
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decon_file(
            fn,
            0.108,
            0.3,
            d + "decon",
            psf_file=psf,
            dz_psf=0.3,
            rl_method="simplified",
            decon_iter=2,
            edge_erosion=0,
            parse_cluster=False,
            gpu_job=False,
            **kw,
        )
    assert spy and set(spy) == {mode}


def test_the_in_place_block_tasks_carry_the_switch(tmp_path, monkeypatch):
    # (call.json: the tasks of a cluster run are the Task records)
    from petakit5d.decon import large as L
    from petakit5d.jobs import framework

    tasks = []

    def fake(inputs, outputs, ts, **kw):
        tasks.extend(ts)
        return [False] * len(list(outputs))

    monkeypatch.setattr(framework, "run_tasks", fake)
    d, fn, psf, _ = _files(tmp_path, zarr=True)
    for mode in (None, "none", "mirror"):
        tasks.clear()
        with pytest.raises(L.DeconLargeError):
            L.decon_large_in_place(
                fn,
                0.108,
                0.3,
                d + f"decon_{mode}",
                psf,
                dz_psf=0.3,
                decon_iter=2,
                batch_size=(16, 24, 24),
                block_size=(16, 16, 16),
                parse_cluster=False,
                fft_padding=mode,
            )
        assert tasks and all(t.record()["kwargs"]["fft_padding"] == mode for t in tasks)


@pytest.mark.parametrize("mode", [None, "none", "mirror"])
def test_the_datasets_function_strings_carry_the_switch(spy, tmp_path, mode):
    from petakit5d.decon import dataset as D
    from petakit5d.decon.dataset import decon_dataset

    d, fn, psf, _ = _files(tmp_path)
    seen = []
    real = D._Loop._func_str

    def keep(self, *a, **k):
        s = real(self, *a, **k)
        seen.append(s)
        return s

    D._Loop._func_str = keep
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            decon_dataset(
                [d],
                channel_patterns=["CamA_ch0"],
                psf_fullpaths=[psf],
                dz=0.3,
                dz_psf=0.3,
                decon_iter=2,
                rl_method="omw",
                parse_cluster=False,
                fft_padding=mode,
                gpu_job=False,
            )
    finally:
        D._Loop._func_str = real
    assert seen
    for s in seen:
        # (only a value given is appended: the tasks' default is the wrapper's)
        assert ("'fftPadding'" in s) == (mode is not None)
        assert s.endswith(f",'fftPadding','{mode}')") == (mode is not None)
        # (the task the function string makes, here and in a job)
        assert D.frame_task(s).kwargs.get("fft_padding") == mode
    assert spy and set(spy) == {mode}
    assert os.path.isfile(d + "matlab_decon/" + os.path.basename(fn))


def test_the_matlab_name_layer_takes_the_python_only_option():
    from petakit5d import matlab
    from petakit5d.core.arrays import from_matlab, to_matlab

    im = _data()
    pf, pb = _psfs()
    args = (to_matlab(im), to_matlab(pf), to_matlab(pb), 2, "useGPU", False, "Background", 100)
    for mode in ("none", "mirror"):
        a = matlab.decon_lucy_omw_function(*args, "fftPadding", mode)[0]
        b = rl.lucy_omw(im, pf, pb, 2, background=100, fft_padding=mode).decon
        same_bits(np.ascontiguousarray(from_matlab(a)), b)
    same_bits(
        np.ascontiguousarray(from_matlab(matlab.decon_lucy_omw_function(*args)[0])),
        rl.lucy_omw(im, pf, pb, 2, background=100, fft_padding=FP.resolve(None, "omw")).decon,
    )
    with pytest.raises(Exception) as e:
        matlab.decon_lucy_omw_function(*args, "fftPadding", "zero")
    assert getattr(e.value, "identifier", "")


def test_the_read_ahead_room_counts_the_padded_size(monkeypatch):
    # (decon_file reads the next file during a GPU decon if the GPU has the decon's memory twice
    # over: at the size of its FFT domain)
    from petakit5d.decon import file as Fi

    size = (767, 1072, 1143)
    padded = math.prod(FP.padded_shape(size, FP.fft_pads(size, "mirror")))
    need = 2 * 38 * padded
    monkeypatch.setattr(Fi, "gpu_free_bytes", lambda: need)
    # (full spectra: 38 bytes per voxel)
    assert Fi.gpu_has_room(size, "omw", "mirror", "full")
    monkeypatch.setattr(Fi, "gpu_free_bytes", lambda: need - 1)
    assert not Fi.gpu_has_room(size, "omw", "mirror", "full")
    assert Fi.gpu_has_room(size, "omw", "none", "full")
