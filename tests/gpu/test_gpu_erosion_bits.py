"""The mask erosion on the GPU, on bits (``cpp/cuda/decon/edge_erosion.cu``), against the plain
erosion on bytes of ``tests/decon/test_erosion_bits.py``; the masks as bits; and the decon that
keeps its mask as bits: its results and its memory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decon"))

import test_erosion_bits as C  # noqa: E402

from petakit5d.decon import rl_gpu  # noqa: E402
from petakit5d.kernels import decon_gpu as G  # noqa: E402


@pytest.fixture
def gpu():
    cp = pytest.importorskip("cupy")
    from petakit5d.gpu import device

    n, reason, _ = device.usable_gpu_count()
    if n == 0:
        pytest.skip(f"no usable GPU: {reason}")
    device.select_device()
    return cp


def test_a_masks_bytes():
    assert G.mask_bytes((768, 1120, 1152)) == 768 * 1120 * 1152 // 8
    assert G.mask_bytes((3, 5, 33)) == 3 * 5 * 8 and G.mask_bytes((5, 32)) == 5 * 4


@pytest.mark.gpu
@pytest.mark.parametrize("axis", [0, 1, 2], ids=["z", "y", "x"])
def test_every_length_equals_the_plain_erosion(gpu, axis):
    for a, e, case in C.sweep(axis):
        got = G.decon_mask_edge_erosion_gpu(a, e)
        assert got.dtype == gpu.bool_ and got.shape == a.shape, case
        assert np.array_equal(got.get(), C.plain_erosion(a, e)), case


@pytest.mark.gpu
def test_images_planes_and_volumes_equal_the_plain_erosion(gpu):
    for a, e, case in C.others():
        got = G.decon_mask_edge_erosion_gpu(a, e).get()
        assert np.array_equal(got, C.plain_erosion(a, e)), case


@pytest.mark.gpu
def test_wide_neighborhoods_equal_the_plain_erosion(gpu):
    for t, (a, *args) in enumerate(C.wide_neighborhoods()):
        nhoods, pu, pl, rz, clear = args
        pads = [[float(v) for v in p] for p in (pu, pl)]
        got = G.mask_edge_erosion(a, nhoods, *pads, rz, clear).get()
        assert np.array_equal(got, C.plain(a, *args)), t


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bool", "uint16", "float32", "float64", "int16", "uint8"])
def test_packing_takes_the_nonzero_voxels(gpu, dtype):
    for shape in ((3, 7, 65), (3, 7, 64), (7, 31), (1, 1, 1), (2, 0, 5)):
        a = (C.CounterRNG(2).uniform(shape) * 3).astype(dtype)
        if a.dtype.kind == "f" and a.size > 3:
            a.reshape(-1)[:4] = np.nan, -0.0, np.finfo(dtype).tiny / 4, np.inf
        m = G.pack_mask(gpu.asarray(a))
        assert m.shape == shape and m.words.nbytes == G.mask_bytes(shape)
        assert np.array_equal(G.unpack_mask(m).get(), a != 0)
        # the bits after a row's end are 0
        bits = np.unpackbits(m.words.get().view(np.uint8), axis=-1, bitorder="little")
        assert not bits[..., shape[-1] :].any()


@pytest.mark.gpu
@pytest.mark.parametrize("use_mex", [False, True])
@pytest.mark.parametrize("shape", [(20, 40, 70), (45, 67)])
def test_the_decon_multiplies_by_the_plain_mask(gpu, use_mex, shape):
    im, psf, back = C.decon_arguments(shape)
    kw = {"background": 100.0, "save_16bit": False, "fft_padding": "none"}
    kw.update(use_gpu=True, use_mex=use_mex)
    box = (2, 3, 5, 17, 36, 68) if len(shape) == 3 else None
    cut = tuple(slice(*v) for v in zip(box[:3], box[3:], strict=True)) if box else ...
    for layout in ("matlab", "native") if use_mex else ("matlab",):
        kw["layout"] = layout
        free = rl_gpu.decon_lucy_omw(im, psf, back, 2, **kw).decon
        for e, offset in ((0, 7), (1, 0), (3, 7), (6, 0)):
            mask = C.plain_erosion(im != 0, e) if e else im != 0
            got = rl_gpu.decon_lucy_omw(
                im, psf, back, 2, edge_erosion=e, decon_offset=offset, bbox=box, **kw
            ).decon
            want = (free.astype(np.float64) + offset).astype(np.float32) * mask
            assert np.array_equal(got, want[cut]), (layout, e, offset)


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(20, 40, 70), (45, 67)])
def test_double_data_without_iterations_take_the_plain_mask(gpu, shape):
    """(the result stays double there: the mask goes to the host)"""
    im, psf, back = C.decon_arguments(shape)
    kw = {"background": 100.0, "save_16bit": False, "use_gpu": True}
    for e, offset in ((0, 7), (3, 7), (6, 0)):
        mask = C.plain_erosion(im != 0, e) if e else im != 0
        got = rl_gpu.decon_lucy_omw(
            im.astype(np.float64), psf, back, 0, edge_erosion=e, decon_offset=offset, **kw
        ).decon
        # (the background-subtracted data, not cut at 0)
        want = (im.astype(np.float64) - 100 + offset) * mask
        assert np.count_nonzero(want) and np.array_equal(got, want), (e, offset)


@pytest.mark.gpu
@pytest.mark.parametrize("use_mex", [False, True])
def test_subnormal_voxels_are_data_as_on_the_cpu(gpu, use_mex):
    """a single voxel of 1e-40 gets the offset and is not a hole of the mask (until 1.0.0rc4 the
    GPU's mask was CuPy's ``!=``, which takes subnormal values as 0)"""
    from petakit5d.decon import rl

    _, psf, back = C.decon_arguments((6, 40, 50))
    im = np.full((6, 40, 50), 500, np.float32)
    im[3, 20, 25] = 1e-40
    im[2, 10, 12] = 0
    kw = {"background": 100.0, "save_16bit": False, "fft_padding": "none"}
    for e, at in ((0, 7), (2, None)):
        kw.update(decon_offset=7, edge_erosion=e)
        got = rl_gpu.decon_lucy_omw(im, psf, back, 2, use_gpu=True, use_mex=use_mex, **kw).decon
        cpu = rl.decon_lucy_omw(im, psf, back, 2, use_gpu=False, **kw).decon
        mask = C.plain_erosion(im != 0, e) if e else im != 0
        assert mask[3, 20, 25] and np.array_equal(got != 0, mask)
        assert np.array_equal(cpu != 0, mask)
        assert at is None or got[3, 20, 25] == cpu[3, 20, 25] == at


@pytest.mark.gpu
@pytest.mark.parametrize("save_16bit", [False, True])
@pytest.mark.parametrize("layout", ["matlab", "native"])
def test_the_mask_before_its_erosion_is_not_kept(gpu, layout, save_16bit):
    """OMW on half spectra of a tile in GPU memory: damped, with a single result, the call holds
    as much after the iterations as during them, so a second mask there would exceed the need"""
    from petakit5d.gpu import fft, memory
    from petakit5d.gpu import io as gio

    im, psf, back = C.decon_arguments((128, 160, 160))
    kw = {"use_mex": True, "layout": layout}
    rl_gpu.clear_otf_cache()
    fft.clear_plan_cache()
    memory.release_cached()
    tile = gio.DeviceTile(gpu.asarray(im), "x", False)
    with memory.track_peak() as p:
        rl_gpu.decon_lucy_omw(
            tile, psf, back, 3, background=100.0, use_gpu=True, fft_padding="none",
            edge_erosion=5, damp_factor=2, save_16bit=save_16bit, **kw,
        )  # fmt: skip
    need = rl_gpu.memory_need("omw", im.shape, im.dtype, mask=True, **kw)
    peak = p.peak_above_start + im.nbytes  # (the need counts the tile)
    assert peak <= need.total + (1 << 12), (peak, need)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["simplified", "omw"])
@pytest.mark.parametrize("use_mex", [False, True])
@pytest.mark.parametrize("shape", [(128, 160, 64), (125, 160, 70)])
def test_the_peak_with_a_mask_is_at_most_the_need(gpu, method, use_mex, shape):
    from petakit5d.decon import padding as FP
    from petakit5d.gpu import fft, memory

    im, psf, back = C.decon_arguments(shape)
    padded = FP.padded_shape(shape, FP.fft_pads(shape, "mirror") or ((0, 0),) * 3)
    kw = {"background": 100.0, "use_gpu": True, "use_mex": use_mex, "fft_padding": "mirror"}
    psfs = (psf, back) if method == "omw" else (psf,)
    fn = rl_gpu.decon_lucy_omw if method == "omw" else rl_gpu.decon_lucy
    for more in ({"edge_erosion": 5}, {"decon_offset": 3}, {"edge_erosion": 5, "damp_factor": 2}):
        rl_gpu.clear_otf_cache()
        fft.clear_plan_cache()
        memory.release_cached()
        with memory.track_peak() as p:
            fn(im, *psfs, 3, **more, **kw)
        need = rl_gpu.memory_need(method, padded, im.dtype, use_mex=use_mex, mask=True)
        assert p.peak_above_start <= need.total + (1 << 12), (more, p.peak_above_start, need)
