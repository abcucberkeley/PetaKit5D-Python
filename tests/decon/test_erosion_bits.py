"""The mask erosion on bits (``cpp/decon/erosion.cpp``) against the same rules on bytes
(``plain``: what the kernels did before they packed 64 or, on a GPU, 32 voxels into a word): the
lengths where words begin and end, paddings and neighborhoods wider than a word, and the result
written into the mask. On a GPU: ``tests/gpu/test_gpu_erosion_bits.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from petakit5d.decon import erosion as E
from petakit5d.decon import rl
from petakit5d.kernels import decon as K
from petakit5d.testing.synth import CounterRNG

# the share of true voxels: at an erosion of a few voxels nothing is left of a mask with many holes
DENSITIES = (0.0, 0.5, 0.97, 0.999, "one hole", "a hole at an end", 1.0)


def plain(mask, nhoods, pu, pl, rz, clear):
    """the erosion by its rules: pad the slices with true, AND of the voxels of each neighborhood
    in turn (outside the padded slice: true), crop, AND along z"""
    a = mask.reshape((1,) * (3 - mask.ndim) + mask.shape).copy()
    d, h, w = a.shape
    if clear:
        a[:, [0, -1]] = False
        a[:, :, [0, -1]] = False
        if d > 1:
            a[[0, -1]] = False
    a = np.pad(a, ((0, 0), (pu[0], pl[0]), (pu[1], pl[1])), constant_values=True)
    _, hp, wp = a.shape
    for n in nhoods:
        n = np.asarray(n).reshape((1,) * (2 - np.ndim(n)) + np.shape(n)) != 0
        cy, cx = ((s + 1) // 2 - 1 for s in n.shape)
        gy, gx = n.shape
        g = np.pad(a, ((0, 0), (gy, gy), (gx, gx)), constant_values=True)
        a = np.ones_like(a)
        for i, j in np.argwhere(n):
            y, x = gy + i - cy, gx + j - cx
            a &= g[:, y : y + hp, x : x + wp]
    a = a[:, pu[0] : pu[0] + h, pu[1] : pu[1] + w]
    out = a.copy()
    for k in range(1, min(rz, d - 1) + 1):
        out[k:] &= a[:-k]
        out[:-k] &= a[k:]
    return out.reshape(mask.shape)


def plain_erosion(mask, e):
    """``decon_mask_edge_erosion`` by its rules, for an integer erosion of at least 1"""
    if mask.all():
        inner = [slice(e, max(s - e, e)) for s in mask.shape]
        if mask.ndim == 3 and mask.shape[0] == 1:
            inner[0] = slice(None)  # (MATLAB's image: a volume's only plane is not an edge)
        out = np.zeros_like(mask)
        out[tuple(inner)] = True
        return out
    rz = e - 1 if mask.ndim == 3 and mask.shape[0] > 1 else 0
    return plain(mask, *E.disk_decomposition(e - 1), rz, True)


def mask_of(shape, density, seed=0):
    a = np.ones(shape, bool)
    if density == "one hole":
        a[tuple(s // 2 for s in shape)] = False
    elif density == "a hole at an end":
        a[tuple(s - 1 for s in shape)] = False
    elif density < 1:
        a = CounterRNG(seed, f"bits/{density}").uniform(shape) < density
    return a


def sweep(axis):
    """masks with each length 1 .. 70 of an axis and each erosion 1 .. 17; along x with every
    density, along the others in turn"""
    for n in range(1, 71):
        shape = [5, 11, 38]
        shape[axis] = n
        for e in range(1, 18):
            for k, density in enumerate(DENSITIES):
                if axis == 2 or (n + e) % len(DENSITIES) == k:
                    yield mask_of(tuple(shape), density, n), e, (shape, density, e)


def others():
    """images, single planes, thin and longer volumes"""
    for shape in ((70, 45), (1, 70), (70, 1), (1, 1), (33, 64), (1, 40, 65), (2, 40, 65)):
        for e in (1, 2, 3, 6, 12, 17, 40):
            for density in DENSITIES:
                yield mask_of(shape, density), e, (shape, density, e)
    for shape in ((90, 100, 130), (130, 3, 200), (3, 130, 129), (64, 128, 1)):
        for e in (1, 5, 12, 17, 41, 70):
            for density in (0.999, 0.99999, "one hole"):
                yield mask_of(shape, density), e, (shape, density, e)


def wide_neighborhoods():
    """arguments of ``mask_edge_erosion``: neighborhoods and paddings beyond a word on either side,
    even sizes, none at all, and lines along z longer than the volume"""
    rng = np.random.default_rng(3)
    for t in range(60):
        nhoods = []
        for _ in range(t % 4):
            n = rng.random((rng.integers(1, 6), rng.integers(1, 400))) > 0.97
            n[rng.integers(n.shape[0]), rng.integers(n.shape[1])] = True
            nhoods.append(n)
        pu, pl = ([int(v) for v in rng.integers(0, m, 2)] for m in (90, 140))
        shape = tuple(int(v) for v in rng.integers(1, (9, 20, 150)))
        mask = rng.random(shape) < (0.5, 0.95, 0.999)[t % 3]
        yield mask, nhoods, pu, pl, int(rng.integers(0, 12)), bool(t % 2)
    # few voxels far from the center, narrow paddings and masks with few holes: there a voxel read
    # from beyond the words around a row shows in the result (many voxels erode all there is)
    for t in range(40):
        n = np.zeros((int(rng.integers(1, 4)), int(rng.integers(260, 400))), bool)
        n[(n.shape[0] - 1) // 2, (n.shape[1] - 1) // 2] = True
        n[rng.integers(n.shape[0]), (0, -1)[t % 2]] = True
        pu, pl = ([int(v) for v in rng.integers(0, 9, 2)] for _ in range(2))
        shape = tuple(int(v) for v in rng.integers((1, 4, 20), (5, 20, 250)))
        yield rng.random(shape) < 0.97, [n], pu, pl, 0, False


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["z", "y", "x"])
def test_every_length_equals_the_plain_erosion(axis):
    for a, e, case in sweep(axis):
        assert np.array_equal(E.decon_mask_edge_erosion(a, e, threads=1), plain_erosion(a, e)), case


def test_images_planes_and_volumes_equal_the_plain_erosion():
    for a, e, case in others():
        want = plain_erosion(a, e)
        for t in (1, 3, 24):
            got = E.decon_mask_edge_erosion(a, e, threads=t)
            assert got.dtype == np.bool_ and np.array_equal(got, want), (case, t)


def test_wide_neighborhoods_equal_the_plain_erosion():
    for t, (a, *args) in enumerate(wide_neighborhoods()):
        want = plain(a, *args)
        for threads in (1, 4):
            assert np.array_equal(K.mask_edge_erosion(a, *args, threads=threads), want), t


def test_any_nonzero_byte_is_true():
    # (a bool array made from other bytes, as the bits are taken from the bytes)
    b = (np.arange(3 * 9 * 70) % 256).astype(np.uint8).reshape(3, 9, 70)
    a = np.where(CounterRNG(1).uniform(b.shape) < 0.01, 0, b).astype(np.uint8)
    got = K.mask_edge_erosion(a.view(np.bool_), [np.ones((1, 1))], (0, 0), (0, 0), 0, False)
    assert np.array_equal(got.view(np.uint8), (a != 0).astype(np.uint8))


@pytest.mark.parametrize("shape", [(256, 512, 512), (257, 511, 513)])
def test_a_volume_beyond_the_caches_equals_the_plain_erosion(shape):
    # (from 2 ** 26 voxels on the result is written past the caches, where a row begins at 16 bytes)
    a = np.ones(shape, bool)
    a[:, 40:44, : shape[2] // 3] = False
    a[100, 300, 401] = False
    assert a.size >= 1 << 26
    want = plain_erosion(a, 3)
    for t in (1, 4):
        assert np.array_equal(E.decon_mask_edge_erosion(a, 3, threads=t), want)


def test_a_mask_without_a_hole_is_found():
    a = np.ones((3, 700, 400), bool)  # (four blocks of the kernel's)
    for t in (1, 3, 24):
        assert K.all_true(a, threads=t) and K.all_true(a[:0], threads=t)
        assert K.all_true(a[:, :, ::2], threads=t)
        for i in (0, 1 << 18, a.size - 1):
            b = a.copy()
            b.reshape(-1)[i] = False
            assert not K.all_true(b, threads=t) and not K.all_true(np.asfortranarray(b), threads=t)


@pytest.mark.parametrize("density", [0.999, 1.0])
def test_the_result_can_take_the_masks_memory(density):
    a = mask_of((40, 50, 70), density)
    want = plain_erosion(a, 4)
    for t in (1, 4, 24):
        m = a.copy()
        got = E.erode_own_mask(m, 4, threads=t)
        assert np.shares_memory(got, m) and np.array_equal(got, want)
        assert np.array_equal(E.erode_own_mask(np.asfortranarray(a), 4, threads=t), want)
    # (no erosion of a mask without a hole changes nothing)
    full = np.ones((3, 4, 5), bool)
    assert E.decon_mask_edge_erosion(full, 0).all() and E.erode_own_mask(full, 0) is full
    # the public function leaves its argument
    m = a.copy()
    got = E.decon_mask_edge_erosion(m, 4)
    assert not np.shares_memory(got, m) and np.array_equal(m, a) and np.array_equal(got, want)
    for bad in (np.empty((40, 50, 71), bool), np.empty(a.shape, np.uint8), np.asfortranarray(a)):
        with pytest.raises(ValueError, match="out must be"):
            K.mask_edge_erosion(a, [np.ones((3, 3))], (0, 0), (0, 0), 1, True, out=bad)


def decon_arguments(shape=(20, 40, 70)):
    """(data with empty bands and holes, forward PSF, back projector)"""
    rng = CounterRNG(4)
    im = (rng.uniform(shape) * 900 + 100).astype(np.uint16)
    im[..., : shape[-1] // 3, :6] = 0
    im[..., -5:, :] = 0
    im[tuple(s // 2 for s in shape)] = 0
    psf = np.zeros((3, 5, 5)[-len(shape) :], np.float32)
    psf[...] = 1 + CounterRNG(5).uniform(psf.shape)
    return im, psf, psf[..., ::-1, ::-1].copy()


@pytest.mark.parametrize("shape", [(20, 40, 70), (45, 67)])
def test_the_decon_multiplies_by_the_plain_mask(shape):
    im, psf, back = decon_arguments(shape)
    kw = {"background": 100.0, "save_16bit": False, "fft_padding": "none", "use_gpu": False}
    free = rl.decon_lucy_omw(im, psf, back, 2, **kw).decon
    for e, offset in ((0, 7), (1, 0), (3, 7), (6, 0)):
        mask = plain_erosion(im != 0, e) if e else im != 0
        got = rl.decon_lucy_omw(im, psf, back, 2, edge_erosion=e, decon_offset=offset, **kw).decon
        want = (free.astype(np.float64) + offset).astype(np.float32) * mask
        assert np.array_equal(got, want), (e, offset)
