"""``feather_blend_tiles`` (a batch blended from its tiles where they lie) against the stacks of
tiles and weights that MATLAB's code makes: ``feather_blend`` for the whole batch, the tiles
pasted in order and ``feather_blend_into`` for a region of it, byte for byte."""

from __future__ import annotations

import numpy as np
import pytest

from petakit5d.kernels import stitch as K
from petakit5d.testing.synth import CounterRNG


def _box(rng, shape):
    """a random box that isn't empty (now and then the whole axis)"""
    lo, hi = [], []
    for n in shape:
        a, b = sorted(int(v) for v in np.floor(rng.uniform(2) * (n + 1)))
        if rng.uniform(1)[0] < 0.35:
            a, b = 0, n
        a = min(a, n - 1)
        lo.append(a)
        hi.append(max(b, a + 1))
    return [*lo, *hi]


def _weights(rng, shape, kind):
    d = (rng.uniform(shape) * 2).astype(np.float32) ** 3
    r = rng.uniform(shape)
    d[r < 0.1] = 0
    if kind == "negative":
        d -= 1
    elif kind == "huge":
        d *= np.float32(3e38) / 8
    elif kind == "tiny":
        d *= np.float32(1e-44)
    elif kind == "opposite":
        d = np.where(r < 0.5, np.float32(1), np.float32(-1))
    elif kind == "nonfinite":
        d[r > 0.9] = np.inf
        d[r > 0.95] = np.nan
    return d


def _tile(rng, shape, dtype):
    if dtype == np.uint16:
        f = np.floor(rng.uniform(shape) * 65536).astype(np.uint16)
        r = rng.uniform(shape)
        f[r > 0.95] = 65535
    else:
        f = ((rng.uniform(shape) - 0.5) * 2000).astype(np.float32)
        r = rng.uniform(shape)
        f[r > 0.95] = np.inf
        f[r > 0.97] = np.nan
        f[(r > 0.4) & (r < 0.45)] = -0.0
    f[r < 0.3] = 0
    return f


def _inside_a_larger(t, k):
    """a tile as a part of a larger array (every other one: the array itself), and its place"""
    if k % 2:
        return t, [0, 0, 0]
    start = [k % 3, k // 2 % 3, k // 3 % 4]
    a = np.full([start[q] + t.shape[q] + q for q in range(3)], 9, dtype=t.dtype)
    a[tuple(slice(start[q], start[q] + t.shape[q]) for q in range(3))] = t
    return a, start


def _case(seed, dtype, kind):
    """a batch: its size, the tiles, their boxes, the region and the weights in larger maps"""
    rng = CounterRNG(seed, f"feather_tiles/{np.dtype(dtype).name}/{kind}")
    size = [int(v) for v in 1 + np.floor(rng.uniform(3) * [5, 9, 70])]
    n = 1 + int(rng.uniform(1)[0] * 9)
    boxes = [_box(rng, size) for _ in range(n)]
    tiles = [_tile(rng, tuple(b[q + 3] - b[q] for q in range(3)), dtype) for b in boxes]
    c = _box(rng, size)
    weights, parts = [], []
    for b in boxes:
        lo = [max(b[q], c[q]) for q in range(3)]
        ext = [max(0, min(b[q + 3], c[q + 3]) - lo[q]) for q in range(3)]
        start = [int(v) for v in np.floor(rng.uniform(3) * 3)]
        w = _weights(rng, tuple(start[q] + ext[q] + q for q in range(3)), kind)
        weights.append((w, start))
        parts.append((lo, ext))
    return size, tiles, boxes, c, weights, parts


def _by_stacks(size, tiles, boxes, c, weights, parts, paste):
    """the reference: MATLAB's stacks, blended by the kernels of the mex functions"""
    dbsz = [c[q + 3] - c[q] for q in range(3)]
    f = np.zeros((len(tiles), *dbsz), dtype=tiles[0].dtype)
    d = np.zeros((len(tiles), *dbsz), dtype=np.float32)
    out = np.zeros(size, dtype=tiles[0].dtype)
    for j, (t, b, (w, s), (lo, ext)) in enumerate(zip(tiles, boxes, weights, parts, strict=True)):
        if paste:
            out[tuple(slice(b[q], b[q + 3]) for q in range(3))] = t
        if min(ext) == 0:
            continue
        at = tuple(slice(lo[q] - c[q], lo[q] - c[q] + ext[q]) for q in range(3))
        f[(j, *at)] = t[tuple(slice(lo[q] - b[q], lo[q] - b[q] + ext[q]) for q in range(3))]
        d[(j, *at)] = w[tuple(slice(s[q], s[q] + ext[q]) for q in range(3))]
    K.feather_blend_into(f, d, out, c, num_threads=1)
    return out


@pytest.mark.parametrize("kind", ["normal", "negative", "huge", "tiny", "opposite", "nonfinite"])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("paste", [False, True])
def test_the_blend_of_the_stacks(dtype, kind, paste):
    blended = 0
    for seed in range(60):
        size, tiles, boxes, c, weights, parts = _case(seed, dtype, kind)
        want = _by_stacks(size, tiles, boxes, c, weights, parts, paste)
        places = [_inside_a_larger(t, seed + j) for j, t in enumerate(tiles)]
        for nt in (1, 3, 8):
            # (the output holds an earlier batch)
            out = np.full(size, 77, dtype=dtype)
            K.feather_blend_tiles(places, boxes, weights, out, c, paste=paste, num_threads=nt)
            assert out.tobytes() == want.tobytes(), (seed, nt)
        blended += int(np.count_nonzero(want))
    assert blended > 0


def test_every_uint16_value_and_the_halves_between():
    """the rounding (+ 0.5 in double and a truncation in the mex) for every quotient x / 2"""
    v = np.arange(65536, dtype=np.uint16)
    a, b = np.maximum(v, 1), np.maximum(v[::-1], 1)
    one = np.ones((1, 256, 256), dtype=np.float32)
    for other in (np.roll(a, 1), a, b):
        t = [a.reshape(1, 256, 256), np.ascontiguousarray(other).reshape(1, 256, 256)]
        out = np.empty((1, 256, 256), dtype=np.uint16)
        box = [0, 0, 0, 1, 256, 256]
        K.feather_blend_tiles(
            [(a, [0, 0, 0]) for a in t], [box] * 2, [(one, [0, 0, 0])] * 2, out, box, paste=False
        )
        want = K.feather_blend(np.stack(t), np.stack([one, one]))
        assert np.array_equal(out, want)
        mean = (t[0].astype(np.int64) + t[1] + 1) // 2
        assert np.array_equal(out, mean)


def test_what_does_not_fit_is_refused():
    t = np.ones((2, 3, 4), dtype=np.uint16)
    w = np.ones((2, 3, 4), dtype=np.float32)
    box, whole = [0, 0, 0, 2, 3, 4], [0, 0, 0, 3, 3, 4]
    out = np.zeros((3, 3, 4), dtype=np.uint16)

    def call(t=t, at=(0, 0, 0), box=box, w=w, start=(0, 0, 0), out=out, region=whole):
        K.feather_blend_tiles([(t, at)], [box], [(w, start)], out, region, paste=True)

    call()
    assert out[:2].all() and not out[2].any()
    for bad in (
        {"box": [2, 0, 0, 4, 3, 4]},
        {"at": (0, 1, 0)},
        {"start": (1, 0, 0)},
        {"region": [0, 0, 0, 4, 3, 4]},
        {"region": [2, 0, 0, 1, 3, 4]},
        {"w": w[0]},
    ):
        with pytest.raises(ValueError):
            call(**bad)
    with pytest.raises(TypeError):
        call(w=w.astype(np.float64))
    with pytest.raises(TypeError):
        call(t=t.astype(np.float32))
    with pytest.raises(K.StitchKernelTypeError):
        call(out=out.astype(np.uint8))
    with pytest.raises(ValueError, match="contiguous"):
        call(t=np.ones((2, 3, 8), dtype=np.uint16)[:, :, ::2])
    ro = out.copy()
    ro.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        call(out=ro)
    with pytest.raises(ValueError):
        K.feather_blend_tiles([], [], [], out, whole, paste=True)
