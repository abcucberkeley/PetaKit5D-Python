"""The all-zero chunks of the zarr DSR results: left out by default (parity F11), all written with
``save_zero_chunks``; the voxels, the metadata (``fill_value`` 0) and the MIPs the same.

The risk of leaving them out is an old chunk file that stays where the voxels are now zero: a block
written again (a retry, a result an earlier try left) removes it, whatever wrote it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from petakit5d import io
from petakit5d.core.bbox import boxes_from_matlab
from petakit5d.deskew_rotate import (
    deskew_rotate_block,
    deskew_rotate_dataset,
    deskew_rotate_file,
    deskew_rotate_zarr,
)
from petakit5d.deskew_rotate.zarr import large_file_geometry
from petakit5d.testing.synth import CounterRNG

NAME = "scan_CamA_ch0_0000t"
RAW = (29, 75, 61)
PX, DZ = 0.108, 0.5
CHUNKS = (8, 16, 16)
KW = {
    "reverse": True,
    "batch_size": (1024, 32, 1024),
    "block_size": CHUNKS,
    "parse_cluster": False,
}


def _data(shape=RAW):
    return CounterRNG(3, "zero_chunks").integers(1, 60000, shape, dtype=np.int64).astype(np.uint16)


def _input(folder, data=None):
    os.makedirs(folder, exist_ok=True)
    fn = f"{folder}/{NAME}.zarr"
    io.write_zarr(_data() if data is None else data, fn, block_size=(16, 32, 32))
    return fn


def temporary_result(fn, *a, **kw):
    """the temporary result of a call with the uuid u1 that stops before its first block"""
    from petakit5d.jobs import framework

    def stopped(*a, **k):
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as m:
        m.setattr(framework, "run_tasks", stopped)
        with pytest.raises(KeyboardInterrupt):
            deskew_rotate_zarr(fn, *a, uuid="u1", **kw)
    (tmp,) = (Path(fn).parent / "DSR").glob(f"{NAME}.zarr_u1_????????")
    return str(tmp)


def _chunks(path):
    return {f for f in os.listdir(path) if not f.startswith(".")}


def _nonzero_chunks(a, chunks=CHUNKS):
    """the chunk files (of every chunk, of those that hold a value)"""
    every, some = set(), set()
    for k in np.ndindex(*(-(-s // c) for s, c in zip(a.shape, chunks, strict=True))):
        name = ".".join(map(str, k))
        every.add(name)
        if a[tuple(slice(i * c, (i + 1) * c) for i, c in zip(k, chunks, strict=True))].any():
            some.add(name)
    return every, some


def _same_but_zero_chunks(sparse, full):
    """two results folders' zarrs: the same but for the all-zero chunks"""
    x, y = Path(sparse) / f"{NAME}.zarr", Path(full) / f"{NAME}.zarr"
    a, b = io.read_zarr(str(x)), io.read_zarr(str(y))
    np.testing.assert_array_equal(a, b)
    every, some = _nonzero_chunks(b)
    assert some < every, "the case has no all-zero chunk"
    assert _chunks(y) == every and _chunks(x) == some
    assert (x / ".zarray").read_bytes() == (y / ".zarray").read_bytes()
    meta = json.loads((x / ".zarray").read_text())
    assert meta["zarr_format"] == 2 and meta["fill_value"] == 0
    for f in some:
        assert (x / f).read_bytes() == (y / f).read_bytes()
    return a


@pytest.mark.parametrize("save_16bit", [True, False])
def test_large_files(tmp_path, save_16bit):
    for d, kw in (("a", {}), ("b", {"save_zero_chunks": True})):
        deskew_rotate_zarr(_input(tmp_path / d), PX, DZ, save_16bit=save_16bit, **KW, **kw)
    a, b = (tmp_path / d / "DSR" for d in "ab")
    _same_but_zero_chunks(a, b)
    mips = sorted(f.name for f in (a / "MIPs").glob("*.tif"))
    assert len(mips) == 3
    assert sorted(os.listdir(a / "MIPs")) == sorted(os.listdir(b / "MIPs"))
    for f in mips:
        assert (a / "MIPs" / f).read_bytes() == (b / "MIPs" / f).read_bytes()


@pytest.mark.parametrize("save_16bit", [True, False])
@pytest.mark.parametrize("combined", [True, False])
def test_other_files(tmp_path, save_16bit, combined):
    """the DSR result only: a DS result keeps every chunk"""
    kw = {
        "rotate": True,
        "save_zarr": True,
        "block_size": CHUNKS,
        "reverse": True,
        "save_16bit": save_16bit,
        "dsr_combined": combined,
    }
    for d, z in (("a", {}), ("b", {"save_zero_chunks": True})):
        deskew_rotate_file(_input(tmp_path / d), PX, DZ, **kw, **z)
    _same_but_zero_chunks(tmp_path / "a" / "DSR", tmp_path / "b" / "DSR")
    if not combined:
        ds = tmp_path / "a" / "DS" / f"{NAME}.zarr"
        every, some = _nonzero_chunks(io.read_zarr(str(ds)))
        assert some < every and _chunks(ds) == every


@pytest.mark.parametrize("large", [True, False])
def test_the_dataset_passes_the_option(tmp_path, large):
    for d, z in (("a", {}), ("b", {"save_zero_chunks": True})):
        folder = str(tmp_path / d)
        _input(folder)
        deskew_rotate_dataset(
            [folder],
            dz=DZ,
            xy_pixel_size=PX,
            channel_patterns=["CamA_ch0"],
            zarr_file=True,
            save_zarr=True,
            large_file=large,
            **KW,
            **z,
        )
    _same_but_zero_chunks(tmp_path / "a" / "DSR", tmp_path / "b" / "DSR")


@pytest.mark.parametrize("keep", [False, True])
def test_a_result_an_earlier_try_left(tmp_path, keep):
    """the call's temporary result with other voxels in every chunk"""
    kw = {"save_zero_chunks": True} if keep else {}
    deskew_rotate_zarr(_input(tmp_path / "new"), PX, DZ, **KW, **kw)
    new = tmp_path / "new" / "DSR" / f"{NAME}.zarr"
    fn = _input(tmp_path / "again")
    old = temporary_result(fn, PX, DZ, **KW, **kw)
    size = io.get_image_size(str(new))
    io.write_zarr(np.full(size, 54321, np.uint16), old, block_size=CHUNKS)
    deskew_rotate_zarr(fn, PX, DZ, uuid="u1", **KW, **kw)
    again = tmp_path / "again" / "DSR" / new.name
    np.testing.assert_array_equal(io.read_zarr(str(again)), io.read_zarr(str(new)))
    assert _chunks(again) == _chunks(new)


def test_a_block_that_is_now_all_zero(tmp_path):
    """``overwrite`` of a block after its input became zero: none of its chunk files stays, the
    next block's do"""
    fn = _input(tmp_path / "in")
    g = large_file_geometry(
        [75, 61, 29], PX, DZ, 32.45, [32, 1024, 1024], [16, 16, 8], None, None, None
    )
    size = tuple(int(g.out_size[k]) for k in (2, 0, 1))
    out = str(tmp_path / "out.zarr")
    io.create_zarr(out, data_size=size, block_size=CHUNKS, dtype="uint16")
    os.makedirs(tmp_path / "flags")
    b = [
        [[int(v) for v in r] for r in boxes_from_matlab(x)]
        for x in (g.in_batch_bboxes, g.out_batch_bboxes, g.out_region_bboxes, g.out_local_bboxes)
    ]

    def block(k):
        flag = str(tmp_path / "flags" / f"b{k}.mat")
        deskew_rotate_block([k], fn, out, flag, *([x[k]] for x in b), PX, DZ, overwrite=True)

    def of(k):
        r = b[2][k]
        return {f for f in _chunks(out) if r[1] <= int(f.split(".")[1]) * 16 < r[4]}

    block(0)
    block(1)
    first, second = of(0), of(1)
    assert first and second
    io.write_zarr(np.zeros(RAW, np.uint16), fn, overwrite=True, block_size=(16, 32, 32))
    block(0)
    assert not of(0) and of(1) == second
    a = io.read_zarr(out)
    assert not a[:, : b[2][0][4]].any() and a[:, b[2][1][1] : b[2][1][4]].any()


@pytest.mark.parametrize("ny", [1, 15, 16, 17, 75, 200])
@pytest.mark.parametrize("batch", [1, 16, 30, 33, 1024])
@pytest.mark.parametrize("block", [1, 7, 16, 500])
def test_blocks_share_no_chunk(ny, batch, block):
    """each chunk is written by one block"""
    g = large_file_geometry(
        [ny, 61, 29], PX, DZ, 32.45, [batch, 1024, 1024], [block, 16, 8], None, None, None
    )
    r = boxes_from_matlab(g.out_region_bboxes)
    c = int(g.out_block_size[0])
    assert all(int(v[1]) % c == 0 for v in r)
    assert [int(v[4]) for v in r[:-1]] == [int(v[1]) for v in r[1:]]
    assert all((int(v[0]), int(v[2])) == (0, 0) for v in r)


@pytest.mark.parametrize("dtype", ["uint16", "single"])
@pytest.mark.parametrize("kind", ["v2", "v2 folders", "v3 sharded"])
def test_a_chunk_two_writes_touch(tmp_path, kind, dtype):
    """not in this step (its blocks are whole chunks); the writer's rule in every format: zeros in
    a part of a chunk keep the rest of it, its file goes with its last value (a shard's file may
    stay: the step writes no shards)"""
    kw = {"v2": {}, "v2 folders": {"dim_separator": "/"}, "v3 sharded": {"shard_size": (8, 8, 8)}}
    p = str(tmp_path / "a.zarr")
    io.create_zarr(p, data_size=(8, 32, 16), block_size=CHUNKS, dtype=dtype, **kw[kind])
    meta = json.loads(Path(p, "zarr.json" if "v3" in kind else ".zarray").read_text())
    assert meta["fill_value"] == 0

    def files():
        n = sum(len(f) for _, _, f in os.walk(p))
        return n - 1  # (the metadata)

    a = _data((8, 32, 16)).astype(np.uint16 if dtype == "uint16" else np.float32)
    io.write_zarr(a, p, create=False, sparse_data=True)
    assert files() == 2
    for y0, y1, left in ((0, 9, 2), (9, 20, 1), (20, 32, 0)):
        a[:, y0:y1] = 0
        box = (0, y0, 0, 8, y1, 16)
        io.write_zarr(a[:, y0:y1], p, bbox=box, create=False, sparse_data=True)
        assert files() == left or "v3" in kind
        np.testing.assert_array_equal(io.read_zarr(p), a)
    # and back: a part of a chunk that has no file
    a[:, 3:5] = 9
    io.write_zarr(a[:, 3:5], p, bbox=(0, 3, 0, 8, 5, 16), create=False, sparse_data=True)
    assert files() == 1 or "v3" in kind
    np.testing.assert_array_equal(io.read_zarr(p), a)
