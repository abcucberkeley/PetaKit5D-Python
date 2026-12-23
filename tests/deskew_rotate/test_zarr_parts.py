"""The large-file deskew/rotation of uint16 batches in parts (``deskew_rotate_block``): layers of
whole chunks along z, each only as wide along x as its data can reach, computed, written and
projected one after another. The files are those of a batch computed and written whole (the way
other batches still take, the reference here): every chunk file, the metadata and the MIPs."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest

from petakit5d.deskew_rotate import zarr as dz
from petakit5d.io import create_zarr, get_image_size, write_zarr
from petakit5d.jobs import framework
from petakit5d.testing import synth
from petakit5d.testing.synth import CounterRNG
from petakit5d.tools.mip import block_mips

NAME = "scan_CamA_ch0_0000t"
PX = 0.108
KW = {"batch_size": (1024, 20, 1024), "block_size": (8, 10, 16), "parse_cluster": False}


def _data(shape, empty=False):
    a = CounterRNG(5, "dsrzarr/parts").integers(0, 60000, shape, dtype=np.int64).astype(np.uint16)
    if empty:
        a[:, : shape[1] // 2, : shape[2] // 2] = 0
        a[shape[0] // 2 :, :, shape[2] // 2 :] = 0
    return a


def _files(folder):
    d = Path(folder) / "DSR"
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def _run(folder, data, dz_, *, whole=False, monkeypatch=None, spy=None, layout=None, **kw):
    folder.mkdir(parents=True)
    fn = str(folder / f"{NAME}.zarr")
    if layout:
        synth.write_zarr(fn, data, (16, 32, 32), layout)
    else:
        write_zarr(data, fn, block_size=(16, 32, 32))
    with monkeypatch.context() as m:
        real = dz._part_boxes
        if whole:
            # (a batch whose kernels are not known takes the way of whole batches)
            m.setattr(dz, "_kernel_geometry", lambda *a: None)
        m.setattr(dz, "_part_boxes", lambda *a: spy.append(real(*a)) or spy[-1])
        dz.deskew_rotate_zarr(fn, PX, dz_, **{**KW, **kw})
    return _files(folder)


@pytest.mark.parametrize("save_zero_chunks", [False, True])
@pytest.mark.parametrize(
    "shape, dz_, kw",
    [
        ((40, 47, 90), 0.5, {"reverse": True}),
        ((40, 47, 90), 0.5, {"reverse": False, "flip_zstack": True}),
        ((40, 47, 90), 0.2, {"reverse": True}),
        ((90, 21, 40), 0.3, {"reverse": True, "skew_angle": -32.45}),
        ((25, 47, 130), 0.4, {"reverse": True, "skew_angle": 60.0}),
        ((40, 47, 90), 0.5, {"reverse": True, "input_bbox": (3, 5, 7, 38, 40, 81)}),
        ((40, 47, 90), 0.5, {"reverse": True, "save_mip": False}),
        ((2, 3, 12), 0.5, {"reverse": True}),
        ((40, 47, 90), 0.5, {"reverse": True, "layout": "matlab"}),
        ((40, 47, 90), 0.2, {"reverse": True, "flip_zstack": True, "layout": "matlab"}),
    ],
)
def test_parts_give_the_files_of_whole_batches(
    tmp_path, monkeypatch, shape, dz_, kw, save_zero_chunks
):
    data = _data(shape, empty=shape[1] == 47)
    kw = {**kw, "save_zero_chunks": save_zero_chunks}
    seen, none = [], []
    a = _run(tmp_path / "parts", data, dz_, monkeypatch=monkeypatch, spy=seen, **kw)
    b = _run(tmp_path / "whole", data, dz_, whole=True, monkeypatch=monkeypatch, spy=none, **kw)
    assert seen and not none, "a batch did not take its way"
    assert sorted(a) == sorted(b)
    for k in b:
        assert a[k] == b[k], k


def test_other_inputs_are_computed_whole(tmp_path, monkeypatch):
    """single data, single results and resampling take the way they had"""
    data, seen = _data((29, 37, 61)), []
    run = {"monkeypatch": monkeypatch, "spy": seen, "reverse": True}
    _run(tmp_path / "a", data.astype(np.float32), 0.5, **run)
    _run(tmp_path / "b", data, 0.5, save_16bit=False, **run)
    _run(tmp_path / "c", data, 0.5, resample_factor=(1.5, 1.5, 1.5), **run)
    assert not seen
    _run(tmp_path / "e", data, 0.5, **run)
    assert seen


def test_a_box_outside_the_input_is_refused_by_name(tmp_path, monkeypatch):
    run = {"monkeypatch": monkeypatch, "spy": [], "reverse": True}
    for name, box in (("z", (3, 5, 7, 60, 40, 81)), ("x", (3, 5, 7, 38, 40, 95))):
        with pytest.raises(Exception, match="is empty or outside the array of shape"):
            _run(tmp_path / name, _data((40, 47, 90)), 0.5, input_bbox=box, **run)


@pytest.mark.parametrize("threads", [1, 8, 100])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("angle", [32.45, -32.45, 60.0])
def test_part_boxes_hold_all_data(threads, reverse, angle):
    """against the kernels on an input without zeros: whole chunks, in order, none twice, and
    every nonzero voxel inside; and they leave a good share of an empty region out"""
    from petakit5d.deskew_rotate.volume import deskew_rotate_volume

    vol = np.full((20, 4, 200), 1000, np.uint16)
    full = deskew_rotate_volume(vol, angle, 0.5, PX, reverse=reverse)
    g = dz._kernel_geometry(vol.shape, angle, 0.5, PX, reverse, None, "linear")
    chunk = (4, 4, 16)
    # (a region of the result that starts at a voxel (3, 0, 5) of it)
    dsr = (3, 0, 5, *full.shape)
    box = (0, 8, 0, full.shape[0] - 3, 12, full.shape[2] - 5)
    parts = dz._part_boxes(box, dsr, g.tmat, g.nz, chunk, threads)
    assert [p[0] for p in parts] == [0, *(p[3] for p in parts[:-1])] and parts[-1][3] == box[3]
    out = full[3:, :, 5:].copy()
    for p in parts:
        assert p[1] == 8 and p[4] == 12
        if p[5] > p[2]:
            assert p[2] % 16 == 0 and (p[5] % 16 == 0 or p[5] == box[5])
        out[p[0] : p[3], :, p[2] : p[5]] = 0
    assert not out.any()
    share = sum((p[3] - p[0]) * (p[5] - p[2]) for p in parts) / (box[3] * box[5])
    assert threads > 1 or share < 0.9


@pytest.mark.parametrize("separator", [".", "/"])
def test_holds_chunks(tmp_path, separator):
    p = str(tmp_path / "a.zarr")
    create_zarr(
        p, data_size=(16, 40, 64), block_size=(8, 10, 16), dtype="uint16", dim_separator=separator
    )
    assert not dz._holds_chunks(p, [(0, 0, 0, 16, 40, 64)])
    write_zarr(np.ones((8, 10, 16), np.uint16), p, bbox=(8, 20, 32, 16, 30, 48), create=False)
    assert dz._holds_chunks(p, [(0, 0, 0, 16, 40, 64)])
    assert dz._holds_chunks(p, [(8, 20, 32, 16, 30, 48)])
    assert not dz._holds_chunks(p, [(0, 0, 0, 8, 40, 64)])
    assert not dz._holds_chunks(p, [(8, 0, 48, 16, 40, 64)])
    assert not dz._holds_chunks(p, [])
    assert dz._holds_chunks(p, [(0, 0, 0, 8, 40, 64), (8, 0, 32, 16, 40, 64)])


@pytest.mark.parametrize("files", ["all", "one"])
def test_an_earlier_trys_chunks_outside_the_data_go(tmp_path, monkeypatch, files):
    data, seen = _data((40, 47, 90)), []
    run = {"monkeypatch": monkeypatch, "spy": seen, "reverse": True}
    want = _run(tmp_path / "new", data, 0.5, **run)
    size = get_image_size(str(tmp_path / "new" / "DSR" / f"{NAME}.zarr"))
    p = seen[0][0]
    empty = (0, 0, 0, 8, 10, 16) if p[2] > 0 else (0, 0, (size[2] - 1) // 16 * 16, 8, 10, size[2])
    assert empty[5] <= p[2] or empty[2] >= p[5], "the first layer reaches the box"

    folder = tmp_path / "again"
    folder.mkdir()
    fn = str(folder / f"{NAME}.zarr")
    write_zarr(data, fn, block_size=(16, 32, 32))
    call = functools.partial(dz.deskew_rotate_zarr, fn, PX, 0.5, uuid="u1", reverse=True, **KW)

    def earlier():
        """the temporary result of a call that stopped before its first block, then with chunks"""

        def stopped(*a, **k):
            raise KeyboardInterrupt

        with pytest.MonkeyPatch.context() as m:
            m.setattr(framework, "run_tasks", stopped)
            with pytest.raises(KeyboardInterrupt):
                call()
        (old,) = map(str, (folder / "DSR").glob(f"{NAME}.zarr_u1_????????"))
        box = (0, 0, 0, *size) if files == "all" else empty
        shape = [box[k + 3] - box[k] for k in range(3)]
        write_zarr(np.full(shape, 54321, np.uint16), old, bbox=box, create=False)

    earlier()
    call()
    assert _files(folder) == want


def test_block_mips_from_parts():
    a = _data((24, 20, 48))
    a[:8, :, 32:] = 0
    a[8:, :, :16] = 0
    box, mbs = (8, 40, 16, 32, 60, 64), (16, 20, 32)
    m = dz._BlockMips(box, mbs, "uint16")
    for part, b in (
        (a[:8, :, :32], (8, 40, 16, 16, 60, 48)),
        (a[8:, :, 16:], (16, 40, 32, 32, 60, 64)),
    ):
        m.add(np.ascontiguousarray(part.transpose(0, 2, 1)), b)
    for x, y in zip(m.mips, block_mips(a, box, mbs, "uint16"), strict=True):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)
