"""The edge erosion of tiles that are read without a processed copy (parity row ST9;
stitch.tile_source, tile_functions.BlockFunction): each part of a tile is eroded with the tile's
mask. The reference is always the copy that process_zarr_tile writes, or the stitching with copies.
"""

from __future__ import annotations

import os
import shutil
import signal
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from petakit5d.io import read_zarr
from petakit5d.stitch import block as SB
from petakit5d.stitch import tile_functions as TF
from petakit5d.stitch import tile_source as TS
from petakit5d.stitch import volume as V
from petakit5d.testing import slurm_fake
from petakit5d.testing.synth import write_zarr

from .test_no_copies import (
    SMALL,
    XCORR,
    _files,
    _other_voxels,
    _run,
    _same_as_with_copies,
    _some_copies,
    _stitch,
    _stop_after_tasks,
    _zarr,
)
from .test_no_copies import short_waits as short_waits  # (the fixture)
from .test_tile_source import CHUNKS, _boxes, _copy, _images, _same, _settings, _volume
from .test_volume import NAME, _grid, _skewed, _write

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

SHAPE = (13, 27, 26)
FULL = "erodeVolumeBy2DProjection"
ERODE = f"@(x){FULL}(x,2)"


@pytest.fixture(autouse=True)
def a_new_process():
    """no masks of before"""
    TS._tile_masks.clear()
    yield
    TS._tile_masks.clear()


def _tile(what: str, kind: str = "uint16", shape=SHAPE) -> np.ndarray:
    v = np.array(_volume(kind, shape))
    nz, ny, nx = shape
    if what == "zeros":
        v[:] = 0
    elif what == "slanted":
        # (a deskewed and rotated tile: empty corners, all along y)
        for z in range(nz):
            v[z, :, : z * nx // (2 * nz)] = 0
            v[z, :, nx - (nz - 1 - z) * nx // (2 * nz) :] = 0
    elif what == "one row":
        # (whole columns that only the last or the first row shows)
        v[:, 1:-1] = 0
        v[: nz // 2, 0] = 0
        v[2, :, 3] = 0
        v[nz - 3, :, nx - 4] = 0
    elif what == "holes":
        v[nz // 2, :, nx // 2] = 0
        v[:, :, 0] = 0
        v[0, :, 5:9] = 0
    if kind in ("single", "double"):
        # (NaN isn't above 0, and NaN and Inf times 0 are NaN)
        v[3, :, 7] = np.nan
        v[4, :, 8] = -np.abs(v[4, :, 8])
        v[5, 3, 9] = np.inf
        v[0, 0, 0] = np.inf
    return v


FUNCTIONS = {
    "1": f"@(x){FULL}(x,1)",
    "3": f"@(x){FULL}(x,3)",
    "wider": f"@(x){FULL}(x,40)",
    "as_wide": f"@(x){FULL}(x,13)",
    "0": f"@(x){FULL}(x,0)",
    "offset": f"@(x){FULL}(x+7,2)",
    "of_flat": f"@(x){FULL}(processFFCorrectionFrame(x,'{{ff}}','{{bg}}',1,0.25,false),2)",
    "flat_of": f"@(x)processFFCorrectionFrame({FULL}(x,2),'{{ff}}','{{bg}}',1,0.25,false)",
    "of_dark": f"@(x){FULL}(uint16(max(single(x)-single(imread('{{dark}}'))-9000,0)),2)",
    "dark_of": f"@(x)uint16(max(single({FULL}(x,1))-single(imread('{{dark}}')),0)+1)",
    "twice": f"@(x){FULL}({FULL}(x,1)-30000,2)",
    "two": f"@(x){FULL}(x-60000,1)+{FULL}(x,2)",
    "beside": f"@(x){FULL}(x-50000,1)+x",
}


def _check(tmp_path, v, fun, n=40, masks=True, **kw):
    """boxes of the source against the copy; the masks made of parts, read from their file, and
    made by a read of the whole tile"""
    raw = str(tmp_path / "raw.zarr")
    write_zarr(raw, v, CHUNKS)
    s = _settings(fun, **kw)
    folder = str(tmp_path / "masks")
    want = _copy(tmp_path, raw, "copy", **s)
    srcs = TS.tile_sources([raw], [s])
    if masks:
        srcs = TS.with_masks(srcs, folder)
    (src,) = [TS.TileSource.from_text(t.to_text()) for t in srcs]
    assert src.size == want.shape
    boxes = _boxes(want.shape, n)
    for order in (boxes[1:], boxes[1:9], boxes):
        for b in order:
            _same(src.read(b), np.ascontiguousarray(want[b[0] : b[3], b[1] : b[4], b[2] : b[5]]))
        # (the next round: a new process that finds the file; the last: no file, the whole first)
        TS._tile_masks.clear()
        if order is not boxes[1:]:
            shutil.rmtree(folder, ignore_errors=True)
    return src


@pytest.mark.parametrize("part", [1, 128])
@pytest.mark.parametrize("what", ["full", "zeros", "slanted", "one row", "holes"])
@pytest.mark.parametrize("name", FUNCTIONS)
def test_a_part_is_eroded_as_the_whole_tile(tmp_path, monkeypatch, name, what, part):
    monkeypatch.setattr(TS, "_MASK_PART", part)
    fun = FUNCTIONS[name].format(**_images(tmp_path, SHAPE[1:]))
    _check(tmp_path, _tile(what), fun)


@pytest.mark.parametrize("kind", ["uint8", "single", "double"])
@pytest.mark.parametrize("what", ["full", "slanted", "one row"])
@pytest.mark.parametrize("name", ["1", "3", "offset", "dark_of", "two"])
def test_other_classes_and_nan(tmp_path, monkeypatch, name, what, kind):
    monkeypatch.setattr(TS, "_MASK_PART", 1)
    fun = FUNCTIONS[name].format(**_images(tmp_path, SHAPE[1:]))
    if kind == "double" and name == "dark_of":
        fun = fun.replace("uint16(", "double(")
    _check(tmp_path, _tile(what, kind), fun)


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("boxes", ["none", "in", "out", "both"])
@pytest.mark.parametrize("name", ["2", "of_flat"])
def test_the_mask_is_that_of_the_cropped_and_turned_tile(tmp_path, monkeypatch, name, boxes, flip):
    monkeypatch.setattr(TS, "_MASK_PART", 1)
    in_box, out_box = [1, 3, 2, 12, 25, 25], [2, 1, 4, 9, 18, 21]
    kw = {
        "none": {},
        "in": {"input_bbox": in_box},
        "out": {"tile_out_bbox": out_box},
        "both": {"input_bbox": in_box, "tile_out_bbox": out_box},
    }[boxes]
    plane = {"none": SHAPE[1:], "in": (22, 23), "out": (17, 17), "both": (17, 17)}[boxes]
    fun = {**FUNCTIONS, "2": f"@(x){FULL}(x,2)"}[name].format(**_images(tmp_path, plane))
    _check(tmp_path, _tile("slanted"), fun, flip=flip, **kw)


@pytest.mark.parametrize("shape", [(1, 9, 11), (2, 1, 5), (3, 2, 1), (2, 9, 9), (1, 1, 1)])
@pytest.mark.parametrize("esize", [0, 1, 4])
def test_small_tiles(tmp_path, monkeypatch, shape, esize):
    """a tile of one slice is an image, which keeps its values; one voxel of a part"""
    monkeypatch.setattr(TS, "_MASK_PART", 1)
    v = np.array(_volume("uint16", shape))
    v[..., 0] = 0
    _check(tmp_path, v, f"@(x){FULL}(x,{esize})")


@pytest.mark.parametrize("fun", ["3", "offset", "of_flat", "twice"])
@pytest.mark.parametrize("boxes", ["in", "out"])
def test_a_box_that_leaves_one_slice(tmp_path, monkeypatch, fun, boxes):
    """an image, as in MATLAB: the erosion keeps its values, with a copy and without"""
    monkeypatch.setattr(TS, "_MASK_PART", 1)
    box = [4, 1, 2, 5, 24, 25]
    kw = {"in": {"input_bbox": box}, "out": {"tile_out_bbox": box}}[boxes]
    fun = FUNCTIONS[fun].format(**_images(tmp_path, (23, 23)))
    src = _check(tmp_path, np.maximum(_tile("full"), 1), fun, **kw)
    assert src.size == (1, 23, 23)
    if boxes == "out" and "ff.tif" not in fun and "30000" not in fun:
        assert np.count_nonzero(read_zarr(str(tmp_path / "copy.zarr"))) == 23 * 23


def test_one_voxel_that_decides_a_column_rounds_as_the_tile(tmp_path, monkeypatch):
    """(MATLAB's class functions round one number otherwise than an array: 0 here, not 1)"""
    monkeypatch.setattr(TS, "_MASK_PART", 1)
    v = np.full((12, 9, 14), np.float32(0.49999997), np.float32)
    # (only the last row, a chunk of its own along y, shows this column)
    v[5, :8, 5] = 0
    _check(tmp_path, v, f"@(x){FULL}(uint16(x),1)")


def test_random_scenes(tmp_path, monkeypatch):
    monkeypatch.setattr(TS, "_MASK_PART", 1)
    r = np.random.default_rng(7)
    for k in range(40):
        shape = tuple(int(n) for n in r.integers(2, 20, 3))
        v = r.integers(1, 9000, shape).astype(np.uint16)
        v[r.random(shape) < 0.5] = 0
        cols = r.random((shape[0], shape[2])) < r.choice([0, 0.02, 0.2])
        v[np.broadcast_to(cols[:, None, :], shape)] = 0
        folder = tmp_path / str(k)
        folder.mkdir()
        flip = bool(r.integers(2))
        _check(folder, v, f"@(x){FULL}(x,{r.integers(1, 4)})", 15, flip=flip)


@pytest.mark.parametrize("esize", ["1.5", "-1", "'a'", "true", "[]"])
def test_an_erosion_size_that_fails_is_left_to_the_tile_preparation(tmp_path, esize):
    write_zarr(str(tmp_path / "raw.zarr"), _tile("full"), CHUNKS)
    fun = f"@(x){FULL}(x,{esize})"
    with pytest.raises(TS.CopiesNeeded, match="the tile function fails"):
        TS.tile_sources([str(tmp_path / "raw.zarr")], [_settings(fun)])
    with pytest.raises(Exception, match="esize|Array indices"):
        _copy(tmp_path, str(tmp_path / "raw.zarr"), "copy", usr_fcn=fun)


# ---------------------------------------------------------------------------------------------
# where the masks come from and are kept
# ---------------------------------------------------------------------------------------------


def _reads(monkeypatch) -> list:
    """the boxes read from the raw tiles"""
    out = []
    real = TS.TileSource._part

    def part(self, box, nt):
        out.append(tuple(box))
        return real(self, box, nt)

    monkeypatch.setattr(TS.TileSource, "_part", part)
    return out


def _source(tmp_path, v, fun=ERODE, **kw):
    raw = str(tmp_path / "raw.zarr")
    write_zarr(raw, v, CHUNKS)
    return TS.with_masks(TS.tile_sources([raw], [_settings(fun, **kw)]), str(tmp_path / "masks"))[0]


BOX = [2, 9, 3, 6, 15, 9]


def test_a_mask_reads_no_more_of_the_tile_than_shows_it(tmp_path, monkeypatch):
    monkeypatch.setattr(TS, "_MASK_PART", 1)
    v = np.array(_tile("full"))
    v[v == 0] = 1
    v[0:4, :, 0:8] = 0
    s = _source(tmp_path, v)
    reads = _reads(monkeypatch)
    s.read(BOX)
    assert reads.pop() == tuple(BOX)
    # (4 x 4 columns of chunks: the middle one of 4 chunks along y shows all but one of them)
    assert len(reads) == 16 + 3
    assert sum(b[0] == 0 and b[2] == 0 for b in reads) == 4
    assert {(b[1], b[4]) for b in reads if b[0] > 0} == {(8, 16)}
    # (once a process)
    s.read(BOX)
    assert len(reads) == 20


def test_the_whole_tile_makes_its_mask_on_the_way(tmp_path, monkeypatch):
    s = _source(tmp_path, _tile("slanted"), FUNCTIONS["twice"])
    reads = _reads(monkeypatch)
    TS.read_whole(s)
    assert reads == [(0, 0, 0, *SHAPE)]
    assert len(os.listdir(tmp_path / "masks")) == 1
    TS._tile_masks.clear()
    s.read(BOX)
    assert reads[1:] == [tuple(BOX)]


@pytest.mark.parametrize("change", ["tile", "function", "image", "box", "flip"])
def test_a_saved_mask_is_only_for_the_same_tile_and_settings(tmp_path, monkeypatch, change):
    fun = FUNCTIONS["of_dark"].format(**_images(tmp_path, SHAPE[1:]))
    first = _source(tmp_path, _tile("full"), fun)
    first.read(BOX)
    assert len(os.listdir(tmp_path / "masks")) == 1
    TS._tile_masks.clear()
    v, kw = _tile("full"), {}
    if change == "tile":
        shutil.rmtree(tmp_path / "raw.zarr")
        v = _tile("slanted")
    elif change == "function":
        fun = fun.replace(",2)", ",1)")
    elif change == "image":
        im = _images(tmp_path, SHAPE[1:])["dark"]
        os.utime(im, ns=(10**18, 10**18))
    elif change == "box":
        kw["tile_out_bbox"] = [1, 0, 0, *SHAPE]
    else:
        kw["flip"] = True
    raw = str(tmp_path / "raw.zarr")
    if change == "tile":
        write_zarr(raw, v, CHUNKS)
    (s,) = TS.with_masks(TS.tile_sources([raw], [_settings(fun, **kw)]), str(tmp_path / "masks"))
    reads = _reads(monkeypatch)
    want = _copy(tmp_path, raw, "copy", **_settings(fun, **kw))
    got = s.read(BOX)
    _same(got, np.ascontiguousarray(want[2:6, 9:15, 3:9]))
    assert len(reads) > 1 and len(os.listdir(tmp_path / "masks")) == 2


@pytest.mark.parametrize("left", ["nothing", "half", "other bytes", "another size", "a .tmp"])
def test_a_file_that_is_no_mask_is_made_again(tmp_path, left):
    s = _source(tmp_path, _tile("slanted"))
    want = s.read(BOX)
    (name,) = os.listdir(tmp_path / "masks")
    path = tmp_path / "masks" / name
    whole = path.read_bytes()
    if left == "a .tmp":
        path.rename(f"{path}_12345678.tmp")
    elif left == "another size":
        np.save(path, np.zeros((1, 2, 2), np.uint8))
    else:
        path.write_bytes({"nothing": b"", "half": whole[:-5], "other bytes": b"x" * 200}[left])
    TS._tile_masks.clear()
    _same(s.read(BOX), want)
    assert path.read_bytes() == whole


def test_two_jobs_that_make_the_same_mask(tmp_path, monkeypatch):
    """(neither has it: both make it, at the same time) the file is whole at every moment, and
    both have the same parts"""
    s = _source(tmp_path, _tile("slanted"))
    want = _copy(tmp_path, s.path, "copy", usr_fcn=ERODE)[2:6, 9:15, 3:9]
    monkeypatch.setattr(TS, "_saved_masks", lambda *a: None)
    # (as two processes: no lock or masks in common)
    monkeypatch.setattr(TS, "_remember", lambda *a: None)
    monkeypatch.setattr(TS, "_making", {})
    keep, both = TS._keep_masks, threading.Barrier(2, timeout=60)
    real = TS._made_masks

    def made(*a):
        TS._making.clear()
        both.wait()
        return real(*a)

    monkeypatch.setattr(TS, "_made_masks", made)
    names = []

    def kept(src, masks):
        both.wait()
        keep(src, masks)
        names.append(os.listdir(tmp_path / "masks"))

    monkeypatch.setattr(TS, "_keep_masks", kept)
    out = [None, None]

    def job(k):
        out[k] = s.read(BOX)

    jobs = [threading.Thread(target=job, args=(k,)) for k in range(2)]
    for j in jobs:
        j.start()
        time.sleep(0.1)
    for j in jobs:
        j.join(60)
    for a in out:
        _same(a, np.ascontiguousarray(want))
    (name,) = os.listdir(tmp_path / "masks")
    assert name.endswith(".npy") and all(name in n for n in names)


def test_threads_of_a_process_make_a_mask_once(tmp_path, monkeypatch):
    s = _source(tmp_path, _tile("slanted"))
    calls, real = [], TS._made_masks
    monkeypatch.setattr(
        TS, "_made_masks", lambda *a: (calls.append(1), time.sleep(0.2), real(*a))[2]
    )
    jobs = [threading.Thread(target=s.read, args=(BOX,)) for _ in range(6)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join(60)
    assert len(calls) == 1


def test_the_steps_of_a_mask_share_the_threads(tmp_path, monkeypatch):
    """each part's steps get their share of the call's threads, not all CPUs each"""
    from petakit5d.flatfield import correction

    monkeypatch.setattr(TS, "_MASK_PART", 1)
    fun = f"@(x){FULL}({FULL}(processFFCorrectionFrame(x,'{{ff}}','{{bg}}',1,0.25,false)+1,1),2)"
    s = _source(tmp_path, _tile("slanted"), fun.format(**_images(tmp_path, SHAPE[1:])))
    seen = []

    def spy(where, name):
        real = getattr(where, name)
        monkeypatch.setattr(where, name, lambda *a: (seen.append((name, a[-1])), real(*a))[1])

    for where, name in ((correction, "_correct"), (TF, "_projection"), (TF, "_masked")):
        spy(where, name)
    TS._made_masks(s, 3)
    assert {n for n, _ in seen} == {"_correct", "_projection", "_masked"}
    assert {t for _, t in seen} == {1}


def _wait(pid: int, limit: float) -> int | None:
    """the child's wait status, or None when it did not end in time (then killed)"""
    end = time.monotonic() + limit
    while time.monotonic() < end:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return status
        time.sleep(0.01)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this platform")
def test_a_child_forked_while_a_mask_is_made_makes_its_own(tmp_path, monkeypatch):
    """another thread's locks at the fork, the tile's and that of the list, are new in the child
    (decision 0012)"""
    s = _source(tmp_path, _tile("slanted"))
    held, release, real = threading.Event(), threading.Event(), TS._made_masks

    def slow(*a):
        with TS._guard:
            held.set()
            release.wait(60)
        return real(*a)

    monkeypatch.setattr(TS, "_made_masks", slow)
    t = threading.Thread(target=s.read, args=(BOX,))
    t.start()
    try:
        assert held.wait(60)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # (fork of a threaded process)
            pid = os.fork()
        if pid == 0:
            code = 3
            try:
                TS._made_masks = lambda s, nt: [np.ones((s.size[0], s.size[2]), bool)]
                code = 0 if len(TS._masks(s, 1, True)) == 1 else 4
            finally:
                os._exit(code)
        status = _wait(pid, 60)
    finally:
        release.set()
        t.join(60)
    assert status is not None, "the forked child did not end in 60 s (killed)"
    assert os.waitstatus_to_exitcode(status) == 0


def test_a_tile_changed_while_its_mask_is_made_leaves_no_mask(tmp_path, monkeypatch):
    s = _source(tmp_path, _tile("slanted"))
    real = TS._made_masks

    def made(*a):
        os.utime(f"{s.path}/.zarray", ns=(1, 1))
        return real(*a)

    monkeypatch.setattr(TS, "_made_masks", made)
    s.read(BOX)
    assert os.listdir(tmp_path / "masks") == [] and TS._tile_masks == {}
    assert TS.changed([s]).endswith("was changed")


def test_a_mask_that_can_t_be_saved_is_made_where_it_is_needed(tmp_path):
    # (the volume was finished by another job, which removed the folder: it isn't made again)
    s = _source(tmp_path, _tile("slanted"))
    want = s.read(BOX)
    shutil.rmtree(tmp_path / "masks")
    TS._tile_masks.clear()
    _same(s.read(BOX), want)
    assert not os.path.exists(tmp_path / "masks")


def test_the_masks_in_memory_are_limited(tmp_path, monkeypatch):
    monkeypatch.setattr(TS, "_KEPT_MASKS", 2)
    for k in range(4):
        (tmp_path / str(k)).mkdir()
        _source(tmp_path / str(k), _tile("slanted")).read(BOX)
        assert len(TS._tile_masks) <= 2


def test_only_an_erosion_has_a_folder(tmp_path):
    raw = str(tmp_path / "raw.zarr")
    write_zarr(raw, _tile("full"), CHUNKS)
    folder = str(tmp_path / "masks")
    plain = TS.tile_sources([raw] * 2, [_settings("@(x)x+1"), _settings(FUNCTIONS["0"])])
    assert TS.with_masks(plain, folder) == plain and not os.path.exists(folder)
    # (the record of an earlier version's stitching is still that of the same tiles)
    assert "masks" not in plain[0].to_text()
    (s,) = TS.with_masks(TS.tile_sources([raw], [_settings(ERODE)]), folder)
    assert s.masks == folder and os.path.isdir(folder)


# ---------------------------------------------------------------------------------------------
# volumes
# ---------------------------------------------------------------------------------------------

FF_ERODE = f"@(x){FULL}(processFFCorrectionFrame(x,'{{r}}/ff.tif','{{r}}/bg.tif',1,0.3,false),2)"


def _corners(root):
    """the tiles as deskewed and rotated ones, with empty corners in (z, x)"""
    for f in os.listdir(root):
        if f.endswith(".zarr"):
            a = np.array(read_zarr(f"{root}/{f}"))
            nz, _, nx = a.shape
            for z in range(nz):
                a[z, :, : z * nx // (3 * nz)] = 0
                a[z, :, nx - (nz - 1 - z) * nx // (3 * nz) :] = 0
            shutil.rmtree(f"{root}/{f}")
            write_zarr(f"{root}/{f}", a, (16, 32, 32))


def _no_masks_left(root):
    tmp = f"{root}/matlab_stitch/tmp"
    assert not [n for n in os.listdir(tmp) if not n.startswith("processFunction_")]


@pytest.mark.parametrize("batches", ["small", "default"])
@pytest.mark.parametrize("method", ["none", "feather", "max", "mean", "median"])
def test_every_blend_method(tmp_path, monkeypatch, method, batches):
    monkeypatch.setattr(TS, "_MASK_PART", 1)
    kw = SMALL if batches == "small" else {}
    _, b = _same_as_with_copies(
        tmp_path, _zarr(_grid()), fun="", edge_artifacts=2, before=_corners, blend_method=method,
        secondary=True, **kw
    )  # fmt: skip
    _no_masks_left(b)


@pytest.mark.parametrize("fun", [FF_ERODE, ERODE])
def test_registered_with_a_users_function(tmp_path, fun):
    _, b = _same_as_with_copies(
        tmp_path, _zarr(_grid()), fun=fun, secondary=True, xcorr_shift=True, xy_max_offset=8,
        z_max_offset=4, xcorr_downsample=(1, 1, 1), least=3, blend_method="feather",
        local_worker_num=2, **SMALL
    )  # fmt: skip
    _no_masks_left(b)


def test_tiles_in_skewed_space(tmp_path):
    """(turned around; the pipeline's tile offset of MATLAB's string is added before the erosion)"""
    _same_as_with_copies(
        tmp_path, _zarr(_skewed()), fun="", edge_artifacts=2, tile_offset=1, blend_method="mean",
        dsr=False, dz=0.3, skew_angle=32.45, reverse=True, axis_order="-x,y,z",
        flipped_tile=[1, 0, 1, 0],
    )  # fmt: skip


def test_the_pipeline_s_stitching(tmp_path, capsys):
    """automatic_processing's call: no registration, 'none', an erosion of 2; False isn't an error
    any more"""
    kw = {"fun": "", "edge_artifacts": 2, "blend_method": "none", "before": _corners}
    _same_as_with_copies(tmp_path, _zarr(_grid()), **kw)
    assert "processed as they are read, without copies" in capsys.readouterr().out
    c = _run(tmp_path / "c", _zarr(_grid()), False, **kw)
    assert _files(c) == _files(str(tmp_path / "a"))


@pytest.mark.parametrize("windows", [False, True])
def test_another_result_of_the_same_tiles_keeps_the_distance_maps(tmp_path, monkeypatch, windows):
    """the masks' folder is each result's, and no part of what the maps and the registration are
    made of (removed, they would be missing in a stitching that runs beside this one)"""
    if windows:
        monkeypatch.setattr("petakit5d.stitch.distance._is_pc", lambda: True)
    kw = {"edge_artifacts": 2, **XCORR, **SMALL}
    root = _run(tmp_path / "a", _zarr(_grid()), None, fun="", **kw)
    top = f"{root}/matlab_stitch"

    def maps():
        # (in a folder of the volume's; on Windows, as in MATLAB, in imdist itself)
        return {p.name: p.stat().st_ino for p in Path(f"{top}/imdist").rglob("*.zarr")}

    before = maps()
    with open(f"{top}/xcorr/{NAME}/tile_sources.txt") as f:
        assert "edge_masks" not in f.read()
    fns = sorted(f"{root}/{n}" for n in os.listdir(root) if n.endswith(".zarr"))
    _, *more = _write(_zarr(_grid()), str(tmp_path / "coordinates"))
    _stitch(root, fns, *more, result_path=f"{top}/other.zarr", save_processed_tiles=None, **kw)
    assert before and maps() == before
    _same(read_zarr(f"{top}/other.zarr"), read_zarr(f"{top}/{NAME}.zarr"))


def test_copies_of_every_tile_are_used(tmp_path):
    root = _run(tmp_path / "a", _zarr(_grid()), None, fun="", edge_artifacts=2,
                before=_some_copies(4), blend_method="none")  # fmt: skip
    assert set(np.unique(read_zarr(f"{root}/matlab_stitch/{NAME}.zarr"))) == {0, 7}


@pytest.mark.parametrize("first", [True, None], ids=["primary_with_copies", "primary_without"])
def test_a_secondary_of_a_primary_stitched_before(tmp_path, first):
    kw = {"blend_method": "feather", "fun": "", "edge_artifacts": 2, **SMALL}
    want = _files(_run(tmp_path / "a", _zarr(_grid()), True, secondary=True, **kw))
    root = _run(tmp_path / "b", _zarr(_grid()), first, **kw)
    del kw["fun"]
    fns, *more = _write(_zarr(_grid()), root, "B")
    shutil.rmtree(f"{root}/zarr_processed", ignore_errors=True)
    _stitch(root, fns, *more, is_primary_ch=False, save_processed_tiles=None,
            stitch_info_fullpath=f"{root}/matlab_stitch/stitchInfo/{NAME}.mat", **kw)  # fmt: skip
    assert not os.path.exists(f"{root}/zarr_processed")
    assert _files(root) == want


@pytest.mark.parametrize("change", ["nothing", "tile"])
def test_a_stitch_that_was_stopped(tmp_path, monkeypatch, change):
    """a killed call leaves its masks; the next one uses those of the tiles that are as they were,
    and removes all"""
    monkeypatch.setattr(V, "blend_task_size", lambda *a, **k: 4)
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    tiles = _write(_zarr(_grid()), root)
    kw = {"edge_artifacts": 2, "uuid": "u1", "save_processed_tiles": None, **XCORR, **SMALL}
    with monkeypatch.context() as m:
        with pytest.raises(_stop_after_tasks(m, 3)):
            _stitch(root, *tiles, **kw)
    folder = f"{root}/matlab_stitch/tmp/edge_masks_{NAME}"
    assert sorted(os.listdir(folder)) and len(os.listdir(folder)) == 4
    for d, _, files in os.walk(f"{root}/matlab_stitch/zarr_flags"):
        for f in files:
            if f.endswith(".tmp"):
                os.remove(f"{d}/{f}")
    if change == "tile":
        _other_voxels(tiles[0][1])
    TS._tile_masks.clear()
    made, real = [], TS._keep_masks
    monkeypatch.setattr(TS, "_keep_masks", lambda s, m: (made.append(s.path), real(s, m))[1])
    _stitch(root, *tiles, **kw)
    assert [os.path.basename(p) for p in made] == (
        [os.path.basename(tiles[0][1])] if change == "tile" else []
    )
    _no_masks_left(root)
    got = _files(root)
    shutil.rmtree(f"{root}/matlab_stitch")
    _stitch(root, *tiles, **{**kw, "save_processed_tiles": True})
    assert got == _files(root)


@pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")
def test_cluster_mode(tmp_path, monkeypatch, fake_slurm):
    monkeypatch.setattr(SB, "in_process", lambda *a, **k: False)
    monkeypatch.setattr(V, "blend_task_size", lambda *a, **k: 16)
    _, b = _same_as_with_copies(
        tmp_path, _zarr(_grid()), fun="", edge_artifacts=2, before=_corners,
        blend_method="feather", secondary=True, parse_cluster=True, **SMALL
    )  # fmt: skip
    _no_masks_left(b)
