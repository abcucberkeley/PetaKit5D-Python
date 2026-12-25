"""Zarr tiles stitched without a processed copy of each (saveProcessedTiles, Python-only, parity
row ST9; stitch.tile_source): the result is, byte for byte, that of the stitching with the copies
(MATLAB's way, which test_volume.py's oracle cases hold to MATLAB), nothing is written to
zarr_processed/, and a tile that is changed or goes away meanwhile stops the stitching.
"""

from __future__ import annotations

import contextlib
import glob
import itertools
import math
import os
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from petakit5d import io as pio
from petakit5d.io import read_tiff, read_zarr
from petakit5d.stitch import block as SB
from petakit5d.stitch import blockinfo as SBI
from petakit5d.stitch import geometry as G
from petakit5d.stitch import tile_source as TS
from petakit5d.stitch import volume as V
from petakit5d.testing import slurm_fake
from petakit5d.testing.synth import CounterRNG, write_tiff, write_zarr

from .test_volume import NAME, PX, _grid, _nothing_published, _skewed, _write
from .test_volume import _stitch as _stitch_tiles

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

NAME_B = NAME.replace("CamA", "CamB")
SMALL = {"batch_size": (16, 32, 32), "block_size": (16, 16, 16)}
FLAT = "@(x)processFFCorrectionFrame(x,'{r}/ff.tif','{r}/bg.tif',1,0.3,false)"
ERODE = "@(x)erodeVolumeBy2DProjection(x,2)"


@pytest.fixture(autouse=True)
def short_waits(monkeypatch):
    """the job framework's waits between its looks at the (stand-in) jobs"""
    from petakit5d.jobs import cluster

    clock, ahead = cluster._clock, [0.0]

    def sleep(t):
        time.sleep(min(t, 0.01))
        ahead[0] += max(0, t - 0.01)

    monkeypatch.setattr(cluster, "_sleep", sleep)
    monkeypatch.setattr(cluster, "_clock", lambda: clock() + ahead[0])


def _stitch(root, fns, *a, **kw):
    return _stitch_tiles(root, fns, *a, zarr_file=fns[0].endswith(".zarr"), **kw)


def _zarr(sc):
    sc.fmt = "zarr"
    return sc


def _function(root, text=FLAT, plane=(64, 72), seed=3):
    """a function file (and the images of the flat field) in root"""
    rng = CounterRNG(seed, "no_copies")
    write_tiff(f"{root}/ff.tif", rng.integers(300, 1500, plane).astype(np.uint16))
    write_tiff(f"{root}/bg.tif", rng.integers(90, 110, plane).astype(np.uint16))
    with open(f"{root}/fun.txt", "w", newline="\n") as f:
        f.write(text.format(r=root) + "\n")
    return [[f"{root}/fun.txt"]]


def _run(folder, sc, save, *, fun=FLAT, secondary=False, before=None, plane=(64, 72), **kw):
    """a scene stitched in its own folder; the stitched volumes and the MIPs, registration, stitch
    information values and distance maps that the run left"""
    root = str(folder).replace("\\", "/")
    os.makedirs(root, exist_ok=True)
    if fun:
        kw["process_fun_path"] = _function(root, fun, plane)
    tiles = {c: _write(sc, root, c) for c in ("A", "B")[: 1 + secondary]}
    if before is not None:
        before(root)
    _stitch(root, *tiles["A"], save_processed_tiles=save, **kw)
    if secondary:
        si = f"{root}/matlab_stitch/stitchInfo/{NAME}.mat"
        _stitch(root, *tiles["B"], save_processed_tiles=save, is_primary_ch=False,
                stitch_info_fullpath=si, **kw)  # fmt: skip
    return root


def _files(root, *folders):
    """name -> voxels of the zarrs, bytes of the tiffs"""
    out = {}
    top = f"{root}/matlab_stitch"
    for folder, names, files in os.walk(top):
        rel = os.path.relpath(folder, top).replace("\\", "/")
        for n in list(names):
            if n.endswith(".zarr"):
                names.remove(n)
                a = read_zarr(f"{folder}/{n}")
                out[f"{rel}/{n}"] = (a.dtype, a.shape, a.tobytes())
        for n in files:
            if n.endswith(".tif"):
                with open(f"{folder}/{n}", "rb") as f:
                    out[f"{rel}/{n}"] = f.read()
            elif rel.startswith("xcorr") and n.endswith(".mat") and rel == "xcorr":
                out[f"{rel}/{n}"] = [a.tobytes() for a in V.read_xcorr_result(f"{folder}/{n}")]
    return out


def _same_as_with_copies(tmp_path, sc, *, least=1, kept=0, **kw):
    """the same files with the same contents both ways (kept: the distance maps that stay without
    copies only)"""
    a = _run(tmp_path / "a", sc, True, **kw)
    b = _run(tmp_path / "b", sc, None, **kw)
    assert os.path.isdir(f"{a}/zarr_processed") and not os.path.exists(f"{b}/zarr_processed")
    fa, fb = _files(a), _files(b)
    more = [n for n in sorted(fb) if n not in fa]
    assert [n for n in sorted(fa) if n not in fb] == [] and len(fa) > least
    assert len(more) == kept and all(n.startswith("imdist/") for n in more), more
    assert [n for n in fa if fa[n] != fb[n]] == []
    # (not a volume of zeros)
    assert np.frombuffer(fa[f"./{NAME}.zarr"][2], np.uint8).any()
    return a, b


@pytest.mark.parametrize("batches", ["small", "default"])
@pytest.mark.parametrize("method", ["none", "feather", "max", "mean", "median"])
def test_every_blend_method(tmp_path, method, batches):
    kw = SMALL if batches == "small" else {}
    _same_as_with_copies(tmp_path, _zarr(_grid()), blend_method=method, secondary=True, **kw)


@pytest.mark.parametrize("method", ["feather", "mean"])
def test_registered(tmp_path, method):
    # (real registration: the channel's own shifts, the secondary takes them)
    sc = _zarr(_grid())
    a, b = _same_as_with_copies(
        tmp_path, sc, blend_method=method, secondary=True, xcorr_shift=True, xy_max_offset=8,
        z_max_offset=4, xcorr_downsample=(1, 1, 1), least=3, **SMALL
    )  # fmt: skip
    assert os.path.isfile(f"{b}/matlab_stitch/xcorr/{NAME}.mat")
    assert os.listdir(f"{b}/matlab_stitch/xcorr/{NAME}")


@pytest.mark.parametrize(
    "fun", ["", FLAT, "@(x)uint16(max(single(x)-single(imread('{r}/bg.tif')),0)+1)"]
)
@pytest.mark.parametrize("boxes", ["in", "out", "both"])
def test_boxes(tmp_path, boxes, fun):
    kw = {
        "in": {"input_bbox": (1, 2, 3, 30, 60, 70)},
        "out": {"tile_out_bbox": (2, 1, 0, 31, 62, 70)},
        "both": {"input_bbox": (1, 2, 3, 31, 63, 71), "tile_out_bbox": (2, 1, 0, 29, 58, 66)},
    }[boxes]
    plane = {"in": (58, 67), "out": (61, 70), "both": (57, 66)}[boxes]
    _same_as_with_copies(tmp_path, _zarr(_grid()), fun=fun, plane=plane, blend_method="feather",
                         **SMALL, **kw)  # fmt: skip


@pytest.mark.parametrize("method", ["mean", "feather"])
def test_flipped_tiles_in_skewed_space(tmp_path, method):
    _same_as_with_copies(
        tmp_path, _zarr(_skewed()), plane=(64, 64), blend_method=method, dsr=False, dz=0.3,
        skew_angle=32.45, reverse=True, axis_order="-x,y,z", flipped_tile=[1, 0, 1, 0],
    )  # fmt: skip


@pytest.mark.parametrize("kind", ["uint8", "single"])
def test_other_classes(tmp_path, kind):
    sc = _zarr(_grid())
    sc.cls = kind
    _same_as_with_copies(tmp_path, sc, blend_method="feather", save_16bit=kind == "uint8", **SMALL)


def test_uint16_results_that_wrap(tmp_path):
    sc = _zarr(_grid())
    a, _ = _same_as_with_copies(tmp_path, sc, blend_method="none")
    raw = read_zarr(_write(sc, str(tmp_path / "raw"))[0][0]).astype(np.float64)
    n = os.path.basename(_write(sc, str(tmp_path / "raw"))[0][0])
    # (the correction divides by at most 1, so a voxel that is much darker has wrapped)
    assert np.mean(read_zarr(f"{a}/zarr_processed/{n}") < raw - 200) > 0.05


@pytest.mark.parametrize("pc", [False, True], ids=["posix", "windows"])
def test_a_secondary_with_its_own_block_information(tmp_path, monkeypatch, pc):
    """(Windows' shared folder: with copies the secondary's maps replace the primary's, as MATLAB's
    do)"""
    from petakit5d.stitch import distance

    monkeypatch.setattr(distance, "_is_pc", lambda: pc)
    sc = _zarr(_grid())
    sc.secondary, sc.short_tile = {}, 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", V.StitchVolumeWarning)
        _same_as_with_copies(
            tmp_path, sc, kept=int(pc), blend_method="feather", secondary=True, **SMALL
        )


def test_distance_maps_per_tile_and_local_workers(tmp_path):
    _same_as_with_copies(tmp_path, _zarr(_grid()), blend_method="feather", single_dist_map=False,
                         local_worker_num=2, mip_axis=(1, 1, 1), **SMALL)  # fmt: skip


def test_an_output_box_and_a_border(tmp_path):
    _same_as_with_copies(tmp_path, _zarr(_grid()), blend_method="mean", border_size=(2, 3, 1),
                         out_bbox=(2, 3, 5, 30, 90, 100), **SMALL)  # fmt: skip


# ---------------------------------------------------------------------------------------------
# where copies stay
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("why", "fun", "kw"),
    [
        ("the edge erosion needs whole tiles", ERODE, {}),
        ("the tiles are resampled", "", {"resample_type": "given", "resample_factor": (1, 2, 2),
                                         "dsr": False, "ds": True}),
        ("separate tiles are written from them", FLAT, {"blend_method": "separate"}),
        ("large files are read by path", FLAT, {"large_file": True, "pool_size": (2, 2, 2)}),
    ],
    ids=["erosion", "resample", "separate", "large_file"],
)  # fmt: skip
def test_copies_where_they_are_needed(tmp_path, capsys, why, fun, kw):
    kw = {"blend_method": "feather", **kw}
    root = str(tmp_path / "a")
    with contextlib.suppress(Exception) if why.endswith("resampled") else contextlib.nullcontext():
        _run(root, _zarr(_grid()), None, fun=fun, input_bbox=(0, 0, 0, 32, 64, 72), **kw)
    out = capsys.readouterr().out
    assert out.count("written to zarr") == 1 and why in out
    assert [d for d in os.listdir(root) if d.startswith("zarr")] != []
    with pytest.raises(V.StitchVolumeError, match=why) as e:
        _run(tmp_path / "b", _zarr(_grid()), False, fun=fun, input_bbox=(0, 0, 0, 32, 64, 72), **kw)
    assert e.value.identifier == "petakit5d:stitch:copiesNeeded"
    assert _nothing_published(str(tmp_path / "b"))


@pytest.mark.parametrize(("planes", "copies"), [(16, True), (1, False)])
def test_gzip_tiles_get_copies_where_they_are_faster(tmp_path, capsys, planes, copies):
    def gzip(root):
        tiles = glob.glob(f"{root}/*.zarr")
        assert tiles
        for p in tiles:
            a = read_zarr(p)
            pio.create_zarr(p, overwrite=True, data_size=a.shape, block_size=(planes, 32, 32),
                            dtype=str(a.dtype), compressor="gzip")  # fmt: skip
            pio.write_zarr(a, p)
            assert np.array_equal(read_zarr(p), a)
            assert pio.get_zarr_info(p).compressor["id"] == "gzip"

    kw = {"blend_method": "feather", "before": gzip, **SMALL}
    a = _run(tmp_path / "a", _zarr(_grid()), None, **kw)
    out = capsys.readouterr().out
    assert os.path.isdir(f"{a}/zarr_processed") is copies
    assert ("faster with copies" in out) is copies
    b = _run(tmp_path / "b", _zarr(_grid()), not copies, **kw)
    assert os.path.isdir(f"{b}/zarr_processed") is not copies
    assert _files(a) == _files(b)


def test_tiff_tiles_are_converted_as_before(tmp_path, capsys):
    root = _run(tmp_path / "a", _grid(), None, blend_method="none")
    assert len(os.listdir(f"{root}/zarr")) == 4
    assert "tiff tiles are converted to zarr" in capsys.readouterr().out


def test_tiles_used_as_they_are_say_nothing(tmp_path, capsys):
    root = _run(tmp_path / "a", _zarr(_grid()), None, fun="", blend_method="none")
    assert "zarr_processed" not in capsys.readouterr().out
    assert not os.path.exists(f"{root}/zarr_processed")


def test_the_line_that_says_so(tmp_path, capsys):
    _run(tmp_path / "a", _zarr(_grid()), None, blend_method="none")
    out = capsys.readouterr().out
    assert out.count("processed as they are read, without copies in zarr_processed/") == 1
    assert "saveProcessedTiles=true" in out


def _some_copies(n):
    """n of the tiles have a copy, which holds other voxels than the processing would give"""

    def make(root):
        names = sorted(f for f in os.listdir(root) if f.endswith(".zarr"))
        for f in names[:n]:
            a = np.full_like(read_zarr(f"{root}/{f}"), 7)
            write_zarr(f"{root}/zarr_processed/{f}", a, (16, 32, 32))

    return make


def test_copies_of_every_tile_are_used(tmp_path, capsys):
    root = _run(tmp_path / "a", _zarr(_grid()), None, before=_some_copies(4), blend_method="none")
    assert set(np.unique(read_zarr(f"{root}/matlab_stitch/{NAME}.zarr"))) == {0, 7}
    assert "every tile has one" in capsys.readouterr().out


def test_copies_of_some_tiles_are_left_alone(tmp_path):
    root = _run(tmp_path / "a", _zarr(_grid()), None, before=_some_copies(3), blend_method="none")
    want = _run(tmp_path / "b", _zarr(_grid()), True, blend_method="none")
    assert _files(root) == _files(want)
    assert len(os.listdir(f"{root}/zarr_processed")) == 3


def test_false_does_not_use_copies(tmp_path):
    root = _run(tmp_path / "a", _zarr(_grid()), False, before=_some_copies(4), blend_method="none")
    want = _run(tmp_path / "b", _zarr(_grid()), True, blend_method="none")
    assert _files(root) == _files(want)


# ---------------------------------------------------------------------------------------------
# restarts, and tiles that change
# ---------------------------------------------------------------------------------------------


def _stop_after_tasks(monkeypatch, n):
    """the stitching ends (as a job that is killed) after n blending tasks"""
    real, count = SB.process_stitch_block, [0]

    class Killed(BaseException):
        pass

    def task(*a, **k):
        if count[0] == n:
            raise Killed
        count[0] += 1
        return real(*a, **k)

    task.__module__, task.__qualname__ = real.__module__, real.__qualname__
    monkeypatch.setattr(SB, "process_stitch_block", task)
    return Killed


@pytest.mark.parametrize("change", ["nothing", "flat_field", "tile"])
@pytest.mark.parametrize("method", ["feather", "mean"])
def test_a_stitch_started_again(tmp_path, monkeypatch, method, change):
    # (feather: the distance maps of before are made again too when the flat field or a tile was
    # changed)
    sc = _zarr(_grid())
    kw = {"blend_method": method, "uuid": "u1", "save_processed_tiles": None, **SMALL}
    monkeypatch.setattr(V, "blend_task_size", lambda *a, **k: 4)
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    kw["process_fun_path"] = _function(root)
    tiles = _write(sc, root)
    with monkeypatch.context() as m:
        killed = _stop_after_tasks(m, 3)
        with pytest.raises(killed):
            _stitch(root, *tiles, **kw)
    flags = f"{root}/matlab_stitch/zarr_flags"
    left = [f for d in os.listdir(flags) for f in os.listdir(f"{flags}/{d}") if f.endswith(".mat")]
    assert len(left) == 3
    # (the task's marker, which a process that is gone doesn't hold; this one is still there)
    for d, _, files in os.walk(flags):
        for f in files:
            if f.endswith(".tmp"):
                os.remove(f"{d}/{f}")
    if change == "flat_field":
        _function(root, seed=9)
    elif change == "tile":
        a = read_zarr(tiles[0][1])
        shutil.rmtree(tiles[0][1])
        write_zarr(tiles[0][1], a[::-1], (16, 32, 32))
    _stitch(root, *tiles, **kw)
    # the same volume as from the start with what is there now
    kw["save_processed_tiles"] = True
    os.rename(f"{root}/matlab_stitch", f"{root}/first")
    _stitch(root, *tiles, **kw)
    got = read_zarr(f"{root}/first/{NAME}.zarr")
    assert np.array_equal(got, read_zarr(f"{root}/matlab_stitch/{NAME}.zarr"))


def _during_the_blending(monkeypatch, do):
    """do() once the second blending task starts"""
    real, count = SB.process_stitch_block, [0]

    def task(*a, **k):
        count[0] += 1
        if count[0] == 2:
            do()
        return real(*a, **k)

    task.__module__, task.__qualname__ = real.__module__, real.__qualname__
    monkeypatch.setattr(SB, "process_stitch_block", task)


@pytest.mark.parametrize("stage", ["registration", "maps", "blending", "last"])
@pytest.mark.parametrize("cluster", [False, True], ids=["local", "cluster"])
@pytest.mark.usefixtures("late_looks_at_once")
def test_a_raw_tile_removed_in_the_middle(tmp_path, monkeypatch, request, stage, cluster):
    # the job framework counts a task whose input is missing as done: without the check the volume
    # would be published with empty batches
    from petakit5d.jobs import framework

    if cluster:
        if os.name == "nt":
            pytest.skip("The fake Slurm needs a POSIX shell.")
        request.getfixturevalue("fake_slurm")
        monkeypatch.setattr(SB, "in_process", lambda *a, **k: False)
    monkeypatch.setattr(V, "blend_task_size", lambda *a, **k: 4)
    sc = _zarr(_grid())
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    fun = _function(root)
    tiles = _write(sc, root)

    def remove():
        shutil.rmtree(tiles[0][3], ignore_errors=True)

    if stage == "blending":
        _during_the_blending(monkeypatch, remove)
    else:
        real = framework.run_tasks

        def run(inputs, outputs, tasks, *a, **k):
            name = {"registration": "xcorr_tile", "maps": "imdist", "last": "blocks_"}[stage]
            mine = any(name in str(o) and "block_info" not in str(o) for o in outputs)
            if mine and stage != "last":
                remove()
            done = real(inputs, outputs, tasks, *a, **k)
            if mine and stage == "last":
                # (every batch is blended: the tile is still missed before the volume is published)
                remove()
            return done

        monkeypatch.setattr(framework, "run_tasks", run)
    with pytest.raises(Exception) as e:
        _stitch(root, *tiles, blend_method="feather", process_fun_path=fun, parse_cluster=cluster,
                xcorr_shift=stage == "registration", xy_max_offset=8, z_max_offset=4,
                single_dist_map=False, **SMALL)  # fmt: skip
    if stage == "blending" and not cluster:
        # (the task that reads the tile next ends the stitching, as every task's error does
        # without the cluster)
        assert isinstance(e.value, (FileNotFoundError, TS.TileSourceError))
        assert os.path.basename(tiles[0][3]) in str(e.value)
    elif stage != "registration":
        assert os.path.basename(tiles[0][3]) in str(e.value) and "was removed" in str(e.value)
        assert e.value.identifier == "petakit5d:stitch:tileChanged"
    assert not os.path.exists(f"{root}/matlab_stitch/{NAME}.zarr")
    if stage == "last" or (stage == "blending" and cluster):
        assert _nothing_published(root)


def _registered(monkeypatch, do=None, stop=None):
    """one entry per registration task that ran; ``do`` before the second, KeyboardInterrupt at
    ``stop``"""
    from petakit5d.stitch import registration as R

    real, seen = R.cross_correlation_registration, []

    def task(*a, **k):
        if len(seen) == stop:
            raise KeyboardInterrupt
        seen.append(1)
        if len(seen) == 2 and do is not None:
            do()
        return real(*a, **k)

    task.__module__, task.__qualname__ = real.__module__, real.__qualname__
    monkeypatch.setattr(R, "cross_correlation_registration", task)
    return seen


def _other_voxels(tile):
    """another tile in the place of a tile: the same scene moved by 2 planes, 3 and 2 voxels"""
    a = np.roll(read_zarr(tile), (2, 3, 2), (0, 1, 2))
    shutil.rmtree(tile)
    write_zarr(tile, a, (16, 32, 32))


XCORR = {"xcorr_shift": True, "xy_max_offset": 8, "z_max_offset": 4, "blend_method": "feather"}


@pytest.mark.usefixtures("late_looks_at_once")
def test_a_tile_replaced_during_the_registration_leaves_no_shifts(tmp_path, monkeypatch):
    # the next stitching would take the registration of the mixture over, without an error
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    fun = _function(root)
    tiles = _write(_zarr(_grid()), root)
    with monkeypatch.context() as m:

        def change():
            shutil.copytree(f"{root}/matlab_stitch/xcorr/{NAME}", tmp_path / "late")
            _other_voxels(tiles[0][1])

        seen = _registered(m, change)
        with pytest.raises(V.StitchVolumeError, match="was changed") as e:
            _stitch(root, *tiles, process_fun_path=fun, **XCORR, **SMALL)
        assert len(seen) > 2 and e.value.identifier == "petakit5d:stitch:tileChanged"
    assert os.listdir(f"{root}/matlab_stitch/xcorr/{NAME}") == [V._REGISTERED]
    assert not os.path.exists(f"{root}/matlab_stitch/xcorr/{NAME}.mat")
    # (a job that was still running leaves a result of the tile that is gone)
    name = f"{root}/matlab_stitch/xcorr/{NAME}"
    late = [f for f in os.listdir(tmp_path / "late") if f.endswith(".mat")]
    assert late
    for f in late:
        shutil.copy(f"{tmp_path}/late/{f}", f"{name}/{f}")
    _stitch(root, *tiles, process_fun_path=fun, **XCORR, **SMALL)
    again = _files(root)
    shutil.rmtree(f"{root}/matlab_stitch")
    _stitch(root, *tiles, process_fun_path=fun, save_processed_tiles=True, **XCORR, **SMALL)
    assert again == _files(root) and f"xcorr/{NAME}.mat" in again


@pytest.mark.parametrize("change", ["nothing", "tile", "flat_field"])
@pytest.mark.parametrize("finished", [False, True], ids=["stopped", "finished"])
def test_the_registration_of_other_tiles_is_made_again(tmp_path, monkeypatch, finished, change):
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    fun = _function(root)
    tiles = _write(_zarr(_grid()), root)
    with monkeypatch.context() as m:
        seen = _registered(m, stop=None if finished else 2)
        with contextlib.nullcontext() if finished else pytest.raises(KeyboardInterrupt):
            _stitch(root, *tiles, process_fun_path=fun, **XCORR, **SMALL)
        first = len(seen)
    before = _files(root).get(f"xcorr/{NAME}.mat")
    shutil.rmtree(f"{root}/matlab_stitch/{NAME}.zarr", ignore_errors=True)
    if change == "tile":
        _other_voxels(tiles[0][1])
    elif change == "flat_field":
        _function(root, seed=4)
    with monkeypatch.context() as m:
        seen = _registered(m)
        _stitch(root, *tiles, process_fun_path=fun, **XCORR, **SMALL)
        pairs = len(seen)
    again = _files(root)
    shutil.rmtree(f"{root}/matlab_stitch")
    with monkeypatch.context() as m:
        seen = _registered(m)
        _stitch(root, *tiles, process_fun_path=fun, save_processed_tiles=True, **XCORR, **SMALL)
        every = len(seen)
    if finished and change != "tile":
        # (as with the copies: a finished registration stays when the processing was changed)
        assert first == every and pairs == 0 and again[f"xcorr/{NAME}.mat"] == before
    else:
        assert pairs == (every - first if change == "nothing" else every)
        assert again == _files(root)


@pytest.mark.parametrize("change", ["nothing", "before the copies", "after the copies"])
def test_a_registration_of_raw_tiles_is_kept_for_their_own_copies_only(
    tmp_path, monkeypatch, change
):
    """(parity row ST9) raw tiles were registered, and copies are stitched then: a registration that
    was finished was kept without a look at the tiles"""
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    fun = _function(root)
    tiles = _write(_zarr(_grid()), root)
    _stitch(root, *tiles, process_fun_path=fun, save_processed_tiles=False, **XCORR, **SMALL)
    assert os.path.exists(f"{root}/matlab_stitch/xcorr/{NAME}/{V._REGISTERED}")
    before = _files(root)[f"xcorr/{NAME}.mat"]

    def copies() -> int:
        shutil.rmtree(f"{root}/matlab_stitch/{NAME}.zarr")
        with monkeypatch.context() as m:
            seen = _registered(m)
            _stitch(root, *tiles, process_fun_path=fun, save_processed_tiles=True, **XCORR, **SMALL)
        return len(seen)

    if change == "after the copies":
        assert copies() == 0
    if change != "nothing":
        _other_voxels(tiles[0][1])
    pairs = copies()
    got = _files(root)
    if change == "before the copies":
        assert pairs > 0
        shutil.rmtree(f"{root}/matlab_stitch/xcorr")
        assert copies() == pairs and _files(root) == got
    else:
        assert pairs == 0 and got[f"xcorr/{NAME}.mat"] == before


def test_a_registration_of_newer_raw_tiles_is_not_for_older_copies(tmp_path, monkeypatch):
    """(parity row ST9) the copies of an earlier run, then another tile that was registered raw: the
    copies are stitched with their own shifts"""
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    fun = _function(root)
    tiles = _write(_zarr(_grid()), root)
    kw = {"process_fun_path": fun, **XCORR, **SMALL}
    _stitch(root, *tiles, save_processed_tiles=True, **kw)
    want = _files(root)
    shutil.rmtree(f"{root}/matlab_stitch")
    _other_voxels(tiles[0][1])
    _stitch(root, *tiles, save_processed_tiles=False, **kw)
    shutil.rmtree(f"{root}/matlab_stitch/{NAME}.zarr")
    seen = _registered(monkeypatch)
    _stitch(root, *tiles, save_processed_tiles=True, **kw)
    assert seen and _files(root) == want


def test_a_registration_of_older_copies_is_not_for_the_raw_tiles_again(tmp_path, monkeypatch):
    """(parity row ST9) older copies are stitched between two stitchings of the changed raw tiles:
    the second one took the copies' shifts, without a word"""
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    tiles = _write(_zarr(_grid()), root)
    kw = {"process_fun_path": _function(root), **XCORR, **SMALL}
    _stitch(root, *tiles, save_processed_tiles=True, **kw)
    shutil.rmtree(f"{root}/matlab_stitch")
    _other_voxels(tiles[0][1])
    _stitch(root, *tiles, save_processed_tiles=False, **kw)
    want = _files(root)
    for save in (True, False):
        shutil.rmtree(f"{root}/matlab_stitch/{NAME}.zarr")
        with monkeypatch.context() as m:
            seen = _registered(m)
            _stitch(root, *tiles, save_processed_tiles=save, **kw)
        assert seen and (_files(root) == want) != save
    # (nothing changed: it is kept)
    shutil.rmtree(f"{root}/matlab_stitch/{NAME}.zarr")
    seen = _registered(monkeypatch)
    _stitch(root, *tiles, save_processed_tiles=False, **kw)
    assert not seen and _files(root) == want


@pytest.mark.parametrize("what", ["a time ahead", "a file beside the chunks", "one clock tick"])
def test_times_that_mislead_keep_no_registration(tmp_path, monkeypatch, what):
    """(parity row ST9) a changed tile whose time is ahead of the storage's clock looked as if it
    was changed after its copy was made, and older copies as new ones once something was put in
    their folders, or if the tile was changed within one tick of the storage's times"""
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    tiles = _write(_zarr(_grid()), root)
    kw = {"process_fun_path": _function(root), **XCORR, **SMALL}
    if what == "a time ahead":
        _stitch(root, *tiles, save_processed_tiles=False, **kw)
        _other_voxels(tiles[0][1])
        for p in (tiles[0][1], f"{tiles[0][1]}/.zarray"):
            os.utime(p, (time.time() + 600,) * 2)
    else:
        _stitch(root, *tiles, save_processed_tiles=True, **kw)
        shutil.rmtree(f"{root}/matlab_stitch")
        _other_voxels(tiles[0][1])
        if what == "one clock tick":
            from petakit5d.jobs import files as jfiles

            tick = max(jfiles.change_time_ns(p) for p in (tiles[0][1], f"{tiles[0][1]}/.zarray"))
            for name in os.listdir(f"{root}/zarr_processed"):
                for p in (f"{root}/zarr_processed/{name}", f"{root}/zarr_processed/{name}/.zarray"):
                    os.utime(p, ns=(tick, tick))
        _stitch(root, *tiles, save_processed_tiles=False, **kw)
        if what == "a file beside the chunks":
            for name in os.listdir(f"{root}/zarr_processed"):
                Path(root, "zarr_processed", name, ".DS_Store").write_text("x")
    shutil.rmtree(f"{root}/matlab_stitch/{NAME}.zarr")
    seen = _registered(monkeypatch)
    _stitch(root, *tiles, save_processed_tiles=True, **kw)
    assert seen


def test_a_registration_is_kept_for_the_same_tiles_stitched_as_they_are(tmp_path, monkeypatch):
    # (without a function no copies are made; the tiles' change time is newer than their time, as
    # that of tiles that were copied with their times)
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    tiles = _write(_zarr(_grid()), root)
    _stitch(root, *tiles, process_fun_path=_function(root), **XCORR, **SMALL)
    before = _files(root)[f"xcorr/{NAME}.mat"]
    shutil.rmtree(f"{root}/matlab_stitch/{NAME}.zarr")
    for tile in tiles[0]:
        os.utime(tile, ns=(1, os.stat(tile).st_mtime_ns))
    seen = _registered(monkeypatch)
    _stitch(root, *tiles, **XCORR, **SMALL)
    assert not seen and _files(root)[f"xcorr/{NAME}.mat"] == before


def test_a_registration_without_a_record_is_kept(tmp_path, monkeypatch):
    # (with copies, of MATLAB or of an earlier version)
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    fun = _function(root)
    tiles = _write(_zarr(_grid()), root)
    _stitch(root, *tiles, process_fun_path=fun, save_processed_tiles=True, **XCORR, **SMALL)
    assert not os.path.exists(f"{root}/matlab_stitch/xcorr/{NAME}/{V._REGISTERED}")
    want = _files(root)
    shutil.rmtree(f"{root}/matlab_stitch/{NAME}.zarr")
    shutil.rmtree(f"{root}/zarr_processed")
    seen = _registered(monkeypatch)
    _stitch(root, *tiles, process_fun_path=fun, **XCORR, **SMALL)
    assert not seen and _files(root) == want


def test_a_flat_field_changed_in_the_middle(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "blend_task_size", lambda *a, **k: 4)
    root = str(tmp_path / "a").replace("\\", "/")
    os.makedirs(root)
    fun = _function(root)
    tiles = _write(_zarr(_grid()), root)
    _during_the_blending(monkeypatch, lambda: os.utime(f"{root}/ff.tif", ns=(1, 1)))
    with pytest.raises(TS.TileSourceError, match="ff.tif was changed"):
        _stitch(root, *tiles, blend_method="mean", process_fun_path=fun, **SMALL)
    assert not os.path.exists(f"{root}/matlab_stitch/{NAME}.zarr")


# ---------------------------------------------------------------------------------------------
# cluster mode, the MATLAB-name layer
# ---------------------------------------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")
def test_cluster_mode(tmp_path, monkeypatch, fake_slurm):
    from petakit5d.jobs import framework

    monkeypatch.setattr(SB, "in_process", lambda *a, **k: False)
    monkeypatch.setattr(V, "blend_task_size", lambda *a, **k: 16)
    seen = []
    real = framework.run_tasks

    def run(inputs, outputs, tasks, *a, **k):
        seen.append((list(inputs), list(outputs), k))
        if any("xcorr_tile" in str(o) for o in outputs):
            # (the registration is for the jobs alone, which run nothing here)
            k["parse_cluster"] = False
        return real(inputs, outputs, tasks, *a, **k)

    monkeypatch.setattr(framework, "run_tasks", run)
    a, b = _same_as_with_copies(
        tmp_path, _zarr(_grid()), blend_method="feather", secondary=True, xcorr_shift=True,
        xy_max_offset=8, z_max_offset=4, xcorr_downsample=(1, 1, 1), parse_cluster=True,
        **SMALL
    )  # fmt: skip
    # (no task lists a copy that is not there)
    mine = [(i, o, k) for i, o, k in seen if any(str(b) in str(x) for x in o)]
    flat = [p for i, _, _ in mine for x in i for p in ([x] if isinstance(x, str) else x)]
    assert flat and not any("zarr_processed" in p for p in flat)
    blend = [i for i, o, _ in mine if "/blocks_" in o[0] and "zarr_flags" in o[0]]
    assert len(blend) >= 2
    for inputs in blend:
        for x in inputs:
            assert x[0].endswith(".json") and all(p.endswith(".zarr") for p in x[1:])
            assert len(x) > 1


def test_task_size_where_the_blending_processes_the_tiles(monkeypatch):
    def size(n, b, cluster=True, workers=1):
        return V.blend_task_size(n, b, cluster, workers, processes_tiles=True)

    monkeypatch.setattr(V, "PROCESSING_BATCHES", 10)
    assert size(80, (512, 512, 512)) == 10
    assert size(80, (500, 500, 500)) == 11
    # (large batches: at least one)
    assert size(80, (2048, 2048, 2048)) == 1
    # (at most 5,000 jobs, within the same limit as with copies)
    assert size(60_000, (512, 512, 512)) == 12
    for n in (200_000, 10**6):
        assert size(n, (512, 512, 512)) == V.blend_task_size(n, (512, 512, 512), True)
    # (without jobs as with copies)
    for w in (1, 4):
        want = V.blend_task_size(900, (512, 512, 512), False, w)
        assert size(900, (512, 512, 512), False, w) == want


@pytest.mark.parametrize("first", [True, None], ids=["primary_with_copies", "primary_without"])
def test_a_secondary_takes_its_primary_s_task_size(tmp_path, monkeypatch, first):
    """(a primary that an earlier version stitched, with copies, has larger tasks)"""

    def sizes(*a, processes_tiles=False):
        return 8 if processes_tiles else 16

    monkeypatch.setattr(V, "blend_task_size", sizes)
    seen = []
    real = V._blend
    monkeypatch.setattr(V, "_blend", lambda **k: (seen.append(k["task_size"]), real(**k)))
    kw = {"blend_method": "feather", **SMALL}
    want = _files(_run(tmp_path / "a", _zarr(_grid()), True, secondary=True, **kw))
    assert seen == [16, 16]
    seen.clear()
    root = _run(tmp_path / "b", _zarr(_grid()), first, **kw)
    kw["stitch_info_fullpath"] = f"{root}/matlab_stitch/stitchInfo/{NAME}.mat"
    kw["process_fun_path"] = [[f"{root}/fun.txt"]]
    for save in (None, True):
        fns, *more = _write(_zarr(_grid()), root, "B")
        _stitch(root, fns, *more, save_processed_tiles=save, is_primary_ch=False, **kw)
        assert _files(root) == want
        shutil.rmtree(f"{root}/matlab_stitch/{NAME_B}.zarr")
    assert seen == [16 if first else 8] * 3


def test_a_changed_tile_leaves_the_result_that_another_job_finished(tmp_path, monkeypatch):
    """Another job of the volume made the last flags and removed them (it makes its MIP, then puts
    the temporary result in place): a tile that is changed now is no reason to remove that"""
    from petakit5d.jobs import framework

    real, left = framework.run_tasks, []

    def run(inputs, outputs, tasks, *a, **k):
        done = real(inputs, outputs, tasks, *a, **k)
        if "/blocks_" in outputs[0] and "zarr_flags" in outputs[0]:
            shutil.rmtree(os.path.dirname(outputs[0]))
            tile = next(p for p in inputs[0] if p.endswith(".zarr"))
            os.utime(f"{tile}/.zarray", (1, 1))
            left.extend(
                f.path for f in os.scandir(f"{tmp_path}/a/matlab_stitch") if ".zarr_" in f.name
            )
        return done

    monkeypatch.setattr(framework, "run_tasks", run)
    root = _run(tmp_path / "a", _zarr(_grid()), None, blend_method="mean", **SMALL)
    assert len(left) == 1 and os.path.isfile(f"{left[0]}/.zarray")
    assert not os.path.exists(f"{root}/matlab_stitch/{NAME}.zarr")


def test_the_matlab_name_layer(tmp_path):
    from petakit5d import matlab

    outs = []
    for k, v in (("a", True), ("b", None), ("c", False)):
        root = str(tmp_path / k).replace("\\", "/")
        os.makedirs(f"{root}/matlab_stitch")
        fun = _function(root)
        fns, xyz, tidx = _write(_zarr(_grid()), root)
        matlab.XR_stitching_frame_zarr_dev_v1(
            fns, xyz, "DSR", True, "resampleType", "isotropic", "xyPixelSize", PX, "dz", PX,
            "tileIdx", tidx, "zarrFile", True, "processFunPath", fun[0], "xcorrShift", False,
            "parseCluster", False, "saveProcessedTiles", v,
        )  # fmt: skip
        assert os.path.exists(f"{root}/zarr_processed") == (v is True)
        outs.append(_files(root))
    assert outs[0] == outs[1] == outs[2]


@pytest.mark.parametrize("pc", [False, True], ids=["posix", "windows"])
def test_a_volume_leaves_the_maps_that_others_blend_with(tmp_path, monkeypatch, pc):
    """on Windows the volumes of a result folder share imdist/: a volume whose tiles have another
    size makes maps of its own beside the primary's, with which the volumes after it blend"""
    from petakit5d.stitch import distance

    from .test_dataset import GRID_GT, GRID_TILE, name_of, random_volume, write_tiles
    from .test_dataset import stitch as stitch_dataset

    monkeypatch.setattr(distance, "_is_pc", lambda: pc)
    gt, outs = random_volume(GRID_GT), []
    tiles = (GRID_TILE, (GRID_TILE[0] - 2, *GRID_TILE[1:]), GRID_TILE)
    for save in (True, None):
        data = tmp_path / str(save)
        for it, tile in enumerate(tiles):
            csv = write_tiles(data, gt, iter=it, tile=tile)
        for f in sorted(data.glob("*.tif")):
            write_zarr(str(f)[:-4] + ".zarr", read_tiff(str(f)), (16, 32, 32))
            f.unlink()
        with open(csv) as f:
            text = f.read()
        with open(csv, "w", newline="\n") as f:
            f.write(text.replace(".tif", ".zarr"))
        with open(f"{data}/fun.txt", "w", newline="\n") as f:
            f.write("@(x)x+1000\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", V.StitchVolumeWarning)
            stitch_dataset(data, csv, zarr_file=True, process_fun_path=f"{data}/fun.txt",
                           blend_method="feather", save_processed_tiles=save, **SMALL)  # fmt: skip
        outs.append(_files(str(data)))
    assert all(f"./{name_of(it)}.zarr" in outs[0] for it in range(3))
    assert sum(n.startswith("imdist/") for n in outs[0]) == 2
    assert outs[0] == outs[1]


@pytest.mark.parametrize("pc", [False, True], ids=["posix", "windows"])
@pytest.mark.parametrize(
    "before", ["same", "B without copies", "B with copies", "own copies", "no record"]
)
def test_no_maps_of_a_changed_tile_are_kept(tmp_path, monkeypatch, before, pc):
    """the maps of a volume whose tile was changed since are made again, also where the record is
    another volume's (Windows' shared folder), is of copies that are gone (an earlier version's
    result folder) or is gone: the maps and the result are those of a new folder"""
    from petakit5d.stitch import distance

    # (a function that keeps a tile's zeros, which the maps are made of)
    sc, low = _zarr(_grid()), "@(x)min(x,3000)"
    kw = {"blend_method": "feather", **SMALL}
    fns, *places = _write(sc, str(tmp_path / "names"))
    names = [os.path.basename(fn) for fn in fns]

    def change(root):
        first = f"{root}/{names[0]}"
        a = np.asarray(read_zarr(first)).copy()
        a[:, :, : a.shape[2] // 2] = 0
        shutil.rmtree(first)
        write_zarr(first, a, (16, 32, 32))

    monkeypatch.setattr(distance, "_is_pc", lambda: pc)
    root = _run(tmp_path / "a", sc, before == "own copies" or None, fun=low, **kw)
    old = _files(root)
    fun = {"process_fun_path": [[f"{root}/fun.txt"]]}
    if before.startswith("B"):
        save = before == "B with copies"
        _stitch(root, *_write(sc, root, "B"), save_processed_tiles=save, **fun, **kw)
    elif before == "own copies":
        shutil.rmtree(f"{root}/zarr_processed")
    elif before == "no record":
        records = list(Path(f"{root}/matlab_stitch/imdist").rglob("parameters.mat"))
        assert len(records) == 1
        records[0].unlink()
    change(root)
    shutil.rmtree(f"{root}/matlab_stitch/{NAME}.zarr")
    _stitch(root, [f"{root}/{n}" for n in names], *places, **fun, **kw)
    new = _files(root)
    fresh = _files(_run(tmp_path / "b", sc, None, fun=low, before=change, **kw))
    maps = [n for n in fresh if n.startswith("imdist/")]
    assert maps and any(fresh[n] != old[n] for n in maps)
    assert [n for n in [*maps, f"./{NAME}.zarr"] if new[n] != fresh[n]] == []


@pytest.mark.parametrize("pc", [False, True], ids=["posix", "windows"])
@pytest.mark.parametrize("why", ["asked for", "the function needs them"])
def test_no_maps_of_raw_tiles_are_kept_for_copies(tmp_path, monkeypatch, why, pc):
    """a volume stitched without copies and then with them (of a tile that was changed since, or by
    another function, for which they are made by themselves): the maps are those of the copies"""
    from petakit5d.stitch import distance

    monkeypatch.setattr(distance, "_is_pc", lambda: pc)
    sc, low = _zarr(_grid()), "@(x)min(x,3000)"
    kw = {"blend_method": "feather", **SMALL}
    fns, *places = _write(sc, str(tmp_path / "names"))
    names = [os.path.basename(fn) for fn in fns]

    def change(root):
        first = f"{root}/{names[0]}"
        a = np.asarray(read_zarr(first)).copy()
        a[:, :, : a.shape[2] // 2] = 0
        shutil.rmtree(first)
        write_zarr(first, a, (16, 32, 32))

    asked = why == "asked for"
    root = _run(tmp_path / "a", sc, None, fun=low, before=None if asked else change, **kw)
    old = _files(root)
    if asked:
        change(root)
    else:
        with open(f"{root}/fun.txt", "w", newline="\n") as f:
            f.write(ERODE + "\n")
    shutil.rmtree(f"{root}/matlab_stitch/{NAME}.zarr")
    fun = {"process_fun_path": [[f"{root}/fun.txt"]]}
    save = True if asked else None
    _stitch(root, [f"{root}/{n}" for n in names], *places, save_processed_tiles=save, **fun, **kw)
    assert os.path.isdir(f"{root}/zarr_processed")
    new = _files(root)
    fresh = _files(_run(tmp_path / "b", sc, save, fun=low if asked else ERODE, before=change, **kw))
    maps = [n for n in fresh if n.startswith("imdist/")]
    assert maps and any(fresh[n] != old[n] for n in maps)
    assert [n for n in [*maps, f"./{NAME}.zarr"] if new[n] != fresh[n]] == []


def test_only_a_volume_s_own_maps_go_and_each_at_once(tmp_path, monkeypatch):
    """in Windows' shared folder: another volume's maps stay, also of a tile whose name begins with
    this one's, and with ``single_dist_map`` False and other tile positions; a map that another call
    has just removed is no error; and none is removed chunk by chunk under its own name"""
    from petakit5d.jobs import publish
    from petakit5d.stitch import distance

    monkeypatch.setattr(distance, "_is_pc", lambda: True)
    sc = _zarr(_grid())
    kw = {"blend_method": "feather", "single_dist_map": False, **SMALL}
    root = _run(tmp_path / "a", sc, None, fun="@(x)min(x,3000)", **kw)
    folder = f"{root}/matlab_stitch/imdist"
    fns, c, t = _write(sc, root, "B")
    fun = {"process_fun_path": [[f"{root}/fun.txt"]]}
    _stitch(root, fns, c, t, **fun, **kw)
    maps = sorted(n for n in os.listdir(folder) if n.endswith(".zarr"))
    first = next(n for n in maps if "CamB" in n)
    longer = first.replace("_wr_", "_b_wr_")
    shutil.copytree(f"{folder}/{first}", f"{folder}/{longer}")
    others = [n for n in maps if "CamA" in n] + [longer]
    assert len(others) == len(fns) + 1
    shutil.rmtree(f"{root}/matlab_stitch/{NAME_B}.zarr")
    c = c.copy()
    c[-1, 0] += 0.108 * 4
    listdir, remove, gone = os.listdir, publish.remove_path, []

    def listed(path="."):  # (each name twice: the second is of a map that is gone by then)
        names = listdir(path)
        return names * 2 if os.path.normpath(path) == os.path.normpath(folder) else names

    def removed(path, *a, **k):
        gone.append(os.path.basename(str(path)))
        return remove(path, *a, **k)

    monkeypatch.setattr(distance.os, "listdir", listed)
    monkeypatch.setattr(publish, "remove_path", removed)
    _stitch(root, fns, c, t, **fun, **kw)
    monkeypatch.undo()
    now = sorted(n for n in os.listdir(folder) if n.endswith(".zarr"))
    assert [n for n in others if n not in now] == []
    of_b = [n for n in gone if "CamB" in n and "_wr_" in n]
    # (each map once under another name; the second time nothing is there under its own)
    assert len(of_b) == 2 * len(fns)
    assert sum(not n.endswith(".zarr") for n in of_b) == len(fns)


@pytest.mark.parametrize("cli", [False, True], ids=["python", "cli"])
def test_the_dataset_s_option(tmp_path, cli):
    from .test_dataset import GRID_GT, dp, random_volume, write_tiles
    from .test_dataset import stitch as stitch_dataset

    outs = []
    for k, v in (("a", True), ("b", None), ("c", False)):
        data = tmp_path / k
        csv = write_tiles(data, random_volume(GRID_GT))
        for f in sorted(data.glob("*.tif")):
            write_zarr(str(f)[:-4] + ".zarr", read_tiff(str(f)), (16, 32, 32))
            f.unlink()
        with open(csv) as f:
            text = f.read()
        with open(csv, "w", newline="\n") as f:
            f.write(text.replace(".tif", ".zarr"))
        with open(f"{data}/fun.txt", "w", newline="\n") as f:
            f.write("@(x)x+1000\n")
        kw = {} if v is None else {"save_processed_tiles": v}
        if cli:
            from petakit5d.cli import main

            opts = [] if v is None else ["--save-processed-tiles", str(v).lower()]
            code = main.main([
                "stitch_dataset", dp(data), str(csv), "--dsr", "true", "--resample-type",
                "isotropic", "--xy-pixel-size", "0.108", "--xcorr-shift", "false",
                "--channel-patterns", '["CamA_ch0"]', "--primary-ch", "CamA_ch0",
                "--parse-cluster", "false", "--zarr-file", "true", "--process-fun-path",
                f"{data}/fun.txt", *opts,
            ])  # fmt: skip
            assert not code
        else:
            stitch_dataset(data, csv, zarr_file=True, process_fun_path=f"{data}/fun.txt", **kw)
        assert os.path.exists(f"{data}/zarr_processed") == (v is True)
        outs.append(_files(str(data)))
    assert f"./{NAME}.zarr" in outs[0]
    assert outs[0] == outs[1] == outs[2]


# ---------------------------------------------------------------------------------------------
# the kept parts of the tiles
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("border", [(0, 0, 0), (2, 3, 1)])
@pytest.mark.parametrize("out_bbox", [None, (2, 3, 5, 30, 90, 100)])
def test_the_planned_reads_are_the_per_block_information_s(tmp_path, monkeypatch, border, out_bbox):
    got = {}
    blend = V._blend

    def spy(**k):
        got.update(k)
        return blend(**k)

    monkeypatch.setattr(V, "_blend", spy)
    monkeypatch.setattr(V, "blend_task_size", lambda *a, **k: 5)
    _run(tmp_path / "a", _zarr(_grid()), None, blend_method="mean", border_size=border,
         out_bbox=out_bbox, batch_size=(16, 32, 48), block_size=(16, 16, 16))  # fmt: skip
    reads = V._task_reads(*got["tile_boxes"], got["nv_size"], got["batch_size"],
                          got["border_size"], got["task_size"])  # fmt: skip
    want = [SBI.read_per_block_info(p) for p in got["per_block_info_fullpaths"]]
    assert len(reads) == len(want) > 2
    n = 0
    for r, w in zip(reads, want, strict=True):
        assert len(r) == len(w)
        for x, y in zip(r, w, strict=True):
            assert [(t, tuple(b)) for t, b in x] == [(tb.tile, tuple(tb.tile_box)) for tb in y]
            n += len(x)
    assert n > 20


def _decodes(monkeypatch):
    """the (tile, box) read from the raw tiles, and the most bytes kept at a time"""
    reads, peak = [], [0]
    real, blended = TS.read_box, SB._Tiles.blended

    def spy(tile, box, *a, **k):
        reads.append((str(tile), tuple(int(v) for v in box)))
        return real(tile, box, *a, **k)

    def count(self, i):
        with self.lock:
            peak[0] = max(peak[0], sum(a.nbytes for a in self.data.values()))
        blended(self, i)
        self.at_end = dict(self.data)

    monkeypatch.setattr(TS, "read_box", spy)
    monkeypatch.setattr(SB._Tiles, "blended", count)
    return reads, peak


def _chunks(reads, size=(16, 32, 32)):
    """the (tile, chunk) that the reads decode, each as often as it is"""
    return [
        (t, c)
        for t, b in reads
        for c in itertools.product(
            *(range(b[i] // s, (b[3 + i] - 1) // s + 1) for i, s in enumerate(size))
        )
    ]


@pytest.mark.parametrize("fun", [FLAT, ""], ids=["processed", "in_place"])
@pytest.mark.parametrize("method", ["feather", "mean", "none"])
def test_a_task_reads_each_tile_once_and_lets_it_go(tmp_path, monkeypatch, method, fun):
    sc = _zarr(_grid())
    want = _files(_run(tmp_path / "a", sc, True, fun=fun, blend_method=method, **SMALL))
    asked = []
    task = SB.process_stitch_block

    def spy(*a, **k):
        asked.append(k.get("tile_memory", 0))
        return task(*a, **k)

    spy.__module__, spy.__qualname__ = task.__module__, task.__qualname__
    monkeypatch.setattr(SB, "process_stitch_block", spy)
    tiles = []
    init = SB._Tiles.__init__
    monkeypatch.setattr(
        SB._Tiles, "__init__", lambda self, *a: tiles.append(self) or init(self, *a)
    )
    reads, peak = _decodes(monkeypatch)
    got = _run(tmp_path / "b", sc, None, fun=fun, blend_method=method, **SMALL)
    assert _files(got) == want
    assert len(asked) == 1 and asked[0] > 0
    # (no chunk of a tile is decoded twice; box by box they are, see the next test)
    chunks = _chunks(reads)
    assert len(chunks) == len(set(chunks)) and len({t for t, _ in chunks}) == 4
    assert 0 < peak[0] <= asked[0]
    assert all(not t.data for t in tiles)


@pytest.mark.parametrize("way", ["no_memory", "memory_error"])
def test_without_memory_for_them_the_boxes_are_read_one_by_one(tmp_path, monkeypatch, way):
    sc = _zarr(_grid())
    want = _files(_run(tmp_path / "a", sc, True, blend_method="feather", **SMALL))
    if way == "no_memory":
        monkeypatch.setattr(SB, "_tile_memory", lambda *a: 0)
    else:
        real = SB._Tiles._read

        def read(self, tile, box, buf, nt):
            if list(box) == self.kept.get(tile):
                raise MemoryError
            return real(self, tile, box, buf, nt)

        monkeypatch.setattr(SB._Tiles, "_read", read)
    reads, peak = _decodes(monkeypatch)
    assert _files(_run(tmp_path / "b", sc, None, blend_method="feather", **SMALL)) == want
    chunks = _chunks(reads)
    assert len(chunks) > 1.5 * len(set(chunks)) and peak[0] == 0


def _raw(tmp_path, n, shape=(8, 32, 32), chunks=(8, 32, 32)):
    out = []
    for k in range(n):
        out.append(str(tmp_path / f"t{k}.zarr"))
        write_zarr(out[-1], np.zeros(shape, np.uint16), chunks)
    return out


def test_what_is_kept_stays_within_the_limit(tmp_path):
    tiles = _raw(tmp_path, 3)
    half = [[0, 0, 0, 8, 16, 32], [0, 16, 0, 8, 32, 32]]
    n = 8 * 32 * 32 * 2
    # tile 0 in batches 0 and 1, tile 1 in 1 and 2, tile 2 in 5 and 6
    boxes = [[(0, half[0])], [(0, half[1]), (1, half[0])], [(1, half[1])], [], [],
             [(2, half[0])], [(2, half[1])]]  # fmt: skip
    kept, peak = SB.tile_regions(boxes, tiles, "uint16", math.inf)
    assert kept == {k: [0, 0, 0, 8, 32, 32] for k in range(3)} and peak == 2 * n
    kept, peak = SB.tile_regions(boxes, tiles, "uint16", 2 * n - 1)
    assert sorted(kept) == [0, 2] and peak == n
    assert SB.tile_regions(boxes, tiles, "uint16", n - 1) == ({}, 0)
    # (cast to the volume's class: the tile's own voxels too while it is read)
    assert SB.tile_regions(boxes[-2:], tiles, "single", math.inf)[1] == 3 * n


def test_what_saves_no_decoding_is_not_kept(tmp_path):
    tiles = _raw(tmp_path, 1, chunks=(8, 16, 32))
    half = [[0, 0, 0, 8, 16, 32], [0, 16, 0, 8, 32, 32]]
    assert SB.tile_regions([[(0, half[0])], [(0, half[1])]], tiles, "uint16", math.inf) == ({}, 0)
    (src,) = TS.tile_sources(
        tiles, [{"flip_zstack": False, "resample": None, "usr_fcn": "",
                 "input_bbox": [0, 8, 0, 8, 32, 32], "tile_out_bbox": None}]
    )  # fmt: skip
    # (the chunks are the raw tile's: a box from row 8 shares one with the next)
    boxes = [[(0, [0, 0, 0, 8, 12, 32])], [(0, [0, 12, 0, 8, 24, 32])]]
    assert SB.tile_regions(boxes, [src], "uint16", math.inf)[0] == {0: [0, 0, 0, 8, 24, 32]}
    boxes = [[(0, [0, 0, 0, 8, 8, 32])], [(0, [0, 8, 0, 8, 24, 32])]]
    assert SB.tile_regions(boxes, [src], "uint16", math.inf)[0] == {}


def test_the_memory_asked_for_does_not_change_the_task_s_shape(monkeypatch):
    from petakit5d.jobs import local

    # 2 CPUs of 20.9 GB: 41.8 GB are there anyway
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert V._tile_memory_ask(2.0, 0.8, 2, True, "", 1) == 2.0
    assert V._tile_memory_ask(60.0, 0.8, 2, True, "", 1) == 30.0
    assert V._tile_memory_ask(2.0, 41.0, 2, True, "", 1) == 0.5
    assert V._tile_memory_ask(0.0, 1.0, 2, True, "", 1) == 0.0
    monkeypatch.setattr(local, "_system_memory", lambda: 64.0)
    # 64 / 2 / (2 + 2) = 8 workers; a ninth GB would make them fewer
    assert V._tile_memory_ask(8.0, 2.0, 2, False, "", 8) == 0.0
    assert V._tile_memory_ask(8.0, 2.0, 2, False, "", 4) == 4.0


def test_the_canvas_boxes_helper_matches():
    # (the frame gives _task_reads the boxes of the block information)
    cb, tb, ok = G.tile_canvas_boxes(np.zeros((1, 3)), np.array([[4, 5, 6]]), (4, 5, 6))
    assert V._task_reads(cb, tb, ok, (4, 5, 6), (4, 5, 3), (0, 0, 0), 1) == [
        [[(0, [0, 0, 0, 4, 5, 3])]], [[(0, [0, 0, 3, 4, 5, 6])]]
    ]  # fmt: skip
