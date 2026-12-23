"""A call with the ``uuid`` of an earlier one that stopped: the result holds only blocks that were
computed with its own settings, for every function that keeps flags of finished blocks or writes
into a temporary result of a known name (``petakit5d.jobs.resume``; parity row J7).

Each scene runs a call to its end (the reference), stops the same or another call after some block
tasks, and calls it again with that ``uuid``: the voxels are the reference's. The same call goes on
with the finished blocks.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))

from petakit5d import io
from petakit5d.jobs import framework, publish
from petakit5d.jobs.tasks import run_record
from petakit5d.testing.synth import CounterRNG, cut_tiles, stitch_tile_name, write_tiff

SHAPE = (24, 200, 60)
NAME = "scan_CamA_ch0_0000t"


class Stopped(Exception):
    """the coordinating process was killed"""


class Tasks:
    """the framework's tasks, run in this process: the call is stopped before the block task
    ``stop`` + 1 (None: never); ``ran`` counts those that ran (the tasks with a ``blocks_`` or
    ``batches_`` flag, not a stitch's distance maps). MATLAB's rules: a task whose flag
    exists, or whose input is gone, is done."""

    def __init__(self, monkeypatch):
        self.stop, self.ran = None, 0
        monkeypatch.setattr(framework, "run_tasks", self)

    def __call__(self, inputs, outputs, tasks, **kw):
        for i, o, t in zip(inputs, outputs, tasks, strict=True):
            if not os.path.exists(o) and os.path.exists(i):
                if os.path.basename(o).startswith(("blocks_", "batches_")):
                    if self.stop is not None and self.ran >= self.stop:
                        raise Stopped
                    self.ran += 1
                run_record(t.record())
        return [
            os.path.exists(o) or not os.path.exists(i) for i, o in zip(inputs, outputs, strict=True)
        ]


@pytest.fixture
def tasks(monkeypatch):
    from petakit5d.io import n5

    # (MATLAB's blosc needs the n5 extra)
    monkeypatch.setattr(n5, "MATLAB_COMPRESSION", {"type": "gzip", "level": 1})
    return Tasks(monkeypatch)


def _data(shape=SHAPE):
    rng = CounterRNG(5, "resume_settings")
    return rng.integers(200, 60000, shape, dtype=np.int64).astype(np.uint16)


def _zarr(folder, data=None, name=NAME, block=(8, 16, 16)):
    os.makedirs(folder, exist_ok=True)
    fn = f"{folder}/{name}.zarr"
    if not os.path.isdir(fn):
        io.write_zarr(_data() if data is None else data, fn, block_size=block)
    return fn


def _read(path):
    return np.asarray(io.read_zarr(str(path)))


# ------------------------------------------------------------------------------------------
# the functions: scene(folder, **settings) -> the result's voxels
# ------------------------------------------------------------------------------------------


def decon(d, **kw):
    import gpu_io_helpers as H

    from petakit5d.decon.large import decon_large_in_place

    if not (d / "psf").is_dir():
        H.make(d, 1, lambda k: H.frame(k, (20, 640, 200)), ext=".zarr", block=(16, 16, 16))
    fn = _zarr(d / "in", H.frame(0, (20, 640, 200)))
    a = {"batch_size": (64, 64, 128), "decon_iter": 2, **kw}
    decon_large_in_place(
        fn, H.XY, H.DZ, str(d / "out"), str(d / "psf" / "psf.tif"), dz_psf=H.DZ, rl_method="omw",
        background=H.BG, edge_erosion=0, block_size=(16, 32, 32), parse_cluster=False, **a,
    )  # fmt: skip
    return _read(d / "out" / f"{NAME}.zarr")


def deskew(d, **kw):
    from petakit5d.deskew_rotate import deskew_rotate_zarr

    fn = _zarr(d)
    a = {"reverse": True, "batch_size": (1024, 32, 1024), "task_size": 1, **kw}
    deskew_rotate_zarr(fn, 0.108, 0.5, block_size=(8, 16, 16), parse_cluster=False, **a)
    return _read(d / "DSR" / f"{NAME}.zarr")


def crop(d, **kw):
    from petakit5d.tools.crop import crop_zarr

    a = {"bbox": (0, 0, 0, 24, 160, 48), "batch_size": (8, 16, 16), **kw}
    crop_zarr(_zarr(d), str(d / "Cropped" / f"{NAME}.zarr"), a.pop("bbox"),
              block_size=(8, 16, 16), parse_cluster=False, **a)  # fmt: skip
    return _read(d / "Cropped" / f"{NAME}.zarr")


def resample(d, **kw):
    from petakit5d.tools.resample import resample_zarr

    os.makedirs(d / "rs", exist_ok=True)
    a = {"batch_size": (8, 16, 16), "interp_method": "linear", **kw}
    resample_zarr(_zarr(d), str(d / "rs" / f"{NAME}.zarr"), (2, 2, 2), block_size=(8, 8, 8),
                  parse_cluster=False, **a)  # fmt: skip
    return _read(d / "rs" / f"{NAME}.zarr")


def unmix(d, **kw):
    from petakit5d.tools.unmix import unmix_channels_zarr

    fns = [_zarr(d), _zarr(d, _data()[::-1] // 3, name="scan_CamB_ch1_0000t")]
    a = {"unmix_factors": (1, -0.5), "batch_size": (8, 32, 32), **kw}
    unmix_channels_zarr(fns, a.pop("unmix_factors"), block_size=(8, 16, 16), parse_cluster=False,
                        **a)  # fmt: skip
    return _read(d / "Unmixed" / f"{NAME}.zarr")


def puncta(d, **kw):
    from petakit5d.tools.puncta_removal import puncta_removal_zarr

    a = {"batch_size": (65536, 16, 1024), "mode": "bg_estimation", "sigma": 1.5, **kw}
    puncta_removal_zarr(_zarr(d), block_size=(8, 16, 16), parse_cluster=False, **a)
    (out,) = (d / "Puncta_background_estimation").rglob("*_background_values.zarr")
    # (the thresholds beside it, where MATLAB leaves them, and no folder of this call)
    (folder,) = (p for p in out.parent.iterdir() if p.is_dir() and p != out)
    assert list(folder.glob("blocks_*.mat"))
    return _read(out)


def puncta_updated(d, **kw):
    from petakit5d.tools.puncta_removal import puncta_removal_zarr

    a = {"batch_size": (65536, 16, 1024), "sigma": 1.5, "save_16bit": True, **kw}
    puncta_removal_zarr(_zarr(d), block_size=(8, 16, 16), parse_cluster=False, **a)
    return _read(d / "Puncta_Removed" / f"{NAME}.zarr")


def mip(d, **kw):
    from petakit5d.tools.mip import mip_zarr

    a = {"batch_size": (8, 16, 16), **kw}
    mip_zarr(_zarr(d), parse_cluster=False, **a)
    return np.asarray(io.read_tiff(str(d / "MIPs" / f"{NAME}_MIP_z.tif")))


def resave(d, **kw):
    from petakit5d.io.resave import resave_zarr

    a = {"batch_size": (8, 16, 16), "input_bbox": (0, 0, 0, 16, 200, 60), **kw}
    resave_zarr(_zarr(d), str(d / "resaved.zarr"), block_size=(8, 16, 16), parse_cluster=False, **a)
    return _read(d / "resaved.zarr")


def to_n5(d, **kw):
    from petakit5d.io import n5

    a = {"batch_size": (8, 16, 16), **kw}
    n5.zarr_to_n5(_zarr(d), block_size=(8, 16, 16), parse_cluster=False, **a)
    return np.asarray(n5.read_n5(str(d / "n5" / f"{NAME}.n5")))


def from_n5(d, **kw):
    from petakit5d.io import n5

    if not (d / f"{NAME}.n5").is_dir():
        os.makedirs(d, exist_ok=True)
        n5.create_n5(str(d / f"{NAME}.n5"), SHAPE, (8, 16, 16), "uint16")
        n5.write_n5(_data(), str(d / f"{NAME}.n5"))
    a = {"batch_size": (8, 16, 16), **kw}
    n5.n5_to_zarr(str(d / f"{NAME}.n5"), block_size=(8, 16, 16), parse_cluster=False, **a)
    return _read(d / "zarr" / f"{NAME}.zarr")


def stitch(d, **kw):
    from petakit5d.stitch import volume as V

    px = 0.108
    gt = _data((29, 97, 115))
    starts = [(0, 0, 0), (0, 36, 0), (0, 0, 48), (0, 36, 48)]
    tiles = cut_tiles(gt, starts, (29, 61, 67), (px, px, px))
    os.makedirs(d / "matlab_stitch", exist_ok=True)
    fns = [f"{d}/{stitch_tile_name(t['idx'], 'A')}.tif" for t in tiles]
    for fn, t in zip(fns, tiles, strict=True):
        if not os.path.exists(fn):
            write_tiff(fn, t["im"])
    a = {"batch_size": (8, 32, 32), "blend_method": "feather", **kw}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(V, "blend_task_size", lambda *a, **k: 3)
        V.stitch_volume(
            fns, np.array([t["xyz"] for t in tiles], dtype=float),
            tile_idx=np.array([[*t["idx"], 0] for t in tiles], dtype=float), dsr=True,
            resample_type="isotropic", xy_pixel_size=px, dz=px, axis_order="x,y,z",
            xcorr_shift=False, save_16bit=True, block_size=(8, 16, 16), parse_cluster=False, **a,
        )  # fmt: skip
    (out,) = (d / "matlab_stitch").glob("*.zarr")
    return _read(out)


# (the function, another call's settings)
SCENES = {
    "decon-batch_size": (decon, {"batch_size": (64, 64, 96)}),
    "decon-edge_fill": (decon, {"edge_fill": "mean"}),
    "decon-edge_fill_lines": (decon, {"edge_fill": "lines"}),
    "decon-decon_iter": (decon, {"decon_iter": 5}),
    "deskew-batch_size": (deskew, {"batch_size": (1024, 48, 1024)}),
    "deskew-reverse": (deskew, {"reverse": False}),
    "deskew-interp_method": (deskew, {"interp_method": "cubic"}),
    "crop-batch_size": (crop, {"batch_size": (8, 32, 16)}),
    "crop-bbox": (crop, {"bbox": (0, 40, 8, 24, 200, 56)}),
    "resample-batch_size": (resample, {"batch_size": (8, 32, 16)}),
    "resample-interp_method": (resample, {"interp_method": "nearest"}),
    "unmix-batch_size": (unmix, {"batch_size": (8, 64, 32)}),
    "unmix-factors": (unmix, {"unmix_factors": (1, -1.5)}),
    "puncta_estimation-sigma": (puncta, {"sigma": 4.0}),
    "puncta_updated-offset": (puncta_updated, {"offset": 500}),
    "mip-batch_size": (mip, {"batch_size": (8, 32, 16)}),
    "mip-input_bbox": (mip, {"input_bbox": (8, 0, 0, 24, 200, 60)}),
    "resave-batch_size": (resave, {"batch_size": (8, 32, 16)}),
    "resave-input_bbox": (resave, {"input_bbox": (8, 0, 0, 24, 200, 60)}),
    "zarr_to_n5-batch_size": (to_n5, {"batch_size": (8, 32, 16)}),
    "zarr_to_n5-bbox": (to_n5, {"bbox": (0, 0, 0, 16, 200, 60)}),
    "n5_to_zarr-batch_size": (from_n5, {"batch_size": (8, 32, 16)}),
    "n5_to_zarr-bbox": (from_n5, {"bbox": (0, 0, 0, 16, 200, 60)}),
    "stitch-batch_size": (stitch, {"batch_size": (16, 32, 32)}),
    "stitch-blend_method": (stitch, {"blend_method": "max"}),
}


@pytest.mark.parametrize("scene", SCENES)
def test_another_calls_blocks_are_not_taken(scene, tmp_path, tasks):
    run, other = SCENES[scene]
    (tmp_path / "ref").mkdir()
    (tmp_path / "out").mkdir()
    want = run(tmp_path / "ref", uuid="ref", **other)
    assert want.any()
    tasks.stop, tasks.ran = 1, 0
    with pytest.raises(Stopped):
        run(tmp_path / "out", uuid="u1")
    tasks.stop = None
    got = run(tmp_path / "out", uuid="u1", **other)
    assert got.shape == want.shape
    lost = int(((got == 0) & (want != 0)).sum())
    n = int((got != want).sum())
    assert n == 0, f"{n} of {want.size} voxels differ, {lost} of them are zero"


@pytest.mark.parametrize("scene", dict.fromkeys(s.split("-")[0] for s in SCENES))
def test_the_same_call_goes_on(scene, tmp_path, tasks):
    run = next(f for s, (f, _) in SCENES.items() if s.split("-")[0] == scene)
    (tmp_path / "ref").mkdir()
    (tmp_path / "out").mkdir()
    want = run(tmp_path / "ref", uuid="ref")
    n = tasks.ran
    assert n > 1
    tasks.stop, tasks.ran = 1, 0
    with pytest.raises(Stopped):
        run(tmp_path / "out", uuid="u1")
    tasks.stop = None
    np.testing.assert_array_equal(run(tmp_path / "out", uuid="u1"), want)
    assert tasks.ran == n  # (the finished one was not run again)


# ------------------------------------------------------------------------------------------
# results written in one piece
# ------------------------------------------------------------------------------------------


def _whole_crop(d, **kw):
    from petakit5d.tools.crop import crop_file

    os.makedirs(d / "c", exist_ok=True)
    crop_file(_zarr(d), str(d / "c" / "a.zarr"), (0, 0, 0, 24, 160, 48), zarr_file=True,
              save_zarr=True, block_size=(8, 16, 16), **kw)  # fmt: skip
    return d / "c" / "a.zarr"


def _whole_resample(d, **kw):
    from petakit5d.tools.resample import resample_file

    os.makedirs(d / "c", exist_ok=True)
    resample_file(_zarr(d), str(d / "c" / "a.zarr"), (2, 2, 2), zarr_file=True, save_zarr=True,
                  block_size=(8, 16, 16), **kw)  # fmt: skip
    return d / "c" / "a.zarr"


def _whole_tiff(d, **kw):
    from petakit5d.io.convert import tiff_to_zarr

    write_tiff(str(d / "a.tif"), _data())
    tiff_to_zarr(str(d / "a.tif"), str(d / "a.zarr"), block_size=(8, 16, 16), **kw)
    return d / "a.zarr"


def _whole_tile(d, **kw):
    from petakit5d.stitch.tiles import process_zarr_tile

    process_zarr_tile(_zarr(d), str(d / "a.zarr"), block_size=(8, 16, 16), **kw)
    return d / "a.zarr"


def _whole_deskew(d, **kw):
    from petakit5d.deskew_rotate import deskew_rotate_file

    deskew_rotate_file(_zarr(d), 0.108, 0.5, reverse=True, save_zarr=True,
                       block_size=(8, 16, 16), **kw)  # fmt: skip
    return d / "DSR" / f"{NAME}.zarr"


def _whole_unmix(d, **kw):
    from petakit5d.tools.unmix import unmix_channels_file

    fns = [_zarr(d), _zarr(d, _data()[::-1] // 3, name="scan_CamB_ch1_0000t")]
    unmix_channels_file(fns, (1, -0.5), zarr_file=True, save_zarr=True, block_size=(8, 16, 16),
                         **kw)  # fmt: skip
    return d / "Unmixed" / f"{NAME}.zarr"


def _whole_decon(d, **kw):
    from petakit5d.decon.rl_file import _publish

    _publish(
        lambda fn: io.write_zarr(_data(), fn, block_size=(8, 16, 16)),
        f"{d}/a_{kw['uuid']}.zarr", f"{d}/a.zarr", True,
    )  # fmt: skip
    return d / "a.zarr"


def _whole_decon_in_memory(d, **kw):
    import gpu_io_helpers as H

    from petakit5d.decon.large import decon_large_in_memory

    H.make(d, 1, lambda k: H.frame(k, (20, 160, 60)), ext=".zarr", block=(16, 16, 16))
    fn = _zarr(d / "in", H.frame(0, (20, 160, 60)))
    decon_large_in_memory(
        fn, str(d / "psf" / "psf.tif"), str(d / "out" / "a.zarr"), H.XY, H.DZ, dz_psf=H.DZ,
        rl_method="omw", background=H.BG, edge_erosion=0, decon_iter=2, save_zarr=True,
        block_size=(8, 16, 16), **kw,
    )  # fmt: skip
    return d / "out" / "a.zarr"


def _whole_mask(d, **kw):
    from petakit5d.decon.file import _save_mask

    fn = _zarr(d)
    kw = {"flip_zstack": False, "edge_erosion": 1, "block_size": (8, 16, 16), **kw}
    _save_mask(fn, ".zarr", str(d / "dec"), "a", kw)
    return d / "dec" / "Masks" / "a_eroded.zarr"


def _fake_reader(m):
    """a file of one series and one channel, whose planes are _data()"""
    from petakit5d.io import bioformats as B

    m.setattr(B, "_series_layouts", lambda fn: [B._Layout(1, *_data().shape)])
    m.setattr(B, "read_series", lambda fn: iter([_data()]))


def _whole_bioformats(d, **kw):
    from petakit5d.io import bioformats as B

    with pytest.MonkeyPatch.context() as m:
        _fake_reader(m)
        B.bioformats_to_tiff_or_zarr_file("a.nd2", str(d), "a", str(d / "a.flag"), n_channels=1,
                                          save_zarr=True, block_size=(8, 16, 16), **kw)  # fmt: skip
    return d / "a_ch0.zarr"


WHOLE = {
    "crop": (_whole_crop, {}),
    "crop_overwrite": (_whole_crop, {"overwrite": True}),
    "resample": (_whole_resample, {}),
    "tiff": (_whole_tiff, {}),
    "tile": (_whole_tile, {}),
    "deskew": (_whole_deskew, {}),
    "unmix": (_whole_unmix, {}),
    "decon": (_whole_decon, {}),
    "decon_in_memory": (_whole_decon_in_memory, {}),
    "mask": (_whole_mask, {}),
    "bioformats": (_whole_bioformats, {}),
    "bioformats_overwrite": (_whole_bioformats, {"over_write": True}),
}


def _held_write(m, meanwhile):
    """the next temporary zarr of the call ``u1`` that is written: its first z chunks, then
    ``meanwhile()``, then the rest"""
    real = io.write_zarr

    def write(data, path, **kw):
        name = os.path.basename(path)
        if "_u1" not in name or "_MIP_" in name:
            return real(data, path, **kw)
        m.setattr(io, "write_zarr", real)
        data = np.asarray(data)
        n = min(kw["block_size"][0], data.shape[0])
        real(data, path, **kw)
        for p in Path(path).iterdir():
            if p.name[0].isdigit() and p.name.split(".")[0] != "0":
                p.unlink()
        meanwhile()
        if n < data.shape[0]:
            real(data[n:], path, bbox=(n, 0, 0, *data.shape))

    m.setattr(io, "write_zarr", write)


def _same_array(path, ref):
    a, b = _read(path), _read(ref)
    assert a.dtype == b.dtype
    np.testing.assert_array_equal(a, b)
    assert io.get_zarr_info(str(path)) == io.get_zarr_info(str(ref))


@pytest.mark.parametrize("scene", WHOLE)
def test_an_array_a_killed_writer_left(scene, tmp_path, monkeypatch):
    """written in part, under any settings: not taken over, and not data to the next step"""
    run, kw = WHOLE[scene]
    (tmp_path / "ref").mkdir()
    (tmp_path / "out").mkdir()
    ref = run(tmp_path / "ref", uuid="u1", **kw)

    with monkeypatch.context() as m:

        def killed():
            # (a killed process removes nothing)
            m.setattr(publish, "remove_path", lambda *a, **k: False)
            raise Stopped

        _held_write(m, killed)
        with pytest.raises(Stopped):
            run(tmp_path / "out", uuid="u1", **kw)
    out = tmp_path / "out" / ref.relative_to(tmp_path / "ref")
    assert not out.exists()
    (left,) = [p for p in out.parent.iterdir() if "_u1" in p.name]
    assert left.suffix != ".zarr"
    assert run(tmp_path / "out", uuid="u1", **kw) == out
    _same_array(out, ref)


@pytest.mark.parametrize("scene", WHOLE)
def test_a_write_that_fails_leaves_nothing(scene, tmp_path, monkeypatch):
    """no room, say, or SIGTERM at the job's time limit: the array would stay for ever"""
    run, kw = WHOLE[scene]
    (tmp_path / "ref").mkdir()
    (tmp_path / "out").mkdir()
    ref = run(tmp_path / "ref", uuid="u1", **kw)

    def failed():
        raise Stopped

    _held_write(monkeypatch, failed)
    with pytest.raises(Stopped):
        run(tmp_path / "out", uuid="u1", **kw)
    folder = (tmp_path / "out" / ref.relative_to(tmp_path / "ref")).parent
    assert [p.name for p in folder.iterdir() if ".zarr" in p.name and "_u1" in p.name] == []


@pytest.mark.parametrize("scene", WHOLE)
def test_two_processes_of_one_call(scene, tmp_path, monkeypatch):
    """a job that Slurm started again while the first one works, say: the slow one is in the middle
    of its write while the other makes and publishes the result"""
    run, kw = WHOLE[scene]
    (tmp_path / "ref").mkdir()
    (tmp_path / "out").mkdir()
    ref = run(tmp_path / "ref", uuid="u1", **kw)
    seen = []

    def meanwhile():
        out = run(tmp_path / "out", uuid="u1", **kw)
        _same_array(out, ref)
        seen.append(os.stat(out).st_ino)

    _held_write(monkeypatch, meanwhile)
    out = run(tmp_path / "out", uuid="u1", **kw)
    assert seen
    _same_array(out, ref)
    # (the first one's is kept, also by an overwrite, as it is the same: a reader may have it open)
    assert os.stat(out).st_ino == seen[0]
    assert not [p.name for p in out.parent.iterdir() if "_u1" in p.name or ".zarr_" in p.name]


def test_an_older_mask_is_replaced(tmp_path):
    ref = _whole_mask(tmp_path / "ref", uuid="u1")
    out = tmp_path / "out" / "dec" / "Masks" / ref.name
    io.write_zarr(np.ones((4, 5, 6), np.uint8), str(out), block_size=(4, 5, 6))
    assert _whole_mask(tmp_path / "out", uuid="u1") == out
    _same_array(out, ref)
    # (damaged: a chunk is missing)
    (out / "1.1.1").unlink()
    _whole_mask(tmp_path / "out", uuid="u1")
    _same_array(out, ref)
    assert [p.name for p in out.parent.iterdir()] == [out.name]


# ------------------------------------------------------------------------------------------
# flags without their result, and an input that is gone
# ------------------------------------------------------------------------------------------


RESULTS = {
    "crop": "Cropped/*.zarr",
    "deskew": "DSR/*.zarr",
    "resave": "resaved.zarr",
    "stitch": "matlab_stitch/*.zarr",
}


@pytest.mark.parametrize("scene", RESULTS)
def test_flags_whose_temporary_result_is_gone(scene, tmp_path, tasks):
    """every task's flag, but no temporary result: a call that stopped after it published, whose
    result was removed since"""
    run = next(f for s, (f, _) in SCENES.items() if s.split("-")[0] == scene)
    want = run(tmp_path, uuid="ref")
    (res,) = tmp_path.glob(RESULTS[scene])
    shutil.rmtree(res)
    tasks.stop, tasks.ran = 1, 0
    with pytest.raises(Stopped):
        run(tmp_path, uuid="u1")
    (tmp,) = [p for p in res.parent.iterdir() if p.name.startswith(f"{res.name}_u1")]
    shutil.rmtree(tmp)
    tasks.stop = None
    np.testing.assert_array_equal(run(tmp_path, uuid="u1"), want)


@pytest.mark.parametrize("scene", dict.fromkeys(s.split("-")[0] for s in SCENES))
def test_an_input_that_is_removed_publishes_nothing(scene, tmp_path, tasks, monkeypatch):
    """the framework counts the tasks of a missing input as done (MATLAB's rule)"""
    from petakit5d.jobs.publish import remove_path

    run = next(f for s, (f, _) in SCENES.items() if s.split("-")[0] == scene)

    def removed(inputs, outputs, todo, **kw):
        blocks = [o for o in outputs if os.path.basename(o).startswith(("blocks_", "batches_"))]
        if not blocks or not os.path.exists(inputs[-1]):
            return tasks(inputs, outputs, todo)
        # (after the first block task; some calls have one, on a machine with few CPUs)
        tasks.stop = min(1, len(blocks) - 1)
        with pytest.raises(Stopped):
            tasks(inputs, outputs, todo)
        tasks.stop = None
        remove_path(inputs[-1])
        return tasks(inputs, outputs, todo)

    monkeypatch.setattr(framework, "run_tasks", removed)
    with pytest.raises(RuntimeError, match="Nothing is published"):
        run(tmp_path, uuid="u1")


@pytest.mark.parametrize("scene", ["zarr_to_n5", "n5_to_zarr", "puncta_estimation"])
def test_a_result_another_process_published_is_no_failure(scene, tmp_path, tasks, monkeypatch):
    """the other process of the call removed the flags and the temporary result with it"""
    run = next(f for s, (f, _) in SCENES.items() if s.split("-")[0] == scene)
    want = run(tmp_path / "ref", uuid="ref")

    def meanwhile(inputs, outputs, todo, **kw):
        with monkeypatch.context() as m:
            m.setattr(framework, "run_tasks", tasks)
            run(tmp_path / "out", uuid="u1")
        # (the framework's answer where it looks for the final result)
        return ["final_out_fullpath" in kw] * len(outputs)

    monkeypatch.setattr(framework, "run_tasks", meanwhile)
    np.testing.assert_array_equal(run(tmp_path / "out", uuid="u1"), want)


@pytest.mark.parametrize("scene", ["zarr_to_n5", "n5_to_zarr"])
def test_failed_tasks_publish_nothing(scene, tmp_path, tasks, monkeypatch):
    run = next(f for s, (f, _) in SCENES.items() if s.split("-")[0] == scene)
    monkeypatch.setattr(framework, "run_tasks", lambda i, o, t, **kw: [False] * len(o))
    with pytest.raises(RuntimeError, match="Nothing is published"):
        run(tmp_path, uuid="u1")
    folder = "n5" if scene == "zarr_to_n5" else "zarr"
    assert not [p for p in (tmp_path / folder).iterdir() if p.suffix in (".n5", ".zarr")]


@pytest.mark.parametrize("scene", ["crop", "deskew", "puncta_estimation"])
def test_another_input_under_the_same_path(scene, tmp_path, tasks):
    """of the same size and class. The thresholds' folder has no uuid in its name: a call without
    one takes them over too"""
    run = next(f for s, (f, _) in SCENES.items() if s.split("-")[0] == scene)
    uuid = {} if scene == "puncta_estimation" else {"uuid": "u1"}
    _zarr(tmp_path / "ref", _data()[::-1] // 3)
    want = run(tmp_path / "ref", **uuid)
    tasks.stop, tasks.ran = 1, 0
    with pytest.raises(Stopped):
        run(tmp_path / "out", **uuid)
    tasks.stop = None
    shutil.rmtree(tmp_path / "out" / f"{NAME}.zarr")
    _zarr(tmp_path / "out", _data()[::-1] // 3)
    np.testing.assert_array_equal(run(tmp_path / "out", **uuid), want)


@pytest.mark.parametrize("uuid", ["u1", ""])
@pytest.mark.parametrize("scene", ["crop-bbox", "deskew-reverse"])
def test_mips_of_a_call_that_stopped_before_it_published(scene, uuid, tmp_path, tasks, monkeypatch):
    from petakit5d.jobs import publish

    run, other = SCENES[scene]
    want = run(tmp_path / "ref", **other)
    real = publish.publish_result

    def killed(tmp, final, *a, **k):
        if "/MIPs/" not in final:
            raise Stopped
        return real(tmp, final, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(publish, "publish_result", killed)
        with pytest.raises(Stopped):
            run(tmp_path / "out", uuid=uuid)
    np.testing.assert_array_equal(run(tmp_path / "out", uuid=uuid, **other), want)
    for a in "xyz":
        (got,), (ref,) = ((tmp_path / d).glob(f"*/MIPs/*_MIP_{a}.tif") for d in ("out", "ref"))
        np.testing.assert_array_equal(io.read_tiff(str(got)), io.read_tiff(str(ref)))


def test_flags_of_converted_files(tmp_path, monkeypatch):
    """the Bio-Formats converter: a flag for each file, of a call that was killed (it removes them
    when it ends), whose other settings made other files"""
    from petakit5d.io import bioformats as B

    (tmp_path / "a.nd2").touch()
    _fake_reader(monkeypatch)

    def run(**kw):
        B.bioformats_to_tiff_or_zarr_dataset(str(tmp_path), n_channels=1, uuid="u1", **kw)
        return sorted(p.name for p in (tmp_path / "tiffs").iterdir() if "flag" not in p.name)

    with monkeypatch.context() as m:
        from petakit5d.jobs import publish

        m.setattr(publish, "remove_path", lambda *a, **k: None)
        assert run() == ["a_ch0.tif"]
    assert list((tmp_path / "tiffs").glob("bioformats_flag_*/a.flag"))
    assert run(save_zarr=True, block_size=(8, 16, 16)) == ["a_ch0.tif", "a_ch0.zarr"]
    np.testing.assert_array_equal(_read(tmp_path / "tiffs" / "a_ch0.zarr"), _data())
