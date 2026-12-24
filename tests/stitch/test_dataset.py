"""Stitching of datasets (petakit5d.stitch.dataset) against MATLAB's XR_matlab_stitching_wrapper
(the oracle tree's), and StitchingTest's wrapper tests in intent.

Oracle cases ``wrapper.<scene>``: each side gets the same tiles and image list (and, where the
scene registers, the primary volumes' registration results ``xcorr/<name>.mat``, the shifts
given, since the registration is S04's), then runs the wrapper in local mode (MATLAB's
function, the port's through its MATLAB-name layer, with the same arguments). Compared: every
file the runs wrote (the parameters files, the stitched volumes and their MIPs, the stitch and
block information, the converted tiles, the distance maps), the zarr files by voxels and
metadata after the axis mapping. Scenes: a time series of two cameras registered once
('primaryFirst': every time point on the primary's canvas), 'primary' and 'all', a pinned stitch
information file, processed DSR zarr tiles, skewed space, tiles without camera names, several
folders (multiLoc), online stitching, streaming with the tiles there, local workers; and the
demo datasets (``demo.*``, with ``PETAKIT5D_DEMO_DATA``): demo_skewed_space_stitching and the
DSR stitching of demo_zarr_stitching.

The pytest functions port StitchingTest's wrapper methods (local mode, and cluster mode against
the fake Slurm: the jobs' sizes and nice, the master's last volume, the last tries, results,
tiles and stitch information other nodes just made, the waits of a second, the pipeline's
marker, streaming, local workers, secondaries) and test the wrapper's own logic (the function
string and its values, the names, the modes, online stitching, the parameters files, the tile
information file, MATLAB's quirks).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from petakit5d.core.paths import slash_path
from petakit5d.io import read_mat, read_zarr
from petakit5d.jobs import files as jfiles
from petakit5d.jobs import single
from petakit5d.stitch import dataset as SD
from petakit5d.stitch import volume as V
from petakit5d.testing import oracle, slurm_fake
from petakit5d.testing.cases import Case, In, InPath, Tree, Value
from petakit5d.testing.compare import tree
from petakit5d.testing.synth import CounterRNG, cut_tiles, stitch_tile_name, write_stitch_tiles

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

POSIX = pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")
LINUX = pytest.mark.skipif(
    not os.sys.platform.startswith("linux"), reason="Task runners run on Linux only."
)

PX = 0.108
NAME = "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs"
GRID_STARTS = [(0, 0, 0), (0, 36, 0), (0, 0, 48), (0, 36, 48)]  # (z0, y0, x0)
GRID_GT = (32, 100, 120)
GRID_TILE = (32, 64, 72)


def name_of(it: int = 0, cam: str = "A") -> str:
    return NAME.replace("Iter_0000", f"Iter_{it:04d}").replace("CamA", f"Cam{cam}")


def random_volume(shape, seed: int = 1, stream: str = "gt", lo: int = 1000, hi: int = 60000):
    """nonzero random uint16 values (0 means no data in stitching)"""
    return CounterRNG(seed, stream).integers(lo, hi, shape).astype(np.uint16)


def write_tiles(data, gt, starts=GRID_STARTS, tile=GRID_TILE, pixel=(PX, PX, PX), stage=None,
                tidx=None, **kw):  # fmt: skip
    """the tiles of cut_tiles and their image list (StitchingTest.writeTiles)"""
    tiles = cut_tiles(gt, starts, tile, pixel, stage, tidx)
    return write_stitch_tiles(str(data), tiles, **kw)[1]


def dp(path) -> str:
    """a data folder with a trailing separator, as MATLAB's tests and demos give them (the
    wrapper's paths then have MATLAB's '//')"""
    s = str(path)
    return s if s.endswith(("/", "\\")) else s + "/"


def stitch(data, csv, **kw):
    """the wrapper with StitchingTest's defaults for exact DSR stitching (later ones win)"""
    args = {
        "dsr": True,
        "resample_type": "isotropic",
        "xy_pixel_size": PX,
        "axis_order": "x,y,z",
        "xcorr_shift": False,
        "channel_patterns": ("CamA_ch0",),
        "primary_ch": "CamA_ch0",
        "parse_cluster": False,
        **kw,
    }
    SD.stitch_dataset(dp(data), str(csv), **args)


def result(data, name: str = NAME, folder: str = "matlab_stitch") -> np.ndarray:
    return read_zarr(f"{data}/{folder}/{name}.zarr")


def two_volumes(root: Path, n: int = 2):
    """two (or n) time points of the 2 x 2 tile layout, and the paths of their results"""
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    gt = random_volume(GRID_GT)
    csv = None
    for it in range(n):
        csv = write_tiles(data, gt, iter=it)
    res = [f"{data}/matlab_stitch/{name_of(it)}.zarr" for it in range(n)]
    return data, csv, res


def tiles_to_come(root: Path):
    """the raw tiles of the 2 x 2 layout, and their processed (DSR) tiles in stage/DSR/, to
    be moved to data/DSR/"""
    data, stage = root / "data", root / "stage"
    data.mkdir(parents=True)
    stage.mkdir()
    gt = random_volume(GRID_GT)
    csv = write_tiles(data, gt)
    write_tiles(stage, gt, tile_dir="DSR")
    (data / "DSR").mkdir()
    return data, csv, stage


class FrameSpy:
    """the frame's calls (keyword arguments), each running ``action`` if given"""

    def __init__(self, action=None):
        self.calls: list[dict] = []
        self.action = action

    def __call__(self, *a, **kw):
        self.calls.append(kw)
        if self.action is not None:
            self.action(kw)


@pytest.fixture(autouse=True)
def _raw_tiles_of_any_age(monkeypatch):
    """the tests' raw tiles are just written: streaming takes them at once (the tests of the
    minute they are left alone set it)"""
    monkeypatch.setattr(SD, "RAW_TILE_MINUTES", 0)


@pytest.fixture
def frames(monkeypatch):
    spy = FrameSpy()
    monkeypatch.setattr(V, "stitch_volume", spy)
    return spy


def make_result(path: str):
    """an empty file in place of a volume's result (as the MATLAB tests' spies make it)"""

    def act(_kw=None):
        with open(path, "w"):
            pass

    return act


@pytest.fixture
def pauses(monkeypatch):
    """the waits' pauses, without waiting (the fake clock moves by each pause)"""
    now = [0.0]
    calls: list[float] = []

    def pause(t):
        calls.append(t)
        now[0] += t

    monkeypatch.setattr(jfiles, "_pause", pause)
    monkeypatch.setattr(jfiles, "_clock", lambda: now[0])
    return calls


def at_call(counter: list, n, fcn):
    """count the calls; at the n-th run fcn (n a list: at the n[i]-th, run fcn[i])"""
    ns = n if isinstance(n, (list, tuple)) else [n]
    fs = fcn if isinstance(fcn, (list, tuple)) else [fcn]

    def hook(*_a):
        counter[0] += 1
        for k, f in zip(ns, fs, strict=True):
            if counter[0] == k:
                f()

    return hook


def waits_of_a_second_problem(waits, n) -> str:
    """pktest.waitsOfASecondProblem: n waits, the first a second, none of 2 s or more"""
    if len(waits) != n:
        return f"There were {len(waits)} waits instead of {n}: {waits} s."
    if n > 0 and waits[0] != 1:
        return f"The first wait was not a second: {waits} s."
    if any(w <= 0 or w >= 2 for w in waits):
        return f"A wait was not between 0 and 2 s: {waits} s."
    return ""


def cluster(data, csv, logs: Path, **kw):
    logs.mkdir(exist_ok=True)
    kw.setdefault("parse_cluster", True)
    kw.setdefault("job_log_dir", str(logs))
    stitch(data, csv, **kw)


def cpus_of(fake) -> list[int]:
    return [int(re.search(r"--cpus-per-task=(\d+)", c).group(1)) for c in fake.calls("sbatch")]


@pytest.fixture
def submitted(monkeypatch):
    """the task record of each sbatch submission, in order"""
    out: list[dict] = []
    real = single.submit_single_job

    def spy(task, *a, **kw):
        r = real(task, *a, **kw)
        if r[2] > 0:
            out.append(task.record())
        return r

    monkeypatch.setattr(single, "submit_single_job", spy)
    return out


# ---------------------------------------------------------------------------------------------
# StitchingTest in intent: local mode
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["none", "feather", "max", "mean", "median"])
def test_exact_positions_reproduce_ground_truth(tmp_path, method):
    """(exactPositionsReproduceGroundTruth) the wrapper's result is the ground truth at the
    canvas convention: the first tile at voxel 0, two empty voxels at the end of each axis"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    stitch(tmp_path, csv, blend_method=method, batch_size=(16, 32, 32), block_size=(16, 16, 16))
    out = result(tmp_path)
    assert out.shape == tuple(s + 2 for s in GRID_GT)
    np.testing.assert_array_equal(out[:32, :100, :120], gt)
    assert not out[32:].any() and not out[:, 100:].any() and not out[:, :, 120:].any()


def test_tiles_2d(tmp_path):
    """(tiles2D) single page tiles"""
    gt = random_volume((100, 120))
    starts = [(0, 0), (36, 0), (0, 48), (36, 48)]
    csv = write_tiles(tmp_path, gt, starts, (64, 72))
    stitch(tmp_path, csv, blend_method="feather")
    out = result(tmp_path)
    assert out.shape[-2:] == (102, 122)
    np.testing.assert_array_equal(out.reshape(102, 122)[:100, :120], gt)


def test_io_scan_uses_stage_positions_as_is(tmp_path):
    """(ioScanUsesStagePositionsAsIs) IO scan tiles in x and z (z offsets in units of dz)"""
    gt = random_volume((40, 64, 104))
    starts = [(0, 0, 0), (0, 0, 40), (16, 0, 0), (16, 0, 40)]
    csv = write_tiles(tmp_path, gt, starts, (24, 64, 64), (0.5, PX, PX))
    stitch(tmp_path, csv, dsr=False, io_scan=True, dz=0.5, blend_method="none")
    out = result(tmp_path)
    assert out.shape == (42, 66, 106)
    np.testing.assert_array_equal(out[:40, :64, :104], gt)


@pytest.mark.parametrize("axis_order", ["x,y,z", "-x,y,z"])
def test_skewed_space_placement(tmp_path, axis_order):
    """(skewedSpacePlacement) a stage x step of n * dz is n raw frames in z; '-x' flips it"""
    n, dz = 10, 0.3
    gt = random_volume((50, 100, 64))
    z1, z2 = (0, n) if axis_order.startswith("-") else (n, 0)
    starts = [(z1, 0, 0), (z1, 36, 0), (z2, 0, 0), (z2, 36, 0)]
    stage = [[0, 0, 0], [0, 36 * PX, 0], [n * dz, 0, 0], [n * dz, 36 * PX, 0]]
    tidx = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]]
    csv = write_tiles(tmp_path, gt, starts, (40, 64, 64), stage=stage, tidx=tidx)
    stitch(tmp_path, csv, dsr=False, dz=dz, skew_angle=32.45, reverse=True,
           axis_order=axis_order, blend_method="none")  # fmt: skip
    out = result(tmp_path)
    np.testing.assert_array_equal(out[:50, :100, :64], gt)


def test_processed_zarr_tiles(tmp_path):
    """(processedZarrTiles) DSR zarr tiles of the raw names in DSR/"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt, tile_dir="DSR", save_format="zarr")
    stitch(tmp_path, csv, zarr_file=True, processed_dir_str="DSR", blend_method="feather")
    np.testing.assert_array_equal(result(tmp_path)[:32, :100, :120], gt)


@pytest.mark.parametrize("processed", ["", "DSR"])
@pytest.mark.parametrize("fmt", ["tif", "zarr"])
def test_the_format_of_the_tiles_is_found(tmp_path, capsys, fmt, processed):
    """(pipeline's parity row PL5) without zarr_file the tiles that are there are taken, the
    processed ones where they are used"""
    from petakit5d.pipeline import MatlabError

    gt = random_volume(GRID_GT)
    kw = {"processed_dir_str": processed} if processed else {}
    if processed:  # (the raw tiles have the other format)
        write_tiles(tmp_path, gt, save_format="tif" if fmt == "zarr" else "zarr")
        (tmp_path / "ImageList.csv").unlink()
    csv = write_tiles(tmp_path, gt, save_format=fmt, tile_dir=processed)
    with pytest.raises(MatlabError, match=rf"4 \.{fmt} that match.*zarr_file={fmt == 'zarr'} t"):
        stitch(tmp_path, csv, zarr_file=fmt != "zarr", **kw)
    capsys.readouterr()
    stitch(tmp_path, csv, **kw)
    assert capsys.readouterr().out.count("The input files are zarr") == (fmt == "zarr")
    shape = tuple(slice(0, n) for n in gt.shape)
    np.testing.assert_array_equal(result(tmp_path)[shape], gt)
    with pytest.raises(MatlabError, match="'CamZ'"):
        stitch(tmp_path, csv, channel_patterns=("CamZ",), **kw)


@pytest.mark.parametrize("raw_left", [0, 1])
def test_processed_tiles_of_a_folder_without_its_last_separator(tmp_path, raw_left):
    """(parity row ST8) without raw files MATLAB lists the processed tiles in '<folder>DSR'; a
    raw file of the other format that is left doesn't take the other tiles out"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt, tile_dir="DSR", save_format="zarr")
    for fn in sorted((tmp_path / "DSR").glob("*.zarr"))[:raw_left]:
        (tmp_path / f"{fn.stem}.tif").touch()
    SD.stitch_dataset(str(tmp_path), csv, dsr=True, xy_pixel_size=PX, axis_order="x,y,z",
                      resample_type="isotropic", xcorr_shift=False, parse_cluster=False,
                      channel_patterns=("CamA_ch0",), processed_dir_str="DSR")  # fmt: skip
    np.testing.assert_array_equal(result(tmp_path)[:32, :100, :120], gt)


def test_volume_size_estimate_matches_the_stitched_volume(tmp_path):
    """(volumeSizeEstimateMatchesTheStitchedVolume, the wrapper's part) the wrapper sizes a
    volume's job by stitch_volume_size_estimate, which is the stitched size (S03 tests its
    layouts); here through the wrapper's own call"""
    from petakit5d.stitch.geometry import stitch_volume_size_estimate

    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    stitch(tmp_path, csv, out_bbox=(1, 4, 2, 30, 90, 100))
    out = result(tmp_path)
    tiles = cut_tiles(gt, GRID_STARTS, GRID_TILE)
    est, _, rng, _ = stitch_volume_size_estimate(
        np.array([t["xyz"] for t in tiles]), GRID_TILE,
        tile_idx=np.array([[*t["idx"], 1] for t in tiles], dtype=np.float64),
        dsr=True, resample_type="isotropic", xcorr_shift=False, out_bbox=(1, 4, 2, 30, 90, 100),
    )  # fmt: skip
    assert tuple(int(v) for v in est) == out.shape
    assert tuple(int(v) for v in rng[0]) == out.shape


def test_secondary_channel_uses_the_task_size_of_the_primary(tmp_path, monkeypatch):
    """(secondaryChannelUsesTheTaskSizeOfThePrimary) the secondary reads the primary's per-task
    block information, whose task size depends on the primary's local workers"""
    from petakit5d.core import memory

    monkeypatch.setattr(memory, "get_system_memory", lambda: 0.0)
    gt_a, gt_b = random_volume((32, 64, 104), 1), random_volume((32, 64, 104), 2)
    stage = [[0, 0, 0], [40 * PX, 0, 0]]
    tidx = [[0, 0, 0], [1, 0, 0]]
    starts = [(0, 0, 0), (0, 0, 40)]
    write_tiles(tmp_path, gt_a, starts, (32, 64, 64), stage=stage, tidx=tidx, cam="A")
    csv = write_tiles(tmp_path, gt_b, starts, (32, 64, 64), stage=stage, tidx=tidx, cam="B")
    opts = {"primary_ch": "CamA_ch0", "blend_method": "feather", "batch_size": (16, 32, 32),
            "block_size": (16, 16, 16)}  # fmt: skip
    stitch(tmp_path, csv, **opts, channel_patterns=("CamA_ch0",), local_worker_num=4)
    stitch(tmp_path, csv, **opts, channel_patterns=("CamA_ch0", "CamB_ch0"), local_worker_num=1)
    out_b = result(tmp_path, name_of(0, "B"))
    np.testing.assert_array_equal(out_b[:32, :64, :104], gt_b)


def test_secondary_with_a_short_tile_stitches_what_it_has(tmp_path):
    """(secondaryWithAShortTileStitchesWhatItHas) time point 1's tile 4 is shorter in z and
    its tile 2 one voxel off the primary's: it gets its own block information, with the
    primary's tile positions and shifts, and is its tiles stitched on their own"""
    data, alone = tmp_path / "data", tmp_path / "alone"
    data.mkdir()
    alone.mkdir()
    write_tiles(data, random_volume(GRID_GT, 1))
    tiles = cut_tiles(random_volume(GRID_GT, 2), GRID_STARTS, GRID_TILE)
    tiles[3]["im"] = np.ascontiguousarray(tiles[3]["im"][:20])
    _, csv_alone = write_stitch_tiles(str(alone), tiles, iter=1)
    tiles[1]["xyz"] = [tiles[1]["xyz"][0] + PX, *tiles[1]["xyz"][1:]]
    _, csv = write_stitch_tiles(str(data), tiles, iter=1)
    with pytest.warns(V.StitchVolumeWarning) as rec:
        stitch(data, csv)
    assert any(getattr(w.message, "identifier", "") == "XR_stitching_frame_zarr_dev_v1:tileSizes"
               for w in rec)  # fmt: skip
    stitch(alone, csv_alone)
    np.testing.assert_array_equal(result(data, name_of(1)), result(alone, name_of(1)))
    info = data / "matlab_stitch" / "stitchInfo"
    assert list(info.glob(f"{name_of(1)}_task_size_*")), "The secondary has no block info."
    assert list(info.glob(f"{NAME}_task_size_*"))


def test_secondary_of_the_primary_sizes_uses_its_block_info(tmp_path):
    """(secondaryOfThePrimarySizesUsesItsBlockInfo) the same tiles and size: no block
    information of its own, the same result"""
    data, csv, _ = two_volumes(tmp_path)
    stitch(data, csv)
    info = data / "matlab_stitch" / "stitchInfo"
    assert list(info.glob(f"{NAME}_task_size_*"))
    assert not list(info.glob(f"{name_of(1)}_task_size_*")), "The secondary made its own."
    np.testing.assert_array_equal(result(data, name_of(1)), result(data))


def test_secondary_of_another_stitched_size_gets_its_own_block_info(tmp_path):
    """(secondaryOfAnotherStitchedSizeGetsItsOwnBlockInfo) a later time point stitched with
    another out box makes its own block information: its result is its box of the volume"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    stitch(tmp_path, csv, out_bbox=(0, 0, 0, 32, 100, 120))
    write_tiles(tmp_path, gt, iter=1)
    with pytest.warns(V.StitchVolumeWarning) as rec:
        stitch(tmp_path, csv, out_bbox=(0, 10, 20, 32, 90, 100))
    assert any(
        getattr(w.message, "identifier", "") == "XR_stitching_frame_zarr_dev_v1:stitchedSize"
        for w in rec
    )
    np.testing.assert_array_equal(result(tmp_path, name_of(1)), gt[:, 10:90, 20:100])
    info = tmp_path / "matlab_stitch" / "stitchInfo"
    assert list(info.glob(f"{name_of(1)}_task_size_*")), "The secondary has no block info."


def test_a_time_series_is_registered_once_on_one_canvas(tmp_path):
    """('primaryFirst', acceptance) the first time point's primary is registered (here its
    registration result is given: S04), and every time point and channel is placed with its
    shifts on the same canvas"""
    gt = random_volume(GRID_GT)
    stage = [[t["xyz"][0] + (2 * PX if k == 2 else 0), *t["xyz"][1:]]
             for k, t in enumerate(cut_tiles(gt, GRID_STARTS, GRID_TILE))]  # fmt: skip
    for it in range(3):
        for cam in "AB":
            csv = write_tiles(tmp_path, gt, stage=stage, iter=it, cam=cam)
    _write_shift_result(tmp_path, gt, stage, [[0, 0, 0], [0, 0, 0], [-2, 0, 0], [0, 0, 0]])
    stitch(tmp_path, csv, xcorr_shift=True, channel_patterns=("CamA_ch0", "CamB_ch0"),
           blend_method="none")  # fmt: skip
    outs = {(it, cam): result(tmp_path, name_of(it, cam)) for it in range(3) for cam in "AB"}
    shapes = {o.shape for o in outs.values()}
    assert len(shapes) == 1, shapes
    for o in outs.values():
        np.testing.assert_array_equal(o, outs[(0, "A")])
    # registered once: only the primary's registration result and stitch information
    rt = tmp_path / "matlab_stitch"
    assert sorted(p.name for p in (rt / "xcorr").iterdir()) == [f"{NAME}.mat"]
    infos = [p.name for p in (rt / "stitchInfo").glob("*.mat") if "_block_info" not in p.name]
    assert infos == [f"{NAME}.mat"]


def _write_shift_result(data, gt, stage, shift_vox, name: str = NAME, folder="matlab_stitch",
                        **layout):  # fmt: skip
    """the registration result of the volume (MATLAB's xcorr/<name>.mat), shifts in voxels
    (x, y, z) per tile, as S08's cases write it"""
    from petakit5d.stitch import geometry as G

    tiles = cut_tiles(gt, GRID_STARTS, GRID_TILE, stage_xyz=stage)
    lay = G.prepare_layout(
        np.array([t["xyz"] for t in tiles]),
        np.array([t["im"].shape for t in tiles]),
        tile_idx=np.array([[*t["idx"], 1] for t in tiles], dtype=np.float64),
        axis_order="x,y,z", data_order="z,y,x", xy_pixel_size=PX, dz=0.5, dsr=True,
        resample_type="isotropic", **layout,
    )  # fmt: skip
    d = np.asarray(shift_vox, dtype=np.float64)[lay.sinds] * lay.space.pixel_sizes
    out = Path(data, folder, "xcorr")
    out.mkdir(parents=True, exist_ok=True)
    V.write_xcorr_result(str(out / f"{name}.mat"), lay.xyz + d, d)


def test_volumes_with_another_tile_count_are_skipped_in_primary_first(tmp_path, capsys,
                                                                       frames):  # fmt: skip
    """('primaryFirst') a volume of another number of tiles than the primary is skipped"""
    gt = random_volume(GRID_GT)
    write_tiles(tmp_path, gt)
    csv = write_tiles(tmp_path, gt, GRID_STARTS[:3], iter=1)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv)
    assert [Path(c["result_path"]).name for c in frames.calls] == [f"{NAME}.zarr"]
    assert "different from the number of tiles in the primary channel" in capsys.readouterr().out


def _strips(folder, lacks, tidx=None, **kw):
    """a strip of 5 tiles in two channels, each without the tiles it lacks; the image list"""
    starts = [(0, 0, 8 * k) for k in range(5)]
    gt = random_volume((4, 12, 48))
    for cam, lack in zip("AB", lacks, strict=True):
        keep = [k for k in range(5) if k not in lack]
        csv = write_tiles(
            folder, gt, [starts[k] for k in keep], (4, 12, 16),
            stage=[[8 * k * PX, 0, 0] for k in keep],
            tidx=[[k, 0, 0] if tidx is None else tidx(cam, k) for k in keep], cam=cam, **kw,
        )  # fmt: skip
    return csv


def _other_tiles(rec):
    return [w for w in rec
            if getattr(w.message, "identifier", "") == "petakit5d:stitch:otherTiles"]  # fmt: skip


@pytest.mark.parametrize("xcorr_shift", [True, False])
@pytest.mark.parametrize("xcorr_mode", ["primaryFirst", "primary"])
def test_a_secondary_with_other_tiles_than_its_primary_warns(tmp_path, frames, recwarn, xcorr_mode,
                                                             xcorr_shift):  # fmt: skip
    """(parity row ST10) as many tiles as the primary, but others: one warning a volume that names
    the first differing tile; the frame gets what it got"""
    csv = _strips(tmp_path, ([1], [3]))
    frames.action = _primary_info(tmp_path)
    stitch(tmp_path, csv, xcorr_shift=xcorr_shift, xcorr_mode=xcorr_mode,
           channel_patterns=("CamA_ch0", "CamB_ch0"))  # fmt: skip
    (w,) = _other_tiles(recwarn)
    text = str(w.message)
    names = [stitch_tile_name((k, 0, 0), cam=c) for c, k in (("B", 1), ("A", 2))]
    assert text.startswith(f"{name_of(0, 'B')}: ")
    assert f"tile 2 of 4 is {names[0]}.tif here and {names[1]}.tif in the primary" in text
    assert w.filename == __file__
    assert [Path(c["result_path"]).stem for c in frames.calls] == [name_of(0, "A"), name_of(0, "B")]
    assert [t[0] for t in np.asarray(frames.calls[1]["tile_idx"])] == [0, 1, 2, 4]


def test_a_later_time_point_with_other_tiles_warns_once(tmp_path, frames, pauses, recwarn):
    """(parity row ST10) with 'primaryFirst' the time points are secondaries too; tries again
    don't say it again"""
    _strips(tmp_path, ([1], [1]), iter=0)
    csv = _strips(tmp_path, ([1], [2]), iter=1)
    info = _primary_info(tmp_path)
    frames.action = lambda kw: info(kw) if kw["is_primary_ch"] or len(frames.calls) > 6 else None
    stitch(tmp_path, csv, xcorr_shift=True, channel_patterns=("CamA_ch0", "CamB_ch0"),
           unit_wait_time=0)  # fmt: skip
    assert len(frames.calls) > 4
    assert [str(w.message).split(":")[0] for w in _other_tiles(recwarn)] == [name_of(1, "B")]


@pytest.mark.parametrize(
    ("lacks", "tidx", "kw"),
    [
        (([1], [1]), None, {}),
        (([1], [3]), None, {"xcorr_mode": "all"}),
        (([1], [3]), None, {"xcorr_mode": "all", "xcorr_shift": False}),
        # another number of tiles: skipped with MATLAB's message
        (([1], []), None, {}),
        # the channels number their tiles apart
        (([], []), lambda cam, k: [k + (10 if cam == "B" else 0), 0, 0], {}),
    ],
)
def test_a_secondary_with_its_primarys_tiles_does_not_warn(tmp_path, frames, recwarn, lacks, tidx,
                                                           kw):  # fmt: skip
    csv = _strips(tmp_path, lacks, tidx)
    frames.action = _primary_info(tmp_path)
    stitch(tmp_path, csv, channel_patterns=("CamA_ch0", "CamB_ch0"),
           **{"xcorr_shift": True, **kw})  # fmt: skip
    assert frames.calls
    assert _other_tiles(recwarn) == []


def test_the_tiles_of_channels_in_two_folders_are_compared(recwarn):
    """each channel in a folder of its own (the folder's number is part of the tile indices);
    those with one index for all tiles are not"""
    tab = {k: np.arange(3.0) for k in ("x", "y", "z")}
    a = {**tab, "did": np.ones(3), "Filename": ["a"] * 3}
    b = {**tab, "did": np.full(3, 2.0), "Filename": ["b"] * 3}
    one = {**a, "x": np.zeros(3), "y": np.zeros(3), "z": np.zeros(3)}
    for x, y in ((a, b), (a, one), (one, a), (a, a)):
        SD._warn_of_other_tiles("v", x, y)
    assert _other_tiles(recwarn) == []
    SD._warn_of_other_tiles("v", a, {**b, "x": np.array([0.0, 1.0, 3.0])})
    (w,) = _other_tiles(recwarn)
    assert "tile 3 of 3 is a here and b in the primary" in str(w.message)
    # the same tiles in another order
    x = [np.array(v) for v in ([0.0, 2.0, 1.0], [0.0, 1.0, 2.0])]
    SD._warn_of_other_tiles("w", *({**one, "x": v} for v in x))
    text = str(_other_tiles(recwarn)[1].message)
    assert "or are in another order: tile 2 of 3 is a here" in text


def test_the_result_of_a_secondary_with_other_tiles_is_as_before(tmp_path, monkeypatch):
    """(parity row ST10) only the warning is new: the voxels and the task are those of a run
    that doesn't compare the tiles"""
    out = []
    for name in ("compared", "not"):
        data = tmp_path / name
        data.mkdir()
        csv = _strips(data, ([1], [3]))
        shift = {"xcorr_mode": "primaryFirst", "xcorr_shift": True}
        _write_strip_shifts(data, [0, 2, 3, 4], [0, 0, 2, 0])
        if name == "not":
            monkeypatch.setattr(SD, "_warn_of_other_tiles", lambda *a: None)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            stitch(data, csv, **shift, blend_method="none",
                   channel_patterns=("CamA_ch0", "CamB_ch0"))  # fmt: skip
        assert len(_other_tiles(rec)) == (name == "compared")
        out.append([result(data, name_of(0, c)) for c in "AB"])
        # the same files, whose names hold no digest of a changed task
        out[-1].append(sorted(str(p.relative_to(data)) for p in (data / "matlab_stitch").iterdir()))
    for a, b in zip(*out, strict=True):
        np.testing.assert_array_equal(a, b)


def _write_strip_shifts(data, tiles, shift):
    """a registration result of _strips' CamA: shifts in voxels along x"""
    d = np.zeros((len(tiles), 3))
    d[:, 0] = np.asarray(shift) * PX
    xyz = np.zeros_like(d)
    xyz[:, 0] = np.asarray(tiles) * 8 * PX
    out = Path(data, "matlab_stitch", "xcorr")
    out.mkdir(parents=True)
    V.write_xcorr_result(str(out / f"{NAME}.mat"), xyz + d, d)


def test_local_workers_give_the_same_result(tmp_path):
    """(localWorkersGiveTheSameResult, without the registration: S04) the frame's tasks on 2
    local workers give the result and MIP of one task at a time"""
    gt = random_volume(GRID_GT)
    outs = []
    for k in (2, 1):
        d = tmp_path / f"w{k}"
        d.mkdir()
        csv = write_tiles(d, gt)
        stitch(d, csv, blend_method="feather", batch_size=(16, 32, 32), block_size=(16, 16, 16),
               local_worker_num=k)  # fmt: skip
        outs.append((result(d), _read_mip(d)))
    np.testing.assert_array_equal(outs[0][0], outs[1][0])
    np.testing.assert_array_equal(outs[0][1], outs[1][1])


def _read_mip(d, name: str = NAME, folder: str = "matlab_stitch"):
    from petakit5d.io import read_tiff

    return read_tiff(f"{d}/{folder}/MIPs/{name}_MIP_z.tif")


def test_large_datasets_use_local_workers(tmp_path, frames, pauses, monkeypatch):
    """(largeDatasetsUseLocalWorkers) without local_worker_num, volumes with 32 or more tiles
    to register use local workers (one per 3 CPUs, up to 8), smaller ones none"""
    from petakit5d.core import threads

    monkeypatch.setattr(threads, "available_cpus", lambda: 12)
    for n_t in (4, 32):
        d = tmp_path / f"n{n_t}"
        d.mkdir()
        x, y = np.meshgrid(np.arange(4), np.arange(n_t // 4), indexing="ij")
        x, y = x.ravel(order="F"), y.ravel(order="F")
        tiles = [
            {
                "im": np.ones((2, 8, 8), np.uint16),
                "idx": [int(a), int(b), 0],
                "xyz": [a * 6 * PX, b * 6 * PX, 0.0],
            }
            for a, b in zip(x, y, strict=True)
        ]
        _, csv = write_stitch_tiles(str(d), tiles)
        stitch(d, csv, xcorr_shift=True, max_trial_num=1)
    assert len(frames.calls) == 2
    # (the function string names localWorkerNum only when it is over 1)
    assert "local_worker_num" not in frames.calls[0], "The small dataset used local workers."
    assert frames.calls[1]["local_worker_num"] == 4


def test_an_existing_result_is_kept(tmp_path, frames):
    """a volume whose result exists is done (no frame call)"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    os.makedirs(f"{tmp_path}/matlab_stitch/{NAME}.zarr")
    stitch(tmp_path, csv)
    assert frames.calls == []


def test_a_young_tmp_marker_is_another_process_volume(tmp_path, frames, monkeypatch):
    """(local mode) a volume whose .tmp marker is younger than unit_wait_time minutes per tile
    is left to the process that made it (a wait, no try); an older one is taken over"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    os.makedirs(f"{tmp_path}/matlab_stitch")
    marker = f"{tmp_path}/matlab_stitch/{NAME}.tmp"
    Path(marker).touch()
    waits = []

    def wait(groups, t):
        waits.append((groups, t))
        os.utime(marker, (1, 1))
        return False

    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv)
    assert len(waits) == 1 and waits[0][1] == 5
    assert waits[0][0][0] == [slash_path(f"{tmp_path}//matlab_stitch/{NAME}.zarr")]
    assert len(frames.calls) == 1 and not os.path.exists(marker)


def test_a_marker_just_renewed_is_left_though_stat_shows_it_old(
    tmp_path, frames, monkeypatch, stat_shows
):
    """another machine took the volume a moment ago and this one's stat still gives the
    marker's earlier time: the volume is left to it"""
    csv, marker = _marker_scene(tmp_path)
    Path(marker).touch()
    stat_shows(marker, 1000)
    waits = []

    def wait(groups, t):
        waits.append(len(frames.calls))
        os.utime(marker, (1, 1))
        return False

    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv)
    assert waits == [0] and len(frames.calls) == 1


def _marker_scene(tmp_path):
    csv = write_tiles(tmp_path, random_volume(GRID_GT))
    os.makedirs(f"{tmp_path}/matlab_stitch")
    return csv, f"{tmp_path}/matlab_stitch/{NAME}.tmp"


def _refuse(marker, act=None):
    """a frame that finds the volume's marker and refuses the stitch"""

    def frame(_kw):
        assert os.path.isfile(marker)
        if act is not None:
            act()
        raise V.StitchVolumeError("refused", "petakit5d:stitch:batchSizeMismatch")

    return frame


def test_a_refused_stitch_leaves_no_marker(tmp_path, frames, pauses):
    """(parity row ST7, local mode) a stitch that is refused removes the .tmp marker it made, so
    that the corrected call starts at once (the port before: it waited, for a process that is
    gone, unit_wait_time minutes per tile)"""
    csv, marker = _marker_scene(tmp_path)
    frames.action = _refuse(marker)
    with pytest.raises(V.StitchVolumeError, match="refused"):
        stitch(tmp_path, csv)
    assert not os.path.exists(marker)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv)
    assert len(frames.calls) == 2 and pauses == []
    assert not os.path.exists(marker)


def test_a_refused_stitch_gives_back_a_marker_it_took_over(tmp_path, frames):
    """(parity row ST7) an old marker of another process, taken over by a stitch that is then
    refused, stays with its earlier time: it is not this run's, and holds up no other"""
    csv, marker = _marker_scene(tmp_path)
    Path(marker).touch()
    os.utime(marker, (1000, 1000))
    frames.action = _refuse(marker)
    for _ in range(2):
        with pytest.raises(V.StitchVolumeError, match="refused"):
            stitch(tmp_path, csv)
        assert os.path.getmtime(marker) == 1000
    assert len(frames.calls) == 2


def test_a_marker_of_an_earlier_try_is_this_run_s(tmp_path, frames, pauses):
    """(parity row ST7) a try ends without a result and without an error, the next one, which
    takes the run's own marker over, with an error: the marker is removed"""
    csv, marker = _marker_scene(tmp_path)
    refuse = _refuse(marker)
    frames.action = lambda kw: refuse(kw) if len(frames.calls) == 2 else None
    with pytest.raises(V.StitchVolumeError, match="refused"):
        stitch(tmp_path, csv, unit_wait_time=0, max_trial_num=3)
    assert len(frames.calls) == 2 and not os.path.exists(marker)


def test_given_up_volumes_leave_no_marker(tmp_path, frames, pauses):
    """(parity row ST7) every try ends without a result and without an error"""
    csv, marker = _marker_scene(tmp_path)
    stitch(tmp_path, csv, unit_wait_time=0, max_trial_num=2)
    assert len(frames.calls) == 2 and not os.path.exists(marker)


def test_a_marker_another_process_wrote_since_stays(tmp_path, frames):
    """(parity row ST7) the marker this run made, taken over by another process since"""
    csv, marker = _marker_scene(tmp_path)
    frames.action = _refuse(marker, lambda: os.utime(marker, (5000, 5000)))
    with pytest.raises(V.StitchVolumeError, match="refused"):
        stitch(tmp_path, csv)
    assert os.path.getmtime(marker) == 5000


def test_a_marker_that_comes_in_the_meantime_is_not_this_run_s(tmp_path, frames, monkeypatch):
    """(parity row ST7) another process makes the marker between this run's look and its own"""
    csv, marker = _marker_scene(tmp_path)
    make = SD._make_marker

    def late(path):
        Path(path).touch()
        return make(path)

    monkeypatch.setattr(SD, "_make_marker", late)
    frames.action = _refuse(marker)
    with pytest.raises(V.StitchVolumeError, match="refused"):
        stitch(tmp_path, csv)
    assert os.path.isfile(marker)


def _server_time(marker) -> int:
    with open(marker) as f:
        return os.fstat(f.fileno()).st_mtime_ns


def test_a_marker_another_machine_wrote_stays_though_stat_does_not_show_it(
    tmp_path, frames, stat_shows
):
    """(parity row ST7) another machine takes the run's marker over, and this one's stat still
    gives the time the run gave it"""
    csv, marker = _marker_scene(tmp_path)

    def other_machine():
        made = os.path.getmtime(marker)
        os.utime(marker, (5000, 5000))
        stat_shows(marker, made)

    frames.action = _refuse(marker, other_machine)
    with pytest.raises(V.StitchVolumeError, match="refused"):
        stitch(tmp_path, csv)
    assert os.path.exists(marker) and _server_time(marker) == 5000 * 10**9


@pytest.mark.parametrize("there", [False, True], ids=["made", "taken_over"])
def test_a_run_s_own_marker_is_known_though_stat_is_late(tmp_path, frames, stat_shows, there):
    """(parity row ST7) stat gives an older time during the whole run: the run still removes the
    marker it made, and gives one it took over the time it had on the server"""
    csv, marker = _marker_scene(tmp_path)
    if there:
        Path(marker).touch()
        os.utime(marker, (3000, 3000))
    stat_shows(marker, 1000)
    frames.action = _refuse(marker)
    with pytest.raises(V.StitchVolumeError, match="refused"):
        stitch(tmp_path, csv)
    assert os.path.exists(marker) == there
    if there:
        assert _server_time(marker) == 3000 * 10**9


def test_a_stitch_that_the_user_stops_leaves_no_marker(tmp_path, frames):
    csv, marker = _marker_scene(tmp_path)

    def stop(_kw):
        assert os.path.isfile(marker)
        raise KeyboardInterrupt

    frames.action = stop
    with pytest.raises(KeyboardInterrupt):
        stitch(tmp_path, csv)
    assert not os.path.exists(marker)


@pytest.mark.parametrize(
    "error",
    [
        V.StitchVolumeError("a damaged tile"),
        V.StitchVolumeError("a damaged tile", "MATLAB:imagesci:h5read:libraryError"),
        OSError("a damaged tile"),
    ],
    ids=["no_identifier", "matlab_s", "system"],
)
def test_other_runs_go_on_after_a_volume_that_failed(tmp_path, frames, monkeypatch, error):
    """(parity row ST7) after an error that is no refusal the marker stays, as MATLAB's: another
    local run of the dataset makes the other volumes first and comes to the failed one last"""
    data, csv, res = two_volumes(tmp_path, 4)
    marker = f"{data}/matlab_stitch/{NAME}.tmp"

    def frame(kw):
        if os.path.normpath(kw["result_path"]) == os.path.normpath(res[0]):
            raise error
        os.makedirs(kw["result_path"])

    waits = []

    def wait(groups, t):
        # (the marker is old after the first wait)
        waits.append([os.path.isdir(r) for r in res])
        os.utime(marker, (1, 1))
        return False

    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    frames.action = frame
    with pytest.raises(type(error), match="a damaged tile"):
        stitch(data, csv, xcorr_mode="all")
    assert os.path.isfile(marker) and len(frames.calls) == 1
    with pytest.raises(type(error), match="a damaged tile"):
        stitch(data, csv, xcorr_mode="all")
    assert waits == [[False, True, True, True]]
    assert len(frames.calls) == 5 and os.path.isfile(marker)


def test_missing_processed_tiles_count_as_tries(tmp_path, frames, pauses, capsys):
    """(local mode) processed tiles that aren't there count as tries: max_trial_num rounds; the end
    of the run names the result not made (it said nothing), unless the caller does"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    stitch(tmp_path, csv, processed_dir_str="DSR", zarr_file=False, max_trial_num=2)
    assert frames.calls == []
    assert pauses == [5], "The tries were not rounds 5 s apart."
    line = f"The stitching ends: 1 result not made: {NAME}\n"
    said = capsys.readouterr().out
    assert said.count(line) == 1 and ".err" not in said
    with SD.caller_names_results():
        stitch(tmp_path, csv, processed_dir_str="DSR", zarr_file=False, max_trial_num=2)
    assert "not made" not in capsys.readouterr().out
    stitch(tmp_path, csv, processed_dir_str="DSR", zarr_file=False, max_trial_num=2)
    assert line in capsys.readouterr().out


def test_the_command_line_ends_with_1_without_all_results(tmp_path, frames, pauses):
    """(parity row TL1) processed tiles that aren't there; the function itself doesn't raise"""
    from petakit5d.cli.main import main

    csv = write_tiles(tmp_path, random_volume(GRID_GT))
    kw = {"dsr": True, "channel_patterns": ["CamA_ch0"], "primary_ch": "CamA_ch0",
          "parse_cluster": False, "max_trial_num": 1, "zarr_file": False,
          "processed_dir_str": "DSR"}  # fmt: skip
    argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
    with pytest.warns(single.SingleJobWarning, match="The stitching ends: 1 result not made"):
        assert main(["stitch_dataset", dp(tmp_path), str(csv), *argv]) == 1
    assert frames.calls == []


@pytest.mark.parametrize("mode", ["primaryFirst", "primary"])
def test_the_command_line_ends_with_1_after_skipped_volumes(tmp_path, pauses, mode):
    """(parity row TL1) CamB's volume of a time point where it has fewer tiles than the primary of
    the first one ('primaryFirst'), or where there is no tile of the primary ('primary'); ends with
    0 once its result is there"""
    from petakit5d.cli.main import main

    _grid(tmp_path, 4, 4)
    csv = _grid(tmp_path, 4, 3, it=1)
    if mode == "primary":
        rows = Path(csv).read_text().splitlines(keepends=True)
        Path(csv).write_text("".join(r for r in rows if "Iter_0001_0000_CamA" not in r))
    kw = {**ST3_KW, "xy_pixel_size": PX, "axis_order": "x,y,z", "xcorr_shift": False, "dsr": True,
          "resample_type": "isotropic", "primary_ch": "CamA_ch0", "parse_cluster": False,
          "xcorr_mode": mode}  # fmt: skip
    argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
    match = f"The stitching ends: 1 result not made: {name_of(1, 'B')}"
    with pytest.warns(single.SingleJobWarning, match=match):
        assert main(["stitch_dataset", dp(tmp_path), str(csv), *argv]) == 1
    folder = tmp_path / "matlab_stitch"
    assert len(list(folder.glob("*.zarr"))) == (3 if mode == "primaryFirst" else 2)
    (folder / f"{name_of(1, 'B')}.zarr").mkdir()
    with warnings.catch_warnings():
        warnings.simplefilter("error", single.SingleJobWarning)
        assert main(["stitch_dataset", dp(tmp_path), str(csv), *argv]) == 0


# ---------------------------------------------------------------------------------------------
# StitchingTest in intent: cluster mode against the fake Slurm
# ---------------------------------------------------------------------------------------------


@POSIX
def test_master_does_not_stitch_a_volume_whose_job_runs(tmp_path, fake_slurm, pauses, frames):
    """(masterDoesNotStitchAVolumeWhoseJobRuns) once the master's last volume is done, the
    last unfinished one is one whose job runs: the master waits for it"""
    data, csv, res = two_volumes(tmp_path)
    fake_slurm.set_job_states("1000_1", ["R", "done"], res[:1])
    frames.action = make_result(res[1])
    cluster(data, csv, tmp_path / "logs", master_compute=True, xcorr_mode="all")
    assert len(frames.calls) == 1, "The master stitched a volume whose job was running."
    assert "Scan_Iter_0001" in frames.calls[0]["result_path"]


def refuse_task(monkeypatch, task_id: int) -> list[int]:
    """Slurm refuses the job of one task for good, and takes the others (parity row J4); the list
    of the times it was asked for"""
    from petakit5d.jobs.refusals import JobRefusedError

    real, asked = single.submit_single_job, []

    def spy(task, job_id, tid, **kw):
        if tid == task_id:
            asked.append(tid)
            raise JobRefusedError("Requested node configuration is not available")
        return real(task, job_id, tid, **kw)

    monkeypatch.setattr(single, "submit_single_job", spy)
    return asked


@POSIX
def test_a_refused_volume_does_not_end_the_call(
    tmp_path, fake_slurm, pauses, frames, monkeypatch, capsys
):
    data, csv, res = two_volumes(tmp_path)
    asked = refuse_task(monkeypatch, 1)
    fake_slurm.set_job_states("1000_2", ["R", "done"], res[1:])
    cluster(data, csv, tmp_path / "logs", master_compute=False, xcorr_mode="all")
    assert asked == [1] and fake_slurm.call_count("sbatch") == 1
    assert capsys.readouterr().err.count("is given up") == 1


@POSIX
@pytest.mark.parametrize("master", [False, True])
def test_volumes_whose_jobs_slurm_refuses(
    tmp_path, fake_slurm, pauses, frames, monkeypatch, master
):
    """(Python only, parity row J4) jobs refused for good end the call, or its master stitches
    the volumes; MATLAB submits them for ever"""
    from itertools import count

    from petakit5d.jobs import single
    from petakit5d.jobs.refusals import SlurmSubmitError

    data, csv, _ = two_volumes(tmp_path)
    single.reset()
    ticks = count(0, 40)
    monkeypatch.setattr(single, "_clock", lambda: next(ticks))
    fake_slurm.fail(
        "sbatch", "sbatch: error: Batch job submission failed: Invalid qos specification"
    )
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    kw = {"master_compute": master, "xcorr_mode": "all"}
    if master:
        cluster(data, csv, tmp_path / "logs", **kw)
        assert len(frames.calls) == 2
        return
    with pytest.raises(SlurmSubmitError, match="Invalid qos specification"):
        cluster(data, csv, tmp_path / "logs", **kw)
    assert frames.calls == []


@POSIX
def test_master_in_a_job_stitches_no_volume_that_does_not_fit_it(
    tmp_path, fake_slurm, pauses, frames, monkeypatch
):
    """(masterInAJobStitchesNoVolumeThatDoesNotFitIt) in a Slurm job without the memory for it,
    the master submits its last volume"""
    from petakit5d.core import memory

    data, csv, res = two_volumes(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setattr(memory, "get_system_memory", lambda: 1e-6)
    fake_slurm.set_job_states("1000_1", ["R", "done"], res[:1])
    fake_slurm.set_job_states("1001_2", ["R", "done"], res[1:])
    cluster(data, csv, tmp_path / "logs", master_compute=True, xcorr_mode="all")
    assert frames.calls == [], "The master stitched a volume that does not fit its job."
    assert fake_slurm.call_count("sbatch") == 2


@POSIX
@pytest.mark.parametrize(
    "case",
    [
        ((16, 16, 16), "", 2, {}),
        ((16, 16, 16), "masterCompute", 2, {}),
        ((16, 20, 24), "", 2, {}),
        ((16, 16, 16), "coordinatorCompute", 1, {}),
        ((512, 512, 512), "", 8, {}),
        ((16, 16, 16), "", 8, {"xcorr_shift": True}),
        ((16, 16, 16), "", 2, {"xcorr_shift": True, "xy_max_offset": 2, "z_max_offset": 1}),
    ],
    ids=[
        "168_batches",
        "config_master_compute",
        "batches_rounded_up_to_blocks",
        "config_coordinators_wait",
        "one_batch",
        "xcorr_could_be_small",
        "xcorr_small_offsets",
    ],  # fmt: skip
)
def test_cluster_jobs_ask_for_what_they_hold(tmp_path, fake_slurm, pauses, frames, monkeypatch,
                                             case):  # fmt: skip
    """(clusterJobsAskForWhatTheyHold) a volume of 30 batches or more asks for a block's job (2
    CPUs), whatever masterCompute is, or with the config's coordinatorCompute false, as MATLAB's
    with masterCompute off, for what it holds (one CPU); a smaller one (or one
    the registration could make so) is stitched in its job (cpus_per_task, 8); the wrapper's
    master_compute reaches the jobs, and they go first (nice)"""
    from petakit5d.jobs import coordinator

    monkeypatch.setattr(coordinator, "coordinator_nice", lambda slurm=None: 1000)
    # (so that a block of this small volume decides the memory)
    monkeypatch.setattr(coordinator, "PROCESS_MEMORY", 0.0)
    batch, config, cpus, more = case
    cfg = ""
    if config:
        cfg = str(tmp_path / "cpu_config.json")
        Path(cfg).write_text(
            '{"masterCompute": true}'
            if config == "masterCompute"
            else '{"coordinatorCompute": false}'
        )
    data, csv, res = two_volumes(tmp_path)
    fake_slurm.set_job_states("1000_1", ["R", "done"], res[:1])
    fake_slurm.set_job_states("1001_2", ["R", "done"], res[1:])
    submitted, mems = [], []
    real = single.submit_single_job

    def spy(task, *a, **kw):
        r = real(task, *a, **kw)
        if r[2] > 0:
            submitted.append(task.record())
            mems.append(kw["mem_allocate"])
        return r

    monkeypatch.setattr(single, "submit_single_job", spy)
    cluster(data, csv, tmp_path / "logs", master_compute=False, xcorr_mode="all",
            batch_size=batch, block_size=(16, 16, 16), config_file=cfg, **more)  # fmt: skip
    lines = fake_slurm.calls("sbatch")
    assert len(lines) == 2
    assert cpus_of(fake_slurm) == [cpus, cpus], "the jobs' CPUs"
    # the memory: a coordinator's (the process and its z MIP, uint16), else all the tiles' in
    # single times 2 (MATLAB's 8 bytes per voxel)
    from petakit5d.jobs.coordinator import coordinator_resources
    from petakit5d.stitch.geometry import batch_grid, stitch_volume_size_estimate

    tiles = cut_tiles(random_volume(GRID_GT), GRID_STARTS, GRID_TILE)
    _, _, rng, _ = stitch_volume_size_estimate(
        np.array([t["xyz"] for t in tiles]), GRID_TILE,
        tile_idx=np.array([[*t["idx"], 1] for t in tiles], dtype=np.float64), dsr=True,
        resample_type="isotropic", xcorr_shift=more.get("xcorr_shift", False),
        xy_max_offset=more.get("xy_max_offset", 300), z_max_offset=more.get("z_max_offset", 50),
        batch_size=batch, block_size=(16, 16, 16),
    )  # fmt: skip
    nz, ny, nx = (float(v) for v in rng[1])
    mip = ny * nx * 2 / 2**30
    # (the frame's batches: whole blocks)
    whole = batch_grid((nz, ny, nx), [GRID_TILE], batch, (16, 16, 16))[0]
    block = math.prod(float(v) for v in whole) * 2 / 2**30 * 20
    if cpus == 8:
        want = 4 * math.prod(GRID_TILE) * 4 / 2**30 * 2
    else:
        want = coordinator_resources(mip, config != "coordinatorCompute", 2, block)[1]
    assert mems == [pytest.approx(want, rel=1e-12)] * 2
    assert all("--nice=1000" in x for x in lines), "no nice"
    assert all(t["kwargs"]["master_compute"] is False for t in submitted), (
        "The wrapper's masterCompute did not reach the jobs."
    )


@POSIX
def test_job_sizes_use_the_first_tile_size(tmp_path, fake_slurm, pauses, monkeypatch):
    """(MATLAB's quirk) the jobs' memory comes from the first tile size measured, for every
    volume: a time point of larger tiles gets the first one's"""
    data = tmp_path / "data"
    data.mkdir()
    write_tiles(data, random_volume(GRID_GT), iter=0)
    csv = write_tiles(data, random_volume((40, 100, 120)), tile=(40, 64, 72), iter=1)
    res = [f"{data}/matlab_stitch/{name_of(it)}.zarr" for it in (0, 1)]
    fake_slurm.set_job_states("1000_1", ["R", "done"], res[:1])
    fake_slurm.set_job_states("1001_2", ["R", "done"], res[1:])
    mems = []
    real = single.submit_single_job

    def spy(task, *a, **kw):
        r = real(task, *a, **kw)
        if r[2] > 0:
            mems.append(kw["mem_allocate"])
        return r

    monkeypatch.setattr(single, "submit_single_job", spy)
    cluster(data, csv, tmp_path / "logs", master_compute=False, xcorr_mode="all")
    want = 4 * math.prod(GRID_TILE) * 4 / 2**30 * 2
    assert mems == [pytest.approx(want, rel=1e-12)] * 2


@POSIX
def test_master_waits_for_the_last_try_of_a_job(tmp_path, fake_slurm, pauses, frames):
    """(masterWaitsForTheLastTryOfAJob) with master_compute, once the last try of every
    unfinished volume was submitted, the wrapper waits for those jobs"""
    data, csv, res = two_volumes(tmp_path)
    fake_slurm.set_job_states("1000_1", ["PD", "R", "done"])
    frames.action = make_result(res[1])
    cluster(data, csv, tmp_path / "logs", master_compute=True, xcorr_mode="all", max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 1, "The last try was submitted again."
    # (the status checks; the call's end looks at its task folder's jobs once more)
    checks = [c for c in fake_slurm.history() if c.startswith("squeue -j") and "1000_1" in c]
    assert len(checks) == 3, "The job was not checked until it ended."


def _claim(logs: Path, i: int, job: str) -> None:
    for c in logs.glob(f"{single.POOL_PREFIX}*/claims"):
        try:
            os.symlink(f"{job}:othernode:5:1", c / f"t{i}")
        except FileExistsError:
            pass


@LINUX
@POSIX
def test_last_try_waits_for_a_task_runner_that_has_the_task(tmp_path, fake_slurm, monkeypatch,
                                                            frames):  # fmt: skip
    """(lastTryWaitsForATaskRunnerThatHasTheTask) the second volume's job runs the third
    volume's task (a task runner), so the third's own job ends at once: the wrapper counts it as
    running while the second's job runs, and does not submit it again"""
    data, csv, res = two_volumes(tmp_path, 3)
    logs = tmp_path / "logs"
    logs.mkdir()
    fake_slurm.set_job_states("1000_1", ["R", "done"], res[:1])
    fake_slurm.set_job_states("1001_2", ["R", "R", "R", "R", "done"], res[1:2])
    monkeypatch.setattr(jfiles, "_pause", lambda t: _claim(logs, 2, "1001_2"))
    cluster(data, csv, logs, master_compute=False, xcorr_mode="all", max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 3, "The third volume was submitted again."
    checks = [c for c in fake_slurm.history() if c.startswith("squeue") and "1001_2" in c]
    assert len(checks) >= 5, "The wrapper did not wait for the job that had the third volume."
    assert not list(logs.glob(f"{single.POOL_PREFIX}*")), "The pool is still there."


@POSIX
def test_cluster_mode_sees_results_other_nodes_just_made(tmp_path, fake_slurm, pauses,
                                                         monkeypatch):  # fmt: skip
    """(clusterModeSeesResultsOtherNodesJustMade) results are looked for with batch_file_exist
    (the stub reports them made, so no job is submitted)"""
    data, csv, _ = two_volumes(tmp_path, 1)
    monkeypatch.setattr(jfiles, "batch_file_exist", lambda p, *a, **k: [True] * len(p))
    cluster(data, csv, tmp_path / "logs", master_compute=False, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 0, "A job was submitted for a finished result."


def test_processed_tiles_other_nodes_just_made_are_seen(tmp_path, frames, pauses, monkeypatch):
    """(processedTilesOtherNodesJustMadeAreSeen) processed tiles are looked for with
    batch_file_exist: the stub reports them missing though they are on disk"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt, tile_dir="DSR", save_format="zarr")
    monkeypatch.setattr(jfiles, "batch_file_exist", lambda p, *a, **k: [False] * len(p))
    stitch(tmp_path, csv, zarr_file=True, processed_dir_str="DSR", max_trial_num=1)
    assert frames.calls == [], "The wrapper stitched tiles that batch_file_exist did not see."


@POSIX
def test_cluster_mode_waits_for_the_last_try(tmp_path, fake_slurm, pauses, frames):
    """(clusterModeWaitsForTheLastTry) the last try's job is checked until it ends, one check
    per round (none before submitting), without submitting again"""
    data, csv, _ = two_volumes(tmp_path, 1)
    fake_slurm.set_job_states("1000_1", ["PD", "R", "done"])
    cluster(data, csv, tmp_path / "logs", master_compute=False, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 1, "The last try was submitted again."
    assert sum(c.startswith("-j ") for c in fake_slurm.calls("squeue")) == 3


@POSIX
def test_cluster_mode_ends_soon_after_the_last_result(tmp_path, fake_slurm, pauses):
    """(clusterModeEndsSoonAfterTheLastResult) the results still to come are looked for each
    second; the result comes during the second second"""
    data, csv, res = two_volumes(tmp_path, 1)
    fake_slurm.set_job_states("1000_1", ["R"])
    hook = at_call([0], 2, lambda: os.makedirs(res[0]))
    real = jfiles._pause

    def pause(t):
        real(t)
        hook()

    jfiles._pause = pause
    try:
        cluster(data, csv, tmp_path / "logs", master_compute=False, max_trial_num=1)
    finally:
        jfiles._pause = real
    assert fake_slurm.call_count("sbatch") == 1
    assert not waits_of_a_second_problem(pauses, 2), waits_of_a_second_problem(pauses, 2)


@POSIX
def test_cluster_mode_waits_for_tiles_jobs_still_make(tmp_path, fake_slurm, pauses, frames):
    """(clusterModeWaitsForTilesJobsStillMake) while the pipeline's marker in their folder is
    recent, missing processed tiles are waited for without counting tries, looked for each
    second; they come at the third wait, and the master stitches the volume"""
    data, csv, stage = tiles_to_come(tmp_path)
    (data / "DSR" / SD.DESKEW_MARKER).touch()
    res = f"{data}/matlab_stitch/{NAME}.zarr"
    frames.action = make_result(res)
    real = jfiles._pause

    def move():
        for p in (stage / "DSR").iterdir():
            shutil.move(str(p), str(data / "DSR" / p.name))

    hook = at_call([0], 3, move)

    def pause(t):
        real(t)
        hook()

    jfiles._pause = pause
    try:
        cluster(data, csv, tmp_path / "logs", processed_dir_str="DSR", master_compute=True,
                max_trial_num=1)  # fmt: skip
    finally:
        jfiles._pause = real
    assert len(frames.calls) == 1, "The wrapper gave up tiles that jobs still made."
    assert not waits_of_a_second_problem(pauses, 3), waits_of_a_second_problem(pauses, 3)


@POSIX
def test_cluster_mode_looks_for_the_primary_stitch_info_each_second(tmp_path, fake_slurm,
                                                                    pauses):  # fmt: skip
    """(clusterModeLooksForThePrimaryStitchInfoEachSecond) time point 0: the primary is done,
    its stitch information comes at the second wait, and the secondary's job makes its result;
    time point 1 (primary channel) waits for its tiles until the marker goes (third wait)"""
    data = tmp_path / "data"
    data.mkdir()
    gt = random_volume((32, 64, 104))
    stage = [[0, 0, 0], [40 * PX, 0, 0]]
    tidx = [[0, 0, 0], [1, 0, 0]]
    t = ([(0, 0, 0), (0, 0, 40)], (32, 64, 64))
    write_tiles(data, gt, *t, stage=stage, tidx=tidx, cam="A")
    write_tiles(data, gt, *t, stage=stage, tidx=tidx, cam="B")
    csv = write_tiles(data, gt, *t, stage=stage, tidx=tidx, cam="A", iter=1)
    for cam in "AB":
        write_tiles(data, gt, *t, stage=stage, tidx=tidx, cam=cam, tile_dir="DSR",
                    image_list="ImageList_DSR.csv")  # fmt: skip
    marker = data / "DSR" / SD.DESKEW_MARKER
    marker.touch()
    sp = data / "matlab_stitch"
    (sp / "stitchInfo").mkdir(parents=True)
    Path(sp / f"{NAME}.zarr").touch()
    info = sp / "stitchInfo" / f"{NAME}.mat"
    res = str(sp / f"{name_of(0, 'B')}.zarr")
    # the secondary of time point 0 is the third volume
    fake_slurm.set_job_states("1000_3", ["R", "done"], [res])
    real = jfiles._pause
    hook = at_call([0], [2, 3], [info.touch, marker.unlink])

    def pause(t):
        real(t)
        hook()

    jfiles._pause = pause
    try:
        cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
                processed_dir_str="DSR", master_compute=False, max_trial_num=1)  # fmt: skip
    finally:
        jfiles._pause = real
    assert fake_slurm.call_count("sbatch") == 1
    # waits of a second: two for the stitch information, five (a round) for the tiles
    assert not waits_of_a_second_problem(pauses, 7), waits_of_a_second_problem(pauses, 7)


@POSIX
@pytest.mark.parametrize("marker_age", [-1, 11], ids=["none", "old"])
def test_cluster_mode_gives_up_tiles_without_a_recent_marker(tmp_path, fake_slurm, pauses,
                                                             frames, marker_age):  # fmt: skip
    """(clusterModeGivesUpTilesWithoutARecentMarker) without a recent marker (none, or one
    left from a pipeline that ended) missing processed tiles count as tries"""
    data, csv, _ = tiles_to_come(tmp_path)
    if marker_age >= 0:
        m = data / "DSR" / SD.DESKEW_MARKER
        m.touch()
        old = time.time() - marker_age * 60
        os.utime(m, (old, old))
    cluster(data, csv, tmp_path / "logs", processed_dir_str="DSR", master_compute=True,
            max_trial_num=2)  # fmt: skip
    assert frames.calls == [], "The wrapper stitched missing tiles."
    assert len(pauses) == 1, "The tiles did not count as tries."


def test_streaming_sees_tiles_other_machines_just_made(tmp_path, pauses, monkeypatch):
    """(streamingSeesTilesOtherMachinesJustMade) streaming checks tiles with batch_file_exist:
    the stub reports every file made (the result too), while there are no raw tiles"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt, tile_dir="DSR")
    monkeypatch.setattr(jfiles, "batch_file_exist", lambda p, *a, **k: [True] * len(p))
    stitch(tmp_path, csv, processed_dir_str="DSR", streaming=True)
    assert pauses == [], "The wrapper waited for tiles batch_file_exist reported made."


# ---------------------------------------------------------------------------------------------
# the function string and its values
# ---------------------------------------------------------------------------------------------


def _values(**over):
    v = {k: "" for k, kind in SD.FRAME_FIELDS if kind == "s"}
    v.update({k: False for k, kind in SD.FRAME_FIELDS if kind == "l"})
    v.update({k: 0 for k, kind in SD.FRAME_FIELDS if kind == "n"})
    v.update(over)
    return v


def test_numbers_go_through_matlabs_conversions():
    s = SD.frame_task_string(
        _values(
            xy_pixel_size=0.1,
            dz=1 / 3,
            skew_angle=32.45,
            tile_offset=1.5,
            xy_max_offset=SD.xy_max_offset_text(150, "%0.10f"),
            z_max_offset=150,
            xcorr_thresh=0.25,
            edge_artifacts=2,
        )  # fmt: skip
    )
    assert "'xyPixelSize',0.1000000000," in s
    assert "'dz',0.3333333333," in s
    assert "'tileOffset',1.500000e+00," in s  # (%d of a non-integer is %e)
    assert "'xyMaxOffset',150.0000000000," in s
    assert "'edgeArtifacts',2.0000000000," in s
    assert s.endswith("'mccMode',false,'configFile','')")


def test_a_vector_where_matlab_formats_a_scalar_raises():
    with pytest.raises(SD.StitchDatasetError, match="z_max_offset"):
        SD.frame_task_string(_values(z_max_offset=np.array([150.0, 100.0])))


def test_two_value_max_offset_is_x_and_y():
    # (StitchingTest/twoValueMaxOffsetIsXAndY) MATLAB formats both values as [x, y] (two
    # garbled the string until 0fe22a5); the frame reads them as (y, x)
    assert SD.xy_max_offset_text(np.array([10.0, 2.0]), "%0.10f") == "[10.0000000000,2.0000000000]"
    assert SD.xy_max_offset_text(300, "%0.10f") == "300.0000000000"
    v = _values(
        tile_fullpaths="{'/mnt/a/t1.tif','/mnt/a/t2.tif'}", xyz="[0,0,0;6.912,0,0]",
        axis_order="x,y,z", data_order="y,x,z", pool_size="[]", batch_size="[64,32,16]",
        block_size="[16,16,8]", shard_size="[]", resample_type="isotropic",
        resample_factor="0000000001,0000000001,0000000001,", input_bbox="[]", tile_out_bbox="[]",
        blend_method="none", xy_max_offset=SD.xy_max_offset_text([10, 2], "%0.10f"),
        z_max_offset=2, xcorr_downsample="[1,1,1]", shift_method="grid", axis_weight="[1,0.1,10]",
        tile_idx="[0,0,0,1;1,0,0,1]", flipped_tile="0,0,", process_fun_path="{''}",
        stitch_mip="[]", dist_bboxes="[]", uuid="ab12",
    )  # fmt: skip
    s = SD.frame_task_string(v)
    assert "'xyMaxOffset',[10.0000000000,2.0000000000],'zMaxOffset',2.0000000000," in s
    kw = SD.frame_task(s).record()["kwargs"]
    assert list(kw["xy_max_offset"]) == [2, 10]


def test_matrices_and_resample_factors_are_matlabs_text():
    assert SD._mat2str_commas(np.array([[1 / 3, 2.0], [3.0, 4.0]])) == ("[0.333333333333333,2;3,4]")
    assert SD._mat2str_commas(None) == "[]"
    assert SD._mat2str_commas(np.array([False, False, True])) == "[false,false,true]"
    assert SD._mat2str_commas(True) == "true"
    assert SD._num2str_commas(np.array([[2.0, 1.0, 1.0]]), "%.10d,") == (
        "0000000002,0000000001,0000000001,"
    )
    assert SD._num2str_commas(np.array([[1.5, 1.0]]), "%.10d,") == "1.5000000000e+00,0000000001,"
    assert SD._num2str_commas(np.array([[3.0, 5, 2, 90, np.inf, np.inf]]), "%d,") == (
        "3,5,2,90,Inf,Inf,"
    )
    assert SD._num2str_commas(None, "%d,") == ""
    with pytest.raises(SD.StitchDatasetError):
        SD._num2str_commas(np.ones((3, 2)), "%d,")


def test_the_frame_gets_the_values_of_matlabs_string(tmp_path):
    """the function string read back as MATLAB's parser does, bound to stitch_volume: Python
    values (z, y, x) with MATLAB's rounding"""
    v = _values(
        tile_fullpaths="{'/mnt/a/t1.tif','/mnt/a/t2.tif'}", xyz="[0,0,0;6.912,0,0]",
        axis_order="x,y,z", data_order="y,x,z", xy_pixel_size=0.1 / 3, dz=0.3,
        skew_angle=32.45, result_path="/mnt/a/matlab_stitch/r.zarr", stitch_info_dir="stitchInfo",
        pool_size="[]", batch_size="[64,32,16]", block_size="[16,16,8]", shard_size="[]",
        resample_type="isotropic", resample_factor="0000000002,0000000001,0000000001,",
        input_bbox="[]", tile_out_bbox="[]", blend_method="feather",
        xy_max_offset=SD.xy_max_offset_text(300, "%0.10f"),
        z_max_offset=50, xcorr_downsample="[2,2,1]", xcorr_thresh=0.25, shift_method="grid",
        axis_weight="[1,0.1,10]", out_bbox="3,5,2,90,Inf,Inf,", tile_idx="[0,0,0,1;1,0,0,1]",
        flipped_tile="0,1,", process_fun_path="{''}", stitch_mip="[]", dist_bboxes="[]",
        save_16bit=True, is_primary_ch=True, uuid="ab12", save_mip=True, dsr=True,
    )  # fmt: skip
    task = SD.frame_task(SD.frame_task_string(v))
    kw = task.record()["kwargs"]
    assert task.func == SD.FRAME_FUNC
    assert kw["tile_fullpaths"] == ["/mnt/a/t1.tif", "/mnt/a/t2.tif"]
    assert kw["xy_pixel_size"] == 0.0333333333  # (%0.10f)
    assert kw["batch_size"] == [16, 64, 32] and kw["block_size"] == [8, 16, 16]
    assert kw["resample_factor"] == [1, 2, 1]
    assert kw["xcorr_downsample"] == [1, 2, 2] and kw["axis_weight"] == [10, 1, 0.1]
    assert kw["out_bbox"] == [1, 2, 4, None, 90, None]
    assert kw["data_order"] == "z,y,x"
    assert kw["flipped_tile"] == [0, 1]
    assert kw["tile_idx"] == [[0, 0, 0, 1], [1, 0, 0, 1]]
    assert kw["result_path"] == "/mnt/a/matlab_stitch/r.zarr"


def test_the_wrapper_passes_matlabs_values_to_the_frame(tmp_path, frames):
    """the call's values reach the frame through MATLAB's text (%0.10f, mat2str's 15 digits)"""
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    stitch(tmp_path, csv, xy_pixel_size=PX + 1e-12, dz=1 / 3, batch_size=(16, 32, 64),
           resample_factor=(1, 1, 1), axis_weight=(10, 1, 1 / 3), out_bbox=(1, 2, 3, 30, None,
           None), uuid="feed")  # fmt: skip
    kw = frames.calls[0]
    assert kw["xy_pixel_size"] == 0.108 and kw["dz"] == 0.3333333333
    assert tuple(kw["batch_size"]) == (16, 32, 64)
    assert tuple(kw["axis_weight"]) == (10, 1, 0.333333333333333)
    assert tuple(kw["out_bbox"]) == (1, 2, 3, 30, None, None)
    assert kw["uuid"] == "feed" and kw["is_primary_ch"] is True
    assert kw["parse_cluster"] is False and kw["stitch_info_dir"] == "stitchInfo"
    assert kw["result_path"] == slash_path(f"{tmp_path}//matlab_stitch/{NAME}.zarr")


def test_axis_order_loses_its_spaces(tmp_path, frames):
    """MATLAB removes the spaces of axisOrder before its (never failing) check, and the frame
    gets it so"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, axis_order=" x, y ,z")
    assert frames.calls[0]["axis_order"] == "x,y,z"


def test_coordinates_keep_15_digits(tmp_path, frames):
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    gt = random_volume(GRID_GT)
    stage = [[t["xyz"][0] + 1e-9 / 3, *t["xyz"][1:]] for t in cut_tiles(gt, GRID_STARTS,
                                                                        GRID_TILE)]  # fmt: skip
    csv = write_tiles(tmp_path, gt, stage=stage)
    stitch(tmp_path, csv)
    got = np.asarray(frames.calls[0]["coordinates"], dtype=np.float64)
    from petakit5d.core.text import through_mat2str

    want = through_mat2str(np.array([[float(f"{v:.15g}") for v in r] for r in stage]))
    # (the image list keeps 15 digits too; the rows in the image list's sorted order)
    assert sorted(map(tuple, got)) == sorted(map(tuple, want))


# ---------------------------------------------------------------------------------------------
# names, modes and files
# ---------------------------------------------------------------------------------------------


def test_names_with_and_without_cameras(tmp_path, frames):
    gt = random_volume(GRID_GT)
    tiles = cut_tiles(gt, GRID_STARTS, GRID_TILE)
    _, csv = write_stitch_tiles(str(tmp_path), tiles, cam="")
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, channel_patterns=("ch0",), primary_ch="ch0")
    assert Path(frames.calls[0]["result_path"]).name == (
        "Scan_Iter_0000_0000_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs.zarr"
    )


def _set_msec(folder, csv, names, msecs):
    """the tiles' msec fields (renamed, and in the image list)"""
    text = Path(csv).read_bytes()
    for n, ms in zip(names, msecs, strict=True):
        new = n.replace("_0000000msec_", f"_{ms:07d}msec_")
        os.rename(f"{folder}/{n}.tif", f"{folder}/{new}.tif")
        text = text.replace(n.encode(), new.encode())
    Path(csv).write_bytes(text)


def _primary_info(root):
    """a frame spy's action: the result, and for a primary its stitch information"""

    def act(kw):
        os.makedirs(kw["result_path"])
        if kw["is_primary_ch"]:
            n = Path(kw["result_path"]).stem
            os.makedirs(f"{root}/matlab_stitch/stitchInfo", exist_ok=True)
            Path(f"{root}/matlab_stitch/stitchInfo/{n}.mat").touch()

    return act


@pytest.mark.parametrize("xcorr_mode", ["primaryFirst", "primary", "all"])
def test_tiles_with_other_msec_fields_are_stitched(tmp_path, frames, xcorr_mode):
    """(StitchingTest/tilesWithOtherMsecFieldsAreStitched) the msec fields of a volume's tiles
    can differ (real data): its names take the first tile's, as the fpga time, also for the
    primary's stitch information that the secondary channel reads (until 60740c5 MATLAB's
    sprintf took all of them, with a char(0) from the fpga time: the .tmp marker failed)"""
    gt = random_volume(GRID_GT)
    tiles = cut_tiles(gt, GRID_STARTS, GRID_TILE)
    for ch, base in ((0, 5000), (1, 5500)):
        _, csv = write_stitch_tiles(str(tmp_path), tiles, ch=ch)
        names = [stitch_tile_name(t["idx"], ch=ch) for t in tiles]
        _set_msec(tmp_path, csv, names, [base, base + 1000, base, base + 1000])
    frames.action = _primary_info(tmp_path)
    stitch(tmp_path, csv, channel_patterns=("CamA_ch0", "CamA_ch1"), xcorr_mode=xcorr_mode)
    want = [NAME.replace("_0000000msec_", "_0005000msec_"),
            NAME.replace("ch0", "ch1").replace("_0000000msec_", "_0005500msec_")]  # fmt: skip
    assert [Path(c["result_path"]).stem for c in frames.calls] == want
    if xcorr_mode != "all":
        assert Path(frames.calls[1]["stitch_info_fullpath"]).stem == want[0]


def test_primary_mode_registers_each_time_point(tmp_path, frames):
    """('primary') each time point's primary channel is a primary; the other channels wait for
    it and get its stitch information"""
    gt = random_volume(GRID_GT)
    for it in range(2):
        for cam in "AB":
            csv = write_tiles(tmp_path, gt, iter=it, cam=cam)

    def act(kw):
        os.makedirs(kw["result_path"])
        if kw["is_primary_ch"]:
            n = Path(kw["result_path"]).stem
            os.makedirs(f"{tmp_path}/matlab_stitch/stitchInfo", exist_ok=True)
            Path(f"{tmp_path}/matlab_stitch/stitchInfo/{n}.mat").touch()

    frames.action = act
    stitch(tmp_path, csv, xcorr_mode="primary", channel_patterns=("CamA_ch0", "CamB_ch0"))
    got = [(Path(c["result_path"]).stem, c["is_primary_ch"], Path(c["stitch_info_fullpath"]).stem)
           for c in frames.calls]  # fmt: skip
    # (time points outermost, then cameras)
    assert got == [
        (name_of(0, "A"), True, name_of(0, "A")),
        (name_of(0, "B"), False, name_of(0, "A")),
        (name_of(1, "A"), True, name_of(1, "A")),
        (name_of(1, "B"), False, name_of(1, "A")),
    ]


def test_all_mode_makes_every_volume_a_primary(tmp_path, frames):
    gt = random_volume(GRID_GT)
    for cam in "AB":
        csv = write_tiles(tmp_path, gt, cam=cam)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, xcorr_mode="all", channel_patterns=("CamA_ch0", "CamB_ch0"))
    assert [(c["is_primary_ch"], Path(c["stitch_info_fullpath"]).stem) for c in frames.calls] == [
        (True, name_of(0, "A")),
        (True, name_of(0, "B")),
    ]


def test_a_pinned_stitch_info_file_places_every_volume(tmp_path, frames):
    """(stitch_info_fullpath) every volume is a secondary of the given file ('stitchInfo')"""
    gt = random_volume(GRID_GT)
    for it in range(2):
        csv = write_tiles(tmp_path, gt, iter=it)
    pinned = tmp_path / "pinned.mat"
    pinned.touch()
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, stitch_info_fullpath=str(pinned))
    assert [(c["is_primary_ch"], c["stitch_info_fullpath"]) for c in frames.calls] == [
        (False, slash_path(pinned)),
        (False, slash_path(pinned)),
    ]


def test_a_pinned_stitch_info_of_another_batch_size_is_refused(tmp_path):
    """a stitch with the stitch information of a run of another batch size (parity row ST1):
    MATLAB publishes an all-zero result as done; the port raises the frame's error and
    publishes nothing, and the batch size of that run stitches"""
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    gt = random_volume(GRID_GT)
    small = {"batch_size": (16, 32, 32), "block_size": (16, 16, 16)}
    stitch(first, write_tiles(first, gt), **small)
    pinned = first / "matlab_stitch" / "stitchInfo" / f"{NAME}.mat"
    csv = write_tiles(second, gt)
    with pytest.raises(V.StitchVolumeError) as e:
        stitch(second, csv, stitch_info_fullpath=str(pinned), batch_size=(32, 64, 64),
               block_size=(16, 16, 16))  # fmt: skip
    assert e.value.identifier == "petakit5d:stitch:batchSizeMismatch"
    assert str(e.value).startswith("The batch size 64x64x32 differs from the primary channel's")
    assert not (second / "matlab_stitch" / f"{NAME}.zarr").exists()
    stitch(second, csv, stitch_info_fullpath=str(pinned), **small)
    np.testing.assert_array_equal(result(second)[:32, :100, :120], gt)


def test_primary_mode_skips_the_channels_of_a_time_point_without_its_primary(tmp_path, frames):
    """(StitchingTest/primaryModeSkipsTheChannelsOfATimePointWithoutItsPrimary) 'primary' skips
    the other channels of a time point whose primary channel is missing (MATLAB marked those of
    the first time point instead, and the secondary failed, until 60740c5)"""
    gt = random_volume(GRID_GT)
    write_tiles(tmp_path, gt, iter=0, cam="A")
    write_tiles(tmp_path, gt, iter=0, cam="B")
    csv = write_tiles(tmp_path, gt, iter=1, cam="B")
    frames.action = _primary_info(tmp_path)
    stitch(tmp_path, csv, xcorr_mode="primary", channel_patterns=("CamA_ch0", "CamB_ch0"))
    assert [Path(c["result_path"]).stem for c in frames.calls] == [name_of(0, "A"), name_of(0, "B")]


def test_primary_mode_keeps_the_channels_of_other_time_points(tmp_path, frames, monkeypatch):
    """('primary') only the time point without its primary is skipped: a secondary of another
    time point still waiting for its primary's stitch information is stitched once it comes
    (MATLAB marked the first time point's volumes done instead until 60740c5)"""
    gt = random_volume(GRID_GT)
    write_tiles(tmp_path, gt, iter=0, cam="A")
    write_tiles(tmp_path, gt, iter=0, cam="B")
    csv = write_tiles(tmp_path, gt, iter=1, cam="B")
    info = tmp_path / "matlab_stitch" / "stitchInfo" / f"{name_of(0, 'A')}.mat"
    # (the primary's stitch information comes at the first wait, as from a job)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    monkeypatch.setattr(SD, "_wait", lambda groups, t: info.touch())
    stitch(tmp_path, csv, xcorr_mode="primary", channel_patterns=("CamA_ch0", "CamB_ch0"))
    assert [Path(c["result_path"]).stem for c in frames.calls] == [name_of(0, "A"), name_of(0, "B")]


# a secondary waits for its primary stitched again in the same run (parity row ST3)

ST3_KW = {"channel_patterns": ("CamA_ch0", "CamB_ch0"), "batch_size": (16, 32, 32),
          "block_size": (16, 16, 16)}  # fmt: skip


def _two_channels(folder: Path, moved: bool = False) -> str:
    """the 2 x 2 tiles of CamA and CamB (one list; tile 2 one voxel further in x if moved)"""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ImageList.csv").unlink(missing_ok=True)
    gt_a, gt_b = random_volume(GRID_GT, 1), random_volume(GRID_GT, 2)
    stage = [list(t["xyz"]) for t in cut_tiles(gt_a, GRID_STARTS, GRID_TILE)]
    if moved:
        stage[1][0] += PX
    write_tiles(folder, gt_a, stage=stage, cam="A")
    return write_tiles(folder, gt_b, stage=stage, cam="B")


# (the other process stitches CamA alone: the list's CamB tiles are "files that do not exist")
@pytest.mark.filterwarnings("ignore:Some files in the image list file do not exist")
@pytest.mark.parametrize("xcorr_mode", ["primaryFirst", "primary"])
def test_a_secondary_waits_for_its_primary_stitched_again(tmp_path, monkeypatch, xcorr_mode):
    """(parity row ST3) the results removed, the stitch information kept, a tile moved (the
    primary placed again) at the same batch size; another process stitches the primary (its
    young .tmp marker): the secondary waits for it, and is the moved layout. MATLAB, and the
    port before, blended at once with the earlier stitch information and per-block files and
    published the earlier layout"""
    data, fresh = tmp_path / "data", tmp_path / "fresh"
    # (the .tmp marker counts as another process's for 4 tiles x 60 min of wall time)
    kw = {**ST3_KW, "xcorr_mode": xcorr_mode, "unit_wait_time": 60}
    stitch(data, _two_channels(data), **kw)
    name_b = name_of(0, "B")
    earlier = result(data, name_b)
    rt = data / "matlab_stitch"
    for name in (NAME, name_b):
        shutil.rmtree(rt / f"{name}.zarr")
    csv = _two_channels(data, moved=True)
    (rt / f"{NAME}.tmp").touch()
    waits = [0]

    def other_process(groups, t):
        waits[0] += 1
        if waits[0] == 1:
            (rt / f"{NAME}.tmp").unlink()
            stitch(data, csv, **{**kw, "channel_patterns": ("CamA_ch0",)})

    monkeypatch.setattr(SD, "_wait", other_process)
    stitch(data, csv, **kw)
    stitch(fresh, _two_channels(fresh, moved=True), **kw)
    want = result(fresh, name_b)
    assert not np.array_equal(want, earlier), "The moved tile does not change the result."
    np.testing.assert_array_equal(result(data, name_b), want)
    np.testing.assert_array_equal(result(data), result(fresh))


@POSIX
def test_cluster_mode_secondaries_wait_for_their_primary_stitched_again(
    tmp_path, fake_slurm, pauses, frames, monkeypatch
):
    """(parity row ST3) the primary's stitch information is there from an earlier stitching
    and its result is not: the secondary's job is submitted only once the primary's job has
    made its result (MATLAB and the port before: in the first round)"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    sp = data / "matlab_stitch"
    (sp / "stitchInfo").mkdir(parents=True)
    (sp / "stitchInfo" / f"{NAME}.mat").touch()
    res_a, res_b = sp / f"{NAME}.zarr", sp / f"{name_of(0, 'B')}.zarr"
    fake_slurm.set_job_states("1000_1", ["PD", "R", "done"], [res_a])
    fake_slurm.set_job_states("1001_2", ["R", "done"], [res_b])
    seen = []
    real = single.submit_single_job

    def spy(task, *a, **kw):
        r = real(task, *a, **kw)
        if r[2] > 0:
            seen.append((Path(kw["output"]).name, res_a.exists()))
        return r

    monkeypatch.setattr(single, "submit_single_job", spy)
    cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
            master_compute=False, max_trial_num=1)  # fmt: skip
    assert seen == [(res_a.name, False), (res_b.name, True)]
    assert res_b.exists()


@POSIX
def test_cluster_mode_looks_for_the_primary_s_result_each_second(tmp_path, fake_slurm, pauses):
    """(parity row ST3, 'primary') two time points, their earlier stitch information there:
    time point 0's primary makes its result during the second wait while time point 1's still
    runs; the wait returns then (not after the round), and the secondaries are submitted in
    the next round"""
    data = tmp_path / "data"
    data.mkdir()
    gt = random_volume(GRID_GT)
    for it in range(2):
        for cam in "AB":
            csv = write_tiles(data, gt, iter=it, cam=cam)
    sp = data / "matlab_stitch"
    (sp / "stitchInfo").mkdir(parents=True)
    for it in range(2):
        (sp / "stitchInfo" / f"{name_of(it)}.mat").touch()
    # (volumes in MATLAB's order: A0, A1, B0, B1)
    fake_slurm.set_job_states("1000_1", ["R"])
    fake_slurm.set_job_states("1001_2", ["R"], [sp / f"{name_of(1)}.zarr"])
    fake_slurm.set_job_states("1002_3", ["R"], [sp / f"{name_of(0, 'B')}.zarr"])
    fake_slurm.set_job_states("1003_4", ["R"], [sp / f"{name_of(1, 'B')}.zarr"])
    real = jfiles._pause
    hook = at_call([0], 2, lambda: os.makedirs(sp / f"{NAME}.zarr"))

    def pause(t):
        real(t)
        hook()

    jfiles._pause = pause
    try:
        cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
                xcorr_mode="primary", master_compute=False, max_trial_num=1)  # fmt: skip
    finally:
        jfiles._pause = real
    assert fake_slurm.call_count("sbatch") == 4
    assert (sp / f"{name_of(0, 'B')}.zarr").exists() and (sp / f"{name_of(1, 'B')}.zarr").exists()
    # waits of a second: two for time point 0's primary, five (a round) for the secondaries
    assert not waits_of_a_second_problem(pauses, 7), waits_of_a_second_problem(pauses, 7)


@pytest.mark.parametrize("missed", [False, True], ids=["late", "seen_and_missed"])
def test_stitch_information_that_shows_up_late_is_used(tmp_path, monkeypatch, capsys, frames,
                                                       missed):  # fmt: skip
    """the primary's result is seen 60 s before its stitch information file; an absence before,
    ended by a look that saw the file, doesn't count (missed)"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    rt = data / "matlab_stitch"
    (rt / f"{NAME}.zarr").mkdir(parents=True)
    info = rt / "stitchInfo" / f"{NAME}.mat"
    info.parent.mkdir()
    waits = []
    # (the frame makes no result at first: the volume stays, and its file goes for a moment)
    ends = 200 if missed else 60

    def act(kw):
        if sum(waits) >= ends:
            os.makedirs(kw["result_path"], exist_ok=True)

    def wait(groups, t):
        waits.append(t)
        assert len(waits) < 60, "the call still runs"
        t = sum(waits)
        there = t in (100, 105) or t >= ends if missed else t >= ends
        info.touch() if there else info.unlink(missing_ok=True)

    frames.action = act
    monkeypatch.setattr(SD, "_wait", wait)
    monkeypatch.setattr(SD, "_marker_age", lambda *a: math.inf)
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), max_trial_num=9)
    assert "skip it" not in capsys.readouterr().out
    assert (rt / f"{name_of(0, 'B')}.zarr").is_dir()


@POSIX
@pytest.mark.parametrize("primary", ["done", "given_up"])
def test_a_secondary_whose_job_and_information_are_gone_ends(
    tmp_path, fake_slurm, frames, monkeypatch, capsys, primary
):
    """the secondary's job is submitted while the stitch information is there; the file goes and
    the job ends without a result: it is given up once, after its job (it stayed "active", and the
    run went on for ever)"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    rt = data / "matlab_stitch"
    info = rt / "stitchInfo" / f"{NAME}.mat"
    info.parent.mkdir(parents=True)
    waits = []
    job = "1000_2" if primary == "done" else "1001_2"
    if primary == "done":
        (rt / f"{NAME}.zarr").mkdir()
        info.touch()
    else:
        fake_slurm.set_job_states("1000_1", ["R", "R", "done"])
    fake_slurm.set_job_states(job, ["R"] * 50 + ["done"])

    def wait(groups, t):
        waits.append(t)
        assert len(waits) < 100, "the call still runs"
        if primary == "given_up" and len(waits) == 1:
            info.touch()
        if len(waits) == 3:
            info.unlink()

    monkeypatch.setattr(SD, "_wait", wait)
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))
    cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
            master_compute=False, max_trial_num=1)  # fmt: skip
    assert fake_slurm.call_count("sbatch") == (1 if primary == "done" else 2)
    out = capsys.readouterr().out
    assert out.count("skip it!") == 1
    # (its job was seen running 50 times, once a round or twice)
    assert len(waits) >= 45, "given up while its job ran"


@POSIX
def test_a_late_result_of_a_given_up_primary_without_its_information_ends(
    tmp_path, fake_slurm, frames, monkeypatch, capsys
):
    """the primary's tries are used up, then its result shows up, but not its stitch information:
    the secondary is given up after the time for late files"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    result = data / "matlab_stitch" / f"{NAME}.zarr"
    waits, late, real = [], [], SD._Loop._primary_wait

    def primary_wait(self, sub, info, awaited):
        if self.trials[0, 0, 0, 0, 0] >= 2 and not self.active[0, 0, 0, 0, 0] and not late:
            late.append(len(waits))
            result.mkdir()
        return real(self, sub, info, awaited)

    def wait(groups, t):
        waits.append(t)
        assert len(waits) < 100, "the call still runs"

    monkeypatch.setattr(SD._Loop, "_primary_wait", primary_wait)
    monkeypatch.setattr(SD, "_wait", wait)
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))
    cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
            master_compute=False, max_trial_num=2)  # fmt: skip
    assert late and fake_slurm.call_count("sbatch") == 2
    assert sum(waits[late[0] :]) == jfiles.LATE_FILE_TIME
    assert "its stitch information file" in capsys.readouterr().out


@POSIX
def test_cluster_mode_counts_a_last_try_that_ends_within_a_round(
    tmp_path, fake_slurm, frames, monkeypatch, capsys
):
    # the job writes its result and ends between the round's look and its squeue: the volume is
    # done, not reported as not made
    data = tmp_path / "data"
    csv = write_tiles(data, random_volume(GRID_GT))
    real = single.job_states

    def states(job_ids, task_ids):
        os.makedirs(data / "matlab_stitch" / f"{NAME}.zarr", exist_ok=True)
        return real(job_ids, task_ids)

    monkeypatch.setattr(single, "job_states", states)
    monkeypatch.setattr(SD, "_wait", lambda groups, t: None)
    cluster(data, csv, tmp_path / "logs", master_compute=False, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 1
    assert "not made" not in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["primaryFirst", "primary"])
def test_a_secondary_of_a_finished_primary_without_its_information_ends(
    tmp_path, monkeypatch, capsys, frames, mode
):
    """(parity row ST3) the primary's result is there from an earlier stitching, its stitch
    information file is not: no volume of this run makes the file, and the secondary is given up
    with what to do (MATLAB, and the port before, waited for it for ever)"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    first = data / "matlab_stitch" / f"{NAME}.zarr"
    first.mkdir(parents=True)
    waits = []

    def wait(groups, t):
        waits.append(t)
        assert len(waits) < 60, "the call still runs"

    monkeypatch.setattr(SD, "_wait", wait)
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), xcorr_mode=mode, max_trial_num=2)
    out = capsys.readouterr().out
    assert sum(waits) == jfiles.LATE_FILE_TIME, "shared storage may show the file that late"
    assert out.count("can't be stitched, skip it!") == 1
    assert name_of(0, "B") in out and f"stitchInfo/{NAME}.mat" in out and first.is_dir()
    assert not frames.calls


@POSIX
@pytest.mark.parametrize("info", [True, False], ids=["earlier_info", "no_info"])
def test_cluster_mode_secondaries_of_a_failed_primary_end(tmp_path, fake_slurm, pauses, frames,
                                                          capsys, info):  # fmt: skip
    """(parity row ST3) the primary's jobs end without its result in every try: its secondary
    counts tries and is given up, never submitted, and the run ends (MATLAB, and the port
    before: with the earlier stitch information the secondary blended with it; without, the
    run waited for the file forever)"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    sp = data / "matlab_stitch"
    if info:
        (sp / "stitchInfo").mkdir(parents=True)
        (sp / "stitchInfo" / f"{NAME}.mat").touch()
    cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
            master_compute=False, max_trial_num=2)  # fmt: skip
    assert fake_slurm.call_count("sbatch") == 2, "Only the primary's two tries are submitted."
    out = capsys.readouterr().out
    assert f"The primary channel's result {NAME} was not made in this run, skip it!" in out
    assert not (sp / f"{name_of(0, 'B')}.zarr").exists()
    # (the jobs' errors don't reach the caller: the run says what is missing and where to look)
    assert (
        f"The stitching ends: 2 results not made: {NAME}, {name_of(0, 'B')}\n"
        f"    The errors of failed jobs are in the job logs (.err): {tmp_path / 'logs'}\n"
    ) in out


@POSIX
@pytest.mark.parametrize("n", [1, 22])
def test_cluster_mode_names_at_most_20_results_not_made(tmp_path, fake_slurm, pauses, frames,
                                                        capsys, n):  # fmt: skip
    """(cluster mode) the jobs end without results: the run names the first 20"""
    data, csv, res = two_volumes(tmp_path, n)
    cluster(data, csv, tmp_path / "logs", master_compute=False, max_trial_num=1)
    line = [ln for ln in capsys.readouterr().out.splitlines() if "not made: " in ln]
    names = [Path(r).stem for r in res]
    want = "1 result not made: " + names[0]
    if n > 1:
        want = f"22 results not made: {', '.join(names[:20])} and 2 more"
    assert line == [f"The stitching ends: {want}"]


def test_secondaries_of_a_primary_without_its_tiles_end(tmp_path, frames, pauses, capsys):
    """(parity row ST3, local mode) the primary's processed tiles are missing (tries), the
    secondary's are there: the secondary counts tries too, and is not stitched with the
    earlier stitch information"""
    data = tmp_path / "data"
    gt = random_volume(GRID_GT)
    write_tiles(data, gt, cam="A")
    csv = write_tiles(data, gt, cam="B")
    write_tiles(data, gt, cam="B", tile_dir="DSR", image_list="ImageList_DSR.csv")
    (data / "matlab_stitch" / "stitchInfo").mkdir(parents=True)
    (data / "matlab_stitch" / "stitchInfo" / f"{NAME}.mat").touch()
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), processed_dir_str="DSR",
           zarr_file=False, max_trial_num=2)  # fmt: skip
    assert frames.calls == []
    out = capsys.readouterr().out
    assert "was not made in this run, skip it!" in out
    assert out.count("The stitching ends: 2 results not made: ") == 1 and ".err" not in out
    assert sum(pauses) == 10, "The tries were not two rounds 5 s apart."


def _second_stack(folder: Path, cams: str) -> None:
    """copies of the stack-0 tiles of these cameras as stack 1, added to the image list"""
    rows = []
    for f in sorted(folder.glob("*_stack0000_*.tif")):
        if any(f"_Cam{c}_" in f.name for c in cams):
            name = f.name.replace("_stack0000_", "_stack0001_")
            shutil.copy(f, folder / name)
            rows.append(name)
    lines = (folder / "ImageList.csv").read_text().splitlines()
    by_name = {ln.split(",", 1)[0]: ln for ln in lines[1:]}
    extra = [
        n + "," + by_name[n.replace("_stack0001_", "_stack0000_")].split(",", 1)[1] for n in rows
    ]
    (folder / "ImageList.csv").write_text("\n".join(lines + extra) + "\n")


@pytest.mark.parametrize("primary_s0", [True, False], ids=["another_process", "missing"])
def test_a_secondary_waits_only_for_its_own_stack_s_primary(tmp_path, frames, pauses,
                                                           monkeypatch, primary_s0):  # fmt: skip
    """('primary', camera names) stack 1's secondary waits only for stack 1's primary: it is
    stitched while stack 0's primary is another process's, or when stack 0 has no primary
    (its secondary then skipped)"""
    data = tmp_path / "data"
    gt = random_volume(GRID_GT)
    write_tiles(data, gt, cam="A")
    csv = write_tiles(data, gt, cam="B")
    _second_stack(data, "AB")
    s1 = NAME.replace("stack0000", "stack0001")
    sp = data / "matlab_stitch"
    (sp / "stitchInfo").mkdir(parents=True)
    for n in (NAME, s1):
        (sp / "stitchInfo" / f"{n}.mat").touch()
    (sp / f"{s1}.zarr").mkdir()
    if primary_s0:
        (sp / f"{NAME}.tmp").touch()
    else:
        for f in data.glob("*CamA_ch0_CAM1_stack0000_*.tif"):
            f.unlink()
        lines = (data / "ImageList.csv").read_text().splitlines()
        keep = [ln for ln in lines if "CamA_ch0_CAM1_stack0000_" not in ln]
        (data / "ImageList.csv").write_text("\n".join(keep) + "\n")
    frames.action = lambda kw: os.makedirs(kw["result_path"])

    def other_process(groups, t):
        (sp / f"{NAME}.tmp").unlink()
        os.makedirs(sp / f"{NAME}.zarr")

    monkeypatch.setattr(SD, "_wait", other_process)
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), xcorr_mode="primary",
           unit_wait_time=60)  # fmt: skip
    b0, b1 = name_of(0, "B"), name_of(0, "B").replace("stack0000", "stack0001")
    want = [b1, b0] if primary_s0 else [b1]
    assert [Path(c["result_path"]).stem for c in frames.calls] == want


def _spy_submissions(monkeypatch, info: Path, res_a: Path) -> list:
    """(result name, the stitch information there, the primary's result there) per sbatch"""
    seen = []
    real = single.submit_single_job

    def spy(task, *a, **kw):
        r = real(task, *a, **kw)
        if r[2] > 0:
            seen.append((Path(kw["output"]).name, info.exists(), res_a.exists()))
        return r

    monkeypatch.setattr(single, "submit_single_job", spy)
    return seen


@POSIX
@pytest.mark.parametrize("xcorr_mode", ["primaryFirst", "primary"])
def test_cluster_mode_a_first_stitch_starts_secondaries_with_the_stitch_info(
    tmp_path, fake_slurm, pauses, frames, monkeypatch, xcorr_mode
):
    """(parity row ST3: unchanged) a first stitch: the secondary's job is submitted once the
    primary's job has written its stitch information, while the primary still blends, as
    MATLAB does"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    sp = data / "matlab_stitch"
    info = sp / "stitchInfo" / f"{NAME}.mat"
    res_a, res_b = sp / f"{NAME}.zarr", sp / f"{name_of(0, 'B')}.zarr"
    fake_slurm.set_job_states("1000_1", ["R"] * 20 + ["done"], [info])
    fake_slurm.set_job_states("1001_2", ["R", "done"], [res_b])
    seen = _spy_submissions(monkeypatch, info, res_a)
    real = jfiles._pause
    hook = at_call([0], 14, lambda: os.makedirs(res_a))

    def pause(t):
        real(t)
        hook()

    jfiles._pause = pause
    try:
        cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
                xcorr_mode=xcorr_mode, master_compute=False, max_trial_num=1)  # fmt: skip
    finally:
        jfiles._pause = real
    assert seen == [(res_a.name, False, False), (res_b.name, True, False)]


@POSIX
def test_cluster_mode_a_first_stitch_looks_for_the_stitch_info_each_second(
    tmp_path, fake_slurm, pauses, frames
):
    """(parity row ST3: unchanged) a first stitch, the primary a job of this run: the
    secondary waits for the stitch information file (it comes at the second wait), not for the
    primary's result (at the fourth), as MATLAB does"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    sp = data / "matlab_stitch"
    info = sp / "stitchInfo" / f"{NAME}.mat"
    res_a, res_b = sp / f"{NAME}.zarr", sp / f"{name_of(0, 'B')}.zarr"
    fake_slurm.set_job_states("1000_1", ["R"])
    fake_slurm.set_job_states("1001_2", ["R"], [res_b])
    real = jfiles._pause
    hook = at_call([0], [2, 4], [info.touch, lambda: os.makedirs(res_a)])

    def pause(t):
        real(t)
        hook()

    jfiles._pause = pause
    try:
        cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
                master_compute=False, max_trial_num=1)  # fmt: skip
    finally:
        jfiles._pause = real
    assert fake_slurm.call_count("sbatch") == 2 and res_b.exists()
    # waits of a second: two for the stitch information, five (a round) for the results
    assert not waits_of_a_second_problem(pauses, 7), waits_of_a_second_problem(pauses, 7)


@POSIX
@pytest.mark.parametrize(
    ("earlier", "how"),
    [(False, "rename"), (True, "rename"), (True, "in_place")],
    ids=["first", "again", "again_in_place"],
)
def test_cluster_mode_secondaries_of_a_primary_failing_after_its_stitch_info_are_stitched(
    tmp_path, fake_slurm, pauses, frames, monkeypatch, capsys, earlier, how
):
    """(parity row ST3) the primary's job writes this run's stitch information (replacing an
    earlier one, or a first) and then ends without its result: the secondary is stitched with
    that file, as MATLAB does. A replaced file is told by its modification time (renamed into
    place, or written in place)"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    sp = data / "matlab_stitch"
    info = sp / "stitchInfo" / f"{NAME}.mat"
    res_a, res_b = sp / f"{NAME}.zarr", sp / f"{name_of(0, 'B')}.zarr"
    if earlier:
        info.parent.mkdir(parents=True)
        info.write_bytes(b"earlier")
        old = time.time() - 3600
        os.utime(info, (old, old))
    # (the job's output replaces the earlier file: a new file by a rename, as the frame does)
    fake_slurm.set_job_states("1000_1", ["R", "R", "done"], [f"{info}.new"])
    fake_slurm.set_job_states("1001_2", ["R", "done"], [res_b])
    real = jfiles._pause

    def replace():
        if how == "in_place":
            info.write_bytes(Path(f"{info}.new").read_bytes())
            os.utime(info, (time.time(), time.time()))
            os.remove(f"{info}.new")
            return
        os.replace(f"{info}.new", info)

    hook = at_call([0], 6, replace)

    def pause(t):
        real(t)
        hook()

    seen = _spy_submissions(monkeypatch, info, res_a)
    jfiles._pause = pause
    try:
        cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
                master_compute=False, max_trial_num=1)  # fmt: skip
    finally:
        jfiles._pause = real
    assert [s[:2] for s in seen] == [(res_a.name, earlier), (res_b.name, True)]
    assert res_b.exists() and not res_a.exists()
    assert "was not made in this run" not in capsys.readouterr().out


@pytest.mark.parametrize("own_result", [False, True], ids=["to_stitch", "own_result"])
@pytest.mark.parametrize("xcorr_mode", ["primaryFirst", "primary"])
def test_a_finished_primary_without_its_tiles_keeps_its_secondaries(
    tmp_path, frames, pauses, capsys, xcorr_mode, own_result
):
    """(parity row ST3) the primary's result and stitch information are there, its processed
    tiles gone: the secondary is stitched (or, its own result there, done), as MATLAB does;
    no message"""
    data = tmp_path / "data"
    gt = random_volume(GRID_GT)
    write_tiles(data, gt, cam="A")
    csv = write_tiles(data, gt, cam="B")
    write_tiles(data, gt, cam="B", tile_dir="DSR", image_list="ImageList_DSR.csv")
    sp = data / "matlab_stitch"
    (sp / "stitchInfo").mkdir(parents=True)
    (sp / "stitchInfo" / f"{NAME}.mat").touch()
    (sp / f"{NAME}.zarr").mkdir()
    if own_result:
        (sp / f"{name_of(0, 'B')}.zarr").mkdir()
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), processed_dir_str="DSR",
           zarr_file=False, max_trial_num=2, xcorr_mode=xcorr_mode)  # fmt: skip
    want = [] if own_result else [name_of(0, "B")]
    assert [Path(c["result_path"]).stem for c in frames.calls] == want
    assert "was not made in this run" not in capsys.readouterr().out


def test_a_secondary_with_its_result_is_done_whatever_its_primary(tmp_path, frames, pauses,
                                                                  capsys):  # fmt: skip
    """(parity row ST3) only the primary's result removed, its processed tiles gone (given
    up): the secondary, whose result is there, is done, with no message"""
    data = tmp_path / "data"
    gt = random_volume(GRID_GT)
    write_tiles(data, gt, cam="A")
    csv = write_tiles(data, gt, cam="B")
    write_tiles(data, gt, cam="B", tile_dir="DSR", image_list="ImageList_DSR.csv")
    sp = data / "matlab_stitch"
    (sp / "stitchInfo").mkdir(parents=True)
    (sp / "stitchInfo" / f"{NAME}.mat").touch()
    (sp / f"{name_of(0, 'B')}.zarr").mkdir()
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), processed_dir_str="DSR",
           zarr_file=False, max_trial_num=2)  # fmt: skip
    assert frames.calls == []
    assert "was not made in this run" not in capsys.readouterr().out
    assert sum(pauses) == 5, "The secondary was not done in the first round."


@pytest.mark.parametrize("res_there", [True, False], ids=["result_there", "no_result"])
def test_streaming_ends_while_a_secondary_waits_for_its_primary(tmp_path, frames, monkeypatch,
                                                                res_there):  # fmt: skip
    """(parity row ST3, streaming) the primary's tiles never come, the secondary's are there,
    the primary's stitch information from an earlier stitching: the run ends after the
    streaming's rounds without new tiles (a secondary waiting is not a new tile); with the
    primary's result there the secondary is stitched"""
    data = tmp_path / "data"
    gt = random_volume(GRID_GT)
    write_tiles(data, gt, cam="A")
    csv = write_tiles(data, gt, cam="B")
    for f in data.glob("*CamA_ch0*.tif"):
        f.unlink()
    sp = data / "matlab_stitch"
    (sp / "stitchInfo").mkdir(parents=True)
    (sp / "stitchInfo" / f"{NAME}.mat").touch()
    if res_there:
        (sp / f"{NAME}.zarr").mkdir()
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    rounds = [0]

    def count(groups, t):
        rounds[0] += 1
        if rounds[0] > 3000:
            raise RuntimeError("more than 3000 rounds")

    monkeypatch.setattr(SD, "_wait", count)
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), streaming=True)
    assert rounds[0] < 1000
    want = [name_of(0, "B")] if res_there else []
    assert [Path(c["result_path"]).stem for c in frames.calls] == want


def _guarded_pause(hook, limit):
    """the fake pause, then hook; fails after limit pauses (a run that would wait for ever)"""
    fake = jfiles._pause
    n = [0]

    def pause(t):
        fake(t)
        hook()
        n[0] += 1
        if n[0] > limit:
            raise AssertionError(f"more than {limit} pauses")

    return pause


@POSIX
@pytest.mark.parametrize("end", ["result_later", "fails"])
@pytest.mark.parametrize("tiles", ["dsr", "streaming"])
def test_cluster_mode_a_first_stitch_with_late_secondary_tiles(
    tmp_path, fake_slurm, pauses, frames, monkeypatch, tiles, end
):
    """(parity row ST3: unchanged) a first stitch whose secondary's tiles (processed tiles the
    pipeline still makes, or raw tiles while streaming) come after the primary's job has
    written its stitch information: the secondary starts with that file, also when the
    primary's job then ends without its result, as MATLAB does"""
    data, stage = tmp_path / "data", tmp_path / "stage"
    gt = random_volume(GRID_GT)
    kw = {}
    csv = _two_channels(data)
    if tiles == "dsr":
        write_tiles(data, gt, cam="A", tile_dir="DSR", image_list="ImageList_DSR.csv")
        write_tiles(stage, gt, cam="B", tile_dir="DSR", image_list="ImageList_DSR.csv")
        (data / "DSR" / SD.DESKEW_MARKER).touch()
        src, dst = stage / "DSR", data / "DSR"
        kw["processed_dir_str"] = "DSR"
        move_at, res_at = 7, 40
    else:
        stage.mkdir()
        for f in list(data.glob("*CamB_ch0*.tif")):
            shutil.move(str(f), str(stage / f.name))
        src, dst = stage, data
        kw["streaming"] = True
        move_at, res_at = 2, 12
    sp = data / "matlab_stitch"
    info = sp / "stitchInfo" / f"{NAME}.mat"
    res_a, res_b = sp / f"{NAME}.zarr", sp / f"{name_of(0, 'B')}.zarr"
    states = ["R"] * 60 + ["done"] if end == "result_later" else ["R"] * 6 + ["done"]
    fake_slurm.set_job_states("1000_1", states, [info])
    fake_slurm.set_job_states("1001_2", ["R", "done"], [res_b])
    seen = _spy_submissions(monkeypatch, info, res_a)
    was = []

    def move():
        was.append(info.exists())
        for p in src.glob("*.tif"):
            shutil.move(str(p), str(dst / p.name))

    def finish():
        if end == "result_later":
            os.makedirs(res_a)

    real = jfiles._pause
    jfiles._pause = _guarded_pause(at_call([0], [move_at, res_at], [move, finish]), 400)
    try:
        cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
                master_compute=False, max_trial_num=1, **kw)  # fmt: skip
    finally:
        jfiles._pause = real
    assert was == [True]
    assert seen == [(res_a.name, False, False), (res_b.name, True, False)]


@POSIX
def test_the_master_takes_over_a_primary_job_that_stays_pending(tmp_path, fake_slurm, pauses,
                                                                frames):  # fmt: skip
    """(parity row ST3, 'primary') the primary's stitch information is there from an earlier
    stitching, its job stays pending: the waiting secondary is not the master's last volume,
    so the master stitches the primary (its job cancelled), then the secondary"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    sp = data / "matlab_stitch"
    info = sp / "stitchInfo" / f"{NAME}.mat"
    info.parent.mkdir(parents=True)
    info.write_bytes(b"earlier")
    old = time.time() - 3600
    os.utime(info, (old, old))
    fake_slurm.set_job_states("1000_1", ["PD"])

    def act(kw):
        os.makedirs(kw["result_path"])
        if kw["is_primary_ch"]:
            tmp = f"{info}.new"
            Path(tmp).write_bytes(b"new")
            os.replace(tmp, info)

    frames.action = act
    real = jfiles._pause
    jfiles._pause = _guarded_pause(lambda: None, 600)
    try:
        cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
                xcorr_mode="primary", master_compute=True)  # fmt: skip
    finally:
        jfiles._pause = real
    assert [Path(c["result_path"]).stem for c in frames.calls] == [NAME, name_of(0, "B")]


def _rounds_guard(monkeypatch, limit):
    """the rounds' waits, counted, without waiting; fails after limit rounds"""
    rounds = [0]

    def count(groups, t):
        rounds[0] += 1
        if rounds[0] > limit:
            raise AssertionError(f"more than {limit} rounds")

    monkeypatch.setattr(SD, "_wait", count)
    return rounds


def test_streaming_a_first_stitch_ends_without_the_primary_s_tiles(tmp_path, frames, monkeypatch,
                                                                    capsys):  # fmt: skip
    """(streaming) a first stitch whose primary's tiles never come, the secondary's there: a
    secondary waiting for the stitch information file is not a new tile after its first round,
    so the run ends after the streaming's rounds without new tiles (MATLAB, and the port
    before, waited for ever), and says which results were not made"""
    data = tmp_path / "data"
    gt = random_volume(GRID_GT)
    write_tiles(data, gt, cam="A")
    csv = write_tiles(data, gt, cam="B")
    for f in data.glob("*CamA_ch0*.tif"):
        f.unlink()
    rounds = _rounds_guard(monkeypatch, 3000)
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), streaming=True)
    assert rounds[0] < 1000 and frames.calls == []
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "streaming ends" in ln]
    assert lines == [f"No new tiles, streaming ends: 2 results not made: {NAME}, {name_of(0, 'B')}"]


@pytest.mark.filterwarnings("ignore:Some files in the image list file do not exist")
@pytest.mark.parametrize("again", [False, True], ids=["first", "again"])
@pytest.mark.parametrize("xcorr_mode", ["primaryFirst", "primary"])
def test_streaming_a_stitch_whose_secondary_s_tiles_come_first(tmp_path, monkeypatch, xcorr_mode,
                                                               again):  # fmt: skip
    """(streaming) a first stitch, or one again (results removed, stitch information kept): the
    secondary's tiles come in round 200, the primary's in round 320 (within the limit of rounds
    without new tiles): the secondary waits for the file or for its primary, its tiles count
    as new in the round they come, so both channels are stitched, as by a plain stitch"""
    data, away, plain = tmp_path / "data", tmp_path / "away", tmp_path / "plain"
    kw = {**ST3_KW, "xcorr_mode": xcorr_mode}
    csv = _two_channels(data)
    if again:
        stitch(data, csv, **kw)
        for p in (data / "matlab_stitch").glob("*.zarr"):
            shutil.rmtree(p)
    away.mkdir()
    # (a tile outside the list, so that the folder has one from the start)
    shutil.copy(next(data.glob("*.tif")), data / "dummy.tif")
    for p in list(data.glob("*Cam*.tif")):
        p.rename(away / p.name)
    rounds = [0]

    def wait(groups, t):
        rounds[0] += 1
        for when, cam in ((200, "_CamB_"), (320, "_CamA_")):
            if when == rounds[0]:
                for p in list(away.glob(f"*{cam}*")):
                    p.rename(data / p.name)
        if rounds[0] > 1200:
            raise AssertionError("more than 1200 rounds")

    monkeypatch.setattr(SD, "_wait", wait)
    stitch(data, csv, streaming=True, **kw)
    assert rounds[0] >= 320
    stitch(plain, _two_channels(plain), **kw)
    for c in "AB":
        np.testing.assert_array_equal(result(data, name_of(0, c)), result(plain, name_of(0, c)))


def _streamed_stitch(data, csv, monkeypatch, **kw):
    """a streaming run on a virtual clock (moved by the pauses): the times (s) of its stitches"""
    real, now, at = time.time, [0.0], []
    monkeypatch.setattr(SD, "RAW_TILE_MINUTES", 1)
    monkeypatch.setattr(time, "time", lambda: real() + now[0])
    task = SD._Loop._task

    def wait(_groups, t):
        now[0] += t
        assert now[0] < 7200, "The run did not end in 2 hours."

    def stitched(self, func_str):
        at.append(now[0])
        return task(self, func_str)

    monkeypatch.setattr(SD, "_wait", wait)
    monkeypatch.setattr(SD._Loop, "_task", stitched)
    stitch(data, csv, streaming=True, **kw)
    return at


def _tiles_ago(folder, seconds):
    t = time.time() - seconds
    for p in Path(folder).glob("*.tif"):
        os.utime(p, (t, t))


@pytest.mark.parametrize("online", [False, True])
def test_streaming_waits_until_raw_tiles_are_a_minute_old(tmp_path, monkeypatch, online):
    """(parity row PL2) one tile was written 10 s ago, and the second time point's tiles never
    come: the first is stitched once that tile is a minute old, although the limit of rounds
    without new tiles (5 with online stitching) is over before"""
    data = tmp_path / "data"
    gt = random_volume(GRID_GT)
    csv = write_tiles(data, gt)
    for it in range(1, 9):
        csv = write_tiles(data, gt, iter=it)
    for p in data.glob("*Iter_000[1-8]*.tif"):
        p.unlink()
    _tiles_ago(data, 600)
    last = sorted(data.glob("*.tif"))[-1]
    os.utime(last, (time.time() - 10,) * 2)
    at = _streamed_stitch(data, csv, monkeypatch, online_stitch=online)
    assert len(at) == 1 and 50 <= at[0] <= 60
    res = list((data / "matlab_stitch").glob("*.zarr"))
    assert len(res) == 1
    plain = tmp_path / "plain"
    stitch(plain, write_tiles(plain, gt))
    np.testing.assert_array_equal(read_zarr(str(res[0])), result(plain))


def test_streaming_a_raw_tile_that_stat_shows_old_waits(tmp_path, monkeypatch, stat_shows, opened):
    """(parity row PL2) and each tile is opened once when all are old"""
    csv = write_tiles(tmp_path, random_volume(GRID_GT))
    _tiles_ago(tmp_path, 600)
    tiles = sorted(p.name for p in tmp_path.glob("*.tif"))
    fresh = tmp_path / tiles[-1]
    os.utime(fresh)
    stat_shows(fresh, time.time() - 600)
    at = _streamed_stitch(tmp_path, csv, monkeypatch)
    assert len(at) == 1 and 55 <= at[0] <= 65
    assert [opened.count(t) for t in tiles[:-1]] == [1] * (len(tiles) - 1)


def test_streaming_takes_processed_tiles_at_once(tmp_path, monkeypatch, opened):
    """they are published by a rename: existence is enough"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    write_tiles(tmp_path, gt, tile_dir="DSR")
    assert _streamed_stitch(tmp_path, csv, monkeypatch, processed_dir_str="DSR") == [0.0]
    assert not [x for x in opened if x.endswith(".tif")]


@pytest.mark.parametrize("prim", ["given_up", "result_there"])
def test_a_secondary_with_its_result_but_no_stitch_info_is_done(tmp_path, frames, monkeypatch,
                                                               prim):  # fmt: skip
    """a secondary whose result is there and whose primary's stitch information file is not
    (its primary given up, or done): it is done, not waiting for the file (MATLAB, and the port
    before, waited for ever)"""
    data = tmp_path / "data"
    gt = random_volume(GRID_GT)
    write_tiles(data, gt, cam="A")
    csv = write_tiles(data, gt, cam="B")
    write_tiles(data, gt, cam="B", tile_dir="DSR", image_list="ImageList_DSR.csv")
    sp = data / "matlab_stitch"
    (sp / f"{name_of(0, 'B')}.zarr").mkdir(parents=True)
    kw = {"processed_dir_str": "DSR", "zarr_file": False}
    if prim == "result_there":
        (sp / f"{NAME}.zarr").mkdir()
        kw = {}
    rounds = _rounds_guard(monkeypatch, 200)
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), max_trial_num=2, **kw)
    assert rounds[0] <= 1 and frames.calls == []


@POSIX
@pytest.mark.parametrize(
    "how", ["stat_fails_at_the_primary", "stat_fails_at_the_secondary", "new_inode_same_mtime"]
)
def test_an_unchanged_stitch_info_counts_as_the_earlier_one(tmp_path, fake_slurm, pauses, frames,
                                                           monkeypatch, how):  # fmt: skip
    """(parity row ST3) the earlier stitch information file, unchanged, when a read of it fails
    (at the primary's first visit: then not recorded; at the secondary's look: taken for the
    earlier one) or when it gets another inode number with the same
    modification time (as some file systems do when their cache drops it): the secondary
    waits for the primary's result, not blending with the earlier file"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    sp = data / "matlab_stitch"
    info = sp / "stitchInfo" / f"{NAME}.mat"
    info.parent.mkdir(parents=True)
    info.write_bytes(b"earlier")
    res_a, res_b = sp / f"{NAME}.zarr", sp / f"{name_of(0, 'B')}.zarr"
    fake_slurm.set_job_states("1000_1", ["R"] * 40 + ["done"])
    fake_slurm.set_job_states("1001_2", ["R", "done"], [res_b])
    seen = _spy_submissions(monkeypatch, info, res_a)
    hooks = [lambda: os.makedirs(res_a)]
    at = [14]
    if how.startswith("stat_fails"):
        real_id, n = SD._file_identity, [0]
        fail = 1 if how == "stat_fails_at_the_primary" else 2

        def ident(path):
            n[0] += 1
            return None if n[0] == fail else real_id(path)

        monkeypatch.setattr(SD, "_file_identity", ident)
    else:

        def new_inode():
            st = info.stat()
            shutil.copy(info, f"{info}.copy")
            os.replace(f"{info}.copy", info)
            os.utime(info, ns=(st.st_atime_ns, st.st_mtime_ns))

        hooks.insert(0, new_inode)
        at.insert(0, 3)
    real = jfiles._pause
    jfiles._pause = _guarded_pause(at_call([0], at, hooks), 400)
    try:
        cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
                master_compute=False, max_trial_num=1)  # fmt: skip
    finally:
        jfiles._pause = real
    assert seen == [(res_a.name, True, False), (res_b.name, True, True)]


@POSIX
@pytest.mark.parametrize("xcorr_mode", ["primaryFirst", "primary"])
@pytest.mark.parametrize("tries", [2, np.inf])
def test_a_secondary_of_a_refused_primary_is_given_up(tmp_path, fake_slurm, monkeypatch, capsys,
                                                      frames, tries, xcorr_mode):  # fmt: skip
    """(parity rows ST3 and J4) Slurm refuses the primary's job for good: its secondary is given
    up, with any limit of tries"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    asked = refuse_task(monkeypatch, 1)
    _rounds_guard(monkeypatch, 50)
    cluster(data, csv, tmp_path / "logs", channel_patterns=("CamA_ch0", "CamB_ch0"),
            xcorr_mode=xcorr_mode, master_compute=False, max_trial_num=tries)  # fmt: skip
    assert asked == [1] and fake_slurm.call_count("sbatch") == 0
    out = capsys.readouterr().out
    assert out.count(f"The primary channel's result {NAME} was not made in this run") == 1


@pytest.mark.parametrize("xcorr_mode", ["primaryFirst", "primary"])
def test_a_resumed_run_does_not_wait_for_a_finished_primary(tmp_path, frames, pauses,
                                                            xcorr_mode):  # fmt: skip
    """the primary's result and stitch information are there (a resumed run): the secondary is
    stitched in the first round, without a wait, as before"""
    data = tmp_path / "data"
    csv = _two_channels(data)
    sp = data / "matlab_stitch"
    (sp / "stitchInfo").mkdir(parents=True)
    (sp / "stitchInfo" / f"{NAME}.mat").touch()
    (sp / f"{NAME}.zarr").mkdir()
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), xcorr_mode=xcorr_mode)
    assert [Path(c["result_path"]).stem for c in frames.calls] == [name_of(0, "B")]
    assert pauses == []


def test_a_secondary_of_another_time_point_does_not_wait_for_this_one(tmp_path, frames, pauses,
                                                                      monkeypatch):  # fmt: skip
    """('primary') a secondary waits only for its own time point's primary: time point 1's
    secondary is stitched while time point 0's primary is another process's"""
    data = tmp_path / "data"
    gt = random_volume(GRID_GT)
    for it in range(2):
        for cam in "AB":
            csv = write_tiles(data, gt, iter=it, cam=cam)
    sp = data / "matlab_stitch"
    (sp / "stitchInfo").mkdir(parents=True)
    for it in range(2):
        (sp / "stitchInfo" / f"{name_of(it)}.mat").touch()
    (sp / f"{name_of(1)}.zarr").mkdir()
    (sp / f"{NAME}.tmp").touch()
    frames.action = lambda kw: os.makedirs(kw["result_path"])

    def other_process(groups, t):
        (sp / f"{NAME}.tmp").unlink()
        os.makedirs(sp / f"{NAME}.zarr")

    monkeypatch.setattr(SD, "_wait", other_process)
    stitch(data, csv, channel_patterns=("CamA_ch0", "CamB_ch0"), xcorr_mode="primary",
           unit_wait_time=60)  # fmt: skip
    assert [Path(c["result_path"]).stem for c in frames.calls] == [
        name_of(1, "B"),
        name_of(0, "B"),
    ]


@pytest.mark.parametrize("xcorr_mode", ["primaryFirst", "primary"])
def test_online_stitch_without_streaming_finds_the_primary_s_stitch_info(
    tmp_path, monkeypatch, xcorr_mode
):
    """(parity row ST4) online stitching without streaming, a first stitch: the primary's frame
    names its stitch information file by its result, with the tile count; the secondaries look
    for that name, so the run ends, and each channel equals a plain stitch (MATLAB looks for the
    name without the tile count and waits for ever)"""
    data, plain = tmp_path / "data", tmp_path / "plain"
    kw = {**ST3_KW, "xcorr_mode": xcorr_mode}
    csv = _two_channels(data)
    rounds = _rounds_guard(monkeypatch, 50)
    stitch(data, csv, online_stitch=True, **kw)
    assert rounds[0] <= 1
    infos = sorted(p.name for p in (data / "matlab_stitch" / "stitchInfo").glob("Scan*Abs*.mat"))
    assert infos[0] == f"{NAME}_004ntile.mat", infos
    stitch(plain, _two_channels(plain), **kw)
    for c in "AB":
        np.testing.assert_array_equal(
            result(data, name_of(0, c) + "_004ntile"), result(plain, name_of(0, c))
        )


def _grid(folder: Path, na: int, nb: int, it: int = 0) -> str:
    """the first na tiles of CamA and nb of CamB of the 2 x 2 grid, at time point it"""
    folder.mkdir(parents=True, exist_ok=True)
    gt_a, gt_b = random_volume(GRID_GT, 1), random_volume(GRID_GT, 2)
    tidx = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]]
    write_tiles(folder, gt_a, GRID_STARTS[:na], tidx=tidx[:na], cam="A", iter=it)
    return write_tiles(folder, gt_b, GRID_STARTS[:nb], tidx=tidx[:nb], cam="B", iter=it)


def test_online_stitch_skips_a_volume_with_fewer_tiles_than_the_primary(tmp_path, monkeypatch,
                                                                        capsys):  # fmt: skip
    """(parity row ST4, 'primaryFirst', online stitching without streaming) CamB a tile short
    at time point 0, time point 1 complete: the volume with fewer tiles than the primary is
    skipped with MATLAB's message and the others are made, as by a plain stitch (without the
    check it reached the frame with the primary's information and failed the run)"""
    made = {}
    for online in (False, True):
        data = tmp_path / ("online" if online else "plain")
        _grid(data, 4, 3)
        csv = _grid(data, 4, 4, it=1)
        _rounds_guard(monkeypatch, 50)
        stitch(data, csv, online_stitch=online, **{**ST3_KW, "xcorr_mode": "primaryFirst"})
        out = capsys.readouterr().out
        assert "The number of tiles is different from the number of tiles in the primary" in out
        made[online] = sorted(
            re.sub(r"_\d{3}ntile", "", p.name) for p in (data / "matlab_stitch").glob("*.zarr")
        )
    assert len(made[False]) == 3 and made[True] == made[False]


def test_online_stitch_names_each_stack_s_stitch_info_by_its_tile_count(tmp_path, monkeypatch):
    """(parity row ST4, 'primary', online stitching without streaming) two stacks, stack 1 with
    3 tiles: each stack's secondary finds its primary's file by that stack's tile count, the
    run ends and each volume equals a plain stitch"""
    kw = {**ST3_KW, "xcorr_mode": "primary"}
    trees = {}
    for online in (False, True):
        data = tmp_path / ("online" if online else "plain")
        _two_channels(data)
        rows = []
        for cam in "AB":
            for f in sorted(data.glob(f"*_Cam{cam}_*_stack0000_*.tif"))[:3]:
                name = f.name.replace("_stack0000_", "_stack0001_")
                shutil.copy(f, data / name)
                rows.append(name)
        lines = (data / "ImageList.csv").read_text().splitlines()
        by_name = {ln.split(",", 1)[0]: ln for ln in lines[1:]}
        extra = [n + "," + by_name[n.replace("_stack0001_", "_stack0000_")].split(",", 1)[1]
                 for n in rows]  # fmt: skip
        (data / "ImageList.csv").write_text("\n".join(lines + extra) + "\n")
        _rounds_guard(monkeypatch, 50)
        stitch(data, str(data / "ImageList.csv"), online_stitch=online, **kw)
        trees[online] = data
    for c in "AB":
        for st, n in (("stack0000", 4), ("stack0001", 3)):
            name = name_of(0, c).replace("stack0000", st)
            np.testing.assert_array_equal(
                result(trees[True], f"{name}_{n:03d}ntile"), result(trees[False], name)
            )


def test_online_stitch_names_by_tile_count_and_removes_fewer(tmp_path, frames):
    """(online_stitch) the result is named by its tile count; a result of fewer tiles goes"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    rt = tmp_path / "matlab_stitch"
    (rt / "MIPs").mkdir(parents=True)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, online_stitch=True, streaming=True)
    assert Path(frames.calls[0]["result_path"]).name == f"{NAME}_000z_004ntile.zarr"


def test_online_stitch_without_streaming_removes_results_of_fewer_tiles(tmp_path, frames):
    """(StitchingTest/onlineStitchWithoutStreamingRemovesResultsOfFewerTiles) without streaming
    the names have no z layer (MATLAB's pattern assumed it, so such results stayed, until
    60740c5)"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    rt = tmp_path / "matlab_stitch"
    old = rt / f"{NAME}_003ntile.zarr"
    old.mkdir(parents=True)
    (rt / "MIPs").mkdir()
    old_mip = rt / "MIPs" / f"{NAME}_003ntile_MIP_z.tif"
    old_mip.touch()
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, online_stitch=True)
    assert Path(frames.calls[0]["result_path"]).name == f"{NAME}_004ntile.zarr"
    assert not old.exists() and not old_mip.exists(), "The result of 3 tiles was not removed."


def test_online_stitch_removes_results_of_fewer_tiles(tmp_path, frames):
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    rt = tmp_path / "matlab_stitch"
    old = rt / f"{NAME}_000z_003ntile.zarr"
    old.mkdir(parents=True)
    (rt / "MIPs").mkdir()
    (rt / "MIPs" / f"{NAME}_000z_003ntile_MIP_z.tif").touch()
    keep = rt / f"{NAME}_000z_005ntile.zarr"
    keep.mkdir()
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, online_stitch=True, streaming=True)
    assert not old.exists() and not (rt / "MIPs" / f"{NAME}_000z_003ntile_MIP_z.tif").exists()
    assert keep.exists()


@pytest.mark.parametrize("mip_axis, removed", [((1, 1, 1), True), ((1, 0, 0), False)])
def test_online_stitch_removes_the_y_and_x_mips_of_fewer_tiles(tmp_path, frames, mip_axis,
                                                                removed):  # fmt: skip
    # (with mip_axis asking for y or x, the y and x MIPs and the MIP slabs of the removed result go
    # with it; without, they stay, as MATLAB leaves those of its large-data MIPs; the z MIP goes
    # either way, and those of the kept result stay)
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    rt = tmp_path / "matlab_stitch"
    mips = rt / "MIPs"
    old = rt / f"{NAME}_000z_003ntile.zarr"
    old.mkdir(parents=True)
    mips.mkdir()
    keep = rt / f"{NAME}_000z_005ntile.zarr"
    keep.mkdir()
    gone, kept = [], []
    for stem, out in ((f"{NAME}_000z_003ntile", gone), (f"{NAME}_000z_005ntile", kept)):
        for lab in ("z", "y", "x"):
            (mips / f"{stem}_MIP_{lab}.tif").touch()
            (mips / f"{stem}_{lab}.zarr").mkdir()
            out += [mips / f"{stem}_MIP_{lab}.tif", mips / f"{stem}_{lab}.zarr"]
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, online_stitch=True, streaming=True, mip_axis=mip_axis)
    assert not old.exists() and keep.exists()
    assert not (mips / f"{NAME}_000z_003ntile_MIP_z.tif").exists()
    left = [p.name for p in gone if p.exists()]
    assert left == ([] if removed else [p.name for p in gone if not p.name.endswith("_MIP_z.tif")])
    assert all(p.exists() for p in kept)


def test_streaming_waits_for_tiles_and_gives_up(tmp_path, frames, pauses):
    """(streaming) missing tiles are waited for in 5 s rounds; with online stitching the
    wrapper gives up after 5 rounds without a new tile"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    os.remove(f"{tmp_path}/{stitch_tile_name([1, 1, 0])}.tif")
    stitch(tmp_path, csv, streaming=True, online_stitch=True)
    assert frames.calls == []
    # each round counts twice (a missing tile, then the round), the counter passes 5 after 3
    assert pauses == [5, 5, 5]


def test_parameters_files_hold_matlabs_values(tmp_path, frames):
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, batch_size=(16, 32, 64), out_bbox=(1, 2, 3, 30, None, None))
    rt = tmp_path / "matlab_stitch"
    pr = json.loads((rt / "parameters.json").read_text())
    # (jsonencode writes Inf as null)
    assert pr["batchSize"] == [32, 64, 16] and pr["outBbox"] == [3, 4, 2, None, None, 30]
    assert pr["dataOrder"] == "y,x,z" and pr["xcorrDownsample"] == [2, 2, 1]
    assert pr["dataPaths"] == slash_path(dp(tmp_path)) and pr["uuid"] == ""
    mat = read_mat(str(rt / "parameters.mat"))["pr"]
    assert list(np.ravel(mat["batchSize"])) == [32, 64, 16]
    assert (rt / "stitchInfo").is_dir() and (rt / "tmp").is_dir()


@POSIX
def test_more_than_10_tiles_go_to_the_frame_in_a_file(tmp_path, fake_slurm, pauses, submitted):
    """(cluster mode) a volume of more than 10 tiles gets its tiles, coordinates, tile indices
    and flips in stitchInfo/<name>_tile_info.mat"""
    d = tmp_path / "data"
    d.mkdir()
    tiles = [{"im": np.ones((2, 8, 8), np.uint16) * (k + 1), "idx": [k, 0, 0],
              "xyz": [k * 6 * PX, 0.0, 0.0]} for k in range(12)]  # fmt: skip
    _, csv = write_stitch_tiles(str(d), tiles)
    res = f"{d}/matlab_stitch/{NAME}.zarr"
    fake_slurm.set_job_states("1000_1", ["R", "done"], [res])
    cluster(d, csv, tmp_path / "logs", master_compute=False, max_trial_num=1)
    kw = submitted[0]["kwargs"]
    fn = f"{d}//matlab_stitch/stitchInfo/{NAME}_tile_info.mat"
    assert kw["tile_info_fullpath"] == fn and kw["tile_fullpaths"] == []
    assert kw["coordinates"] is None
    a = read_mat(fn)
    paths = [str(p) for p in np.asarray(a["tile_fullpaths"], dtype=object).ravel()]
    assert len(paths) == 12 and paths[0].endswith(".tif")
    assert np.asarray(a["xyz"]).shape == (12, 3) and np.asarray(a["tileIdx"]).shape == (12, 4)
    assert np.size(a["flippedTile"]) == 0
    assert not list(Path(f"{d}/matlab_stitch/stitchInfo").glob("*_tile_info_*.mat"))


@POSIX
def test_the_primary_first_primary_is_stitched_by_the_master(tmp_path, fake_slurm, pauses,
                                                             frames, submitted):  # fmt: skip
    """(cluster mode, master_compute, registration) the registered primary of 'primaryFirst'
    is stitched here first, then the others are submitted but the last, which the master
    takes"""
    data, csv, res = two_volumes(tmp_path, 3)

    def act(kw):
        os.makedirs(kw["result_path"])
        os.makedirs(f"{data}/matlab_stitch/stitchInfo", exist_ok=True)
        Path(f"{data}/matlab_stitch/stitchInfo/{NAME}.mat").touch()

    frames.action = act
    fake_slurm.set_job_states("1000_2", ["R", "done"], res[1:2])
    cluster(data, csv, tmp_path / "logs", master_compute=True, xcorr_shift=True)
    assert [Path(c["result_path"]).stem for c in frames.calls] == [NAME, name_of(2)]
    assert fake_slurm.call_count("sbatch") == 1
    # (master_compute True is the frame's default: the function string doesn't name it)
    assert "master_compute" not in submitted[0]["kwargs"]
    assert "--array=2 " in fake_slurm.calls("sbatch")[0] + " "


@POSIX
@pytest.mark.parametrize("job", ["none", "running"])
def test_cluster_mode_a_refused_primary_leaves_no_marker(tmp_path, fake_slurm, pauses, frames,
                                                         monkeypatch, job):  # fmt: skip
    """(parity row ST7, cluster mode) the master's own stitch of the registered primary ends
    with an error: its marker is removed, but not while a job of the volume is there"""
    data, csv, _ = two_volumes(tmp_path, 3)
    marker = f"{data}/matlab_stitch/{NAME}.tmp"
    refuse = _refuse(marker)
    if job == "running":
        rounds = SD._Loop._rounds

        def with_job(self):
            try:
                rounds(self)
            finally:
                self.active[0, 0, 0, 0, 0] = True

        monkeypatch.setattr(SD._Loop, "_rounds", with_job)
    frames.action = refuse
    with pytest.raises(V.StitchVolumeError, match="refused"):
        cluster(data, csv, tmp_path / "logs", master_compute=True, xcorr_shift=True)
    assert os.path.exists(marker) == (job == "running")


@POSIX
def test_multi_loc_volumes_get_their_own_jobs(tmp_path, fake_slurm, pauses, frames):
    """(StitchingTest/multiLocVolumesGetTheirOwnJobs) with multi_loc the tile loops have their
    own index: a volume's job array index is its number (until 60740c5 MATLAB's loops reused
    the volume's number f, so every volume's job got the tile count)"""
    gt = random_volume(GRID_GT)
    folders = []
    for k in range(2):
        d = tmp_path / f"loc{k}"
        d.mkdir()
        tiles = cut_tiles(gt, GRID_STARTS, GRID_TILE)[2 * k : 2 * k + 2]
        _, csv = write_stitch_tiles(str(d), tiles, iter=0)
        for it in (1, 2):
            write_stitch_tiles(str(d), tiles, iter=it)
        folders.append((str(d), csv))
    res = [f"{folders[0][0]}/matlab_stitch/{name_of(it)}.zarr" for it in range(3)]
    for k, (j, r) in enumerate(zip((1000, 1001, 1002), res, strict=True)):
        fake_slurm.set_job_states(f"{j}_{k + 1}", ["R", "done"], [r])
    SD.stitch_dataset(
        [dp(f[0]) for f in folders], [f[1] for f in folders], multi_loc=True, dsr=True,
        resample_type="isotropic", xy_pixel_size=PX, xcorr_shift=False,
        channel_patterns=("CamA_ch0",), primary_ch="CamA_ch0", parse_cluster=True,
        master_compute=False, xcorr_mode="all", job_log_dir=str(tmp_path / "logs"),
    )  # fmt: skip
    arrays = [re.search(r"--array=(\d+)", c).group(1) for c in fake_slurm.calls("sbatch")]
    assert arrays == ["1", "2", "3"]
    assert all(os.path.exists(r) for r in res), "The volumes' jobs did not have their own tasks."


def test_stitching_function_gets_the_job_log_folder(tmp_path, frames):
    """(StitchingTest/stitchingFunctionGetsTheJobLogFolder) the frame gets the wrapper's job
    log folder, unless it is the frame's default (not passed until 60740c5)"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    log_dir = f"{tmp_path}/logs/"
    stitch(tmp_path, csv, job_log_dir=log_dir)
    assert frames.calls[0]["job_log_dir"] == slash_path(log_dir)
    shutil.rmtree(tmp_path / "matlab_stitch")
    stitch(tmp_path, csv)
    # (the default: not in the function string, so the frame takes its own, the same)
    assert "job_log_dir" not in frames.calls[1]


def test_out_bbox_of_three_rows_is_its_six_values(tmp_path, frames):
    """(StitchingTest/outBboxOfThreeRowsIsItsSixValues) outBbox may be 3 x 2 ([min max] per
    axis): its 1 x 6 form, MATLAB's outBbox(:)' (num2str garbled it until 60740c5)"""
    from petakit5d import matlab

    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    matlab.XR_matlab_stitching_wrapper(
        dp(tmp_path), csv, "DSR", True, "resampleType", "isotropic", "xyPixelSize", PX,
        "axisOrder", "x,y,z", "xcorrShift", False, "channelPatterns", ["CamA_ch0"],
        "primaryCh", "CamA_ch0", "parseCluster", False,
        "outBbox", np.array([[3.0, 90.0], [5.0, 100.0], [2.0, 30.0]]),
    )  # fmt: skip
    # (MATLAB's [3 5 2 90 100 30])
    assert tuple(frames.calls[0]["out_bbox"]) == (1, 2, 4, 30, 90, 100)


def test_process_function_row_has_one_path_per_channel(tmp_path, frames):
    """(StitchingTest/processFunctionRowHasOnePathPerChannel) one function file per channel
    pattern, chosen by channel; one file (in a sequence) is for every channel (a 1 x 1 cell
    worked only for the first channel until 60740c5)"""
    gt = random_volume(GRID_GT)
    for ch in (0, 1):
        csv = write_tiles(tmp_path, gt, ch=ch)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    pats = ("CamA_ch0", "CamA_ch1")
    for k, (funs, want) in enumerate(
        ((("f1.mat", "f2.mat"), [["f1.mat"], ["f2.mat"]]), (("f1.mat",), [["f1.mat"]] * 2))
    ):
        # ('all': no channel waits for a primary's stitch information, which the spy doesn't
        # write)
        stitch(tmp_path, csv, channel_patterns=pats, process_fun_path=funs, xcorr_mode="all",
               result_dir_name=f"matlab_stitch_{k}")  # fmt: skip
        assert [list(c["process_fun_path"]) for c in frames.calls[2 * k :]] == want
        # parameters.mat holds the paths as the column cell MATLAB takes (a row per channel)
        from petakit5d.io import read_mat

        pr = read_mat(f"{tmp_path}/matlab_stitch_{k}/parameters.mat")["pr"]
        cell = np.asarray(pr["processFunPath"], dtype=object)
        assert cell.shape == ((2, 1) if len(funs) == 2 else (1,))
        assert list(cell.ravel()) == list(funs)


@pytest.mark.parametrize("factor, want", [(2, (2, 2, 2)), ((1, 2), (1, 2, 2))])
def test_resample_factor_of_one_or_two_values(tmp_path, frames, factor, want):
    """(StitchingTest/resampleFactorOfOneOrTwoValues) one value is for all axes, two for
    (z, xy): completed to three for the frame (MATLAB's index error until 60740c5)"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, resample_type="given", resample_factor=factor)
    assert tuple(frames.calls[0]["resample_factor"]) == want


def _settings(path: Path, interval: str) -> None:
    head = "X Stage Offset, Interval (um), # of Pixels for Excitation (0) :"
    # '\n' on every system (an oracle input: Windows' text mode would write '\r\n')
    path.write_text(f"Settings\n{head}\t0\t{interval}\t101\nEnd\n", newline="\n")


def test_setting_files_flip_tiles(tmp_path, frames):
    """(parse_setting_file) tiles whose setting files have a negative stage interval are
    flipped (a tile without one, where the others differ, is not, or as flip_zstack says, which is
    not MATLAB's: parity row PL8); the flags reach the frame through num2str's '%d,'"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    names = [stitch_tile_name(t["idx"]) for t in cut_tiles(gt, GRID_STARTS, GRID_TILE)]
    for n, iv in zip(names[:3], ("0.5", "-0.5", "-0.3"), strict=True):
        _settings(tmp_path / f"{n}_Settings.txt", iv)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    with pytest.warns(Warning, match="No setting file found"):
        stitch(tmp_path, csv, parse_setting_file=True)
    # (in the image list's order: z, y, x of the tile indices)
    order = sorted(range(4), key=lambda k: cut_tiles(gt, GRID_STARTS, GRID_TILE)[k]["idx"][::-1])
    want = [[0, 1, 1, 0][k] for k in order]
    assert list(frames.calls[0]["flipped_tile"]) == want
    with pytest.warns(Warning, match=f"{names[3]}.*flip_zstack"):
        stitch(tmp_path, csv, parse_setting_file=True, flip_zstack=True, result_dir_name="b")
    want = [[0, 1, 1, 1][k] for k in order]
    assert list(frames.calls[1]["flipped_tile"]) == want


@pytest.mark.parametrize("ends", [True, False], ids=["written", "never"])
def test_a_volume_waits_while_a_tiles_setting_file_is_written(
    tmp_path, frames, monkeypatch, recwarn, ends
):
    """(streaming, parity row PL8) as with a raw tile that is still being written: the volume waits
    as a whole, the run doesn't end meanwhile, and the tile's direction is its file's, the opposite
    of the others'. A file that stays unreadable is MATLAB's error once it is two minutes old, and
    at once without streaming"""
    from petakit5d.pipeline import MatlabError

    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    real, now, pauses = time.time, [0.0], []
    old = real() - 600
    names = [stitch_tile_name(t["idx"]) for t in cut_tiles(gt, GRID_STARTS, GRID_TILE)]
    for n in names:
        _settings(tmp_path / f"{n}_Settings.txt", "-0.3")
        os.utime(tmp_path / f"{n}.tif", (old, old))
    half = tmp_path / f"{names[1]}_Settings.txt"
    half.write_text("x\n")
    frames.action = lambda kw: os.makedirs(kw["result_path"])

    def pause(t):
        assert frames.calls == [] and now[0] < 200
        pauses.append(t)
        now[0] += t
        if ends and now[0] >= 30:
            _settings(half, "0.3")

    monkeypatch.setattr(jfiles, "_pause", pause)
    monkeypatch.setattr(time, "time", lambda: real() + now[0])
    # (without the waiting tile the run would end after the first round without a new one)
    rounds = SD._Loop._rounds

    def short(self):
        self.stream_max = 0
        rounds(self)

    monkeypatch.setattr(SD._Loop, "_rounds", short)
    with pytest.raises(MatlabError, match="Index exceeds"):
        stitch(tmp_path, csv, parse_setting_file=True)
    assert pauses == []
    if ends:
        stitch(tmp_path, csv, parse_setting_file=True, streaming=True)
        (call,) = frames.calls
        tiles = [os.path.basename(p) for p in call["tile_fullpaths"]]
        flips = dict(zip(tiles, map(bool, call["flipped_tile"]), strict=True))
        assert flips == {f"{n}.tif": n != names[1] for n in names}
        assert not [w for w in recwarn.list if "etting file" in str(w.message)]
    else:
        with pytest.raises(MatlabError, match="Index exceeds"):
            stitch(tmp_path, csv, parse_setting_file=True, streaming=True)
        assert frames.calls == [] and 100 <= now[0] < 130


def _setting_files_written(tmp_path, monkeypatch, ready, first=True):
    """4 tiles of a volume scanned backwards, 10 minutes old, whose setting files can't be read and
    are written again at each pause of a virtual clock until ``ready`` s (the first one can be left
    out), when they can be: their names, the image list and the clock"""
    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    real, now = time.time, [0.0]
    names = [stitch_tile_name(t["idx"]) for t in cut_tiles(gt, GRID_STARTS, GRID_TILE)]
    sets = [tmp_path / f"{n}_Settings.txt" for n in names[0 if first else 1 :]]
    old = real() - 600
    for n in names:
        os.utime(tmp_path / f"{n}.tif", (old, old))

    def write():
        for p in sets:
            if now[0] < ready:
                p.write_text("x\n" * (1 + int(now[0]) % 2))
            else:
                _settings(p, "-0.3")
            os.utime(p, (time.time(),) * 2)

    def pause(t):
        now[0] += t
        write()

    monkeypatch.setattr(jfiles, "_pause", pause)
    monkeypatch.setattr(time, "time", lambda: real() + now[0])
    write()
    return names, csv, now


def test_a_setting_file_that_keeps_changing_is_named_once(tmp_path, frames, monkeypatch, recwarn):
    """(streaming, parity row PL8) after 20 minutes, 10 times those it must stay the same, as the
    images are (PL2); the run goes on waiting, and stitches the volume once they can be read"""
    names, csv, now = _setting_files_written(tmp_path, monkeypatch, 1800)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, parse_setting_file=True, streaming=True)
    (call,) = frames.calls
    assert all(call["flipped_tile"]) and now[0] >= 1800
    held = [w.message for w in recwarn.list
            if getattr(w.message, "identifier", "") == "petakit5d:jobs:fileHeldBack"]  # fmt: skip
    assert len(held) == 1 and all(f"{n}_Settings.txt" in str(held[0]) for n in names)
    assert "until its setting file can be read" in str(held[0])


def test_a_tile_without_a_setting_file_is_not_said_to_be_guessed_before_the_others_are_read(
    tmp_path, frames, monkeypatch, recwarn
):
    """(streaming, parity row PL8) the one warning says what it was taken for in the end"""
    names, csv, _ = _setting_files_written(tmp_path, monkeypatch, 30, first=False)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, parse_setting_file=True, streaming=True)
    (call,) = frames.calls
    assert len(call["flipped_tile"]) == 4 and all(call["flipped_tile"])
    said = [str(w.message) for w in recwarn.list if "etting file" in str(w.message)]
    assert len(said) == 1 and names[0] in said[0], said
    assert ": flipped, as the other tiles" in said[0]


def test_processed_tiles_coming(tmp_path):
    d = tmp_path / "DSR"
    d.mkdir()
    tiles = [str(d / "a.zarr")]
    assert not SD.processed_tiles_coming(tiles)
    m = d / SD.DESKEW_MARKER
    m.touch()
    assert SD.processed_tiles_coming(tiles)
    old = time.time() - 11 * 60
    os.utime(m, (old, old))
    assert not SD.processed_tiles_coming(tiles)


def test_processed_tiles_are_coming_though_stat_shows_an_old_marker(tmp_path, stat_shows):
    m = tmp_path / SD.DESKEW_MARKER
    m.touch()
    stat_shows(m, 1000)
    assert SD.processed_tiles_coming([str(tmp_path / "a.zarr")])


def test_process_functions_follow_the_first_tile_s_channel(tmp_path, frames):
    gt = random_volume(GRID_GT)
    for cam in "AB":
        csv = write_tiles(tmp_path, gt, cam=cam)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    stitch(tmp_path, csv, xcorr_mode="all", channel_patterns=("CamA_ch0", "CamB_ch0"),
           process_fun_path=("", ""))  # fmt: skip
    assert [c["process_fun_path"] for c in frames.calls] == [[""], [""]]


def test_paths_follow_matlab_with_windows_rules(monkeypatch):
    """(Windows rules forced) the wrapper's names are text joined with '/' as MATLAB's on any
    platform: a volume's name is the result's name after the last separator of either kind,
    and the pipeline's marker is looked for in each processed tile's folder"""
    from petakit5d.core import paths

    monkeypatch.setattr(paths, "_IS_PC", True)
    rt = "C:\\data\\run\\" + "/matlab_stitch"
    assert paths.fileparts(f"{rt}/{NAME}.zarr")[1] == NAME
    seen = []
    monkeypatch.setattr(SD, "_batch_exist", lambda p: seen.extend(p) or [False] * len(p))
    tiles = ["C:\\data\\run\\DSR\\a.zarr", "C:\\data\\run\\DSR\\b.zarr",
             "D:/other/DSR/c.zarr"]  # fmt: skip
    assert not SD.processed_tiles_coming(tiles)
    # (a tile's folder from fileparts: with '/' on every system, F10)
    assert seen == ["C:/data/run/DSR/deskew_in_progress.tmp",
                    "D:/other/DSR/deskew_in_progress.tmp"]  # fmt: skip


def test_feather_maps_under_the_windows_rule(tmp_path, monkeypatch):
    """(MATLAB's ispc branch forced) the wrapper's feather distance maps go into imdist/ itself,
    not imdist/<first tile>/, and the stitch information names them there; the stitched volume
    and its MIP are those of the other rule (the Linux references, which Windows skips)"""
    from petakit5d.stitch import distance

    gt = random_volume(GRID_GT)
    first = f"{NAME}_000x_000y_000z_0000t"
    got = []
    for pc in (False, True):
        monkeypatch.setattr(distance, "_is_pc", lambda pc=pc: pc)
        d = tmp_path / ("windows" if pc else "posix")
        d.mkdir()
        stitch(d, write_tiles(d, gt), blend_method="feather", batch_size=(16, 32, 32),
               block_size=(16, 16, 16))  # fmt: skip
        folder = d / "matlab_stitch" / "imdist"
        folder = folder if pc else folder / first
        si = V.read_stitch_info(f"{d}/matlab_stitch/stitchInfo/{NAME}.mat", ["imdistFullpaths"])
        assert [Path(p).parent for p in si["imdistFullpaths"]] == [folder]
        assert sorted(os.listdir(folder)) == [f"{first}_wr_10.zarr", "parameters.mat"]
        got.append((result(d), _read_mip(d)))
    for a, b in zip(*got, strict=True):
        np.testing.assert_array_equal(a, b)


def test_the_matlab_name_layer_takes_matlabs_values(tmp_path, frames):
    from petakit5d import matlab

    gt = random_volume(GRID_GT)
    csv = write_tiles(tmp_path, gt)
    frames.action = lambda kw: os.makedirs(kw["result_path"])
    matlab.XR_matlab_stitching_wrapper(
        dp(tmp_path), csv, "DSR", True, "resultDir", "matlab_stitch", "xyPixelSize", PX,
        "batchSize", [64, 32, 16], "xcorrShift", False, "ChannelPatterns", ["CamA_ch0"],
        "parseCluster", False, "outBbox", [1, 1, 1, 90, np.inf, 30],
    )  # fmt: skip
    kw = frames.calls[0]
    assert tuple(kw["batch_size"]) == (16, 64, 32)
    assert tuple(kw["out_bbox"]) == (0, 0, 0, 30, 90, None)


# ---------------------------------------------------------------------------------------------
# oracle cases: the wrapper in local mode, MATLAB's against the port's
# ---------------------------------------------------------------------------------------------

# the registration results a scene gives are written by each side (MATLAB's save, the port's
# write_xcorr_result) before its runs, as the frame's cases do (a .mat file holds its time)

# StitchingTest.stitch's defaults (exact DSR stitching), with small batches and blocks
_BASE = {
    "DSR": True,
    "resampleType": "isotropic",
    "xyPixelSize": PX,
    "axisOrder": "x,y,z",
    "xcorrShift": False,
    "channelPatterns": ["CamA_ch0"],
    "primaryCh": "CamA_ch0",
    "parseCluster": False,
    "batchSize": [32, 32, 16],
    "blockSize": [16, 16, 16],
}
_TWO_CAMS = {"channelPatterns": ["CamA_ch0", "CamB_ch0"]}
_SHIFT = [[0, 0, 0], [0, 0, 0], [-2, 1, 0], [0, 0, 0]]  # (x, y, z) voxels per tile


@dataclass
class Group:
    """the tiles of one volume, cut from a ground truth at the scene's starts"""

    it: int = 0
    cam: str = "A"
    folder: str = ""
    seed: int = 1
    keep: tuple | None = None  # the tiles kept (indices), else all
    tile_dir: str = ""
    fmt: str = "tif"
    intervals: tuple | None = None  # stage intervals of the tiles' setting files
    msec: tuple | None = None  # the tiles' msec fields (else 0)


@dataclass
class WScene:
    groups: list
    runs: list  # per run: MATLAB name-value pairs (with _BASE), its folders and image lists
    results: list  # result paths relative to the root
    gt: tuple = GRID_GT
    starts: list = field(default_factory=lambda: list(GRID_STARTS))
    tile: tuple = GRID_TILE
    pixel: tuple = (PX, PX, PX)
    stage: list | None = None
    tidx: list | None = None
    # registration results given: (result folder, group index, shifts in voxels (x, y, z))
    shifts: list = field(default_factory=list)


def _run(args=None, data=("",), lists=("ImageList.csv",), path_args=()):
    return {
        "args": {**_BASE, **(args or {})},
        "data": list(data),
        "lists": list(lists),
        "path_args": list(path_args),
    }


def _names(groups):
    return [f"matlab_stitch/{name_of(g.it, g.cam)}.zarr" for g in groups]


_TS = [Group(it, cam, seed=1 + (cam == "B")) for it in (0, 1) for cam in "AB"]
_SKEW_STAGE = [[0, 0, 0], [0, 36 * PX, 0], [10 * 0.3, 0, 0], [10 * 0.3, 36 * PX, 0]]
_NOCAM = "Scan_Iter_0000_0000_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs"

WSCENES: dict[str, WScene] = {
    # a time series of two cameras registered once: every volume on the primary's canvas
    "timeseries.feather.xcorr": WScene(
        _TS,
        [_run({**_TWO_CAMS, "xcorrShift": True, "BlendMethod": "feather"})],
        _names(_TS),
        shifts=[("matlab_stitch", 0, _SHIFT)],
    ),
    # 'primary': each time point's primary channel registered (its result given)
    "primary_mode.mean.xcorr": WScene(
        _TS,
        [_run({**_TWO_CAMS, "xcorrShift": True, "xcorrMode": "primary", "BlendMethod": "mean"})],
        _names(_TS),
        shifts=[
            ("matlab_stitch", 0, _SHIFT),
            ("matlab_stitch", 2, [[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, -1, 0]]),
        ],
    ),
    "all_mode.none": WScene(
        _TS[:2], [_run({**_TWO_CAMS, "xcorrMode": "all", "BlendMethod": "none"})], _names(_TS[:2])
    ),
    # a pinned stitch information file (of a first run) for every volume of a second run
    "pinned_stitch_info.max": WScene(
        [Group(0, "A"), Group(0, "B", seed=2), Group(1, "A", seed=3)],
        [
            _run({"xcorrShift": True, "BlendMethod": "max"}),
            _run(
                {
                    **_TWO_CAMS,
                    "xcorrShift": True,
                    "BlendMethod": "max",
                    "resultDirName": "matlab_stitch_pinned",
                },
                path_args=("stitchInfoFullpath", f"matlab_stitch/stitchInfo/{NAME}.mat"),
            ),
        ],
        [f"matlab_stitch/{NAME}.zarr"]
        + [f"matlab_stitch_pinned/{name_of(i, c)}.zarr" for i, c in ((0, "A"), (0, "B"), (1, "A"))],
        shifts=[("matlab_stitch", 0, _SHIFT)],
    ),
    # processed DSR zarr tiles (MATLAB's layout) of the raw names
    "dsr_zarr.feather": WScene(
        [Group(tile_dir="DSR", fmt="zarr")],
        [_run({"zarrFile": True, "processedDirStr": "DSR", "BlendMethod": "feather"})],
        [f"matlab_stitch/{NAME}.zarr"],
    ),
    "skewed.none": WScene(
        [Group()],
        [
            _run(
                {
                    "DSR": False,
                    "dz": 0.3,
                    "skewAngle": 32.45,
                    "reverse": True,
                    "axisOrder": "-x,y,z",
                    "BlendMethod": "none",
                }
            )
        ],
        [f"matlab_stitch/{NAME}.zarr"],
        gt=(50, 100, 64),
        starts=[(0, 0, 0), (0, 36, 0), (10, 0, 0), (10, 36, 0)],
        tile=(40, 64, 64),
        stage=_SKEW_STAGE,
        tidx=[[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]],
    ),
    # tiles flipped by their setting files (negative stage intervals), in skewed space
    "settings.skewed_flipped.max": WScene(
        [Group(intervals=("0.3", "-0.3", "0.3", "-0.3"))],
        [
            _run(
                {
                    "DSR": False,
                    "dz": 0.3,
                    "skewAngle": 32.45,
                    "reverse": True,
                    "axisOrder": "-x,y,z",
                    "BlendMethod": "max",
                    "parseSettingFile": True,
                }
            )
        ],
        [f"matlab_stitch/{NAME}.zarr"],
        gt=(50, 100, 64),
        starts=[(0, 0, 0), (0, 36, 0), (10, 0, 0), (10, 36, 0)],
        tile=(40, 64, 64),
        stage=_SKEW_STAGE,
        tidx=[[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]],
    ),
    "no_cam.mean": WScene(
        [Group(cam="")],
        [_run({"channelPatterns": ["ch0"], "primaryCh": "ch0", "BlendMethod": "mean"})],
        [f"matlab_stitch/{_NOCAM}.zarr"],
    ),
    # tiles in two folders, an image list each
    "multi_loc.feather": WScene(
        [Group(folder="loc0/", keep=(0, 1)), Group(folder="loc1/", keep=(2, 3))],
        [
            _run(
                {"multiLoc": True, "BlendMethod": "feather"},
                data=("loc0/", "loc1/"),
                lists=("loc0/ImageList.csv", "loc1/ImageList.csv"),
            )
        ],
        [f"loc0/matlab_stitch/{NAME}.zarr"],
    ),
    "online.none": WScene(
        [Group()],
        [_run({"onlineStitch": True, "BlendMethod": "none"})],
        [f"matlab_stitch/{NAME}_004ntile.zarr"],
    ),
    "streaming_online.mean": WScene(
        [Group()],
        [_run({"streaming": True, "onlineStitch": True, "BlendMethod": "mean"})],
        [f"matlab_stitch/{NAME}_000z_004ntile.zarr"],
    ),
    "local_workers.feather": WScene(
        [Group()],
        [_run({"BlendMethod": "feather", "localWorkerNum": 2})],
        [f"matlab_stitch/{NAME}.zarr"],
    ),
    # StitchingTest/tilesWithOtherMsecFieldsAreStitched: the volumes take their first tile's msec
    # field (until 60740c5 MATLAB's name took all of them and its .tmp marker failed)
    "msec_differ.none": WScene(
        [
            Group(0, "A", msec=(5000, 6000, 5000, 6000)),
            Group(0, "B", seed=2, msec=(5500, 6500, 5500, 6500)),
        ],
        [_run({**_TWO_CAMS, "BlendMethod": "none"})],
        [
            f"matlab_stitch/{NAME.replace('_0000000msec_', '_0005000msec_')}.zarr",
            f"matlab_stitch/{name_of(0, 'B').replace('_0000000msec_', '_0005500msec_')}.zarr",
        ],
    ),  # fmt: skip
    "msec_differ.primary.none": WScene(
        [
            Group(0, "A", msec=(5000, 6000, 5000, 6000)),
            Group(0, "B", seed=2, msec=(5500, 6500, 5500, 6500)),
        ],
        [_run({**_TWO_CAMS, "xcorrMode": "primary", "BlendMethod": "none"})],
        [
            f"matlab_stitch/{NAME.replace('_0000000msec_', '_0005000msec_')}.zarr",
            f"matlab_stitch/{name_of(0, 'B').replace('_0000000msec_', '_0005500msec_')}.zarr",
        ],
    ),  # fmt: skip
    # StitchingTest/primaryModeSkipsTheChannelsOfATimePointWithoutItsPrimary (MATLAB failed on
    # the secondary until 60740c5)
    "primary_mode.missing_primary.none": WScene(
        [Group(0, "A"), Group(0, "B", seed=2), Group(1, "B", seed=3)],
        [_run({**_TWO_CAMS, "xcorrMode": "primary", "BlendMethod": "none"})],
        [f"matlab_stitch/{name_of(0, c)}.zarr" for c in "AB"],
    ),
    # StitchingTest/resampleFactorOfOneOrTwoValues: completed to three (y, x, z) for the frame
    # (an index error until 60740c5)
    "resample.one_value.none": WScene(
        [Group()],
        [_run({"resampleType": "given", "resampleFactor": 2, "BlendMethod": "none"})],
        [f"matlab_stitch/{NAME}.zarr"],
    ),
    "resample.two_values.none": WScene(
        [Group()],
        [_run({"resampleType": "given", "resampleFactor": [2, 1], "BlendMethod": "none"})],
        [f"matlab_stitch/{NAME}.zarr"],
    ),
    # 'primaryFirst': a time point of another tile count is skipped
    "primary_first.other_count": WScene(
        [Group(0), Group(1, keep=(0, 1, 2))],
        [_run({"BlendMethod": "none"})],
        [f"matlab_stitch/{NAME}.zarr"],
    ),
    # a resample factor through the function string's %.10d
    "resampled.feather": WScene(
        [Group()],
        [_run({"BlendMethod": "feather", "resampleType": "given", "resampleFactor": [2, 1, 1]})],
        [f"matlab_stitch/{NAME}.zarr"],
        gt=(32, 80, 108),
        starts=[(0, 0, 0), (0, 0, 36), (0, 30, 0), (0, 30, 36)],
        tile=(32, 50, 72),
        pixel=(PX, 2 * PX, PX),
    ),
}


def _scene_tiles(sc: WScene, g: Group) -> list[dict]:
    gt = random_volume(sc.gt, g.seed, "s09")
    tiles = cut_tiles(gt, sc.starts, sc.tile, sc.pixel, sc.stage, sc.tidx)
    return [t for k, t in enumerate(tiles) if g.keep is None or k in g.keep]


def _scene_layout(sc: WScene, g: Group, args: dict):
    """the frame's coordinates in stitching space (S03's), for a registration result"""
    from petakit5d.core import axes as ax
    from petakit5d.stitch import geometry as G

    tiles = _scene_tiles(sc, g)
    rf = args.get("resampleFactor")
    return G.prepare_layout(
        np.array([t["xyz"] for t in tiles]),
        np.array([t["im"].shape for t in tiles]),
        tile_idx=np.array([[*t["idx"], 1] for t in tiles], dtype=np.float64),
        axis_order=args.get("axisOrder", "x,y,z"),
        data_order="z,y,x",
        xy_pixel_size=args.get("xyPixelSize", PX),
        dz=args.get("dz", 0.5),
        skew_angle=args.get("skewAngle", 32.45),
        io_scan=args.get("IOScan", False),
        dsr=args.get("DSR", False),
        resample_type=args.get("resampleType", "xy_isotropic"),
        resample_factor=None if rf is None else ax.from_yxz(rf),
    )


def make_wroot(name: str):
    """the tiles and image lists of a scene"""

    def make(d):
        sc = WSCENES[name]
        for g in sc.groups:
            folder = os.path.join(os.fspath(d), g.folder)
            os.makedirs(folder, exist_ok=True)
            write_stitch_tiles(
                folder,
                _scene_tiles(sc, g),
                cam=g.cam,
                iter=g.it,
                tile_dir=g.tile_dir,
                save_format=g.fmt,
                zarr_layout="matlab",
            )
            for tl, iv in zip(_scene_tiles(sc, g), g.intervals or (), strict=False):
                n = stitch_tile_name(tl["idx"], g.cam, g.it)
                _settings(Path(folder, f"{n}_Settings.txt"), iv)
            if g.msec:
                names = [stitch_tile_name(t["idx"], g.cam, g.it) for t in _scene_tiles(sc, g)]
                _set_msec(folder, Path(folder, "ImageList.csv"), names, g.msec)

    return make


def wparams(name: str) -> dict:
    """the case's struct for MATLAB: per run its folders, image lists and name-value pairs
    (paths relative to the root), and the results to read"""
    sc = WSCENES[name]
    runs = []
    for r in sc.runs:
        flat = []
        for k, v in r["args"].items():
            flat += [k, v]
        runs.append(
            {"dataPaths": r["data"], "lists": r["lists"], "args": flat, "pathArgs": r["path_args"]}
        )
    xcorr = []
    for folder, gi, shift in sc.shifts:
        g = sc.groups[gi]
        lay = _scene_layout(sc, g, sc.runs[0]["args"])
        dx = np.asarray(shift, dtype=np.float64)[lay.sinds] * lay.space.pixel_sizes
        xcorr.append({"folder": folder, "name": name_of(g.it, g.cam), "xyz_shift": lay.xyz + dx,
                      "dxyz_shift": dx})  # fmt: skip
    return {"runs": runs, "results": list(sc.results), "xcorr": xcorr}


WRAPPER_CODE = r"""
p = in{1}; d = in{2};
for k = 1 : numel(p.xcorr)
	x = p.xcorr{k};
	mkdir([d x.folder '/xcorr']);
	xyz_shift = x.xyz_shift; dxyz_shift = x.dxyz_shift;
	save('-v7.3', [d x.folder '/xcorr/' x.name '.mat'], 'xyz_shift', 'dxyz_shift');
end
for k = 1 : numel(p.runs)
	q = p.runs{k};
	args = q.args;
	for j = 1 : 2 : numel(q.pathArgs)
		args = [args, {q.pathArgs{j}, [d q.pathArgs{j + 1}]}];
	end
	dps = cellfun(@(x) [d x], q.dataPaths, 'unif', 0);
	lists = cellfun(@(x) [d x], q.lists, 'unif', 0);
	if numel(dps) == 1
		dps = dps{1};
		lists = lists{1};
	end
	XR_matlab_stitching_wrapper(dps, lists, args{:});
end
out = cell(1, numel(p.results));
for k = 1 : numel(p.results)
	out{k} = readzarr([d p.results{k}]);
end
"""


def run_wrapper(name: str, d: str) -> list:
    """the Python side: the same runs through the MATLAB-name layer"""
    from petakit5d import matlab

    p = wparams(name)
    for x in p["xcorr"]:
        os.makedirs(f"{d}{x['folder']}/xcorr", exist_ok=True)
        V.write_xcorr_result(f"{d}{x['folder']}/xcorr/{x['name']}.mat", x["xyz_shift"],
                             x["dxyz_shift"])  # fmt: skip
    for q in p["runs"]:
        args = list(q["args"])
        pa = q["pathArgs"]
        for j in range(0, len(pa), 2):
            args += [pa[j], d + pa[j + 1]]
        dps = [d + x for x in q["dataPaths"]]
        lists = [d + x for x in q["lists"]]
        if len(dps) == 1:
            dps, lists = dps[0], lists[0]
        matlab.XR_matlab_stitching_wrapper(dps, lists, *args)
    return [read_zarr(d + r) for r in p["results"]]


def _wrapper_case(name: str) -> Case:
    n = len(WSCENES[name].results)
    return Case(
        f"wrapper.{name}",
        code=WRAPPER_CODE,
        args=[In("p"), InPath("root")],
        nargout=n,
        python=run_wrapper,
        py_args=[name, InPath("root")],
        out_roles=("vol",) * n,
        inputs={
            "p": Value(lambda name=name: wparams(name)),
            "root": Tree(make_wroot(name), "root"),
        },
        tree=tree(ignore_vars=("t", "t1", "ip")),
        marks=("slow",),
    )


CASES = [_wrapper_case(n) for n in WSCENES]

# MATLAB on Windows (ispc) writes the feather distance maps into imdist/ itself, not
# imdist/<first tile>/, and so does the port there: the references that hold such maps, made
# on Linux, hold the other folder and paths. The Windows layout is tested on every system by
# forcing that branch (test_feather_maps_under_the_windows_rule).
_WINDOWS_MAPS = (
    "the feather distance maps go into imdist/ on Windows (MATLAB's ispc branch); this "
    "reference is MATLAB's on Linux (imdist/<first tile>/): "
    "test_feather_maps_under_the_windows_rule covers it"
)


def _maps_in_tile_folder(case: Case) -> bool:
    """whether the case's MATLAB reference holds files in a folder of imdist/"""
    files = oracle.reference(case).files
    return files is not None and any(re.search(r"(^|/)imdist/[^/]+/", n) for n in files.names())


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    from petakit5d.stitch import distance

    if distance._is_pc() and _maps_in_tile_folder(case):
        pytest.skip(_WINDOWS_MAPS)
    oracle.check(case, tmp_path)


# ---------------------------------------------------------------------------------------------
# cluster mode on a real Slurm cluster: the same trees as local mode
# ---------------------------------------------------------------------------------------------


def _tree_files(root: Path) -> dict[str, Path]:
    """the results' files and zarr arrays (left out: job logs, flags, the parameters files,
    which name the mode, and the block information, whose task size is the mode's: all batches
    in one task here, 20 of 512^3 per cluster job)"""
    out = {}
    for d, dirs, files in os.walk(root):
        rel = Path(d).relative_to(root).as_posix()
        if rel.startswith(("job_logs", "logs")) or "zarr_flags" in rel or "_task_size_" in rel:
            dirs[:] = []
            continue
        files = [f for f in files if "_task_size_" not in f]
        for x in [x for x in dirs if x.endswith(".zarr")]:
            out[f"{rel}/{x}"] = Path(d, x)
        dirs[:] = [x for x in dirs if not x.endswith(".zarr")]
        for f in files:
            if not f.startswith("parameters."):
                out[f"{rel}/{f}"] = Path(d, f)
    return out


# ---------------------------------------------------------------------------------------------
# the volumes' rows of the image list
# ---------------------------------------------------------------------------------------------


def _list_loop(n: int, seed: int, zlayer: bool):
    """a _Loop of an image list of n tiles in random order (volumes of 0 to several tiles, rows
    that are there twice, NaN stacks), without its other settings"""
    from petakit5d.stitch.imagelist import Table

    r = CounterRNG(seed, "rows")

    def pick(values):
        return [values[int(i)] for i in r.integers(0, len(values) - 1, n)]

    iters = [f"{i:04d}_0000" for i in range(4)]
    tab = Table(
        {
            "Filename": [f"t{i // 2}.tif" for i in range(n)],
            "ch": pick([0.0, 1.0, 2.0]),
            "camera": np.array(pick(["A", "B"])),
            "fullIter": pick(iters),
            "stack": pick([0.0, 1.0, math.nan]),
            "z": pick([0.0, 1.0, 2.0]),
        }
    )
    loop = SD._Loop.__new__(SD._Loop)
    loop.info = SimpleNamespace(
        tab=tab, ch=np.array([1.0, 0.0, 2.0, 7.0]), cam="BA", full_iter=[*iters, "0009_0000"],
        stackn=np.array([0.0, 1.0, math.nan]), nz=np.array([0.0, 1.0, 2.0]), zlayer_stitch=zlayer,
    )  # fmt: skip
    loop.dims = (5, 2, 3, 4, 3 if zlayer else 1)
    loop._index, loop._index_of = {}, ()
    return loop


def _rows_by_comparison(info, sub):
    """the reference: the whole list compared with the volume's values (the port before)"""
    tab = info.tab
    n, ncam, st, c, z = sub
    mask = (
        (tab["ch"] == info.ch[c])
        & (tab["camera"] == info.cam[ncam])
        & (tab["fullIter"] == info.full_iter[n])
        & (tab["stack"] == info.stackn[st])
    )
    if info.zlayer_stitch:
        mask &= tab["z"] == info.nz[z]
    return tab[np.asarray(mask, dtype=bool)]


def _same_rows(loop) -> int:
    most = 0
    for sub in np.ndindex(*loop.dims):
        got, want = loop._rows(sub), _rows_by_comparison(loop.info, sub)
        assert got.names == want.names and got.height == want.height
        for k in want.names:
            assert got[k].dtype == want[k].dtype
            assert got[k].tolist() == want[k].tolist()
        most = max(most, want.height)
    return most


@pytest.mark.parametrize("zlayer", [False, True])
@pytest.mark.parametrize("n", [0, 1, 400])
def test_the_index_of_the_image_list_gives_the_rows_of_a_comparison(n, zlayer):
    """same rows in the same order: rows there twice, volumes without tiles, a value not in the
    list, NaN (equal to nothing), and after the list's columns or the list were replaced"""
    loop = _list_loop(n, 1, zlayer)
    if n == 0:
        loop.info.tab["camera"] = np.empty(0, dtype="<U1")
        loop.info.tab["fullIter"] = np.empty(0, dtype=object)
    most = _same_rows(loop)
    assert most > 1 or n < 2
    if n > 1:
        loop.info.tab["ch"] = loop.info.tab["ch"][::-1]
        _same_rows(loop)
        loop.info.tab = _list_loop(n + 50, 2, zlayer).info.tab
        _same_rows(loop)


def test_the_rows_with_and_without_the_z_layer_are_indexed_apart():
    loop = _list_loop(200, 3, True)
    info = loop.info
    key = (info.ch[0], info.cam[0], info.full_iter[1], info.stackn[0])
    parts = [loop._tiles(*key, z).height for z in info.nz]
    assert loop._tiles(*key).height == sum(parts) > max(parts)
    assert [loop._tiles(*key, z).height for z in info.nz] == parts


def test_the_image_list_is_indexed_once_a_round(tmp_path, frames, pauses, monkeypatch):
    data, csv, res = two_volumes(tmp_path, 4)
    made = []
    tiles = SD._Loop._tiles

    def spy(self, *key):
        r = tiles(self, *key)
        made.append(self._index[False])
        return r

    monkeypatch.setattr(SD._Loop, "_tiles", spy)
    # the last volume needs a second round
    frames.action = lambda kw: len(frames.calls) != 4 and os.makedirs(kw["result_path"])
    stitch(data, csv, xcorr_mode="all", unit_wait_time=0)
    assert len(frames.calls) == 5 and len(made) >= 5
    ids = [id(m) for m in made]
    assert ids[0] != ids[-1] and ids == [ids[0]] * ids.count(ids[0]) + [ids[-1]] * ids.count(
        ids[-1]
    )


@pytest.mark.cluster
@pytest.mark.slow
def test_cluster_mode_gives_the_local_trees():
    """a time series of two cameras ('primaryFirst', registration results given) stitched in
    local mode and in cluster mode (one job per volume, the master computing none): the same
    volumes, MIPs, converted tiles, maps and stitch information"""
    import uuid

    from petakit5d.io import read_tiff

    scratch = os.environ.get("PETAKIT5D_TEST_SLURM_SCRATCH")
    if not scratch or not os.path.isdir(scratch):
        pytest.skip("PETAKIT5D_TEST_SLURM_SCRATCH names no folder")
    root = Path(scratch) / f"pk5d_stitch_test_{uuid.uuid4().hex[:12]}"
    name = "timeseries.feather.xcorr"
    try:
        trees = []
        for mode in ("local", "cluster"):
            d = root / mode
            d.mkdir(parents=True)
            make_wroot(name)(d)
            p = wparams(name)
            for x in p["xcorr"]:
                os.makedirs(f"{d}/{x['folder']}/xcorr", exist_ok=True)
                V.write_xcorr_result(
                    f"{d}/{x['folder']}/xcorr/{x['name']}.mat", x["xyz_shift"], x["dxyz_shift"]
                )
            logs = root / f"logs_{mode}"
            logs.mkdir()
            stitch(
                d, d / "ImageList.csv", channel_patterns=("CamA_ch0", "CamB_ch0"),
                xcorr_shift=True, blend_method="feather", batch_size=(16, 32, 32),
                block_size=(16, 16, 16), parse_cluster=mode == "cluster", master_compute=False,
                config_file=os.environ["PETAKIT5D_TEST_SLURM_CONFIG"], job_log_dir=str(logs),
            )  # fmt: skip
            trees.append(d)
        # the volumes were stitched by Slurm jobs (the master computes none): their logs say so
        logs = [f.read_text() for f in (root / "logs_cluster").rglob("job_*.out")]
        made = sum(t.count("Stitching result") + t.count("Stitch for tiles") for t in logs)
        assert made >= 4, logs
        a, b = _tree_files(trees[0]), _tree_files(trees[1])
        assert sorted(a) == sorted(b)
        for rel in a:
            if rel.endswith(".zarr"):
                np.testing.assert_array_equal(read_zarr(str(a[rel])), read_zarr(str(b[rel])))
            elif rel.endswith(".tif"):
                np.testing.assert_array_equal(read_tiff(str(a[rel])), read_tiff(str(b[rel])))
            elif rel.endswith(".json"):
                ta = a[rel].read_text().replace(str(trees[0]), "<R>")
                assert ta == b[rel].read_text().replace(str(trees[1]), "<R>"), rel
    finally:
        shutil.rmtree(root, ignore_errors=True)
