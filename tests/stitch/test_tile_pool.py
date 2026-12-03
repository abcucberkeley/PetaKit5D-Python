"""The tile preparation's local pool: without the cluster, the tiff conversion
(``io.convert.tiff_to_zarr_dataset``) and the stitching's tile preparation
(``stitch.tiles.process_tiles``) convert several files at once on the job framework's local pool,
``local_worker_num`` at a time or by default, for files on network storage, one worker per 4 CPUs
from 24 CPUs on and per 8 below, and per 8 CPUs for ``LOCAL_POOL_MIN_BYTES`` of data or more on
local or unknown storage (``io.convert.local_workers``). MATLAB converts them one after another; the
results are the same.

The default's sizing and its gate on the data's size; the pool's zarr arrays equal the
sequential loop's (decoded voxels and metadata, tiff and zarr tiles, with flips, boxes and a tile
function); finished tiles are skipped; a small memory leaves one process; ``local_worker_num``
reaches the framework from the conversion, the tile preparation, the stitching frame and the
stitching wrapper (1, not given, N), and cluster mode takes no local pool.

The machine's memory caps the pool (half of it at 2 GB per worker and more): every test here
runs with 1 TB patched in, so that the runners' 7 or 16 GB give the same results.
"""

from __future__ import annotations

import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from petakit5d.core import memory, threads
from petakit5d.io import convert, read_zarr
from petakit5d.jobs import framework, slurm
from petakit5d.stitch import tiles as T
from petakit5d.testing.synth import CounterRNG, cut_tiles, stitch_tile_name, write_tiff, write_zarr

ERODE = "@(x)erodeVolumeBy2DProjection(x,2)"
PX = 0.108


@pytest.fixture(autouse=True)
def big_memory(monkeypatch):
    # (and no cgroup limit below it: the pool takes the lower of the two)
    monkeypatch.setattr(memory, "get_system_memory", lambda: 1024.0)
    monkeypatch.setattr(memory, "cgroup_memory_limit", lambda: math.nan)


@pytest.fixture
def ungated(monkeypatch):
    """the default pool also for the tests' small files on any storage and CPUs, sized as for
    local storage (one worker per LOCAL_WORKER_CPUS) wherever the tests' folder is"""
    monkeypatch.setattr(convert, "network_storage", lambda path, mountinfo=None: False)
    monkeypatch.setattr(convert, "LOCAL_POOL_MIN_BYTES", 0)
    monkeypatch.setattr(convert, "LOCAL_POOL_MIN_CPUS", 0)


def _vol(shape, name):
    rng = CounterRNG(15, f"y15/tiles/{name}/{'x'.join(map(str, shape))}")
    v = rng.integers(1, 3000, shape).astype(np.uint16)
    v[:, :, :2] = 0
    v[:2, :, 5] = 0
    return np.ascontiguousarray(v)


# tiles of several sizes (none cubic), the last the largest (the tasks' memory is of the last)
SHAPES = [(9, 22, 26), (10, 23, 27), (9, 22, 26), (11, 21, 25), (12, 24, 28)]


def _tiffs(d):
    d.mkdir(exist_ok=True)
    paths = []
    for k, s in enumerate(SHAPES):
        p = str(d / f"tile{k}_CamA_ch0.tif")
        write_tiff(p, _vol(s, f"t{k}"))
        paths.append(p)
    return paths


def _zarrs(d):
    d.mkdir(exist_ok=True)
    paths = []
    for k, s in enumerate(SHAPES):
        p = str(d / f"tile{k}_CamA_ch0.zarr")
        write_zarr(p, _vol(s, f"z{k}"), (4, 8, 8), "matlab" if k % 2 else "native")
        paths.append(p)
    return paths


def _fun_file(d):
    fn = str(d / "fun.txt")
    with open(fn, "w", newline="\n") as f:
        f.write(ERODE + "\n")
    return fn


def _arrays(folder, names):
    out = []
    for n in names:
        z = f"{folder}/{n}.zarr"
        with open(f"{z}/.zarray") as f:
            meta = json.load(f)
        out.append((read_zarr(z), meta))
    return out


def _same(got, want):
    assert len(got) == len(want)
    for (g, gm), (w, wm) in zip(got, want, strict=True):
        assert g.dtype == w.dtype and g.shape == w.shape and np.array_equal(g, w)
        assert gm == wm


# ---------------------------------------------------------------------------------------------
# the default's sizing
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cpus", "want"),
    [(1, 1), (2, 1), (7, 1), (8, 1), (15, 1), (16, 2), (23, 2), (24, 6), (47, 11), (48, 12),
     (49, 12), (52, 13), (128, 32)],
)  # fmt: skip
def test_default_on_network_storage_is_one_worker_per_4_cpus_from_24_and_per_8_below(cpus, want):
    assert (convert.NETWORK_WORKER_CPUS, convert.NETWORK_WORKER_MIN_CPUS) == (4, 24)
    assert convert.local_workers(None, cpus, network=True) == want
    assert convert.local_workers([], cpus, network=True) == want
    assert convert.local_workers(np.zeros((0,)), cpus, network=True) == want


def test_default_takes_the_cpus_this_process_may_use(monkeypatch):
    monkeypatch.setattr(threads, "available_cpus", lambda: 48)
    assert convert.local_workers(network=True) == 12
    monkeypatch.setattr(threads, "available_cpus", lambda: 4)
    assert convert.local_workers(network=True) == 1
    monkeypatch.setattr(threads, "available_cpus", lambda: 48)
    assert convert.local_workers(work_bytes=convert.LOCAL_POOL_MIN_BYTES, network=False) == 6


@pytest.mark.parametrize(("given", "want"), [(4, 4), (1, 1), (2.5, 2.5), ([3], 3), (0, 0)])
def test_a_given_number_is_taken(given, want):
    # (whatever the storage, the data and the CPUs)
    for network in (True, False, None):
        assert convert.local_workers(given, 48, network=network) == want
        assert convert.local_workers(given, 2, network=network) == want
        assert convert.local_workers(given, 48, work_bytes=0, network=network) == want


def test_network_storage_pools_from_its_floor():
    floor = convert.NETWORK_POOL_MIN_BYTES
    assert floor == 32 * 2**20
    assert convert.local_workers(None, 24, work_bytes=floor, network=True) == 6
    assert convert.local_workers(None, 24, work_bytes=None, network=True) == 6
    assert convert.local_workers(None, 24, work_bytes=floor - 1, network=True) == 1


@pytest.mark.parametrize("network", [False, None])
def test_local_or_unknown_storage_pools_only_much_data_on_many_cpus(network):
    gate, cpus = convert.LOCAL_POOL_MIN_BYTES, convert.LOCAL_POOL_MIN_CPUS
    assert (gate, cpus, convert.LOCAL_WORKER_CPUS) == (4 * 2**30, 40, 8)
    assert convert.local_workers(None, 48, work_bytes=gate, network=network) == 6
    assert convert.local_workers(None, 40, work_bytes=gate, network=network) == 5
    assert convert.local_workers(None, 48, work_bytes=None, network=network) == 6
    assert convert.local_workers(None, 48, work_bytes=gate - 1, network=network) == 1
    assert convert.local_workers(None, 39, work_bytes=10 * gate, network=network) == 1
    assert convert.local_workers(None, 24, work_bytes=None, network=network) == 1


# (a Linux mount table holds POSIX paths)
posix_paths = pytest.mark.skipif(sys.platform == "win32", reason="POSIX paths in a mount table")

# a mount table as /proc/self/mountinfo has it (the tests' folders are mounted below by name)
MOUNTS = """\
21 1 0:20 / / rw,relatime shared:1 - ext4 /dev/sda1 rw
22 21 0:21 / /dev/shm rw,nosuid,nodev shared:2 - tmpfs tmpfs rw
23 21 0:22 / /mnt/lab rw,relatime shared:3 - nfs server:/export rw,vers=3
24 23 0:23 / /mnt/lab/scratch rw,relatime shared:4 - lustre mgs@tcp:/fs rw
25 21 0:24 / /mnt/with\\040space rw - cifs //host/share rw
26 21 0:25 / /mnt/labx rw - xfs /dev/sdb1 rw
"""


@pytest.mark.parametrize(
    ("path", "fstype", "network"),
    [("/", "ext4", False), ("/srv/data/a.tif", "ext4", False),
     ("/dev/shm/x/a.tif", "tmpfs", False),
     ("/mnt/lab", "nfs", True), ("/mnt/lab/data/a.tif", "nfs", True),
     ("/mnt/lab/scratch/a.tif", "lustre", True), ("/mnt/labx/a.tif", "xfs", False),
     ("/mnt/labxyz/a.tif", "ext4", False), ("/mnt/with space/a.tif", "cifs", True)],
)  # fmt: skip
@posix_paths
def test_the_mount_table_gives_the_file_system(path, fstype, network):
    assert convert.file_system_type(path, MOUNTS) == fstype
    assert convert.network_storage(path, MOUNTS) is network
    # (the longest mount point holds it, whatever the table's order)
    reverse = "\n".join(reversed(MOUNTS.splitlines()))
    assert convert.file_system_type(path, reverse) == fstype


@posix_paths
def test_the_top_of_mounts_stacked_at_one_point_counts():
    # (an automount: autofs first, the file system it mounts on top at the same point)
    table = (
        "21 1 0:20 / / rw - ext4 /dev/sda1 rw\n"
        "30 21 0:40 / /mnt/auto rw - autofs systemd-1 rw\n"
        "31 30 0:41 / /mnt/auto rw - nfs4 server:/export rw\n"
    )
    assert convert.file_system_type("/mnt/auto/a.tif", table) == "nfs4"
    assert convert.network_storage("/mnt/auto/a.tif", table) is True
    over = table + "32 31 0:42 / /mnt/auto rw - tmpfs tmpfs rw\n"
    assert convert.network_storage("/mnt/auto/a.tif", over) is False


@posix_paths
def test_links_are_followed_to_their_file_system(tmp_path):
    real = tmp_path.resolve()
    (real / "store").mkdir()
    (real / "run").mkdir()
    (real / "run" / "a.tif").symlink_to(real / "store" / "a.tif")
    table = f"21 1 0:20 / / rw - ext4 /dev/sda1 rw\n22 21 0:21 / {real}/store rw - nfs4 s:/e rw\n"
    assert convert.file_system_type(str(real / "run" / "a.tif"), table) == "nfs4"
    assert convert.network_storage(str(real / "run" / "a.tif"), table) is True
    assert convert.file_system_type(str(real / "run"), table) == "ext4"


def test_without_a_mount_table_the_storage_is_unknown(monkeypatch, tmp_path):
    monkeypatch.setattr(convert, "MOUNTINFO", str(tmp_path / "none"))
    assert convert.file_system_type(str(tmp_path)) is None
    assert convert.network_storage(str(tmp_path)) is None


@pytest.fixture
def mounts(tmp_path, monkeypatch):
    """a mount table that puts the test's folder on the file system type given"""

    def put(fstype):
        real = tmp_path.resolve()
        fn = tmp_path / "mountinfo"
        fn.write_text(
            f"21 1 0:20 / / rw - ext4 /dev/sda1 rw\n22 21 0:21 / {real} rw - {fstype} s rw\n"
        )
        monkeypatch.setattr(convert, "MOUNTINFO", str(fn))

    return put


@posix_paths
@pytest.mark.parametrize(
    ("fstype", "floor", "want"),
    [("nfs", 0, 12), ("nfs", None, 1), ("tmpfs", 0, 1), ("ext4", None, 1)],
)
def test_the_default_follows_the_input_files_storage(
    tmp_path, monkeypatch, mounts, fstype, floor, want
):
    # tiff: files x the last file's voxels x its bytes, and the first file's storage; zarr tiles
    # the same (the tests' files are small: below the network floor, None, and on local storage
    # below the gate)
    if floor is not None:
        monkeypatch.setattr(convert, "NETWORK_POOL_MIN_BYTES", floor)
    seen = []
    real = convert.local_workers

    def spy(n=None, cpus=None, work_bytes=None, network=None):
        out = real(n, cpus, work_bytes, network)
        seen.append((work_bytes, network, out))
        return out

    mounts(fstype)
    monkeypatch.setattr(threads, "available_cpus", lambda: 48)
    monkeypatch.setattr(convert, "local_workers", spy)
    monkeypatch.setattr(framework, "run_tasks", lambda i, o, t, **kw: [True] * len(list(o)))
    convert.tiff_to_zarr_dataset(
        "", tiff_fullpaths=_tiffs(tmp_path / "t"), channel_patterns=["CamA"], parse_cluster=False
    )
    T.process_tiles(
        _zarrs(tmp_path / "z"), zarr_file=True, result_dir_name="proc",
        process_fun_path=[[_fun_file(tmp_path)]], parse_cluster=False,
    )  # fmt: skip
    last = SHAPES[-1][0] * SHAPES[-1][1] * SHAPES[-1][2]
    assert seen == [(len(SHAPES) * last * 2, fstype == "nfs", want)] * 2


# ---------------------------------------------------------------------------------------------
# local_worker_num reaches the framework
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def seen(monkeypatch):
    calls = []

    def fake(inputs, outputs, tasks, **kw):
        calls.append((kw["parse_cluster"], kw.get("local_worker_num")))
        return [True] * len(list(outputs))

    monkeypatch.setattr(framework, "run_tasks", fake)
    monkeypatch.setattr(threads, "available_cpus", lambda: 48)
    return calls


@posix_paths
def test_the_conversion_passes_its_workers(tmp_path, seen, mounts, monkeypatch):
    paths = _tiffs(tmp_path / "d")
    kw = {"tiff_fullpaths": paths, "channel_patterns": ["CamA"], "parse_cluster": False}
    # (the tests' files on local storage are below the gate: one process unless given)
    mounts("ext4")
    convert.tiff_to_zarr_dataset("", **kw)
    monkeypatch.setattr(convert, "LOCAL_POOL_MIN_BYTES", 0)
    convert.tiff_to_zarr_dataset("", **kw)
    convert.tiff_to_zarr_dataset("", local_worker_num=3, **kw)
    convert.tiff_to_zarr_dataset("", local_worker_num=1, **kw)
    cluster = SimpleNamespace(parse_cluster=True)
    monkeypatch.setattr(slurm, "check_slurm_cluster", lambda *a, **k: cluster)
    convert.tiff_to_zarr_dataset("", **{**kw, "parse_cluster": True}, local_worker_num=3)
    # (cluster mode: no local pool)
    assert seen == [(False, 1), (False, 6), (False, 3), (False, 1), (True, None)]


def test_the_tile_preparation_passes_its_workers(tmp_path, seen, ungated, monkeypatch):
    tifs = _tiffs(tmp_path / "t")
    T.process_tiles(tifs, parse_cluster=False)
    T.process_tiles(tifs, parse_cluster=False, local_worker_num=2)
    T.process_tiles(tifs, parse_cluster=False, local_worker_num=1)
    zarrs = _zarrs(tmp_path / "z")
    fn = _fun_file(tmp_path)
    kw = {"zarr_file": True, "result_dir_name": "proc", "process_fun_path": [[fn]]}
    T.process_tiles(zarrs, parse_cluster=False, **kw)
    T.process_tiles(zarrs, parse_cluster=False, local_worker_num=4, **kw)
    T.process_tiles(zarrs, parse_cluster=False, local_worker_num=1, **kw)
    cluster = SimpleNamespace(parse_cluster=True)
    monkeypatch.setattr(slurm, "check_slurm_cluster", lambda *a, **k: cluster)
    T.process_tiles(tifs, parse_cluster=True, local_worker_num=2)
    T.process_tiles(zarrs, parse_cluster=True, local_worker_num=4, **kw)
    assert seen == [
        (False, 6), (False, 2), (False, 1), (False, 6), (False, 4), (False, 1), (True, None),
        (True, None),
    ]  # fmt: skip


def _scene_tiles(root):
    # a 2 x 2 grid of tiles cut from one volume, as the frame's tests make them
    rng = CounterRNG(15, "y15/frame")
    gt = rng.integers(1, 60000, (32, 100, 120)).astype(np.uint16)
    starts = [(0, 0, 0), (0, 36, 0), (0, 0, 48), (0, 36, 48)]
    tiles = cut_tiles(gt, starts, (32, 64, 72), (PX, PX, PX))
    fns = []
    for t in tiles:
        p = f"{root}/{stitch_tile_name(t['idx'], 'A')}.tif"
        write_tiff(p, t["im"])
        fns.append(p)
    coords = np.array([t["xyz"] for t in tiles], dtype=np.float64)
    tidx = np.array([[*t["idx"], 0] for t in tiles], dtype=np.float64)
    return gt, fns, coords, tidx


@pytest.fixture
def prepared(monkeypatch, ungated):
    """the tile preparation's local workers (``local_worker_num`` of each process_tiles call)
    and the framework's of its conversion, on 48 CPUs (default: 6 workers)"""
    got = {"tiles": [], "framework": []}
    real_tiles, real_run = T.process_tiles, framework.run_tasks

    def tiles_spy(paths, **kw):
        got["tiles"].append(kw["local_worker_num"])
        return real_tiles(paths, **kw)

    def run_spy(inputs, outputs, tasks, **kw):
        first = tasks[0] if isinstance(tasks, (list, tuple)) and tasks else tasks
        if str(getattr(first, "func", "")).endswith("tiff_to_zarr"):
            got["framework"].append(kw.get("local_worker_num"))
        return real_run(inputs, outputs, tasks, **kw)

    monkeypatch.setattr(T, "process_tiles", tiles_spy)
    monkeypatch.setattr(framework, "run_tasks", run_spy)
    monkeypatch.setattr(threads, "available_cpus", lambda: 48)
    return got


# a given 1: one tile at a time; not given (also []): the default (6 on 48 CPUs); N: N
GIVEN = [(1, 1, 1), (None, None, 6), ([], None, 6), (3, 3, 3)]


def _saved_local_workers(root):
    # the frame's ip.Results.localWorkerNum in the stitch information file (MATLAB's 1 when
    # not given)
    from petakit5d.io import read_mat

    name = stitch_tile_name((0, 0, 0), "A").rsplit("_000x", 1)[0]
    r = read_mat(f"{root}/matlab_stitch/stitchInfo/{name}.mat", ["ip"])["ip"]["Results"]
    return np.asarray(r["localWorkerNum"], dtype=np.float64).ravel().tolist()


@pytest.mark.parametrize(("given", "tiles", "workers"), GIVEN)
def test_the_frame_passes_its_local_workers(tmp_path, prepared, given, tiles, workers):
    from petakit5d.stitch import volume as V

    root = str(tmp_path)
    gt, fns, coords, tidx = _scene_tiles(root)
    os.makedirs(f"{root}/matlab_stitch")
    kw = {} if given is None else {"local_worker_num": given}
    V.stitch_volume(
        fns, coords, tile_idx=tidx, dsr=True, resample_type="isotropic", xy_pixel_size=PX, dz=PX,
        axis_order="x,y,z", xcorr_shift=False, parse_cluster=False, blend_method="none", **kw,
    )  # fmt: skip
    assert prepared == {"tiles": [tiles], "framework": [workers]}
    assert _saved_local_workers(root) == [1.0 if tiles is None else float(tiles)]
    name = stitch_tile_name((0, 0, 0), "A").rsplit("_000x", 1)[0]
    out = read_zarr(f"{root}/matlab_stitch/{name}.zarr")
    np.testing.assert_array_equal(out[:32, :100, :120], gt)


def test_the_frame_keeps_the_wrappers_own_number_from_the_tiles(tmp_path, prepared):
    from petakit5d.stitch import volume as V

    root = str(tmp_path)
    gt, fns, coords, tidx = _scene_tiles(root)
    os.makedirs(f"{root}/matlab_stitch")
    V.stitch_volume(
        fns, coords, tile_idx=tidx, dsr=True, resample_type="isotropic", xy_pixel_size=PX, dz=PX,
        axis_order="x,y,z", xcorr_shift=False, parse_cluster=False, blend_method="none",
        local_worker_num=3, local_worker_num_tiles=False,
    )  # fmt: skip
    assert prepared == {"tiles": [None], "framework": [6]}
    assert _saved_local_workers(root) == [3.0]


def test_the_wrappers_own_number_is_not_given_for_the_tiles(tmp_path, prepared, monkeypatch):
    # (a large dataset: the wrapper's rule gives up to 8, one per 3 CPUs, to the frame's tasks;
    # the tiles take their own default)
    from petakit5d.stitch import dataset as SD
    from petakit5d.testing.synth import write_stitch_tiles

    monkeypatch.setattr(SD, "LOCAL_WORKER_VOXELS", 0)
    rng = CounterRNG(15, "y15/wrapper")
    gt = rng.integers(1, 60000, (32, 100, 120)).astype(np.uint16)
    starts = [(0, 0, 0), (0, 36, 0), (0, 0, 48), (0, 36, 48)]
    _, csv = write_stitch_tiles(str(tmp_path), cut_tiles(gt, starts, (32, 64, 72), (PX,) * 3))
    SD.stitch_dataset(
        f"{tmp_path}/", csv, dsr=True, resample_type="isotropic", xy_pixel_size=PX,
        axis_order="x,y,z", xcorr_shift=False, channel_patterns=("CamA_ch0",),
        primary_ch="CamA_ch0", parse_cluster=False,
    )  # fmt: skip
    # (the frame's tasks got the wrapper's 8: its saved localWorkerNum)
    assert prepared == {"tiles": [None], "framework": [6]}
    assert _saved_local_workers(tmp_path) == [8.0]


@pytest.mark.parametrize(("given", "tiles", "workers"), GIVEN)
def test_the_stitch_wrapper_passes_its_local_workers(tmp_path, prepared, given, tiles, workers):
    from petakit5d.stitch import dataset as SD
    from petakit5d.testing.synth import write_stitch_tiles

    rng = CounterRNG(15, "y15/wrapper")
    gt = rng.integers(1, 60000, (32, 100, 120)).astype(np.uint16)
    starts = [(0, 0, 0), (0, 36, 0), (0, 0, 48), (0, 36, 48)]
    _, csv = write_stitch_tiles(str(tmp_path), cut_tiles(gt, starts, (32, 64, 72), (PX,) * 3))
    kw = {} if given is None else {"local_worker_num": given}
    SD.stitch_dataset(
        f"{tmp_path}/", csv, dsr=True, resample_type="isotropic", xy_pixel_size=PX,
        axis_order="x,y,z", xcorr_shift=False, channel_patterns=("CamA_ch0",),
        primary_ch="CamA_ch0", parse_cluster=False, **kw,
    )  # fmt: skip
    # (the small dataset: the wrapper's own rule gives 1, which MATLAB leaves out of the string)
    assert prepared == {"tiles": [tiles], "framework": [workers]}
    assert _saved_local_workers(tmp_path) == [1.0 if tiles is None else float(tiles)]
    name = stitch_tile_name((0, 0, 0), "A").rsplit("_000x", 1)[0]
    out = read_zarr(f"{tmp_path}/matlab_stitch/{name}.zarr")
    np.testing.assert_array_equal(out[:32, :100, :120], gt)


# ---------------------------------------------------------------------------------------------
# the pool's results equal the sequential loop's
# ---------------------------------------------------------------------------------------------


def _names(paths):
    return [os.path.splitext(os.path.basename(p))[0] for p in paths]


def test_tiff_conversion_on_the_pool_equals_the_loop(tmp_path, capsys):
    d = tmp_path / "d"
    paths = _tiffs(d)
    fn = _fun_file(tmp_path)
    kw = {"tiff_fullpaths": paths, "channel_patterns": ["CamA"], "parse_cluster": False,
          "block_size": (4, 8, 16), "flipped_tile": [True, False, True, False, False],
          "process_fun_path": [[fn]], "loc_ids": [1, 2, 1, 2, 3],
          "input_bbox": [(0, 1, 0, 8, 20, 24)]}  # fmt: skip
    convert.tiff_to_zarr_dataset("", result_dir_name="seq", local_worker_num=1, **kw)
    assert "local pool" not in capsys.readouterr().out
    convert.tiff_to_zarr_dataset("", result_dir_name="pool", local_worker_num=3, **kw)
    assert "Run 5 tasks on the local pool (3 at a time)" in capsys.readouterr().out
    _same(_arrays(f"{d}/pool", _names(paths)), _arrays(f"{d}/seq", _names(paths)))


def test_zarr_tiles_on_the_pool_equal_the_loop(tmp_path, capsys):
    paths = _zarrs(tmp_path / "z")
    fn = _fun_file(tmp_path)
    kw = {"zarr_file": True, "process_fun_path": [[fn]], "parse_cluster": False,
          "flipped_tile": [False, True, False, True, False], "block_size": (4, 8, 16),
          "tile_out_bbox": (1, 0, 0, 8, 21, 25)}  # fmt: skip
    T.process_tiles(paths, result_dir_name="seq", local_worker_num=1, **kw)
    assert "local pool" not in capsys.readouterr().out
    T.process_tiles(paths, result_dir_name="pool", local_worker_num=2, **kw)
    assert "Run 5 tasks on the local pool (2 at a time)" in capsys.readouterr().out
    d = str(tmp_path / "z")
    _same(_arrays(f"{d}/pool", _names(paths)), _arrays(f"{d}/seq", _names(paths)))


@pytest.mark.parametrize(
    ("given", "want"), [(1, None), (None, "Run 5 tasks on the local pool (5 at a time)"),
                        (2, "Run 5 tasks on the local pool (2 at a time)")],
)  # fmt: skip
def test_one_given_is_one_after_another_none_the_default_n_is_n(
    tmp_path, capsys, monkeypatch, ungated, given, want
):
    # (on 48 CPUs the default is 6 workers, at most one per file)
    monkeypatch.setattr(threads, "available_cpus", lambda: 48)
    d = tmp_path / "d"
    paths = _tiffs(d)
    kw = {} if given is None else {"local_worker_num": given}
    convert.tiff_to_zarr_dataset(
        "", tiff_fullpaths=paths, channel_patterns=["CamA"], parse_cluster=False, **kw
    )
    out = capsys.readouterr().out
    if want is None:
        assert "local pool" not in out
    else:
        assert want in out
    for k, (g, _) in enumerate(_arrays(f"{d}/zarr", _names(paths))):
        assert np.array_equal(g, _vol(SHAPES[k], f"t{k}"))


@pytest.mark.parametrize("given", [None, 3])
def test_a_small_memory_leaves_one_process(tmp_path, capsys, monkeypatch, ungated, given):
    # (a 7 GB machine: half of it holds one worker of 2 GB and a task)
    monkeypatch.setattr(memory, "get_system_memory", lambda: 7.0)
    monkeypatch.setattr(threads, "available_cpus", lambda: 48)
    d = tmp_path / "d"
    paths = _tiffs(d)
    kw = {} if given is None else {"local_worker_num": given}
    convert.tiff_to_zarr_dataset(
        "", tiff_fullpaths=paths, channel_patterns=["CamA"], parse_cluster=False, **kw
    )
    assert "local pool" not in capsys.readouterr().out
    for k, (g, _) in enumerate(_arrays(f"{d}/zarr", _names(paths))):
        assert np.array_equal(g, _vol(SHAPES[k], f"t{k}"))


def test_the_pool_skips_finished_tiles(tmp_path, capsys):
    d = tmp_path / "d"
    paths = _tiffs(d)
    kw = {"tiff_fullpaths": paths, "channel_patterns": ["CamA"], "parse_cluster": False,
          "result_dir_name": "zarr"}  # fmt: skip
    convert.tiff_to_zarr_dataset("", **{**kw, "tiff_fullpaths": paths[1:2]})
    first = os.stat(f"{d}/zarr/{_names(paths)[1]}.zarr/.zarray").st_mtime_ns
    capsys.readouterr()
    convert.tiff_to_zarr_dataset("", local_worker_num=2, **kw)
    assert "Run 4 tasks on the local pool (2 at a time)" in capsys.readouterr().out
    assert os.stat(f"{d}/zarr/{_names(paths)[1]}.zarr/.zarray").st_mtime_ns == first
    got = _arrays(f"{d}/zarr", _names(paths))
    for k, (g, _) in enumerate(got):
        assert np.array_equal(g, _vol(SHAPES[k], f"t{k}"))
