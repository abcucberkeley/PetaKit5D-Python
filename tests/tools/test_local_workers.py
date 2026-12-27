"""The file tools without the cluster on several local processes: crop, MIPs, MIP masks, resampling,
unmixing and the zarr to tiff conversion take ``local_worker_num`` files at a time on the job
framework's local pool, by default ``io.convert.tool_workers``' number (more than one mostly on
network storage) or, for the MIP masks, ``io.convert.compute_workers``' (any storage, from some
data on). MATLAB's functions do one file after another; the files are the same byte for byte.

And ``mip_dataset``'s own choice of batches for a zarr file whose z slab takes much of the
memory."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from petakit5d.core import memory, threads
from petakit5d.io import convert, write_tiff, write_zarr
from petakit5d.jobs import framework, slurm
from petakit5d.tools import (
    crop_dataset,
    mip,
    mip_dataset,
    mip_masks,
    resample_dataset,
    unmix_channels_dataset,
)
from petakit5d.tools.mip_masks import generate_mip_masks

SHAPE = (6, 40, 36)
N = 3  # time points of two channels


@pytest.fixture(autouse=True)
def big_memory(monkeypatch):
    # (the pool takes as many workers as half of the memory holds, 2 GB each and more)
    monkeypatch.setattr(memory, "get_system_memory", lambda: 1024.0)
    monkeypatch.setattr(memory, "cgroup_memory_limit", lambda: math.nan)
    monkeypatch.setattr(convert, "free_memory", lambda: 1024.0)


def make(folder, fmt="tif", mips=False, dtype=np.uint16):
    Path(folder).mkdir(parents=True)
    rng = np.random.default_rng(7)
    for c in ("CamA_ch0", "CamB_ch0"):
        for t in range(N):
            v = rng.integers(1, 4000, SHAPE).astype(dtype)
            name = f"{folder}/Scan_Iter_0000_{c}_CAM1_stack{t:04d}_488nm"
            if mips:
                v[0, 5:30, 4:20] = 9000
                write_tiff(v[0], f"{name}_MIP_z.tif")
            elif fmt == "zarr":
                # (at most 64 blocks a volume: each is a file, and Windows makes those slowly)
                block = tuple(max(b, n // 4) for b, n in zip((4, 16, 16), SHAPE, strict=True))
                write_zarr(v, f"{name}.zarr", block_size=block)
            else:
                write_tiff(v, f"{name}.tif")
    return str(folder)


TOOLS = {
    "crop": (
        "tif",
        lambda d, r, **k: crop_dataset(d, (1, 2, 3, 6, 30, 31), result_dir_name=r, **k),
    ),
    "mip": ("tif", lambda d, r, **k: mip_dataset(d, axis=(1, 1, 1), result_dir_name=r, **k)),
    "mip of zarr": (
        "zarr",
        lambda d, r, **k: mip_dataset(d, axis=(1, 1, 1), result_dir_name=r, **k),
    ),
    "resample": ("tif", lambda d, r, **k: resample_dataset(d, (2, 2, 2), result_dir_name=r, **k)),
    "unmix": (
        "tif",
        lambda d, r, **k: unmix_channels_dataset(
            d, unmix_factors=(1, -0.1), result_dir_name=r, **k
        ),
    ),
    "zarr to tiff": (
        "zarr",
        lambda d, r, **k: convert.zarr_to_tiff_dataset(d, result_dir_name=r, **k),
    ),
    "masks": ("mips", lambda d, r, **k: generate_mip_masks(d, result_dir_str=r, **k)),
}
# (unmixing makes one file of each pair)
FILES = {"unmix": N}
each_tool = pytest.mark.parametrize("name", TOOLS)


def tool(name, folder):
    fmt, call = TOOLS[name]
    return make(folder, fmt, fmt == "mips"), call, FILES.get(name, 2 * N)


def contents(folder):
    return {p.name: p.read_bytes() for p in Path(folder).glob("*.tif")}


@each_tool
def test_the_pool_makes_the_same_files(tmp_path, capfd, name):
    d, call, n = tool(name, tmp_path / "d")
    call(d, "one", parse_cluster=False, local_worker_num=1)
    assert "local pool" not in capfd.readouterr().out
    call(d, "pool", parse_cluster=False, local_worker_num=2)
    assert f"Run {n} tasks on the local pool (2 at a time)" in capfd.readouterr().out
    one = contents(f"{d}/one")
    assert len(one) == n * (3 if name.startswith("mip") else 1)
    assert contents(f"{d}/pool") == one


@pytest.fixture
def seen(monkeypatch):
    """run_tasks' cluster mode, workers and task memory of each call, no task run"""
    calls = []

    def fake(inputs, outputs, tasks, **kw):
        calls.append((kw["parse_cluster"], kw.get("local_worker_num"), kw["mem_allocate"]))
        return [True] * len(list(outputs))

    monkeypatch.setattr(framework, "run_tasks", fake)
    return calls


@pytest.fixture
def low_gates(monkeypatch):
    """the automatic pool from two files on network storage on"""
    monkeypatch.setattr(convert, "TOOL_POOL_MIN_FILES", 2)
    monkeypatch.setattr(mip_masks, "POOL_MIN_FILES", 2)


@each_tool
@pytest.mark.parametrize("network", [True, False])
def test_the_default_follows_storage_and_cpus(tmp_path, monkeypatch, seen, name, network):
    d, call, _ = tool(name, tmp_path / "d")
    monkeypatch.setattr(convert, "network_storage", lambda path, mountinfo=None: network)
    monkeypatch.setattr(threads, "available_cpus", lambda: 6)
    masks = name == "masks"

    def workers(**kw):
        call(d, f"r{len(seen)}", parse_cluster=False, **kw)
        assert seen[-1][0] is False
        return seen[-1][1]

    assert workers() == 1  # (few files, little data)
    assert workers(local_worker_num=3) == 3
    monkeypatch.setattr(mip_masks, "POOL_MIN_FILES", 2)
    monkeypatch.setattr(convert, "TOOL_POOL_MIN_FILES", 2)
    assert workers() == (6 if network or masks else 1)
    # files that are not small
    monkeypatch.setattr(convert, "TOOL_POOL_SMALL_FILE_BYTES", 0)
    many = name in ("unmix", "zarr to tiff")  # (from 24 CPUs on)
    assert workers() == (6 if masks or (network and not many) else 1)
    monkeypatch.setattr(threads, "available_cpus", lambda: 24)
    assert workers() == (12 if masks else 6 if network else 1)
    # large files: the MIPs only
    monkeypatch.setattr(convert, "TOOL_POOL_MAX_FILE_BYTES", 6 * 40 * 36 * 2 - 1)
    mips = network and name.startswith("mip")
    assert workers() == (12 if masks else 6 if mips else 1)
    # many small files on local storage
    monkeypatch.setattr(convert, "LOCAL_TOOL_POOL_MIN_FILES", 3)
    assert workers() == (12 if masks else 6 if mips or not network else 1)


@each_tool
def test_a_machine_without_slurm_takes_the_pool_by_itself(
    tmp_path, monkeypatch, seen, low_gates, name
):
    # (the call as it is: parse_cluster is True by default)
    d, call, _ = tool(name, tmp_path / "d")
    monkeypatch.setattr(convert, "network_storage", lambda path, mountinfo=None: True)
    monkeypatch.setattr(threads, "available_cpus", lambda: 24)
    monkeypatch.setattr(slurm.Slurm, "available", lambda self: False)
    with pytest.warns(UserWarning, match="computing cluster is not exist"):
        call(d, "r")
    monkeypatch.setattr(slurm.Slurm, "available", lambda self: True)
    call(d, "jobs", local_worker_num=3)
    # (jobs: no pool)
    assert [c[:2] for c in seen] == [(False, 12 if name == "masks" else 6), (True, None)]


@pytest.mark.parametrize(
    ("cpus", "want"), [(1, 1), (4, 4), (8, 8), (16, 8), (23, 8), (24, 6), (48, 8)]
)
def test_the_tools_workers(monkeypatch, cpus, want):
    network = [True]
    monkeypatch.setattr(convert, "network_storage", lambda path, mountinfo=None: network[0])
    m = 2**20

    def workers(file, n, **kw):
        return convert.tool_workers("a.tif", file, n, cpus=cpus, **kw)

    assert workers(m, 64) == workers(128 * m, 24, any_size=True) == want
    # (a pool of 8 leaves CPUs of 23 over: only for files that aren't large)
    assert workers(32 * m, 96) == want
    assert workers(32 * m + 1, 96) == workers(128 * m, 24) == (1 if cpus == 23 else want)
    assert workers(4096 * m, 4, any_size=True) == (want if cpus >= 24 else 1)
    assert workers(m, 63) == workers(128 * m, 23) == workers(128 * m + 1, 1000) == 1
    assert workers(16 * m, 64, min_cpus=cpus + 1) == want
    assert workers(16 * m + 1, 64, min_cpus=cpus + 1) == 1
    assert workers(16 * m + 1, 64, min_cpus=cpus) == want
    for network[0] in (False, None):
        assert workers(4 * m, 200) == want
        assert workers(4 * m, 199) == workers(4 * m + 1, 9999, any_size=True) == 1


@pytest.mark.parametrize(("cpus", "want"), [(1, 1), (6, 6), (8, 8), (12, 8), (24, 12), (48, 24)])
def test_the_workers_of_computed_files(monkeypatch, cpus, want):
    assert convert.compute_workers(cpus) == want
    monkeypatch.setattr(threads, "available_cpus", lambda: cpus)
    assert mip_masks.mask_workers(mip_masks.POOL_MIN_FILES, 1) == want
    assert mip_masks.mask_workers(2, mip_masks.POOL_MIN_PIXELS) == want
    few = mip_masks.POOL_MIN_FILES - 1, mip_masks.POOL_MIN_PIXELS - 1
    assert mip_masks.mask_workers(*few) == 1


@each_tool
def test_a_small_memory_leaves_one_process(tmp_path, capfd, monkeypatch, name):
    # (a 7 GB machine: half of it holds one worker of 2 GB and a task)
    monkeypatch.setattr(memory, "get_system_memory", lambda: 7.0)
    d, call, n = tool(name, tmp_path / "d")
    call(d, "r", parse_cluster=False, local_worker_num=4)
    assert "local pool" not in capfd.readouterr().out
    assert len(contents(f"{d}/r")) >= n


# ---------------------------------------------------------------------------------------------
# MIPs of zarr files that would take much of the memory
# ---------------------------------------------------------------------------------------------


def wide(folder, dtype=np.uint16):
    # 150 chunks a layer: slabs of one layer, 4 planes
    Path(folder).mkdir()
    v = np.random.default_rng(3).integers(0, 60000, (10, 80, 120)).astype(dtype)
    write_zarr(v, f"{folder}/Scan_CamA_ch0.zarr", block_size=(4, 8, 8))
    return str(folder), 4 * 80 * 120 * 2 / 2**30


@pytest.fixture
def small_batches(monkeypatch):
    # (batches stop at 512 voxels a side, which is more than these files have)
    real = mip.mip_zarr_batch_size

    def small(size, block, dtype, **kw):
        return real(size, block, dtype, **{**kw, "batch_size": (4, 16, 16)})

    monkeypatch.setattr(mip, "mip_zarr_batch_size", small)


@pytest.mark.parametrize("axis", [(1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1)])
@pytest.mark.parametrize("box", [None, (1, 3, 5, 9, 70, 111)])
def test_a_zarr_too_large_for_the_memory_is_done_in_batches(
    tmp_path, capfd, monkeypatch, small_batches, box, axis
):
    d, slab = wide(tmp_path / "d")
    kw = {"axis": axis, "input_bbox": box, "parse_cluster": False}
    if box is not None:
        slab *= 67 * 106 / (80 * 120)
    monkeypatch.setattr(mip, "_free_memory", lambda: slab / mip.SLAB_MEMORY_SHARE * 1.01)
    mip_dataset(d, result_dir_name="fits", **kw)
    assert "MIPs in batches of up to" not in capfd.readouterr().out
    assert not list(Path(d, "fits").glob("*.zarr"))
    monkeypatch.setattr(mip, "_free_memory", lambda: slab / mip.SLAB_MEMORY_SHARE * 0.99)
    mip_dataset(d, result_dir_name="batches", **kw)
    assert capfd.readouterr().out.count("MIPs in batches of up to") == 1
    # (nothing of the batches stays)
    names = {p.name for p in Path(d, "fits").iterdir()}
    assert {p.name for p in Path(d, "batches").iterdir()} == names
    assert contents(f"{d}/batches") == contents(f"{d}/fits")
    assert len(contents(f"{d}/fits")) == sum(axis)


@pytest.mark.parametrize(
    ("dtype", "kw"),
    [(np.float32, {}), (np.uint8, {}), (np.uint16, {"save_16bit": False}),
     (np.uint16, {"input_bbox": (0, 0, 0, 10, 80, 121)}), (np.uint16, {"parse_cluster": True})],
)  # fmt: skip
def test_batches_are_not_chosen_where_the_files_could_differ(
    tmp_path, monkeypatch, small_batches, dtype, kw
):
    d, _ = wide(tmp_path / "d", dtype)
    monkeypatch.setattr(mip, "_free_memory", lambda: 1e-9)
    monkeypatch.setattr(slurm.Slurm, "available", lambda self: True)
    ran = []
    monkeypatch.setattr(
        framework, "run_tasks", lambda i, o, t, **k: ran.extend(t) or [True] * len(list(o))
    )
    mip_dataset(d, **{"parse_cluster": False, **kw})
    assert [t.func for t in ran] == ["petakit5d.tools.mip:save_mip_zarr"]
    assert "batch_size" not in ran[0].kwargs


def test_the_batches_shrink_to_the_memory(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import petakit5d.io as pio

    # a plane of 6,000 x 9,000 in chunks of 256: a slab takes 25.7 GB
    info = SimpleNamespace(size=(512, 6000, 9000), block_size=(256, 256, 256), dtype="uint16")
    monkeypatch.setattr(pio, "get_zarr_info", lambda fn: info)
    chosen = {}
    for free in (math.nan, 64, 48, 8, 2, 0.1):
        monkeypatch.setattr(mip, "_free_memory", lambda free=free: free)
        chosen[free] = mip._batches_for_memory("a.zarr", None, (2048, 2048, 2048), "uint16")
    assert list(chosen.values()) == [
        None, None, [2048] * 3, [1024] * 3, [512] * 3, [512] * 3,
    ]  # fmt: skip


def test_each_file_is_looked_at_for_the_batches(tmp_path, capfd, monkeypatch, small_batches):
    # (a later file of another class: its batches' MIPs would have that class)
    d, _ = wide(tmp_path / "d")
    v = np.random.default_rng(4).integers(0, 60000, (10, 80, 120))
    write_zarr(v.astype(np.float32), f"{d}/Scan_CamA_ch1.zarr", block_size=(4, 8, 8))
    kw = {"axis": (1, 1, 1), "parse_cluster": False}
    mip_dataset(d, result_dir_name="fits", **kw)
    monkeypatch.setattr(mip, "_free_memory", lambda: 1e-9)
    capfd.readouterr()
    mip_dataset(d, result_dir_name="batches", **kw)
    assert capfd.readouterr().out.count("MIPs in batches of up to") == 1
    assert contents(f"{d}/batches") == contents(f"{d}/fits")
    assert len(contents(f"{d}/fits")) == 6


@pytest.mark.parametrize("change", ["box", "data"])
def test_the_batches_take_no_older_slabs(tmp_path, monkeypatch, small_batches, change):
    # MIPs in batches, their tiffs removed, then MIPs of another box or of new data
    d, _ = wide(tmp_path / "d")
    kw = {"axis": (1, 1, 1), "parse_cluster": False}
    with monkeypatch.context() as m:
        m.setattr(mip, "_free_memory", lambda: 1e-9)
        mip_dataset(d, result_dir_name="r", **kw)
        for p in Path(d, "r").glob("*.tif"):
            p.unlink()
        if change == "box":
            kw["input_bbox"] = (1, 3, 5, 9, 70, 111)
        else:
            v = np.random.default_rng(5).integers(0, 60000, (10, 80, 120)).astype(np.uint16)
            write_zarr(v, f"{d}/Scan_CamA_ch0.zarr", block_size=(4, 8, 8))
        mip_dataset(d, result_dir_name="r", **kw)
    mip_dataset(d, result_dir_name="fits", **kw)
    assert contents(f"{d}/r") == contents(f"{d}/fits")


def test_failed_batches_leave_nothing(tmp_path, monkeypatch, small_batches):
    d, _ = wide(tmp_path / "d")
    monkeypatch.setattr(mip, "_free_memory", lambda: 1e-9)
    (tmp_path / "r").mkdir()

    def fail(src, dst):
        raise OSError("no room")

    monkeypatch.setattr(mip.os, "replace", fail)
    with pytest.raises(OSError, match="no room"):
        mip.save_mip_zarr(
            f"{d}/Scan_CamA_ch0.zarr", str(tmp_path / "r/a_MIP_z.tif"), batch_size=(4, 16, 16)
        )
    assert not list((tmp_path / "r").iterdir())


# ---------------------------------------------------------------------------------------------
# where no pool starts by itself, and how many workers the memory holds
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def network24(monkeypatch, low_gates):
    monkeypatch.setattr(convert, "network_storage", lambda path, mountinfo=None: True)
    monkeypatch.setattr(threads, "available_cpus", lambda: 24)


@each_tool
def test_the_pool_is_sized_for_the_largest_file(tmp_path, monkeypatch, seen, network24, name):
    """two folders, the first with small files: a worker's memory is the second one's files'"""
    small, call, _ = tool(name, tmp_path / "small")
    call(small, "r", parse_cluster=False)
    fmt = TOOLS[name][0]
    monkeypatch.setitem(globals(), "SHAPE", (60, 400, 360))
    large = make(tmp_path / "large", fmt, fmt == "mips")
    call(large, "r", parse_cluster=False)
    call([small, large], "r2", parse_cluster=False)
    alone, big, both = (c[2] for c in seen)
    assert both >= big > 50 * alone
    # half of 2 x (2 GB + a task) x 2 workers of the large files
    monkeypatch.setattr(convert, "free_memory", lambda: 4 * (2 + big) * 1.01)
    call([small, large], "r3", parse_cluster=False)
    call([small, large], "r4", parse_cluster=False, local_worker_num=5)
    monkeypatch.setattr(convert, "free_memory", lambda: 4 * (2 + big) * 0.99)
    call([small, large], "r5", parse_cluster=False)
    assert [c[1] for c in seen[3:]] == [2, 5, 1]


@each_tool
@pytest.mark.parametrize("program", ["", None, "/opt/app/viewer", "worker", "/usr/bin/python3.12"])
def test_where_no_pool_starts_by_itself(tmp_path, monkeypatch, seen, network24, name, program):
    """in a pool's worker, and in a program that has Python built in; the number given counts"""
    from petakit5d.jobs import local

    d, call, _ = tool(name, tmp_path / "d")
    if program == "worker":
        monkeypatch.setattr(local, "worker_info", lambda: object())
    else:
        monkeypatch.setattr("sys.executable", program)
    call(d, "r", parse_cluster=False)
    call(d, "r2", parse_cluster=False, local_worker_num=3)
    pool = 12 if name == "masks" else 6
    assert [c[1] for c in seen] == [pool if program == "/usr/bin/python3.12" else 1, 3]


def test_a_function_of_the_script_starts_no_pool_by_itself(tmp_path, seen, network24):
    # (a worker can't import it: every file would fail there and be done again in this process)
    import sys

    d = make(tmp_path / "d", "zarr")
    main = sys.modules["__main__"]
    main.double_for_the_pool = double = lambda v: v * 2
    double.__module__, double.__qualname__ = "__main__", "double_for_the_pool"
    try:
        convert.zarr_to_tiff_dataset(d, result_dir_name="r", usr_fcn=double, parse_cluster=False)
    finally:
        del main.double_for_the_pool
    convert.zarr_to_tiff_dataset(d, result_dir_name="r2", parse_cluster=False)
    assert [c[1] for c in seen] == [1, 6]
