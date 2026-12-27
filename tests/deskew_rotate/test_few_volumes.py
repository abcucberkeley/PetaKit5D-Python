"""The jobs of a few large volumes (``deskew_rotate_dataset``, parity row DR2): 4 CPUs a job and 4
batches a task where the volumes still to be made are at most 16 such tasks; everything else asks
for the jobs of a call with ``cpus_per_task=1``, which is MATLAB's way. The voxels are the same,
also of a volume that a stopped call began with tasks of another size.
"""

from __future__ import annotations

import glob
import json
import os
import re
import time
from types import SimpleNamespace

import numpy as np
import pytest

from petakit5d.core import threads
from petakit5d.deskew_rotate import dataset as dd
from petakit5d.deskew_rotate import zarr as dz
from petakit5d.io import create_zarr, read_tiff, read_zarr, write_zarr
from petakit5d.jobs import framework, slurm
from petakit5d.jobs.tasks import job_process, run_record
from petakit5d.tools import mip

UUID = "11111111-2222-3333-4444-555555555555"
KW = {
    "channel_patterns": ["CamA"],
    "xy_pixel_size": 0.108,
    "dz": 0.3,
    "reverse": True,
    "zarr_file": True,
    "large_file": True,
    "batch_size": (1024, 16, 1024),
    "block_size": (64, 16, 64),
    "uuid": UUID,
}
RUN_TASKS = framework.run_tasks


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """a cluster whose jobs nobody runs: ``calls`` are run_tasks' arguments"""
    calls = []
    logs = tmp_path / "logs"
    logs.mkdir()

    def fake(inputs, outputs, tasks, **kw):
        calls.append({"inputs": list(inputs), "outputs": list(outputs), "tasks": list(tasks), **kw})
        return [True] * len(calls[-1]["outputs"])

    monkeypatch.setattr(framework, "run_tasks", fake)
    monkeypatch.setattr(
        slurm, "check_slurm_cluster", lambda *a, **k: slurm.SlurmCheck(True, "", "", str(logs))
    )
    monkeypatch.setattr(threads, "available_cpus", lambda: 8)
    for name in ("PETAKIT5D_CONFIG_FILE", "PETAKIT5D_GPU_CONFIG_FILE"):
        monkeypatch.delenv(name, raising=False)
    return calls


def volumes(folder, n, size=(29, 64, 61)):
    """n files of 4 batches, without chunks"""
    folder.mkdir()
    for k in range(n):
        create_zarr(str(folder / f"t{k:03d}_CamA.zarr"), data_size=size, block_size=(16, 16, 32))
    return str(folder) + "/"


def asked(calls, path, **kw):
    """what a call asks run_tasks for, its tasks as records"""
    dd.deskew_rotate_dataset(path, **{**KW, **kw})
    c = dict(calls.pop())
    assert not calls, "more than one round"
    c["tasks"] = [t.record() for t in c["tasks"]]
    return c


def shape(c):
    """(CPUs of the volumes' jobs, of their blocks' jobs, batches per task)"""
    kw = [t["kwargs"] for t in c["tasks"]]
    assert len({(k["cpus_per_task"], k["task_size"]) for k in kw}) == 1
    return c["cpus_per_task"], kw[0]["cpus_per_task"], kw[0]["task_size"]


@pytest.mark.parametrize("n, few", [(1, True), (16, True), (17, False)])
def test_few_volumes_have_more_cpus(tmp_path, cluster, n, few):
    path = volumes(tmp_path / "d", n)
    c = asked(cluster, path)
    assert shape(c) == ((4, 4, 4) if few else (1, 1, None))
    before = asked(cluster, path, cpus_per_task=1)
    assert shape(before) == (1, 1, None)
    if not few:
        assert c == before, "the jobs of many volumes changed"
    else:
        # nothing but the CPUs and the batches of a task
        c["cpus_per_task"] = 1
        for t in c["tasks"]:
            t["kwargs"].update(cpus_per_task=1, task_size=None)
        assert c == before


@pytest.mark.parametrize(
    "n, rows, kw, few",
    [
        (1, 1024, {}, True),  # 64 batches
        (1, 1025, {}, False),
        (4, 256, {}, True),  # 4 tasks each
        (4, 257, {}, False),
        (4, 257, {"input_bbox": (0, 1, 0, 29, 257, 61)}, True),
        (4, 512, {"resample_factor": (1, 2, 1)}, True),
        (4, 514, {"resample_factor": (1, 2, 1)}, False),
        (4, 512, {"batch_size": (1024, 32, 1024)}, True),
    ],
)
def test_volumes_of_many_batches_fill_the_cpus(tmp_path, cluster, n, rows, kw, few):
    path = volumes(tmp_path / "d", n, (29, rows, 61))
    c = asked(cluster, path, **kw)
    assert shape(c) == ((4, 4, 4) if few else (1, 1, None))
    # the count is the volume's own: its tasks of 4 batches
    task = c["tasks"][0]
    task["kwargs"].update(task_size=4, save_mip=False)
    run_record(task)
    assert (n * len(cluster.pop()["tasks"]) <= dd.FEW_TASKS) == few


def test_results_that_are_there_are_not_volumes_to_make(tmp_path, cluster):
    path = volumes(tmp_path / "d", 18)
    os.makedirs(f"{path}DSR/t003_CamA.zarr")
    assert shape(asked(cluster, path)) == (1, 1, None)
    os.makedirs(f"{path}DSR/t011_CamA.zarr")
    assert shape(asked(cluster, path)) == (4, 4, 4)


@pytest.mark.parametrize(
    "given, want",
    [
        ({"cpus_per_task": 1}, (1, 1, None)),
        ({"cpus_per_task": 2}, (2, 2, None)),
        ({"task_size": 1}, (1, 1, 1)),
        ({"cpus_per_task": 8, "task_size": 3}, (8, 8, 3)),
    ],
)
def test_given_values_are_obeyed(tmp_path, cluster, given, want):
    assert shape(asked(cluster, volumes(tmp_path / "d", 2), **given)) == want


@pytest.mark.parametrize(
    "config, few",
    [
        ({"maxJobNum": 2}, False),
        ({"maxJobNum": 3}, True),
        ({"wholeNodeJob": True}, False),
        ({"GNUparallel": True}, False),
        ({"coordinatorCompute": False}, False),
        ({"maxCPUNum": 3}, False),
        ({"maxCPUNum": 4}, True),
        ({"cpusPerTask": 1}, False),
        ({"cpusPerTask": 8}, False),
        ({"minCPUNum": 8}, False),
        ({"minCPUNum": 4}, True),
    ],
    ids=lambda v: "-".join(f"{k}_{x}" for k, x in v.items()) if isinstance(v, dict) else "",
)
def test_the_config_files_limits_hold(tmp_path, cluster, config, few):
    path = volumes(tmp_path / "d", 3)
    cfg = tmp_path / "cpu.json"
    cfg.write_text(json.dumps(config))
    c = asked(cluster, path, config_file=str(cfg))
    before = asked(cluster, path, config_file=str(cfg), cpus_per_task=1)
    if few:
        assert shape(c) == (4, 4, 4)
    else:
        assert c == before


def test_other_ways_ask_for_the_same_as_before(tmp_path, cluster):
    path = volumes(tmp_path / "d", 2)
    gpu = tmp_path / "gpu.json"
    gpu.write_text(json.dumps({"SlurmParam": "-p gpu_test --gres=gpu:1"}))
    for kw in (
        {"gpu_job": True, "gpu_config_file": str(gpu)},
        {"parse_cluster": False},
        {"large_file": False, "save_zarr": True},
    ):
        assert asked(cluster, path, **kw) == asked(cluster, path, cpus_per_task=1, **kw), kw


def test_a_caller_with_few_cpus_leaves_a_part_to_a_job(tmp_path, cluster, monkeypatch):
    path = volumes(tmp_path / "d", 2)
    monkeypatch.setattr(threads, "available_cpus", lambda: 1)
    assert shape(asked(cluster, path)) == (4, 4, None)
    # (a caller that computes nothing doesn't count)
    assert shape(asked(cluster, path, master_compute=False)) == (4, 4, 4)
    cfg = tmp_path / "cpu.json"
    cfg.write_text(json.dumps({"masterCompute": False}))
    assert shape(asked(cluster, path, config_file=str(cfg))) == (4, 4, 4)


@pytest.mark.parametrize("header", [None, "{"], ids=["none", "broken"])
def test_a_volume_that_cant_be_read_doesnt_stop_the_others(tmp_path, cluster, header):
    """(one that is still being copied, say: its own job fails)"""
    path = volumes(tmp_path / "d", 3)
    fn = f"{path}t001_CamA.zarr/.zarray"
    os.remove(fn)
    if header:
        with open(fn, "w") as f:
            f.write(header)
    c = asked(cluster, path)
    assert len(c["tasks"]) == 3 and c == asked(cluster, path, cpus_per_task=1)


@pytest.mark.parametrize("n, cpus", [(2, [4, 4, 4]), (17, [1, 2, 4])])
def test_a_volume_that_fails_gets_no_more_cpus_than_before(tmp_path, cluster, monkeypatch, n, cpus):
    """the rounds of tries; the memory grows as before"""
    calls = []

    def fails(inputs, outputs, tasks, **kw):
        calls.append(kw)
        return [False] * len(outputs)

    monkeypatch.setattr(framework, "run_tasks", fails)
    with pytest.raises(dd.DeskewRotateDatasetError, match="failed"):
        dd.deskew_rotate_dataset(volumes(tmp_path / "d", n), **KW)
    assert [c["cpus_per_task"] for c in calls] == cpus
    mem = [c["mem_allocate"] for c in calls]
    assert mem == [mem[0], 2 * mem[0], 4 * mem[0]]


def test_the_parameter_files_keep_matlabs_default(tmp_path, cluster):
    path = volumes(tmp_path / "d", 1)
    asked(cluster, path)
    with open(f"{path}DSR/parameters.json") as f:
        assert json.load(f)["cpusPerTask"] == 1


# --- the same voxels -----------------------------------------------------------------------------


def files(folder):
    """every file of a result: its zarr chunks and metadata, and the pixels of its MIPs"""
    out = {}
    for fn in sorted(glob.glob(f"{folder}/**", recursive=True, include_hidden=True)):
        name = os.path.relpath(fn, folder).replace("\\", "/")
        if os.path.isdir(fn) or name.startswith("parameters") or "zarr_flag" in name:
            continue
        with open(fn, "rb") as f:
            out[name] = f.read() if ".zarr/" in name else read_tiff(fn).tobytes()
    return out


@pytest.fixture
def blocks():
    """the framework runs the tasks of blocks here, one after another, until ``stop`` have run;
    ``ran`` are their batches"""
    ran = []
    state = {"stop": 99}

    def run(inputs, outputs, tasks, **kw):
        for t, out in zip(tasks, outputs, strict=True):
            if len(ran) < state["stop"] and not os.path.exists(out):
                ran.append([int(b) for b in t.args[0]])
                run_record(t.record())
        return [os.path.exists(out) for out in outputs]

    return ran, state, run


def one_volume(folder, ny=128):
    folder.mkdir()
    rng = np.random.default_rng(3)
    vol = rng.integers(90, 3000, (29, ny, 61), dtype=np.uint16)
    write_zarr(vol, str(folder / "t000_CamA.zarr"), block_size=(16, 16, 32))
    return str(folder) + "/"


def make(cluster, monkeypatch, path, runner, **kw):
    """the volume's task of a cluster call, run here; returns its batches per task"""
    dd.deskew_rotate_dataset(path, **{**KW, **kw})
    task = cluster.pop()["tasks"][0].record()
    with monkeypatch.context() as m:
        m.setattr(framework, "run_tasks", runner)
        m.setattr(slurm, "check_slurm_cluster", lambda *a, **k: slurm.SlurmCheck(False, "", "", ""))
        try:
            run_record(task)
        except dz.DeskewRotateZarrError as e:
            assert "Some blocks are not finished" in str(e)
    return task["kwargs"]["task_size"]


def test_the_files_are_the_same(tmp_path, cluster, blocks, monkeypatch):
    ran, _, runner = blocks
    path = one_volume(tmp_path / "d")
    assert make(cluster, monkeypatch, path, runner, dsr_dir_name="few") == 4
    assert ran == [[0, 1, 2, 3], [4, 5, 6, 7]]
    ran.clear()
    assert make(cluster, monkeypatch, path, runner, dsr_dir_name="one", cpus_per_task=1) is None
    assert ran == [[0, 1], [2, 3], [4, 5], [6, 7]]
    a, b = files(f"{path}few"), files(f"{path}one")
    assert len(a) > 8 and any(n.endswith("_MIP_z.tif") for n in a)
    assert a == b
    assert read_zarr(f"{path}few/t000_CamA.zarr").any()


@pytest.mark.parametrize("first", [{"cpus_per_task": 1}, {}], ids=["before", "few"])
def test_a_stopped_volume_goes_on_from_its_flags(tmp_path, cluster, blocks, monkeypatch, first):
    ran, state, runner = blocks
    path = one_volume(tmp_path / "d")
    make(cluster, monkeypatch, path, runner, dsr_dir_name="whole", cpus_per_task=1)
    ran.clear()
    state["stop"] = 1
    size = make(cluster, monkeypatch, path, runner, **first)
    assert not os.path.isdir(f"{path}DSR/t000_CamA.zarr")
    begun = [b for t in ran for b in t]
    assert begun == list(range(size or 2))
    state["stop"] = 99
    ran.clear()
    assert make(cluster, monkeypatch, path, runner) == size
    assert sorted(begun + [b for t in ran for b in t]) == list(range(8)), "a batch ran twice"
    assert files(f"{path}DSR") == files(f"{path}whole")


@pytest.mark.parametrize("then", ["more volumes", "a caller of 1 CPU", "no cluster"])
def test_a_volume_begun_as_one_of_few_goes_on(tmp_path, cluster, blocks, monkeypatch, then):
    """also where the second call would make tasks of another size"""
    ran, state, runner = blocks
    path = one_volume(tmp_path / "d")
    make(cluster, monkeypatch, path, runner, dsr_dir_name="whole", cpus_per_task=1)
    ran.clear()
    state["stop"] = 1
    assert make(cluster, monkeypatch, path, runner) == 4
    state["stop"] = 99
    kw = {"parse_cluster": False} if then == "no cluster" else {}
    if then == "a caller of 1 CPU":
        monkeypatch.setattr(threads, "available_cpus", lambda: 1)
    elif then == "more volumes":
        for k in range(1, 18):
            create_zarr(
                f"{path}t{k:03d}_CamA.zarr", data_size=(29, 64, 61), block_size=(16, 16, 32)
            )
    assert make(cluster, monkeypatch, path, runner, **kw) == 4
    assert ran == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert files(f"{path}DSR") == files(f"{path}whole")


@pytest.mark.parametrize("batches", [3, 5, 6, 7])
def test_a_volume_goes_on_from_its_last_task(tmp_path, cluster, blocks, monkeypatch, batches):
    """a volume's job begins with the last task, which can have fewer batches"""
    ran, _, runner = blocks
    path = one_volume(tmp_path / "d", 16 * batches)

    def last_only(inputs, outputs, tasks, **kw):
        runner(inputs[-1:], outputs[-1:], tasks[-1:])
        raise dz.DeskewRotateZarrError("Some blocks are not finished!")

    make(cluster, monkeypatch, path, last_only)
    make(cluster, monkeypatch, path, runner)
    assert sorted(b for t in ran for b in t) == list(range(batches)), "a batch ran twice"


def test_flags_of_other_calls_do_not_count(tmp_path):
    root = tmp_path / "zarr_flag"
    assert dd._begun_volumes(str(tmp_path), UUID) == {}
    for folder, flag in (
        ("a_CamA_other_01234567", "blocks_1_2.mat"),
        (f"b_CamA_{UUID}_01234567", "blocks_1_2.mat"),
        (f"c_CamA_{UUID}_01234567", "settings.json"),
        (f"d_CamA_{UUID}0_01234567", "blocks_1_2.mat"),
    ):
        (root / folder).mkdir(parents=True)
        (root / folder / flag).write_text("")
    assert dd._begun_volumes(str(tmp_path), UUID) == {"b_CamA": [(1, 2)], "c_CamA": []}


@pytest.mark.parametrize(
    "flags, few, others",
    [
        ([], 4, None),
        ([(5, 6)], None, None),
        ([(3, 4), (1, 2)], None, None),
        ([(9, 12)], 4, 4),
        ([(5, 7)], 4, 4),
        ([(1, 20)], None, None),  # (the GPU's tasks)
    ],
)
def test_a_begun_volume_keeps_its_tasks(flags, few, others):
    assert (dd._begun_task_size(flags, True), dd._begun_task_size(flags, False)) == (few, others)


def test_the_marker_of_a_job_that_failed_is_not_waited_for(tmp_path, cluster, monkeypatch):
    """a volume of one task: its job does the blocks itself, as local mode does, whose marker stays
    if they fail or the job is killed; the next try would wait until it is 3 minutes old"""
    path = one_volume(tmp_path / "d", 64)
    dd.deskew_rotate_dataset(path, **KW)
    task = cluster.pop()["tasks"][0].record()

    def fails(*a, **k):
        raise OSError("no more")

    def no_pause(seconds):
        raise AssertionError("the job waits for a marker")

    no_slurm = slurm.SlurmCheck(False, "", "", "")
    monkeypatch.setattr(slurm, "check_slurm_cluster", lambda *a, **k: no_slurm)
    monkeypatch.setattr(framework, "run_tasks", RUN_TASKS)
    monkeypatch.setattr(framework, "time", SimpleNamespace(**{**vars(time), "sleep": no_pause}))
    with job_process():
        with monkeypatch.context() as m, pytest.raises(OSError, match="no more"):
            m.setattr(mip, "save_block_mips", fails)
            run_record(task)
        assert glob.glob(f"{path}DSR/zarr_flag/*/blocks_1_4.tmp")
        run_record(task)
    assert os.path.isdir(f"{path}DSR/t000_CamA.zarr")


def test_the_help_names_the_rule():
    text = re.sub(r"\s+", " ", dd.deskew_rotate_dataset.__doc__)
    assert "few large volumes (at most 16 tasks of 4 batches) runs such tasks on 4 CPUs" in text
    assert (dd.FEW_TASKS, dd.FEW_CPUS, dd.FEW_BATCHES) == (16, 4, 4)
