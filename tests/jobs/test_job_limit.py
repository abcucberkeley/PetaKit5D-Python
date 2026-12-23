"""``maxJobNum`` of the config file in the calls that submit a job per file or volume (decon,
stitching, the microscope pipeline): at most so many of these jobs are in the queue at once, and the
jobs that they submit and wait for are not among them, so that no limit makes a call stand still.

The jobs run (``testing.slurm_run``): a call whose jobs wait for a place that the limit doesn't give
them would not end."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from petakit5d.io import read_tiff, read_zarr
from petakit5d.jobs import config, coordinator, single
from petakit5d.testing import slurm_fake
from petakit5d.testing.slurm_fake import hide_slurm
from petakit5d.testing.slurm_run import JobRunner
from petakit5d.testing.synth import (
    CounterRNG,
    beads,
    cut_tiles,
    decon_psf,
    write_stitch_tiles,
    write_tiff,
    write_zarr,
)

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

pytestmark = [
    pytest.mark.skipif(
        not sys.platform.startswith("linux"), reason="The jobs' process pools run on Linux only."
    ),
    pytest.mark.timeout(300),
]

LIMITS = pytest.mark.parametrize("limit", [1, 2])


@pytest.fixture(autouse=True)
def fresh_session(tmp_path_factory, monkeypatch):
    hide_slurm(monkeypatch, tmp_path_factory.mktemp("no_slurm"))
    for name in ("SLURM_CPUS_PER_TASK", "PETAKIT5D_RUNNER_STATE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("USER", os.environ.get("USER") or "tester")
    monkeypatch.setattr(coordinator, "coordinator_nice", lambda slurm=None: 1000)
    single.reset()
    config.clear_cache()
    yield
    single.reset()
    config.clear_cache()


@pytest.fixture
def runner(fake_slurm, tmp_path):
    r = JobRunner(fake_slurm, tmp_path)
    r.start()
    yield r
    r.end()
    # (shown with a test that fails)
    print("\n".join(x.split(" --wrap=")[0] for x in r.lines))
    print(f"ended: {r.ended}, pending: {r.pending}\n{r.output()[-8000:]}")


def config_file(root: Path, runner: JobRunner, limit: float | None, **more) -> dict[str, str]:
    """a config file with this maxJobNum (None: without one), and the job log folder"""
    values = {
        "SlurmParam": "-p cpu_test -n1 --mem-per-cpu=21418M",
        "PythonLaunchStr": runner.launch,
    }
    if limit is not None:
        values["maxJobNum"] = limit
    (root / "cpu.json").write_text(json.dumps({**values, **more}))
    (root / "logs").mkdir(exist_ok=True)
    return {"config_file": str(root / "cpu.json"), "job_log_dir": str(root / "logs")}


def same_trees(got: Path, want: Path, patterns) -> None:
    """the zarr and tiff files of the patterns are the same in both folders, bit for bit"""
    n = 0
    for pattern in patterns:
        names = sorted(p.relative_to(want) for p in want.glob(pattern))
        assert names and names == sorted(p.relative_to(got) for p in got.glob(pattern)), pattern
        for x in names:
            read = read_zarr if x.suffix == ".zarr" else read_tiff
            a, b = np.asarray(read(str(got / x))), np.asarray(read(str(want / x)))
            assert a.dtype == b.dtype and np.array_equal(a, b), x
            n += 1
    assert n


# --- deconvolution --------------------------------------------------------------------------------


def volume_name(t: int) -> str:
    return (
        "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_"
        f"000x_000y_000z_{t:04d}t"
    )


def decon_data(root: Path, n: int, zarr: bool) -> Path:
    data = root / "data"
    data.mkdir(parents=True)
    for t in range(n):
        size = (32, 48, 40)
        pos = CounterRNG(30 + t, "job_limit").uniform((8, 3)) * (np.array(size) - 8) + 4
        im = np.floor(beads(size, pos, (2.0, 1.5), 1000.0, 100.0) + np.float32(0.5))
        if zarr:
            write_zarr(str(data / f"{volume_name(t)}.zarr"), im.astype(np.uint16), (8, 16, 8))
        else:
            write_tiff(str(data / f"{volume_name(t)}.tif"), im.astype(np.uint16))
    psf = np.floor(decon_psf((15, 15, 15), (1.5, 1.2)) + np.float32(0.5)).astype(np.uint16)
    write_tiff(str(root / "PSF.tif"), psf)
    return data


def decon(root: Path, **kw) -> None:
    from petakit5d.decon.dataset import decon_dataset

    args = {
        "channel_patterns": ["CamA_ch0"], "psf_fullpaths": [str(root / "PSF.tif")],
        "xy_pixel_size": 0.108, "dz": 0.2, "dz_psf": 0.2, "gpu_job": False,
    }  # fmt: skip
    decon_dataset([str(root / "data") + "/"], **{**args, **kw})


IN_PLACE = {
    "zarr_file": True, "save_zarr": True, "large_file": True, "large_method": "inplace",
    "batch_size": (16, 32, 24), "block_size": (8, 16, 8),
}  # fmt: skip


@LIMITS
def test_decon_of_files(tmp_path, runner, limit):
    (tmp_path / "local").mkdir()
    data = decon_data(tmp_path, 5, zarr=False)
    decon(tmp_path, parse_cluster=False, result_dir_name="local")
    runner.result = lambda a, nth: f"{data}/decon/{volume_name(a - 1)}.tif"
    decon(tmp_path, result_dir_name="decon", **config_file(tmp_path, runner, limit))
    assert len(runner.lines) == 5 and runner.most == limit
    same_trees(data / "decon", data / "local", ["*.tif", "MIPs/*.tif"])


def test_decon_without_a_limit(tmp_path, runner):
    data = decon_data(tmp_path, 4, zarr=False)
    runner.result = lambda a, nth: f"{data}/matlab_decon/{volume_name(a - 1)}.tif"
    decon(tmp_path, **config_file(tmp_path, runner, None))
    assert len(runner.lines) == 4 and runner.most == 4


@LIMITS
def test_decon_with_several_files_per_job(tmp_path, runner, limit):
    data = decon_data(tmp_path, 5, zarr=False)
    runner.result = lambda a, nth: f"{data}/matlab_decon/{volume_name(min(a, 4))}.tif"
    decon(tmp_path, task_batch_num=2, **config_file(tmp_path, runner, limit))
    # (three jobs: files 1 and 2, 3 and 4, 5)
    assert [runner.array_id(k) for k in range(3)] == [1, 3, 5] and len(runner.lines) == 3
    assert runner.most <= limit
    assert len(list(data.glob("matlab_decon/*.tif"))) == 5


@LIMITS
@pytest.mark.parametrize("computes", [True, False], ids=["computing", "only waiting"])
def test_decon_in_place_whose_jobs_wait_for_block_jobs(tmp_path, runner, limit, computes):
    """each volume's job submits block jobs, at most as many as the limit too, and waits for them;
    with coordinatorCompute false it does nothing else"""
    data = decon_data(tmp_path, 3, zarr=True)
    decon(tmp_path, parse_cluster=False, result_dir_name="local", **IN_PLACE)
    runner.result = lambda a, nth: f"{data}/decon/{volume_name(a - 1)}.zarr"
    cfg = config_file(tmp_path, runner, limit, coordinatorCompute=computes)
    decon(tmp_path, result_dir_name="decon", **IN_PLACE, **cfg)
    own = [runner.own(k) for k in range(len(runner.lines))]
    assert sum(own) == 3 and runner.most == limit
    if not computes:  # (the block jobs)
        assert len(own) - sum(own) >= 3
    same_trees(data / "decon", data / "local", ["*.zarr", "MIPs/*.tif"])


# --- stitching ------------------------------------------------------------------------------------

STITCHED = "Scan_Iter_{:04d}_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs"
PX = 0.108


@LIMITS
def test_stitching_whose_jobs_wait_for_block_jobs(tmp_path, runner, limit):
    """volumes of 30 batches or more: their jobs submit block jobs and only wait for them"""
    from petakit5d.stitch.dataset import stitch_dataset

    gt = CounterRNG(1, "gt").integers(1000, 60000, (32, 100, 120), dtype=np.uint16)
    starts = [(0, 0, 0), (0, 36, 0), (0, 0, 48), (0, 36, 48)]
    data = tmp_path / "data"
    data.mkdir()
    for it in range(3):
        tiles = cut_tiles(gt, starts, (32, 64, 72), (PX, PX, PX))
        csv = write_stitch_tiles(str(data), tiles, iter=it)[1]
    args = {
        "dsr": True, "xy_pixel_size": PX, "axis_order": "x,y,z", "xcorr_shift": False,
        "channel_patterns": ("CamA_ch0",), "primary_ch": "CamA_ch0", "master_compute": False,
        "batch_size": (16, 20, 20), "block_size": (16, 20, 20),
        # (no volume waits for the first one's stitch information, as with 'primaryFirst')
        "xcorr_mode": "primary",
    }  # fmt: skip
    stitch_dataset(f"{data}/", str(csv), parse_cluster=False, result_dir_name="local", **args)
    runner.result = lambda a, nth: f"{data}/stitched/{STITCHED.format(a - 1)}.zarr"
    cfg = config_file(tmp_path, runner, limit, coordinatorCompute=False)
    stitch_dataset(f"{data}/", str(csv), result_dir_name="stitched", **args, **cfg)
    own = [runner.own(k) for k in range(len(runner.lines))]
    assert sum(own) == 3 and runner.most == limit
    assert len(own) - sum(own) >= 3, "no block jobs"
    same_trees(data / "stitched", data / "local", ["*.zarr"])


# --- the pipeline ---------------------------------------------------------------------------------


def pipeline_data(root: Path, sub: str, n: int = 2) -> tuple[str, str]:
    """n time points of two tiles that overlap in y, and their image list"""
    data = root / sub
    data.mkdir(parents=True)
    for it in range(n):
        size = (24, 56, 40)
        pos = CounterRNG(it, "limit").uniform((8, 3)) * (np.array(size) - 8) + 4
        vol = np.floor(beads(size, pos, 1.5, 2000.0, 200.0)).astype(np.uint16)
        tiles = cut_tiles(vol, [(0, 0, 0), (0, 20, 0)], (24, 36, 40), (PX * 2, PX, PX))
        csv = write_stitch_tiles(str(data), tiles, iter=it)[1]
    return f"{data}/", str(csv)


def pipeline(paths, csvs, **kw) -> None:
    from petakit5d.pipeline.automatic import automatic_processing

    args = {
        "channel_patterns": ("CamA_ch0",), "dz": 0.3, "xy_pixel_size": PX, "skew_angle": 32.45,
        "reverse": True, "stitch": True, "axis_order": "-x,y,z", "image_list_fullpaths": csvs,
        "master_compute": False, "streaming": False,
    }  # fmt: skip
    automatic_processing(paths, **{**args, **kw})


@LIMITS
@pytest.mark.parametrize("streaming", [False, True], ids=["", "streaming"])
def test_the_pipeline(tmp_path, runner, limit, streaming, monkeypatch):
    """two datasets, each with the deskew jobs of four files and a stitching job, which submits
    jobs of its own; while streaming, a stitching job waits for tiles whose deskew has no job yet"""
    from petakit5d.pipeline import automatic

    local = [pipeline_data(tmp_path / "local", s) for s in ("a", "b")]
    pipeline([d for d, _ in local], [c for _, c in local], parse_cluster=False)
    mine = [pipeline_data(tmp_path / "jobs", s) for s in ("a", "b")]

    def result(a: int, nth: int):
        # (the files are numbered dataset by dataset; a stitching job has its first file's number)
        d = tmp_path / "jobs" / "ab"[(a - 1) // 4]
        if nth:
            return [f"{d}/matlab_stitch/{STITCHED.format(it)}.zarr" for it in range(2)]
        return f"{d}/DSR/{sorted(p.name for p in d.glob('*.tif'))[(a - 1) % 4]}"

    runner.result = result
    monkeypatch.setattr(automatic, "_pause", lambda s: None)
    kw = {"streaming": True, "min_modify_time": 0, "max_modify_time": 0.02, "max_wait_loop_num": 1,
          } if streaming else {}  # fmt: skip
    pipeline([d for d, _ in mine], [c for _, c in mine], **kw,
             **config_file(tmp_path, runner, limit))  # fmt: skip
    assert sum(runner.own(k) for k in range(len(runner.lines))) == 10
    for s in ("a", "b"):
        same_trees(tmp_path / "jobs" / s, tmp_path / "local" / s,
                   ["DSR/*.tif", "DSR/MIPs/*.tif", "matlab_stitch/*.zarr"])  # fmt: skip
    # (a deskew job may go out beside the stitching jobs that wait for its tile)
    assert limit <= runner.most <= limit + streaming


def test_the_limit_of_a_config_file(tmp_path):
    fn = tmp_path / "c.json"
    for text, want in (("{}", math.inf), ('{"maxJobNum": 3}', 3), ('{"MaxJobNum": 0}', 1),
                       ('{"maxJobNum": []}', math.inf), ('{"maxJobNum": 1e3}', 1000)):  # fmt: skip
        fn.write_text(text)
        assert config.job_limit(str(fn)) == want
    assert config.job_limit("") == math.inf


def test_a_silent_squeue_holds_the_submissions_back_for_minutes_only(monkeypatch, capsys):
    """the limit goes by the loop's own count after NO_VIEW_TIME, with one line; an answer starts
    anew"""
    from types import SimpleNamespace

    from petakit5d.jobs import runner

    clock, answer = [1000.0], [None]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    r = runner.ClusterRunners.__new__(runner.ClusterRunners)
    r.max_job, r.bs, r.call, r._approved, r._no_view = 2, 1, SimpleNamespace(n=9), 0, [0.0, 0.0]
    monkeypatch.setattr(r, "_call_jobs", lambda: answer[0])
    monkeypatch.setattr(r, "names", lambda: set())
    assert r._at_job_limit()
    clock[0] += runner.NO_VIEW_TIME - 1
    assert r._at_job_limit() and capsys.readouterr().out == ""
    clock[0] += 2
    assert not r._at_job_limit() and not r._at_job_limit()
    assert capsys.readouterr().out.count("squeue --me hasn't answered for 5 minutes") == 1
    answer[0] = {"1": ("R", 1), "2": ("PD", 2)}
    assert r._at_job_limit()
    answer[0] = None
    assert r._at_job_limit(), "The time starts again after an answer."
