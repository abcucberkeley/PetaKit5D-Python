"""What a cluster call does without the options its jobs need: the config files of the environment
(``PETAKIT5D_CONFIG_FILE``, ``PETAKIT5D_GPU_CONFIG_FILE``), the warnings of jobs that go out without
a config file or without a GPU request, and the warning of a call that ends without its results."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import pytest

from petakit5d.core import memory
from petakit5d.jobs import config, single
from petakit5d.jobs.framework import run_tasks
from petakit5d.jobs.single import submit_single_job
from petakit5d.jobs.tasks import Task
from petakit5d.testing import slurm_fake
from petakit5d.testing.slurm_fake import hide_slurm

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")

NO_CONFIG, NO_GPU = "petakit5d:jobs:noConfigFile", "petakit5d:jobs:noGPURequest"


@pytest.fixture(autouse=True)
def fresh_session(tmp_path_factory, monkeypatch):
    hide_slurm(monkeypatch, tmp_path_factory.mktemp("no_slurm"))
    single.reset()
    config.clear_cache()
    yield
    single.reset()
    config.clear_cache()


def write_config(path: Path, param: str, **more) -> str:
    path.write_text(json.dumps({"SlurmParam": param, **more}))
    return str(path)


def warned(record) -> list[str]:
    # (not the ResourceWarnings of the tasks' files)
    return [w.message.identifier for w in record if hasattr(w.message, "identifier")]


def make_tasks(folder: Path, n: int) -> tuple[list[str], list[str], list[Task]]:
    """tasks whose outputs are there but for the call's first look, so that a call ends soon"""
    (folder / "in.txt").write_text("x")
    outs = [str(folder / f"o_{k}.txt") for k in range(n)]
    return [str(folder / "in.txt")] * n, outs, [Task("builtins:open", [o, "w"]) for o in outs]


def run(folder: Path, n: int = 2, **kw) -> list[str]:
    """the identifiers of the warnings of a cluster call whose jobs never run (the master does)"""
    (folder / "logs").mkdir(exist_ok=True)
    args = {"query_interval": 0.1, "unit_wait_time": 0, "job_log_dir": str(folder / "logs"), **kw}
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert all(run_tasks(*make_tasks(folder, n), **args))
    return warned(record)


def single_job(folder: Path, task_id: int = 1, **kw) -> list[str]:
    (folder / "logs").mkdir(exist_ok=True)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        task = Task("builtins:open", [str(folder / f"s_{task_id}.txt"), "w"])
        submit_single_job(task, -1, task_id, job_log_dir=str(folder / "logs"), **kw)
    return warned(record)


@pytest.mark.parametrize(
    ("param", "asks"),
    [
        ("-p gpu8 --gres=gpu:1", True),
        ("--gres gpu:a100:2 -p gpu8", True),
        ("--gres=lscratch:10,gpu", True),
        ("--gpus=1", True),
        ("--gpus 1", True),
        ("-G 1", True),
        ("-G1", True),
        ("--gpus-per-node=a100:1", True),
        ("--gpus-per-task=1", True),
        ("--tres-per-task=cpu:4,gres/gpu:1", True),
        ("--gres=shard:1", True),
        ("-p gpu8 --qos gpu_normal -n1", False),
        ("-C gpu --cpus-per-gpu=4 --mem-per-gpu=10G", False),
        ("--gpu-bind=closest", False),
        ("--gres=lscratch:10", False),
        ("", False),
    ],
)
def test_which_options_ask_for_a_gpu(tmp_path, param, asks):
    assert config.asks_for_gpu(write_config(tmp_path / "c.json", param)) is asks
    assert config.asks_for_gpu({"SlurmConstraint": param}) is asks
    assert config.asks_for_gpu({"SlurmParam": "-p a", "SlurmAlternatives": [{"SlurmParam": param}]}
                               ) is asks  # fmt: skip


def test_the_config_file_of_gpu_jobs(tmp_path, monkeypatch):
    """the given GPU file, the environment's, the CPU file if it asks for a GPU, else none"""
    cpu = write_config(tmp_path / "cpu.json", "-p cpu_queue")
    both = write_config(tmp_path / "both.json", "-p all --gpus=1")
    gpu = write_config(tmp_path / "gpu.json", "-p gpu8 --gres=gpu:1")
    assert config.gpu_config(gpu, both) == gpu
    assert config.gpu_config("", both) == both and config.gpu_config("", cpu) == ""
    assert config.gpu_config("", "") == ""
    monkeypatch.setenv(config.CONFIG_FILE_VARIABLE, both)
    assert config.gpu_config("", "") == both and config.gpu_config("", cpu) == ""
    monkeypatch.setenv(config.GPU_CONFIG_FILE_VARIABLE, gpu)
    assert config.gpu_config("", both) == gpu and config.gpu_config(both, cpu) == both


def test_a_missing_file_of_the_environment_is_named(monkeypatch, tmp_path):
    monkeypatch.setenv(config.CONFIG_FILE_VARIABLE, str(tmp_path / "none.json"))
    with pytest.raises(FileNotFoundError, match="which PETAKIT5D_CONFIG_FILE names"):
        config.default_config_file()
    assert config.cluster_config_value("", "memPerCPU", 5) == 5


def test_the_environment_config_is_for_calls_that_give_none(tmp_path, fake_slurm, monkeypatch):
    mine = write_config(tmp_path / "mine.json", "-p of_the_environment")
    given = write_config(tmp_path / "given.json", "-p given")
    monkeypatch.setenv(config.CONFIG_FILE_VARIABLE, mine)
    for kw, part in (
        ({}, "of_the_environment"), ({"config_file": given}, "given"),
        ({"slurm_param": "-p own"}, "own"),
    ):  # fmt: skip
        folder = tmp_path / part
        folder.mkdir()
        n = len(fake_slurm.calls("sbatch"))
        assert run(folder, **kw) == []
        lines = fake_slurm.calls("sbatch")[n:]
        assert lines and all(f" -p {part} " in x for x in lines)
    assert config.cluster_config_value("", "SlurmParam", "") == "-p of_the_environment"
    # a local call doesn't look at it
    monkeypatch.setenv(config.CONFIG_FILE_VARIABLE, str(tmp_path / "none.json"))
    (tmp_path / "local").mkdir()
    assert run(tmp_path / "local", parse_cluster=False) == []


def test_the_calls_own_constraint_and_places_go_before_the_environments(tmp_path, monkeypatch):
    """the file's other values hold; its own places are not those of the call's constraint"""
    from petakit5d.jobs import framework

    entry = {"SlurmParam": "-p of_the_file"}
    mine = write_config(
        tmp_path / "mine.json", "-p env", SlurmConstraint="-C old", SlurmAlternatives=[entry]
    )
    monkeypatch.setenv(config.CONFIG_FILE_VARIABLE, mine)
    seen = []

    class SeenError(Exception):
        pass

    def derived(s):
        others = s["slurm_alternatives"]
        seen.append((s["slurm_param"], s["slurm_constraint"], others and list(others)))
        raise SeenError

    monkeypatch.setattr(framework, "_derived_settings", derived)
    places = [{"SlurmParam": "-p of_the_call"}]
    calls = (
        {}, {"slurm_alternatives": []}, {"slurm_alternatives": ()}, {"slurm_alternatives": {}},
        {"slurm_constraint": "-C new"}, {"slurm_constraint": "-C new", "slurm_alternatives": []},
        {"slurm_alternatives": places},
        {"slurm_constraint": "-C new", "slurm_alternatives": places},
        # (a given file still overrides the call, as MATLAB's)
        {"slurm_constraint": "-C new", "config_file": mine},
    )  # fmt: skip
    for kw in calls:
        with pytest.raises(SeenError):
            run_tasks(*make_tasks(tmp_path, 1), parse_cluster=True, **kw)
    assert seen == [
        *[("-p env", "-C old", [entry])] * 4, *[("-p env", "-C new", None)] * 2,
        ("-p env", "-C old", places),
        ("-p env", "-C new", places), ("-p env", "-C old", [entry]),
    ]  # fmt: skip


def test_jobs_without_a_config_file_are_warned_of_once(tmp_path, fake_slurm):
    assert run(tmp_path) == [NO_CONFIG]
    assert "--mem" not in fake_slurm.calls("sbatch")[0]
    (tmp_path / "again").mkdir()
    assert run(tmp_path / "again") == [] and single_job(tmp_path) == []
    config.clear_cache()
    assert single_job(tmp_path, 2) == [NO_CONFIG] and single_job(tmp_path, 3) == []


def test_no_such_warning_where_the_options_are_given(tmp_path, fake_slurm, monkeypatch):
    assert single_job(tmp_path, 1, slurm_param="-p cpu_queue") == []
    cfg = write_config(tmp_path / "c.json", "-p cpu_queue")
    assert single_job(tmp_path, 2, config_file=cfg) == []
    monkeypatch.setenv("SBATCH_MEM_PER_CPU", "4G")
    assert single_job(tmp_path, 3) == []


def test_no_such_warning_without_slurm(tmp_path):
    assert run(tmp_path) == [] and run(tmp_path, gpu_job=True) == []


def test_gpu_jobs_that_ask_for_no_gpu(tmp_path, fake_slurm, monkeypatch):
    cpu = write_config(tmp_path / "cpu.json", "-p cpu_queue")
    gpu = write_config(tmp_path / "gpu.json", "-p gpu8 --gres=gpu:1")

    def ids(k, **kw):
        (tmp_path / f"r{k}").mkdir()
        return run(tmp_path / f"r{k}", gpu_job=True, **kw)

    # (one warning for a call without a config file, not that of CPU jobs too)
    assert ids(0) == [NO_GPU] and ids(1, config_file=cpu) == [NO_GPU]
    assert ids(2, config_file=gpu) == [] and ids(3, slurm_param="-p gpu8 --gpus=1") == []
    # (one call can run the framework once per folder and pattern: the same is said once)
    assert ids("again", config_file=cpu) == []
    monkeypatch.setenv("SBATCH_GRES", "gpu:1")
    assert ids(4, config_file=cpu) == []


def test_a_gpu_request_that_the_calls_own_options_replace(tmp_path, fake_slurm, monkeypatch):
    """the environment's file asks for the GPU in its constraint, which the call's own replaces: the
    warning is of what the jobs get"""
    gpu = write_config(tmp_path / "gpu.json", "-p gpu8", SlurmConstraint="--gres=gpu:1")
    monkeypatch.setenv(config.GPU_CONFIG_FILE_VARIABLE, gpu)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config.warn_no_gpu(gpu)  # (the file by itself asks for one)
    assert run(tmp_path, gpu_job=True, slurm_constraint="-C big") == [NO_GPU]
    call = fake_slurm.calls("sbatch")[0]
    assert "-C big" in call and "--gres" not in call


def test_results_not_made_are_a_warning_too(tmp_path, capsys):
    from petakit5d.pipeline import datasets

    results = [str(tmp_path / f"vol_{k}.tif") for k in range(3)]
    Path(results[1]).write_text("x")
    with pytest.warns(single.SingleJobWarning) as record:
        single.report_not_made("The call ends", results, "/logs/a.err")
    assert warned(record) == ["petakit5d:jobs:resultsNotMade"]
    line = "The call ends: 2 results not made: vol_0, vol_2"
    assert str(record[0].message) == f"{line} (the errors of failed jobs are in /logs)"
    assert line + "\n" in capsys.readouterr().out
    with pytest.warns(single.SingleJobWarning, match="vol_2$"):
        single.report_not_made("The call ends", results, "", jobs=False)
    # (what pk5d ends with exit status 1 by: parity row TL1)
    n = datasets.failed_calls()
    with pytest.warns(single.SingleJobWarning):
        single.report_not_made("The call ends", results, "", jobs=False)
    assert datasets.failed_calls() == n + 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        single.report_not_made("The call ends", results[1:2], "/logs/a.err")
    assert datasets.failed_calls() == n + 1


def test_a_process_that_computes_too_says_so(tmp_path, fake_slurm, capsys):
    for n, line in ((2, "This process computes tasks too, on "),
                    (1, "This process computes the one task itself, on ")):  # fmt: skip
        (tmp_path / str(n)).mkdir()
        run(tmp_path / str(n), n, slurm_param="-p a")
        out = capsys.readouterr().out
        assert out.count("This process computes") == out.count(line) == 1


def test_a_coordinating_job_does_not(tmp_path, fake_slurm, capsys, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    # (not SLURM_MEM_PER_NODE, which only Linux reads: a computer of less than a task's 20.9 GB)
    monkeypatch.setattr(memory, "get_system_memory", lambda: 400.0)
    run(tmp_path, slurm_param="-p a")
    assert "This process computes" not in capsys.readouterr().out
