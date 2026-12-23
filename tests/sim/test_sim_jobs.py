"""What the SIM functions ask Slurm for (their configuration files, the warning of GPU jobs without
a GPU request), what they say when they run on the CPU although a GPU was asked for, and the OTF
that the files of a call share."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from petakit5d import matlab
from petakit5d.cli import main as cli
from petakit5d.gpu import device
from petakit5d.gpu.device import GPUFallbackWarning
from petakit5d.io import read_tiff
from petakit5d.jobs import config, framework, tasks
from petakit5d.pipeline import datasets
from petakit5d.sim import _call, automatic, otf, synthetic
from petakit5d.sim.dataset import (
    _job_config,
    deskew_phases_dataset,
    rotate_3d_dataset,
    sim_recon_dataset,
)
from petakit5d.sim.file import sim_recon_file
from petakit5d.testing import slurm_fake
from petakit5d.testing.slurm_fake import hide_slurm
from petakit5d.testing.synth import write_tiff

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

needs_shell = pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")
NO_GPU = "petakit5d:jobs:noGPURequest"  # (the framework's)
BEADS = [(2.5, 8.2, 7.1, 900.0), (4.0, 17.3, 21.6, 1400.0), (6.2, 25.4, 9.8, 1100.0)]


@pytest.fixture(autouse=True)
def fresh(tmp_path_factory, monkeypatch):
    hide_slurm(monkeypatch, tmp_path_factory.mktemp("no_slurm"))
    for v in ("SBATCH_GRES", "SBATCH_GPUS", "SBATCH_GPUS_PER_NODE", "SBATCH_GPUS_PER_TASK"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(automatic, "_PAUSE", 0.05)
    config.clear_cache()
    yield
    config.clear_cache()


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(device, "_count", device.GPUCount(0, 0, "CuPy is not installed."))


@pytest.fixture
def otfs(monkeypatch):
    """the PSF files whose OTF was computed"""
    made, real = [], otf.sim_psf_to_otf

    def spy(psf, **kw):
        made.append(os.path.basename(psf))
        return real(psf, **kw)

    monkeypatch.setattr(otf, "sim_psf_to_otf", spy)
    return made


def files(folder: Path, names=("a_CamA", "b_CamA"), psfs=("psf",)) -> list[str]:
    """raw files of one content, and PSFs; the PSFs' paths"""
    folder.mkdir(exist_ok=True)
    raw = synthetic.phase_stack((6, 28, 26), BEADS)
    for n in names:
        write_tiff(folder / f"{n}.tif", raw)
    for k, n in enumerate(psfs):
        write_tiff(folder / f"{n}.tif", synthetic.phase_psf((7 + 2 * k, 24, 22)))
    return [str(folder / f"{n}.tif") for n in psfs]


def write_config(path: Path, param: str, **more) -> str:
    path.write_text(json.dumps({"SlurmParam": param, "queryInterval": 0.1, **more}))
    return str(path)


def jobs_make(slurm, folder: Path, patterns=("CamA",), results="sim_recon") -> None:
    """the next jobs' first look at the queue shows them running, and all results (empty) made"""
    out = folder / results
    out.mkdir(exist_ok=True)
    tail = "_recon.tif" if results == "sim_recon" else ".tif"
    outs = [str(out / f"{n}_{p}{tail}") for p in patterns for n in "ab"]
    slurm.clear_calls()
    for job in range(1000, 1004):
        for batch in (1, 2):
            slurm.set_job_states(f"{job}_{batch}", ["R", "done"], outs)


def warned(record, kind=None) -> list:
    return [
        w.message.identifier if kind is None else str(w.message)
        for w in record
        if (hasattr(w.message, "identifier") if kind is None else w.category is kind)
    ]


@contextlib.contextmanager
def all_warnings():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        yield record


# ---------------------------------------------------------------------------------------------
# what the jobs ask for (parity row R9)
# ---------------------------------------------------------------------------------------------


@needs_shell
@pytest.mark.parametrize("wrapper", ["dataset", "matlab", "automatic"])
def test_reconstruction_jobs_get_the_gpu_file_s_options(tmp_path, fake_slurm, no_gpu, wrapper):
    """the GPU, partition, cores and memory of the GPU file; without it (the first commit of these
    functions) the jobs asked for nothing but CPUs"""
    d = tmp_path / "data"
    psfs = files(d)
    cpu = write_config(tmp_path / "cpu.json", "-p cpu_queue --mem-per-cpu=21418M")
    gpu = write_config(tmp_path / "gpu.json", "-p gpu8 --gres=gpu:1 --mem-per-cpu=8000M",
                       minCPUNum=8, maxCPUNum=8)  # fmt: skip
    kw = {"channel_patterns": ["CamA"]}
    jobs_make(fake_slurm, d)
    with all_warnings() as rec:
        if wrapper == "dataset":
            sim_recon_dataset(str(d), psfs, config_file=cpu, gpu_config_file=gpu, **kw)
        elif wrapper == "matlab":
            matlab.simRecon_data_wrapper(
                str(d), psfs, "ChannelPatterns", ["CamA"], "configFile", cpu, "GPUConfigFile", gpu,
            )  # fmt: skip
        else:
            automatic.sim_recon_automatic_processing(
                str(d), psfs=psfs, deskew=False, config_file=cpu, gpu_config_file=gpu, **kw
            )
    lines = fake_slurm.calls("sbatch")
    assert len(lines) == 1 and NO_GPU not in warned(rec)
    assert " -p gpu8 --gres=gpu:1 --mem-per-cpu=8000M " in lines[0]
    assert "--cpus-per-task=8 " in lines[0] and "--exclusive" not in lines[0]


@needs_shell
def test_the_other_steps_jobs_get_the_config_file(tmp_path, fake_slurm):
    d = tmp_path / "data"
    files(d)
    cpu = write_config(tmp_path / "cpu.json", "-p cpu_queue --mem-per-cpu=21418M", maxCPUNum=4)
    kw = {"channel_patterns": ["CamA"], "config_file": cpu}
    for step, folder in ((lambda: deskew_phases_dataset(str(d), 0.108, 0.3, **kw), "DS"),
                         (lambda: rotate_3d_dataset(str(d), 0.108, 0.3, **kw), "Rotated"),
                         (lambda: automatic.sim_recon_automatic_processing(
                             str(d), recon=False, **kw), "DS")):  # fmt: skip
        shutil.rmtree(d / "DS", ignore_errors=True)
        jobs_make(fake_slurm, d, results=folder)
        with all_warnings() as rec:
            step()
        lines = fake_slurm.calls("sbatch")
        assert lines and NO_GPU not in warned(rec)
        assert all(" -p cpu_queue --mem-per-cpu=21418M " in x for x in lines)
        assert all("--cpus-per-task=4 " in x and "gres" not in x for x in lines)


@needs_shell
@pytest.mark.parametrize("wrapper", ["dataset", "automatic"])
def test_gpu_jobs_without_a_gpu_request_are_warned_of(tmp_path, fake_slurm, no_gpu, monkeypatch,
                                                      wrapper):  # fmt: skip
    """once, by the framework, although every pattern sends jobs"""
    d = tmp_path / "data"
    psfs = files(d, names=("a_CamA", "b_CamA", "a_CamB", "b_CamB"), psfs=("p", "q"))
    cpu = write_config(tmp_path / "cpu.json", "-p cpu_queue --mem-per-cpu=21418M")
    both = write_config(tmp_path / "both.json", "-p all --gres=gpu:1")

    def go(**kw):
        shutil.rmtree(d / "sim_recon", ignore_errors=True)
        kw = {"channel_patterns": ["CamA", "CamB"], **kw}
        jobs_make(fake_slurm, d, ("CamA", "CamB"))
        with all_warnings() as rec:
            if wrapper == "dataset":
                sim_recon_dataset(str(d), psfs, **kw)
            else:
                automatic.sim_recon_automatic_processing(str(d), psfs=psfs, deskew=False, **kw)
        text = [str(w.message) for w in rec if getattr(w.message, "identifier", "") == NO_GPU]
        return text, fake_slurm.calls("sbatch")

    # the CPU file's partition and memory all the same: the jobs run, on the CPU
    text, lines = go(config_file=cpu)
    assert len(text) == 1 and "cpu.json has no such option; add --gres=gpu:1" in text[0]
    assert lines and all(" -p cpu_queue --mem-per-cpu=21418M " in x for x in lines)
    # one file for all jobs that asks for a GPU is enough
    text, lines = go(config_file=both)
    assert text == [] and lines and all(" --gres=gpu:1 " in x for x in lines)
    text, lines = go(use_gpu=False, config_file=cpu)
    assert text == [] and lines
    assert go(parse_cluster=False) == ([], [])
    monkeypatch.setenv("SBATCH_GRES", "gpu:1")
    assert go(config_file=cpu)[0] == []


@needs_shell
def test_gpu_jobs_without_any_config_file(tmp_path, fake_slurm, no_gpu):
    d = tmp_path / "data"
    psfs = files(d)
    # (the call ends once its results are there: made by the job here)
    jobs_make(fake_slurm, d)
    with all_warnings() as rec:
        assert all(sim_recon_dataset(str(d), psfs, channel_patterns=["CamA"]))
    text = [str(w.message) for w in rec if getattr(w.message, "identifier", "") == NO_GPU]
    assert len(text) == 1 and "GPU jobs need a gpu_config_file on a cluster" in text[0]


def test_no_such_warning_without_slurm(tmp_path, no_gpu):
    psfs = files(tmp_path / "data")
    with all_warnings() as rec:
        assert all(sim_recon_dataset(str(tmp_path / "data"), psfs, channel_patterns=["CamA"]))
    assert NO_GPU not in warned(rec) and len(warned(rec, GPUFallbackWarning)) == 1


def test_a_config_file_that_is_not_there_is_an_error(tmp_path, no_gpu):
    psfs = files(tmp_path / "data")
    with pytest.raises(FileNotFoundError, match="none.json"):
        sim_recon_dataset(
            str(tmp_path / "data"), psfs, channel_patterns=["CamA"],
            gpu_config_file=str(tmp_path / "none.json"),
        )  # fmt: skip


@needs_shell
def test_the_environment_s_config_files_are_for_calls_that_give_none(tmp_path, fake_slurm, no_gpu,
                                                                     monkeypatch):  # fmt: skip
    d = tmp_path / "data"
    psfs = files(d)
    cpu = write_config(tmp_path / "cpu.json", "-p cpu_queue")
    monkeypatch.setenv(config.CONFIG_FILE_VARIABLE, cpu)
    for gpu, param, n in ((None, "-p cpu_queue", 1), ("gpu.json", "-p gpu8 --gres=gpu:1", 0)):
        if gpu:
            monkeypatch.setenv(config.GPU_CONFIG_FILE_VARIABLE, write_config(tmp_path / gpu, param))
        shutil.rmtree(d / "sim_recon", ignore_errors=True)
        jobs_make(fake_slurm, d)
        with all_warnings() as rec:
            sim_recon_dataset(str(d), psfs, channel_patterns=["CamA"])
        lines = fake_slurm.calls("sbatch")
        assert len(lines) == 1 and f" {param} " in lines[0] and warned(rec).count(NO_GPU) == n


def test_the_choice_of_the_config_file_is_the_decon_s(tmp_path, monkeypatch):
    """gpu_config_file, the environment's GPU file, a config_file (or the environment's) that asks
    for a GPU; else the CPU jobs' file. CPU reconstructions never get a GPU file"""
    names = ("gpu", "env_gpu", "both", "cpu", "env_cpu", "env_both")
    f = {
        n: write_config(tmp_path / f"{n}.json", "-p a" + " --gres=gpu:1" * ("cpu" not in n))
        for n in names
    }
    for env_gpu in ("", f["env_gpu"]):
        for env in ("", f["env_cpu"], f["env_both"]):
            monkeypatch.setenv(config.GPU_CONFIG_FILE_VARIABLE, env_gpu)
            monkeypatch.setenv(config.CONFIG_FILE_VARIABLE, env)
            for gpu in ("", f["gpu"]):
                for cfg in ("", f["both"], f["cpu"]):
                    chosen = _job_config(True, True, cfg, gpu)
                    assert chosen == (config.gpu_config(gpu, cfg) or cfg or env)
                    assert config.asks_for_gpu(chosen) == bool(config.gpu_config(gpu, cfg))
                    assert _job_config(False, True, cfg, gpu) == cfg
                    assert _job_config(True, False, cfg, gpu) == cfg


@needs_shell
def test_reconstructions_on_the_cpu_ask_for_no_gpu(tmp_path, fake_slurm, monkeypatch):
    d = tmp_path / "data"
    psfs = files(d)
    gpu = write_config(tmp_path / "gpu.json", "-p gpu8 --gres=gpu:1")
    monkeypatch.setenv(config.GPU_CONFIG_FILE_VARIABLE, gpu)
    monkeypatch.setenv(config.CONFIG_FILE_VARIABLE, write_config(tmp_path / "e.json", "-p env"))
    jobs_make(fake_slurm, d)
    sim_recon_dataset(str(d), psfs, channel_patterns=["CamA"], use_gpu=False, gpu_config_file=gpu)
    lines = fake_slurm.calls("sbatch")
    assert lines and all(" -p env " in x and "gres" not in x and "gpu8" not in x for x in lines)


# ---------------------------------------------------------------------------------------------
# tasks that made no result
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "step", ["sim_recon_dataset", "deskew_phases_dataset", "rotate_3d_dataset"]
)
def test_failed_files_are_named_and_counted(tmp_path, monkeypatch, step):
    """one warning at the end of a call, the flags returned as before, exit status 1 of pk5d"""
    d = tmp_path / "data"
    psfs = files(d, names=("a_CamA", "b_CamA", "a_CamB", "b_CamB"), psfs=("p", "q"))

    def failing(inputs, outputs, tasks, **kw):
        os.makedirs(os.path.dirname(outputs[0]), exist_ok=True)
        Path(outputs[0]).touch()
        return [True, False]

    monkeypatch.setattr(framework, "run_tasks", failing)
    fn, tail = {
        "sim_recon_dataset": (sim_recon_dataset, [psfs]),
        "deskew_phases_dataset": (deskew_phases_dataset, [0.108, 0.3]),
        "rotate_3d_dataset": (rotate_3d_dataset, [0.108, 0.3]),
    }[step]
    before = datasets.failed_calls()
    with all_warnings() as rec:
        assert fn(str(d), *tail, channel_patterns=["CamA", "CamB"], parse_cluster=False) == [
            True, False,
        ]  # fmt: skip
    text = [str(w.message) for w in rec if isinstance(w.message, datasets.DatasetWarning)]
    assert len(text) == 1 and datasets.failed_calls() == before + 1
    assert text[0].startswith(f"{step}: 2 of 4 results were not made")
    assert "b_CamA.tif, b_CamB.tif" in text[0]
    argv = [step, str(d), *(json.dumps(v) for v in tail), "--channel-patterns", '["CamA"]',
            "--parse-cluster=false"]  # fmt: skip
    assert cli.main(argv) == 1


def test_a_failed_stage_of_the_automatic_run_counts(tmp_path, monkeypatch):
    psfs = files(tmp_path / "data")
    monkeypatch.setattr(framework, "run_tasks", lambda i, o, t, **kw: [False] * len(o))
    before = datasets.failed_calls()
    with all_warnings() as rec:
        automatic.sim_recon_automatic_processing(
            str(tmp_path / "data"), psfs=psfs, channel_patterns=["CamA"], deskew=False,
            parse_cluster=False,
        )  # fmt: skip
    assert warned(rec).count("petakit5d:sim:stageFailed") == 1
    assert datasets.failed_calls() == before + 1


# ---------------------------------------------------------------------------------------------
# on the CPU although a GPU was asked for
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("wrapper", ["file", "dataset", "automatic"])
def test_a_call_on_the_cpu_says_so_once(tmp_path, no_gpu, wrapper):
    d = tmp_path / "data"
    psfs = files(d, names=("a_CamA", "b_CamA", "a_CamB", "b_CamB"), psfs=("p", "q"))

    def go(use_gpu):
        shutil.rmtree(d / "sim_recon", ignore_errors=True)
        kw = {"channel_patterns": ["CamA", "CamB"], "use_gpu": use_gpu, "parse_cluster": False}
        with all_warnings() as rec:
            if wrapper == "file":
                sim_recon_file([str(d / "a_CamA.tif"), str(d / "b_CamA.tif")], psfs[0],
                               use_gpu=use_gpu)  # fmt: skip
            elif wrapper == "dataset":
                sim_recon_dataset(str(d), psfs, **kw)
            else:
                automatic.sim_recon_automatic_processing(str(d), psfs=psfs, deskew=False, **kw)
        assert (d / "sim_recon" / "b_CamA_recon.tif").is_file()
        return warned(rec, GPUFallbackWarning)

    line = (
        "No GPU is usable (CuPy is not installed), so the SIM reconstruction runs on the CPU "
        "(use_gpu=False asks for the CPU)."
    )
    assert go(True) == [line] and go(True) == [line] and go(False) == []


# ---------------------------------------------------------------------------------------------
# the OTF of the last PSF
# ---------------------------------------------------------------------------------------------


def test_the_files_of_a_call_share_the_otf(tmp_path, otfs):
    """one OTF per PSF, the results those of a call per file, nothing kept after the call"""
    d = tmp_path / "data"
    psfs = files(d, names=("a_CamA", "b_CamA", "a_CamB", "b_CamB"), psfs=("p", "q"))
    kw = {"channel_patterns": ["CamA", "CamB"], "parse_cluster": False, "use_gpu": False}
    assert sim_recon_dataset(str(d), psfs, **kw) == [True, True]
    assert otfs == ["p.tif", "q.tif"] and _call._call() is None
    for n, psf in (("a_CamA", psfs[0]), ("b_CamA", psfs[0]), ("b_CamB", psfs[1])):
        one = sim_recon_file(str(d / f"{n}.tif"), psf, results_dir_name="one", use_gpu=False)
        assert np.array_equal(one * (one >= 0), read_tiff(str(d / f"sim_recon/{n}_recon.tif")))
    assert len(otfs) == 5  # (a direct call keeps none)
    assert not np.array_equal(read_tiff(str(d / "sim_recon/b_CamA_recon.tif")),
                              read_tiff(str(d / "sim_recon/b_CamB_recon.tif")))  # fmt: skip


def test_the_automatic_processing_shares_the_otf(tmp_path, otfs, capsys):
    psfs = files(tmp_path / "data")
    automatic.sim_recon_automatic_processing(
        str(tmp_path / "data"), psfs=psfs, channel_patterns=["CamA"], parse_cluster=False,
        use_gpu=False, dz=0.3,
    )  # fmt: skip
    assert (tmp_path / "data/DS/sim_recon/b_CamA_recon.tif").is_file()
    # (one a round: a file that was deskewed before the other can be reconstructed in its own)
    rounds = capsys.readouterr().out.count("Attempting Recon on ")
    assert rounds in (1, 2) and otfs == ["psf.tif"] * rounds


def test_a_job_s_process_keeps_the_otf_for_its_next_file(tmp_path, otfs, monkeypatch):
    monkeypatch.setattr(_call, "_JOB", _call._Call([False]))
    psf = files(tmp_path / "data")[0]
    with tasks.job_process():
        for n in ("a_CamA", "b_CamA"):
            sim_recon_file(str(tmp_path / f"data/{n}.tif"), psf, use_gpu=False)
    assert otfs == ["psf.tif"]


def test_a_changed_psf_or_option_gets_a_new_otf(tmp_path, otfs):
    """another content with the old size and modification time, and every option that goes in"""
    psf, other = files(tmp_path / "data", psfs=("p", "q"))
    write_tiff(other, synthetic.phase_psf((7, 24, 22), order_amps=(0.3, 0.2)))
    size = max(os.path.getsize(f) for f in (psf, other))
    for name in (psf, other):  # (bytes after a tiff file's end are not read)
        with open(name, "ab") as f:
            f.write(b"\0" * (size - os.path.getsize(name)))
    kw = {"nphases": 5, "norders": 5, "norientations": 1, "lattice_period": 1.2021,
          "phase_step": 0.232, "pxl_dim_psf": (0.107, 0.11, 0.11), "background": 105,
          "use_gpu": False, "gpu_precision": "single", "num_threads": 1,
          "fft_backend": None}  # fmt: skip
    changed = {"norders": 3, "lattice_period": 1.1, "phase_step": 0.2, "background": 100,
               "pxl_dim_psf": (0.2, 0.11, 0.11), "gpu_precision": "double"}  # fmt: skip
    with _call.one_call():
        first = _call.file_otf(psf, **kw)
        assert _call.file_otf(psf, **{**kw, "pxl_dim_psf": [0.107, 0.11, 0.11]}) is first
        for name, v in changed.items():
            new = _call.file_otf(psf, **{**kw, name: v})
            assert new is not first
            assert np.array_equal(new, otf.sim_psf_to_otf(psf, **{**kw, name: v})), name
        again = _call.file_otf(psf, **kw)
        assert np.array_equal(again, first)
        st = os.stat(psf)
        assert os.path.getsize(other) == st.st_size
        shutil.copyfile(other, psf)
        os.utime(psf, ns=(st.st_atime_ns, st.st_mtime_ns))
        new = _call.file_otf(psf, **kw)
        assert not np.array_equal(new, first)
        assert np.array_equal(new, otf.sim_psf_to_otf(other, **kw))
        # another file moved to its name, with its size and modification time
        write_tiff(other, synthetic.phase_psf((7, 24, 22)))
        with open(other, "ab") as f:
            f.write(b"\0" * (size - os.path.getsize(other)))
        os.utime(other, ns=(st.st_atime_ns, st.st_mtime_ns))
        os.replace(other, psf)
        assert np.array_equal(_call.file_otf(psf, **kw), first)


def test_a_psf_that_changes_while_it_is_read_is_not_kept(tmp_path, monkeypatch):
    psf = files(tmp_path / "data")[0]
    real, n = otf.sim_psf_to_otf, []

    def growing(path, **kw):
        out = real(path, **kw)
        n.append(1)
        if len(n) == 1:
            with open(path, "ab") as f:
                f.write(b"\0" * 8)
        return out

    monkeypatch.setattr(otf, "sim_psf_to_otf", growing)
    with _call.one_call():
        for _ in range(3):
            _call.file_otf(psf, use_gpu=False)
    assert len(n) == 2


@pytest.mark.gpu
def test_the_shared_otf_gives_the_same_bits_on_a_gpu(tmp_path, otfs):
    psfs = files(tmp_path / "data")
    d = tmp_path / "data"
    sim_recon_dataset(str(d), psfs, channel_patterns=["CamA"], parse_cluster=False)
    assert otfs == ["psf.tif"]
    for n in ("a_CamA", "b_CamA"):
        one = sim_recon_file(str(d / f"{n}.tif"), psfs[0], results_dir_name="one")
        assert np.array_equal(one * (one >= 0), read_tiff(str(d / f"sim_recon/{n}_recon.tif")))
