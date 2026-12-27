"""``decon_dataset``'s ``gpu_job=None`` (parity row DC11): what a call outside Slurm mode takes, the
GPU or the CPU, its one line and what is recorded. No GPU is needed: a stand-in says what one has,
and the decon that is asked for on it runs on the CPU."""

from __future__ import annotations

import json
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

from petakit5d import matlab
from petakit5d.core import threads
from petakit5d.decon import auto_gpu as A
from petakit5d.decon import dataset as D
from petakit5d.decon import file as FR
from petakit5d.decon import rl_file as F
from petakit5d.gpu import device, memory, selftest, usage
from petakit5d.gpu import io as gpu_io
from petakit5d.params.spec import MatlabArgumentError
from petakit5d.testing.synth import CounterRNG, beads, decon_psf, write_tiff

GIB = 2**30
SIZE = (24, 32, 28)
NAMES = [
    "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_"
    f"000x_000y_000z_{t:04d}t"
    for t in range(3)
]


class Machine:
    """a stand-in for a machine with one GPU, and what the files were asked to run on"""

    def __init__(self, monkeypatch) -> None:
        self.usable, self.reason = 1, ""
        self.free, self.total = 10 * GIB, 12 * GIB
        self.others: usage.Usage | list[usage.Usage] | None = usage.Usage(0, 0, 0)
        self.bad = ""
        self.cpus = 4
        self.held, self.started = 0, False
        self.asked = 0
        self.used: list[bool] = []
        dev = device.GPUInfo(0, "Made-up GPU", 70, self.total, "0000:01:00.0")
        frame = F.rl_decon_file

        def count(**kw):
            self.asked += 1
            return device.GPUCount(self.usable, 1, self.reason, (dev,) * self.usable)

        def rl_decon_file(*args, **kw):
            self.used.append(bool(kw["use_gpu"]))
            kw["use_gpu"] = False
            return frame(*args, **kw)

        monkeypatch.setattr(device, "gpu_count", count)
        monkeypatch.setattr(device, "select_device", lambda *a, **k: dev)
        monkeypatch.setattr(device, "started", lambda: self.started)
        monkeypatch.setattr(memory, "available_bytes", lambda: self.free)
        monkeypatch.setattr(memory, "pool_bytes", lambda: {"used": self.held})
        monkeypatch.setattr(usage, "of_others", self.of_others)
        monkeypatch.setattr(selftest, "quick", lambda: self.bad)
        monkeypatch.setattr(gpu_io, "release", lambda: False)
        monkeypatch.setattr(threads, "available_cpus", lambda: self.cpus)
        monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 0)
        monkeypatch.setattr(F, "rl_decon_file", rl_decon_file)
        monkeypatch.setattr(A, "START_WORK", 1)
        monkeypatch.setattr(A, "GPU_WORK", 1)
        monkeypatch.setattr(A, "LOAD_PAUSE", 0)

    def of_others(self, bus):
        return self.others.pop(0) if isinstance(self.others, list) else self.others


@pytest.fixture
def machine(monkeypatch):
    return Machine(monkeypatch)


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    for t, name in enumerate(NAMES):
        pos = CounterRNG(t, "auto_gpu").uniform((5, 3)) * (np.array(SIZE) - 6) + 3
        im = np.floor(beads(SIZE, pos, (1.5, 1.5), 1000.0, 100.0)).astype(np.uint16)
        write_tiff(str(folder / f"{name}.tif"), im)
    psf = np.floor(decon_psf((15, 15, 15), (1.5, 1.2)) + np.float32(0.5)).astype(np.uint16)
    write_tiff(str(tmp_path / "PSF.tif"), psf)
    return folder


def settings(data: Path, **kw) -> dict:
    return {
        "channel_patterns": ["CamA_ch0"], "psf_fullpaths": [str(data.parent / "PSF.tif")],
        "xy_pixel_size": 0.108, "dz": 0.2, "dz_psf": 0.2, "parse_cluster": False, **kw,
    }  # fmt: skip


def decon(data: Path, **kw) -> dict:
    """a call, and the parameters it left"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset([f"{data}/"], **settings(data, **kw))
    folder = data / kw.get("result_dir_name", "matlab_decon")
    return json.loads((folder / "parameters.json").read_text())


def lines(capsys) -> list[str]:
    return [x for x in capsys.readouterr().out.splitlines() if " deconvolves: " in x]


def test_the_gpu_where_it_fits_is_free_and_pays(data, machine, capsys):
    pr = decon(data)
    assert machine.used == [True] * 3 and pr["GPUJob"] is True and pr["gpuSpectra"] == "half"
    (line,) = lines(capsys)
    assert line.startswith("The GPU deconvolves: the largest piece needs ")
    assert "GPU 0 (Made-up GPU)" in line
    assert line.endswith(" (gpu_job=False: the CPU, whose voxels can differ by 1 count).")


@pytest.mark.parametrize(
    ("change", "why", "other"),
    [
        ({"free": 2**20}, "; large_file=True or a smaller batch_size needs less", False),
        ({"usable": 0, "reason": "No CuPy."}, "no GPU can be used: No CuPy", False),
        ({"others": usage.Usage(1, 4 * GIB, 0)}, "other processes hold 4 of its 12 GiB", True),
        ({"others": None, "free": 8 * GIB}, "other processes hold 4 of its 12 GiB", True),
        ({"others": usage.Usage(1, None, 90)}, "other processes compute on it (90 % load)", True),
        ({"bad": "wrong results of an FFT"}, "a short check: wrong results of an FFT", False),
    ],
)
def test_the_cpu_where_the_gpu_does_not_do(data, machine, capsys, change, why, other):
    """(the GPU is offered only where asking for it would make the results there)"""
    for name, v in change.items():
        setattr(machine, name, v)
    pr = decon(data)
    assert machine.used == [False] * 3 and pr["GPUJob"] is False and "gpuSpectra" not in pr
    (line,) = lines(capsys)
    assert line.startswith("The CPU deconvolves: ") and why in line
    ask = " (gpu_job=True: the GPU, whose voxels can differ by 1 count)."
    assert line.endswith(ask if other else why + ".")


def test_a_load_that_ends_was_this_process_s_last_call(data, machine):
    """it is asked for again a little later, also where no other process is listed"""
    machine.others = [usage.Usage(1, 2**20, 90), usage.Usage(1, 2**20, 60), usage.Usage(1, 0, 3)]
    decon(data)
    assert machine.used == [True] * 3 and not machine.others
    machine.others = [usage.Usage(0, 0, 90)] * A.LOAD_LOOKS
    decon(data, result_dir_name="busy")
    assert machine.used == [True] * 3 + [False] * 3 and not machine.others


def test_what_this_process_holds_is_not_another_s(data, machine):
    """where the driver does not tell who holds the memory (as in a container)"""
    machine.others, machine.free, machine.held = usage.Usage(1, None, 0), 7 * GIB, 3 * GIB
    decon(data)
    assert machine.used == [True] * 3


def test_a_small_call_does_not_look_at_the_gpu(data, machine, monkeypatch, capsys):
    """voxels x (iterations + 1) per CPU"""
    work = 3 * int(np.prod(SIZE)) * 3 / 4
    monkeypatch.setattr(A, "START_WORK", work + 1)
    decon(data)
    assert machine.used == [False] * 3 and not machine.asked
    assert "3 files of 0.0645 million voxels are done on 4 CPUs" in lines(capsys)[0]
    monkeypatch.setattr(A, "START_WORK", work)
    decon(data, result_dir_name="more")
    assert machine.used == [False] * 3 + [True] * 3


def test_a_process_that_has_started_cuda_takes_the_gpu_for_less(data, machine, monkeypatch):
    monkeypatch.setattr(A, "START_WORK", 1e30)
    decon(data)
    machine.started = True
    decon(data, result_dir_name="again")
    assert machine.used == [False] * 3 + [True] * 3


@pytest.mark.parametrize("given", [True, False])
def test_a_given_value_is_taken_and_says_nothing(data, machine, capsys, given):
    machine.free, machine.bad = 0, "broken"
    assert decon(data, gpu_job=given)["GPUJob"] is given
    assert machine.used == [given] * 3 and not lines(capsys)


@pytest.mark.parametrize("first", [True, False])
def test_a_resumed_dataset_goes_on_where_its_results_are_from(
    data, machine, monkeypatch, capsys, first
):
    decon(data, gpu_job=first)
    os.remove(data / "matlab_decon" / f"{NAMES[1]}.tif")
    machine.used.clear()
    if first:  # (also where a new call would take the CPU)
        monkeypatch.setattr(A, "START_WORK", 1e30)
        machine.others = usage.Usage(1, 4 * GIB, 90)
    capsys.readouterr()
    assert decon(data)["GPUJob"] is first
    assert machine.used == [first]
    assert "it made the results that are there already" in lines(capsys)[0]
    # nothing left to make: no line, and the record stays
    assert decon(data)["GPUJob"] is first and not lines(capsys)


def messages(folders, **kw) -> list[str]:
    """the warnings of a call for several folders that name both devices"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        D.decon_dataset([f"{f}/" for f in folders], **settings(folders[0], **kw))
    return [str(x.message) for x in w if "gpu_job=" in str(x.message)]


def without(folder: Path, t: int) -> None:
    os.remove(folder / "matlab_decon" / f"{NAMES[t]}.tif")


def recorded(folder: Path) -> bool:
    return json.loads((folder / "matlab_decon" / "parameters.json").read_text())["GPUJob"]


@pytest.fixture
def two(data, tmp_path):
    """two datasets with the same files"""
    shutil.copytree(data, tmp_path / "data_2")
    return data, tmp_path / "data_2"


@pytest.mark.parametrize("change", [{"usable": 0}, {"free": 0}, {"bad": "broken"}, {"cannot": 1}])
def test_the_gpus_results_go_on_on_the_cpu_where_it_must_with_a_warning(
    data, machine, monkeypatch, change
):
    decon(data, gpu_job=True)
    without(data, 1)
    machine.used.clear()
    for name, v in change.items():
        setattr(machine, name, v)
    if "cannot" in change:
        monkeypatch.setattr(A, "gpu_need", lambda *a, **k: 1 / 0)
    (text,) = messages([data])
    assert machine.used == [False] and not recorded(data)
    assert "made on the CPU, and those that exist are the GPU's in " in text
    assert "matlab_decon" in text and text.endswith("gpu_job=True.")


@pytest.mark.parametrize("first", [True, False])
def test_a_finished_dataset_decides_nothing_and_keeps_its_record(two, machine, monkeypatch, first):
    """beside a new one, which is large enough for the GPU, or not"""
    a, b = two
    decon(a, gpu_job=first)
    machine.used.clear()
    monkeypatch.setattr(A, "START_WORK", 1e30 if first else 1)
    assert not messages([a, b])
    assert machine.used == [not first] * 3
    assert recorded(a) is first and recorded(b) is not first


def test_a_half_made_dataset_goes_on_beside_a_finished_one_of_the_other_device(two, machine):
    a, b = two
    decon(a, gpu_job=True)
    decon(b, gpu_job=False)
    without(b, 1)
    machine.used.clear()
    assert not messages([a, b])
    assert machine.used == [False] and recorded(a) and not recorded(b)


def test_half_made_datasets_of_both_devices_in_one_call_are_named(two, machine):
    a, b = two
    decon(a, gpu_job=True)
    decon(b, gpu_job=False)
    without(a, 1)
    without(b, 2)
    machine.used.clear()
    (text,) = messages([a, b])
    assert machine.used == [True] * 2
    folder = str(b).replace("\\", "/")
    assert f"those that exist are the CPU's in {folder}/matlab_decon/: " in text
    assert text.endswith("gpu_job=False.")


def test_a_second_live_call_takes_what_the_first_one_took(data, machine, monkeypatch, capsys):
    """the first is at its first file: no result is there, but its marker and its settings"""
    frame, second = F.rl_decon_file, []

    def rl_decon_file(*args, **kw):
        if not second:
            machine.others = usage.Usage(1, 4 * GIB, 90)
            with monkeypatch.context() as m:  # (it would wait for the first one's file)
                m.setattr(D._Loop, "run", lambda self, s: second.append(s["gpu_job"]))
                decon(data)
        return frame(*args, **kw)

    monkeypatch.setattr(F, "rl_decon_file", rl_decon_file)
    decon(data)
    assert second == [True] and machine.used == [True] * 3 and recorded(data)
    assert "it made the results that are there already" in lines(capsys)[1]


def test_results_of_both_or_of_no_record_say_nothing():
    a, b = {"GPUJob": True}, {"GPUJob": False}
    assert A.kept_on([a, b], {0}) is True and A.kept_on([a, b], {1}) is False
    assert A.kept_on([a, b], {0, 1}) is None and A.kept_on([None, a], {0}) is None
    assert A.kept_on([a, b], set()) is None
    assert not A.mixed([None, a], {0}, "ab", False) and not A.mixed([a, b], {1}, "ab", False)


def test_the_cpu_for_a_method_of_the_cpu():
    c = A.choose(method="original", sizes=[SIZE], iterations=[2], need=None)
    assert not c.gpu and "runs on the CPU only" in c.why


def test_in_slurm_mode_the_default_is_the_cpu(data, machine, monkeypatch, capsys):
    from petakit5d.jobs import slurm

    seen = []
    check = slurm.SlurmCheck(True, "a.out", "a.err", str(data))
    monkeypatch.setattr(slurm, "check_slurm_cluster", lambda *a, **k: check)
    monkeypatch.setattr(D._Loop, "run", lambda self, s: seen.append((self.cluster, s["gpu_job"])))
    pr = decon(data, parse_cluster=True)
    assert seen == [(True, False)] and pr["GPUJob"] is False
    assert not machine.asked and not lines(capsys)


def test_jobs_that_go_on_with_the_gpus_results_warn(data, machine, monkeypatch):
    from petakit5d.jobs import slurm

    decon(data)
    check = slurm.SlurmCheck(True, "a.out", "a.err", str(data))
    monkeypatch.setattr(slurm, "check_slurm_cluster", lambda *a, **k: check)
    monkeypatch.setattr(D._Loop, "run", lambda self, s: None)
    assert not messages([data], parse_cluster=True) and recorded(data)  # (all done)
    without(data, 1)
    (text,) = messages([data], parse_cluster=True)
    assert "made on the CPU, and those that exist are the GPU's in " in text


def test_the_name_layer_takes_an_empty_array(data, machine):
    args = {
        "channelPatterns": ["CamA_ch0"], "psfFullpaths": [str(data.parent / "PSF.tif")],
        "xyPixelSize": 0.108, "dz": 0.2, "dzPSF": 0.2, "parseCluster": False,
    }  # fmt: skip
    given = ({"GPUJob": []}, {"GPUJob": np.zeros((0, 0))}, {}, {"GPUJob": False})
    for k, kw in enumerate(given):
        machine.used.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            matlab.XR_decon_data_wrapper([f"{data}/"], **args, **kw, resultDirName=f"r{k}")
        assert machine.used == [k < 3] * 3
    with pytest.raises(MatlabArgumentError, match="GPUJob"):
        matlab.XR_decon_data_wrapper([f"{data}/"], **args, GPUJob=1)


NEED = {"fft_padding": "none", "gpu_spectra": None, "edge_fill": None, "border": (12, 12, 12)}


def test_the_need_of_a_file():
    """as the decon counts it before it starts (rl_gpu.memory_need), with its headroom"""
    from petakit5d.decon import rl_gpu
    from petakit5d.decon.padding import fft_pads, padded_shape, resolve

    need = {**NEED, "method": "omw", "mask": False}
    size, n = (128, 256, 256), 128 * 256 * 256
    want = rl_gpu.memory_need("omw", size, np.uint16, use_mex=True).total + rl_gpu._SLACK
    assert A.gpu_need(size, "uint16", **need) == want
    full = A.gpu_need(size, "uint16", **{**need, "gpu_spectra": "full"})
    assert full == rl_gpu.memory_need("omw", size, np.uint16).total + rl_gpu._SLACK > want
    assert A.gpu_need(size, "uint16", **{**need, "debug": True}) == full
    assert A.gpu_need(size, "uint16", **{**need, "mask": True}) == want + n // 8
    # padded, filled, and with a size whose plan can take twice the work area
    odd = (127, 251, 250)
    full = padded_shape(odd, fft_pads(odd, resolve(None, "omw")))
    assert full != odd
    padded = rl_gpu.memory_need("omw", full, np.uint16, use_mex=True).total + rl_gpu._SLACK
    assert A.gpu_need(odd, "uint16", **{**need, "fft_padding": None}) == padded
    assert A.gpu_need(size, "uint16", **{**need, "edge_fill": "mean"}) > want + n
    prime = rl_gpu.memory_need("omw", (127, 256, 256), np.uint16, use_mex=True)
    assert A.gpu_need((127, 256, 256), "uint16", **need) == prime.total + prime.plan + rl_gpu._SLACK


def test_the_need_of_a_file_with_an_odd_length_along_y():
    """half spectra are halved along x there (parity row DC4); where x is odd too, the FFT's work
    area is four half spectra"""
    from petakit5d.decon import rl_gpu

    need = {**NEED, "method": "omw", "mask": False}
    even = A.gpu_need((128, 256, 250), "uint16", **need)
    odd = A.gpu_need((128, 125, 256), "uint16", **need)
    native = rl_gpu.memory_need("omw", (128, 125, 256), use_mex=True, layout="native")
    assert odd == native.total + rl_gpu._SLACK
    assert (odd - rl_gpu._SLACK) / (125 * 256) < 1.01 * (even - rl_gpu._SLACK) / (256 * 250)
    both = A.gpu_need((128, 125, 225), "uint16", **need) - rl_gpu._SLACK
    assert both >= 38 * 128 * 125 * 225
    assert both == rl_gpu.memory_need("omw", (128, 125, 225), use_mex=True).total
    # (that work area does not grow with a prime factor above 7)
    prime = A.gpu_need((128, 121, 225), "uint16", **need) - rl_gpu._SLACK
    assert prime == rl_gpu.memory_need("omw", (128, 121, 225), use_mex=True).total
    # ('simplified' stays in MATLAB's layout, full spectra have none)
    rl = {**need, "method": "simplified", "gpu_spectra": "half"}
    want = rl_gpu.memory_need("simplified", (128, 125, 256), use_mex=True).total
    assert A.gpu_need((128, 125, 256), "uint16", **rl) == want + rl_gpu._SLACK
    want = rl_gpu.memory_need("omw", (128, 125, 256)).total + rl_gpu._SLACK
    assert A.gpu_need((128, 125, 256), "uint16", **{**need, "gpu_spectra": "full"}) == want


@pytest.mark.parametrize("block", [None, (32, 32, 32)])
@pytest.mark.parametrize("fill", [None, "mean", "lines"])
def test_the_need_of_the_largest_batch(block, fill):
    need = {**NEED, "method": "omw", "mask": False, "edge_fill": fill}
    whole = A.gpu_need((512, 512, 512), "uint16", **need)
    cut = A.gpu_need((512, 512, 512), "uint16", **need, batches=((128, 128, 128), block))
    one = A.gpu_need((128, 128, 128), "uint16", **{**need, "edge_fill": None})
    assert one <= cut < whole / 4
