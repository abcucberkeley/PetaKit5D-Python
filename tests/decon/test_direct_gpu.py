"""Large volumes deconvolved in place on GPUs in cluster mode, where a volume is one GPU task: its
job is the GPU job, not a job that submits a GPU job and waits for it.

The jobs run: ``Cluster`` starts the commands that the fake Slurm of the suite got, as Slurm would
(a GPU job at a time per GPU), so controllers, pools, retries and kills are the real ones. The
blocks run on the CPU: a stand-in, loaded into every job's interpreter (``STAND_IN``), turns the
block task's use_gpu off, logs where it ran, and fails or kills the job where a test says so."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import petakit5d
from petakit5d.decon import dataset as D
from petakit5d.jobs import config, coordinator, single
from petakit5d.testing import slurm_fake
from petakit5d.testing.slurm_fake import SLURM_JOB_VARIABLES, hide_slurm
from petakit5d.testing.synth import CounterRNG, beads, decon_psf, write_tiff, write_zarr

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

pytestmark = [
    pytest.mark.skipif(
        not sys.platform.startswith("linux"), reason="The jobs' process pools run on Linux only."
    ),
    # (a call whose jobs wait for each other would not end)
    pytest.mark.timeout(300),
]

SRC_ROOT = str(Path(petakit5d.__file__).resolve().parents[1])
SIZE, BLOCK = (32, 48, 40), (8, 16, 8)  # (z, y, x)
LARGE = (32, 48, 144)  # (24 batches: two GPU tasks)
BATCHES_20, BATCHES_21 = (32, 144, 32), (48, 32, 152)  # (one GPU task at most, one batch more)
BATCH = (16, 32, 24)  # 8 batches: one GPU task
GPU_PARAM = "-p gpu_test -n1 --mem-per-cpu=32128M --gres=gpu:1"
STAND_IN = '''
import functools, json, os, signal, time

import petakit5d.decon.block as B
import petakit5d.jobs.publish as P

LOG = os.environ["PK5D_TEST_LOG"]


def asked(what, path):
    """how often the test still asks for something for this volume"""
    try:
        with open(f"{LOG}.{what}") as fh:
            text, times = json.load(fh)
    except FileNotFoundError:
        return 0
    return times if text in path else 0


def jobs_sent():
    try:
        return os.path.getsize(LOG + ".sent")
    except FileNotFoundError:
        return 0


def die(place, path):
    """kills this process if the test asked for it there and for this volume, as often as it says"""
    fn = f"{LOG}.kill_{place}"
    times = asked(f"kill_{place}", path)
    if not times:
        return
    os.remove(fn)
    if times > 1:
        with open(fn, "w") as fh:
            json.dump([os.path.basename(path), times - 1], fh)
    os.kill(os.getpid(), signal.SIGKILL)


def wrap(module, name):
    def put(f):
        setattr(module, name, functools.wraps(getattr(module, name))(f))
    return put


real_block, real_publish = B.decon_zarr_block, P.publish_result


if os.path.exists(LOG + ".at_once"):  # (two jobs of one volume look for an earlier one at once)
    import petakit5d.jobs.writers as W

    real_read = W._read

    @wrap(W, "_read")
    def read(path):
        text = real_read(path)
        mine = f"{LOG}.looked_{os.getpid()}"
        if text is None and not os.path.exists(mine):
            open(mine, "w").close()
            folder, start = os.path.split(LOG + ".looked_")
            end = time.monotonic() + 60
            while time.monotonic() < end:
                if sum(n.startswith(start) for n in os.listdir(folder)) > 1:
                    break
                time.sleep(0.02)
        return text


@wrap(B, "decon_zarr_block")
def block(inds, frame, psf, out, flag, in_boxes, out_boxes, *args, **kw):
    line = {"frame": os.path.basename(frame), "pid": os.getpid(), "n": len(inds),
            "job": os.environ["SLURM_JOB_ID"], "gpu": kw.pop("use_gpu")}
    with open(LOG, "a") as fh:
        fh.write(json.dumps(line) + "\\n")
    if asked("fail", frame):
        raise RuntimeError("on purpose")
    kw["use_gpu"] = False
    if asked("slow", frame):
        time.sleep(4)
    if asked("kill_block", frame):  # (half of the batches written, no flag)
        h = len(inds) // 2
        real_block(inds[:h], frame, psf, out, flag[:-4] + "_half.mat", in_boxes[:h],
                   out_boxes[:h], *args, **kw)
        # (and a chunk file that wasn't complete, as cpp-zarr names it)
        with open(out + "/0.0.04a4dfe987-8b10-409b-bcab-89d5f2fd1722", "w") as fh:
            fh.write("half")
        die("block", frame)
    return real_block(inds, frame, psf, out, flag, in_boxes, out_boxes, *args, **kw)


@wrap(P, "publish_result")
def publish(tmp, final, *args, **kw):
    mip = "/MIPs/" in final
    if not mip:
        die("rename", final)
    r = real_publish(tmp, final, *args, **kw)
    if mip:  # (the first of the three MIP slabs is there)
        die("mip", final)
    else:  # (the job doesn't end before that many other jobs are sent)
        end = time.monotonic() + 60
        while jobs_sent() < asked("linger", final) and time.monotonic() < end:
            time.sleep(0.05)
    return r
'''


class Cluster(threading.Thread):
    """runs the jobs that the fake Slurm took, in the order of their submission: at most ``gpus``
    jobs with a GPU at once, the others at once; a job cancelled while it is pending doesn't run"""

    def __init__(self, fake, folder: Path, gpus: int = 1) -> None:
        super().__init__(daemon=True)
        self.fake, self.gpus, self.log = fake, gpus, folder / "blocks.log"
        (folder / "stand_in").mkdir()
        (folder / "stand_in" / "sitecustomize.py").write_text(STAND_IN)
        path = os.pathsep.join([str(folder / "stand_in"), SRC_ROOT])
        self.launch = f"PYTHONPATH={path} PK5D_TEST_LOG={self.log} {sys.executable}"
        self.lines: list[str] = []
        self.pending: list[int] = []
        self.running: dict[int, subprocess.Popen] = {}
        self.ran: list[int] = []
        self.status: dict[int, int] = {}
        self.results: dict[int, set[str]] = {}  # the result folder's zarrs when a job ended
        self.folder = folder
        self.logs: dict[int, Path] = {}  # what each job printed
        self.peak = 0  # the most volumes that aren't done with a job in the queue
        self.most_jobs = 0  # the most jobs in the queue, ending ones too
        self.twice = False  # whether an array index had two jobs in the queue
        self.over = threading.Event()
        # (as Slurm: a job is in the queue when sbatch returns, not at this thread's next look)
        # (not over the state of a job that this thread has started meanwhile: noclobber)
        stub, last = fake.folder / "sbatch", 'echo "Submitted batch job $n"'
        text = stub.read_text()
        assert text.count(last) == 1
        pend = 'echo PD > "$D/state/${n}_${arr}"'
        stub.write_text(text.replace(last, f"(set -C; {pend}) 2>/dev/null\n{last}"))

    def key(self, k: int) -> str:
        return f"{1000 + k}_{re.search(r'--array=([0-9]+)', self.lines[k]).group(1)}"

    def state(self, k: int, state: str) -> None:
        # (by a rename: the jobs' squeue reads it meanwhile)
        fn = self.fake.folder / "state" / self.key(k)
        tmp = fn.with_name(fn.name + ".tmp")
        tmp.write_text(state + "\n")
        os.replace(tmp, fn)

    def step(self) -> None:
        sent = [x for x in self.fake.calls("sbatch") if "--test-only" not in x]
        for line in sent[len(self.lines) :]:
            self.lines.append(line)
            self.pending.append(len(self.lines) - 1)
            self.state(self.pending[-1], "PD")
        for k, p in list(self.running.items()):
            if p.poll() is not None:
                self.status[k] = p.returncode
                del self.running[k]
                self.results[k] = {p.name for p in self.folder.glob("data/matlab_decon/*.zarr")}
                self.state(k, "done")
        cancelled = " ".join(self.fake.calls("scancel"))
        for k in list(self.pending):
            if self.key(k) in cancelled:
                self.pending.remove(k)
                self.state(k, "done")
        # (a volume that is done has its place no more, while its job ends)
        made = self.folder / "data" / "matlab_decon"
        volumes = [int(self.key(k).split("_")[1]) - 1 for k in (*self.pending, *self.running)]
        left = sum(not (made / f"{name(t)}.zarr").exists() for t in volumes)
        self.peak = max(self.peak, left)
        self.most_jobs = max(self.most_jobs, len(volumes))
        self.twice = self.twice or len(set(volumes)) < len(volumes)
        # (for jobs that linger: a byte per job, once its place is counted)
        Path(f"{self.log}.sent").write_text("." * len(self.lines))
        for k in list(self.pending):
            busy = sum("--gres=gpu" in self.lines[j] for j in self.running)
            if "--gres=gpu" in self.lines[k] and busy >= self.gpus:
                continue
            self.pending.remove(k)
            self.start_job(k)

    def start_job(self, k: int) -> None:
        self.state(k, "R")
        self.ran.append(k)
        job, task = self.key(k).split("_")
        cpus = int(re.search(r"--cpus-per-task=(\d+)", self.lines[k]).group(1))
        env = dict(os.environ, SLURM_JOB_ID=job, SLURM_ARRAY_JOB_ID=job, SLURM_ARRAY_TASK_ID=task)
        env.update(SLURM_MEM_PER_NODE=str(cpus * 32128), SLURMD_NODENAME="testnode")
        env["SLURM_CPUS_PER_TASK"] = str(cpus)
        self.logs[k] = self.folder / f"job_{job}.txt"
        with open(self.logs[k], "w") as fh:
            self.running[k] = subprocess.Popen(
                ["bash", "-c", self.lines[k].split("--wrap=", 1)[1]],
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def run(self) -> None:
        while not self.over.is_set():
            self.step()
            time.sleep(0.05)

    def end(self) -> None:
        import signal

        self.over.set()
        self.join(30)
        for p in self.running.values():
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()

    # what the jobs did

    def blocks(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(x) for x in self.log.read_text().splitlines()]

    def ask(self, what: str, text: str = "", times: int = 1) -> None:
        """what the stand-in does to the volumes with text in their names, and how often"""
        Path(f"{self.log}.{what}").write_text(json.dumps([text, times]))

    def on_gpus(self) -> list[bool]:
        return ["--gres=gpu:1" in x for x in self.lines]

    def options(self, k: int) -> str:
        """a job's options, without its log names and its command"""
        return re.sub(r" -[oe] \S+", "", self.lines[k].split(" --wrap=")[0])


@pytest.fixture(autouse=True)
def fresh_session(tmp_path_factory, monkeypatch):
    hide_slurm(monkeypatch, tmp_path_factory.mktemp("no_slurm"))
    for name in (*SLURM_JOB_VARIABLES, "SLURM_CPUS_PER_TASK", "PETAKIT5D_RUNNER_STATE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("USER", os.environ.get("USER") or "tester")
    monkeypatch.setattr(coordinator, "coordinator_nice", lambda slurm=None: 1000)
    single.reset()
    config.clear_cache()
    yield
    single.reset()
    config.clear_cache()


@pytest.fixture
def cluster(fake_slurm, tmp_path):
    c = Cluster(fake_slurm, tmp_path)
    c.start()
    yield c
    c.end()
    # (pytest shows it with a test that fails)
    for k, status in sorted(c.status.items()):
        if status:
            text = c.logs[k].read_text(errors="replace")
            print(f"job {c.key(k)} ended with {status}:\n{text[-4000:]}")


def name(t: int) -> str:
    return (
        "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_"
        f"000x_000y_000z_{t:04d}t"
    )


def make_data(root: Path, n: int, sizes=None) -> Path:
    """n volumes of beads with an empty corner, in zarr (the fifth is larger), and a PSF"""
    (root / "data").mkdir(parents=True)
    sizes = sizes or {4: LARGE}
    for t in range(n):
        size = sizes.get(t, SIZE)
        rng = CounterRNG(30 + t, "direct_gpu")
        pos = rng.uniform((8, 3)) * (np.array(size) - 8) + 4
        im = np.floor(beads(size, pos, (2.0, 1.5), 1000.0, 100.0) + np.float32(0.5))
        im = im.astype(np.uint16)
        im[:4, :9, :] = 0
        write_zarr(str(root / "data" / f"{name(t)}.zarr"), im, BLOCK, "native")
    psf = np.floor(decon_psf((15, 15, 15), (1.5, 1.2)) + np.float32(0.5)).astype(np.uint16)
    write_tiff(str(root / "PSF.tif"), psf)
    return root


def configs(root: Path, launch: str, **gpu) -> dict[str, str]:
    """the two configuration files (made-up names), as config_file and gpu_config_file"""
    cpu = {"SlurmParam": "-p cpu_test -n1 --mem-per-cpu=21418M", "PythonLaunchStr": launch}
    base = {"SlurmParam": GPU_PARAM, "MemPerCPU": 31.375, "maxCPUNum": 16, "minCPUNum": 4}
    (root / "cpu.json").write_text(json.dumps(cpu))
    (root / "gpu.json").write_text(json.dumps({**base, "PythonLaunchStr": launch, **gpu}))
    return {"config_file": str(root / "cpu.json"), "gpu_config_file": str(root / "gpu.json")}


def decon(root: Path, **kw) -> None:
    (root / "logs").mkdir(exist_ok=True)
    args = {
        "channel_patterns": ["CamA_ch0"], "psf_fullpaths": [str(root / "PSF.tif")],
        "xy_pixel_size": 0.108, "dz": 0.2, "dz_psf": 0.2, "background": 100, "decon_iter": 2,
        "zarr_file": True, "save_zarr": True, "large_file": True, "large_method": "inplace",
        "batch_size": BATCH, "block_size": BLOCK, "gpu_job": True, "parse_cluster": True,
        "job_log_dir": str(root / "logs"),
    }  # fmt: skip
    D.decon_dataset([str(root / "data") + "/"], **{**args, **kw})


@pytest.fixture(scope="module")
def plain(tmp_path_factory) -> Path:
    """the results of the 5 volumes without jobs and GPUs"""
    root = make_data(tmp_path_factory.mktemp("plain"), 5)
    decon(root, gpu_job=False, parse_cluster=False)
    return root / "data" / "matlab_decon"


def same_results(root: Path, want: Path, volumes, clean: bool = True) -> None:
    """the volumes' results, MIPs and MIP slabs are want's bit for bit, and (clean) no other file
    is left in the result folder"""
    from petakit5d.io import read_tiff, read_zarr

    got = root / "data" / "matlab_decon"
    for t in volumes:
        zarrs = [f"{name(t)}.zarr"] + [f"MIPs/{name(t)}_{a}.zarr" for a in "xyz"]
        tiffs = [f"MIPs/{name(t)}_MIP_{a}.tif" for a in "xyz"]
        for read, names in ((read_zarr, zarrs), (read_tiff, tiffs)):
            for x in names:
                a, b = np.asarray(read(str(got / x))), np.asarray(read(str(want / x)))
                assert a.dtype == b.dtype and np.array_equal(a, b), x
        assert files_of(got / zarrs[0]) == files_of(want / zarrs[0]), "other chunk files"
    if clean:
        assert not left_behind(root, want), "files were left behind"


def files_of(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def left_behind(root: Path, want: Path) -> list[str]:
    """the names in the result folder that want doesn't have, without their ids"""
    got = root / "data" / "matlab_decon"
    names = {str(p.relative_to(got)) for p in got.rglob("Scan_*")}
    names -= {str(p.relative_to(want)) for p in want.rglob("Scan_*")}
    # (a large-file call's id is <uuid>_<8 hex>: jobs.resume)
    uuid = r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}(_[0-9a-f]{8})?"
    return sorted(re.sub(uuid, "ID", x) for x in names)


# --- the settings alone (the guide's recipe) ----------------------------------------------------


def test_the_gpu_file_as_config_file_gives_direct_gpu_jobs(tmp_path, cluster, plain):
    """without the port's choice (coordinatorCompute false): with the GPU file as config_file too,
    masterCompute true, minCPUNum 4 and nice 0, no block job is submitted"""
    make_data(tmp_path, 4)
    cfg = configs(tmp_path, cluster.launch, masterCompute=True, nice=0, coordinatorCompute=False)
    decon(tmp_path, config_file=cfg["gpu_config_file"], gpu_config_file=cfg["gpu_config_file"])
    assert len(cluster.lines) == 4 and all(cluster.on_gpus())
    assert not any("--nice" in x for x in cluster.lines)
    assert [cluster.options(k) for k in range(4)] == [
        f"--array={k + 1} --cpus-per-task=4 {GPU_PARAM} -t 24:0:00" for k in range(4)
    ]
    ran = cluster.blocks()
    assert sorted(x["frame"] for x in ran) == [f"{name(t)}.zarr" for t in range(4)]
    assert all(x["gpu"] and x["n"] == 8 for x in ran)
    # (volumes 2 to 4 are a pool: one process)
    assert len({x["pid"] for x in ran}) == 2 and len(cluster.ran) == 2
    same_results(tmp_path, plain, range(4))


# --- the port's choice --------------------------------------------------------------------------


def test_volumes_of_one_gpu_task_are_direct_gpu_jobs(tmp_path, cluster, plain):
    """volumes 1 to 4: a GPU job each, no other job, volumes 2 to 4 in one process; the fifth has
    24 batches: a controller and its two GPU jobs"""
    make_data(tmp_path, 5)
    decon(tmp_path, **configs(tmp_path, cluster.launch))
    direct, others = cluster.lines[:4], cluster.lines[4:]
    for k in range(4):
        want = f"--array={k + 1} --cpus-per-task=4 {GPU_PARAM} -t 24:0:00"
        assert cluster.options(k) == want, direct[k]
    assert cluster.options(4) == (
        "--array=5 --cpus-per-task=1 -p cpu_test -n1 --mem-per-cpu=21418M --nice=1000 -t 24:0:00"
    )
    assert len(others) == 3 and all("--gres=gpu:1" in x for x in others[1:])
    ran = cluster.blocks()
    small = [x for x in ran if x["frame"] != f"{name(4)}.zarr"]
    assert [x["n"] for x in small] == [8] * 4 and all(x["gpu"] for x in ran)
    assert len({x["pid"] for x in small if x["frame"] != f"{name(0)}.zarr"}) == 1
    assert sorted(x["n"] for x in ran if x not in small) == [4, 20]
    same_results(tmp_path, plain, range(5))


def test_coordinator_compute_false_gives_the_controllers(tmp_path, cluster, plain):
    """the sbatch lines of 1.0.0rc3, byte for byte but for the names of the task folders"""
    make_data(tmp_path, 2)
    decon(tmp_path, **configs(tmp_path, cluster.launch, coordinatorCompute=False))
    logs = f"-o {tmp_path}/logs/job_%A_%a.out -e {tmp_path}/logs/job_%A_%a.err"
    lines = [x for x in cluster.lines if "cpu_test" in x]
    blocks = [x for x in cluster.lines if "cpu_test" not in x]
    assert len(lines) == len(blocks) == 2
    for k, line in enumerate(lines):
        (folder,) = re.findall(r"jobs\.exec (\S+/(?:pk5d|task_runner)_single_\w+) 1$", line)
        run = f"{cluster.launch} -u -m petakit5d.jobs.exec {folder} 1"
        assert line == (
            f"--array={k + 1} {logs} --cpus-per-task=1 -p cpu_test -n1 --mem-per-cpu=21418M "
            f"--nice=1000 -t 24:0:00 --wrap=date; echo Python command: '{run}'; {run}"
        )
    for line in blocks:
        assert f" --cpus-per-task=4 {GPU_PARAM} -t 24:00:00 --comment=" in line
    same_results(tmp_path, plain, range(2))


@pytest.mark.parametrize(
    "settings, over, direct",
    [
        ({}, {}, True),
        ({"coordinatorCompute": True}, {}, True),
        ({"masterCompute": False}, {}, True),
        ({"coordinatorCompute": False}, {}, False),
        ({"wholeNodeJob": True, "GPUNum": 8}, {}, False),
        ({}, {"gpu_job": False}, False),
        ({}, {"gpu_config_file": ""}, False),
        ({}, {"static": {"parse_parfor": True}}, False),
    ],
)
def test_which_calls_have_direct_jobs(tmp_path, monkeypatch, settings, over, direct):
    cfg = configs(tmp_path, "python", **settings)["gpu_config_file"]
    s = {
        "gpu_job": True,
        "gpu_config_file": cfg,
        "config_file": "",
        "static": {"parse_parfor": False},
        **over,
    }
    assert (D._direct_gpu_settings(s) is not None) is direct
    # (the constant is the default of the key)
    monkeypatch.setattr(D, "DIRECT_GPU_JOBS", False)
    on = settings.get("coordinatorCompute", False) and direct
    assert (D._direct_gpu_settings(s) is not None) is on


@pytest.mark.parametrize("keys", [{}, {"minCPUNum": 1, "maxCPUNum": 24}, {"minCPUNum": 5}])
@pytest.mark.parametrize("block_mem", [None, 100.0, 200.0, 10000.0])
def test_direct_jobs_ask_for_what_the_gpu_task_got(tmp_path, keys, block_mem):
    from petakit5d.jobs import framework
    from petakit5d.jobs.cluster import job_shape

    cfg = configs(tmp_path, "python", **keys)["gpu_config_file"]
    s = {
        "gpu_job": True,
        "gpu_config_file": cfg,
        "config_file": "",
        "static": {"parse_parfor": False},
    }
    gpu = D._direct_gpu_settings(s)
    kw = {"batch_size": (1024,) * 3, "block_size": (256,) * 3, "opts": {"gpu_job": True}}
    cpus, mem = D._direct_resources((3000, 7000, 1500), kw, block_mem, gpu)
    # (the job a controller submits for the volume's GPU task)
    today = {p.python: p.default for p in framework.RUN_TASKS_PARAMS}
    today.update(cpus_per_task=4, mem_allocate=block_mem, gpu_job=True)
    assert cpus == job_shape(framework.apply_config(today, cfg), 1).cpus_per_task
    assert mem >= (block_mem or 0)


def test_direct_jobs_hold_the_merge_of_the_mips(tmp_path):
    cfg = configs(tmp_path, "python", MemPerCPU=1)["gpu_config_file"]
    s = {
        "gpu_job": True,
        "gpu_config_file": cfg,
        "config_file": "",
        "static": {"parse_parfor": False},
    }
    kw = {"batch_size": (1024,) * 3, "block_size": (256,) * 3, "opts": {"gpu_job": True}}
    size = (8000, 20000, 20000)
    cpus, mem = D._direct_resources(size, kw, None, D._direct_gpu_settings(s))
    assert mem == D._in_place_resources(size, kw)[1] > 4 and cpus >= min(16, mem)


# --- failures, kills, resumed runs --------------------------------------------------------------


@pytest.mark.parametrize("place", ["block", "rename"])
def test_a_killed_job_is_submitted_again(tmp_path, cluster, plain, place):
    """a job killed (as by Slurm, for its memory or time) in the block or before the result's
    rename: nothing is published, and a new job like it makes the volume"""
    make_data(tmp_path, 3)
    cluster.ask(f"kill_{place}")
    t0 = time.monotonic()
    decon(tmp_path, **configs(tmp_path, cluster.launch))
    # (no wait for the killed job's marker, 3 minutes)
    assert time.monotonic() - t0 < 120
    (killed,) = [k for k, status in cluster.status.items() if status]
    volume = int(cluster.key(killed).split("_")[1])
    assert f"{name(volume - 1)}.zarr" not in cluster.results[killed]
    again = [k for k in range(len(cluster.lines)) if cluster.options(k) == cluster.options(killed)]
    assert len(cluster.lines) == 4 and again == [killed, 3]
    same_results(tmp_path, plain, range(3))


def test_a_job_killed_between_the_mips(tmp_path, cluster, plain):
    """after the first MIP slab is published: the result is not, a new job makes the volume, and
    what the killed job leaves in the MIP folder is what a controller killed there leaves"""
    left = {}
    for direct in (True, False):
        root = make_data(tmp_path / str(direct), 1)
        cluster.folder = root
        before = set(cluster.status)
        cluster.ask("kill_mip")
        decon(root, **configs(root, cluster.launch, coordinatorCompute=direct))
        (killed,) = [k for k, status in cluster.status.items() if status and k not in before]
        assert cluster.on_gpus()[killed] is direct and not cluster.results[killed]
        same_results(root, plain, [0], clean=False)
        left[direct] = left_behind(root, plain)
    assert left[True] == left[False]
    # (each call of mip_zarr has its own id: temporary slabs and the folder of its flags)
    known = {f"MIPs/{name(0)}_{a}_ID.zarr" for a in "xyz"} | {f"MIPs/zarr_flag/{name(0)}_ID"}
    assert set(left[True]) <= known


@pytest.mark.parametrize("place", ["block", "rename"])
def test_a_run_goes_on_after_a_killed_one(tmp_path, cluster, plain, place, capsys):
    """the first call gives the volume up after all its jobs were killed"""
    make_data(tmp_path, 2)
    cluster.ask(f"kill_{place}", name(1), 2)
    cfg = configs(tmp_path, cluster.launch, maxTrialNum=1)
    decon(tmp_path, **cfg, max_trial_num=1)
    assert "The deconvolution ends: 1 result not made" in capsys.readouterr().out
    assert len(cluster.lines) == 3
    decon(tmp_path, **cfg)
    assert len(cluster.lines) == 4, "a finished volume was submitted again"
    # (the temporary result of the killed call stays, as with a controller)
    same_results(tmp_path, plain, range(2), clean=False)


def test_a_volume_that_fails_does_not_end_the_call(tmp_path, cluster, plain, capsys):
    make_data(tmp_path, 3)
    cluster.ask("fail", f"{name(1)}.zarr")
    decon(tmp_path, **configs(tmp_path, cluster.launch, maxTrialNum=1), max_trial_num=2)
    assert f"The deconvolution ends: 1 result not made: {name(1)}" in capsys.readouterr().out
    # (four jobs, each tries the blocks twice; the others' jobs: none twice)
    tried = [x["frame"] for x in cluster.blocks()]
    assert tried.count(f"{name(1)}.zarr") == 8 and len(tried) == 10
    assert len(cluster.lines) == 6
    assert not (tmp_path / "data" / "matlab_decon" / f"{name(1)}.zarr").exists()
    same_results(tmp_path, plain, [0, 2], clean=False)


@pytest.mark.parametrize("direct", [True, False])
def test_a_run_ends_when_the_raw_file_of_a_volume_goes(
    tmp_path, cluster, plain, monkeypatch, capsys, direct
):
    """a direct volume has 18 tries, not 3: it was given up, and the run went on for ever"""
    from petakit5d.jobs import files

    make_data(tmp_path, 2)
    monkeypatch.setattr(files, "LATE_FILE_TIME", 4.0)
    raw, real, waits = tmp_path / "data" / f"{name(1)}.zarr", files.wait_for_files, []

    def wait(groups, seconds):
        waits.append(seconds)
        assert len(waits) < 40, "the run doesn't end"
        if raw.exists():
            shutil.rmtree(raw)
        return real(groups, seconds)

    monkeypatch.setattr(files, "wait_for_files", wait)
    cfg = configs(tmp_path, cluster.launch, maxJobNum=1, coordinatorCompute=direct)
    decon(tmp_path, **cfg)
    said = capsys.readouterr()
    assert "1 file of" in said.err and "not there any more" in said.err
    assert f"The deconvolution ends: 1 result not made: {name(1)}" in said.out
    same_results(tmp_path, plain, [0])


@pytest.mark.parametrize("save_zarr", [True, False])
@pytest.mark.parametrize("direct", [True, False])
def test_a_finished_first_file_gets_its_mask_from_a_job(tmp_path, cluster, direct, save_zarr):
    """(parity row DC9) a GPU decon in one piece whose first file has its result but no mask: the
    job makes only the mask, as a full decon does, with direct GPU jobs on and off (they are the
    large files', which have no such masks)"""
    kw = {"large_file": False, "save_zarr": save_zarr}
    full, root = (make_data(tmp_path / x, 1) for x in ("full", "root"))
    decon(full, gpu_job=False, parse_cluster=False, edge_erosion=3, **kw)
    decon(root, gpu_job=False, parse_cluster=False, edge_erosion=0, **kw)
    out = f"data/matlab_decon/{name(0)}" + (".zarr" if save_zarr else ".tif")
    mask = f"data/matlab_decon/Masks/{name(0)}_eroded.zarr"

    def stamp(p):
        return p.stat().st_ino, p.stat().st_mtime_ns

    before = stamp(root / out)
    cfg = configs(root, cluster.launch, coordinatorCompute=direct)
    decon(root, edge_erosion=3, **kw, **cfg)
    assert stamp(root / out) == before, "the finished result was made again"
    assert files_of(root / mask) == files_of(full / mask)
    assert len(files_of(root / mask)) > 1


@pytest.mark.parametrize("gpu", [True, False])
@pytest.mark.parametrize("fill", [None, "lines"])
def test_a_psf_that_cannot_be_read_fails_in_the_jobs(tmp_path, cluster, capsys, gpu, fill):
    """not in the call (with psf_gen the call reads it first), which would leave the other
    channels' volumes too: the controllers' jobs fail, as before"""
    make_data(tmp_path, 1)
    (tmp_path / "PSF.tif").write_bytes(b"not a tiff")
    kw = {"psf_gen": False, "max_trial_num": 2, "gpu_job": gpu, "edge_fill": fill}
    decon(tmp_path, **configs(tmp_path, cluster.launch), **kw)
    assert "The deconvolution ends: 1 result not made" in capsys.readouterr().out
    assert cluster.on_gpus() == [False, False] and not cluster.blocks()
    logs = [p.read_text(errors="replace") for p in cluster.logs.values()]
    assert len(logs) == 2 and all('PSF.tif" as a TIFF' in x for x in logs), logs


@pytest.mark.parametrize("gpu, fill", [(False, None), (True, "lines")])
def test_a_psf_that_cannot_be_read_leaves_the_other_channels(tmp_path, cluster, gpu, fill):
    """the channel with the bad PSF comes first; the other one's volume is made, as in a call of
    its own"""
    from petakit5d.io import read_zarr

    roots = [make_data(tmp_path / x, 1) for x in ("one", "two")]
    (tmp_path / "bad.tif").write_bytes(b"not a tiff")
    other = name(0).replace("CamA", "CamB")
    got = []
    for root, bad in zip(roots, (False, True), strict=True):
        data = root / "data"
        shutil.copytree(data / f"{name(0)}.zarr", data / f"{other}.zarr")
        channels, psfs = ["CamB_ch0"], [str(root / "PSF.tif")]
        if bad:
            channels, psfs = ["CamA_ch0", *channels], [str(tmp_path / "bad.tif"), *psfs]
        kw = {"channel_patterns": channels, "psf_fullpaths": psfs, "psf_gen": False}
        kw |= {"gpu_job": gpu, "edge_fill": fill, "max_trial_num": 1}
        decon(root, **configs(root, cluster.launch), **kw)
        got.append(np.asarray(read_zarr(str(data / "matlab_decon" / f"{other}.zarr"))))
    assert got[0].any() and np.array_equal(*got)
    assert not (roots[1] / "data" / "matlab_decon" / f"{name(0)}.zarr").exists()


# (with controllers each GPU job's failure takes 45 s to be seen)
@pytest.mark.parametrize("direct, tries", [(True, 1), (True, 2), (False, 1)])
def test_a_failing_volume_gets_as_many_gpu_jobs_as_with_controllers(
    tmp_path, cluster, direct, tries
):
    make_data(tmp_path, 1)
    cluster.ask("fail")
    cfg = configs(tmp_path, cluster.launch, maxTrialNum=tries, coordinatorCompute=direct)
    decon(tmp_path, **cfg, max_trial_num=1)
    assert sum(cluster.on_gpus()) == 2 * tries


def two_equal_jobs(tmp_path: Path, cluster: Cluster) -> None:
    """Slurm took the job, but sbatch says it didn't: a second job is submitted, and both run"""
    make_data(tmp_path, 1)
    cluster.gpus = 2
    fn = cluster.fake.folder / "sbatch"
    fn.rename(cluster.fake.folder / "sbatch_real")
    fn.write_text(
        f'#!/bin/bash\n"{cluster.fake.folder}/sbatch_real" "$@" > "{tmp_path}/answer"\n'
        f'case " $* " in *" --test-only "*) ;; *) if mkdir "{tmp_path}/lost" 2>/dev/null; then\n'
        'echo "sbatch: error: Socket timed out on send/recv operation" >&2; exit 1; fi;; esac\n'
        f'cat "{tmp_path}/answer"\n'
    )
    fn.chmod(0o755)
    decon(tmp_path, **configs(tmp_path, cluster.launch))
    # (the call ends once the result is there, the second job a little later)
    deadline = time.monotonic() + 60
    while len(cluster.status) < 2 and time.monotonic() < deadline:
        time.sleep(0.1)


def test_a_job_whose_sbatch_failed_is_waited_for(tmp_path, cluster, plain):
    cluster.ask("slow")
    two_equal_jobs(tmp_path, cluster)
    same_results(tmp_path, plain, [0])
    assert cluster.on_gpus() == [True, True] and cluster.status == {0: 0, 1: 0}
    assert len(cluster.blocks()) == 1, "the volume was computed twice"


def test_two_equal_jobs_that_start_at_once(tmp_path, cluster, plain):
    """both look for an earlier job before either is recorded: one makes the volume, the other
    waits for it (both went on, and one ended with an error once the other had put the result in
    place)"""
    Path(f"{cluster.log}.at_once").touch()
    two_equal_jobs(tmp_path, cluster)
    assert len(list(tmp_path.glob("blocks.log.looked_*"))) == 2, "the jobs didn't meet"
    same_results(tmp_path, plain, [0])
    assert cluster.status == {0: 0, 1: 0}
    assert len(cluster.blocks()) == 1, "the volume was computed twice"


# --- jobs that Slurm refuses, and maxJobNum -----------------------------------------------------


REFUSED = "sbatch: error: Batch job submission failed: Invalid partition name specified"


@pytest.fixture
def fast_clock(monkeypatch):
    """the minute between the tries of a refused job takes a second"""
    monkeypatch.setattr(single, "_clock", lambda: 60 * time.monotonic())


def refuse(fake, pattern: str) -> Path:
    """from now on sbatch refuses the jobs whose arguments match a shell pattern; their log"""
    fn = fake.folder / "sbatch"
    fn.rename(fake.folder / "sbatch_real")
    log = fake.folder / "refused.log"
    fn.write_text(
        f'#!/bin/bash\ncase " $* " in *" --test-only "*) ;; *"{pattern}"*)\n'
        f'echo "$*" >> "{log}"; echo "{REFUSED}" >&2; exit 1;; esac\n'
        f'exec "{fake.folder}/sbatch_real" "$@"\n'
    )
    fn.chmod(0o755)
    return log


def test_refused_gpu_jobs_end_the_call(tmp_path, fake_slurm, fast_clock):
    """with a controller, each of them submitted and gave up its GPU job by itself"""
    from petakit5d.jobs.refusals import SlurmSubmitError

    make_data(tmp_path, 2)
    log = refuse(fake_slurm, "-p gpu_test")
    with pytest.raises(SlurmSubmitError, match="Invalid partition name") as err:
        decon(tmp_path, **configs(tmp_path, sys.executable))
    assert "-p gpu_test" in str(err.value) and "gpu.json" in str(err.value)
    assert len(log.read_text().splitlines()) == 3 and not fake_slurm.calls("sbatch")


def test_a_refused_volume_is_given_up_alone(tmp_path, cluster, plain, monkeypatch, capsys):
    from petakit5d.jobs.refusals import JobRefusedError

    real, asked = single.submit_single_job, []

    def submit(task, job_id, tid, **kw):
        if tid == 2:
            asked.append(tid)
            raise JobRefusedError(REFUSED)
        return real(task, job_id, tid, **kw)

    monkeypatch.setattr(single, "submit_single_job", submit)
    make_data(tmp_path, 3)
    decon(tmp_path, **configs(tmp_path, cluster.launch))
    assert asked == [2] and len(cluster.lines) == 2
    said = capsys.readouterr()
    assert said.err.count("is given up") == 1 and name(1) in said.err
    same_results(tmp_path, plain, [0, 2])


def test_refused_gpu_jobs_go_to_the_other_place(tmp_path, cluster, plain, fast_clock, capsys):
    make_data(tmp_path, 3)
    log = refuse(cluster.fake, "-p gpu_test")
    other = GPU_PARAM.replace("gpu_test", "gpu_other")
    places = [{"SlurmParam": other, "memPerCPU": 31.375, "maxCPUNum": 16, "minCPUNum": 4}]
    cfg = configs(tmp_path, cluster.launch, SlurmAlternatives=places, minCPUNum=8)
    decon(tmp_path, **cfg)
    # (each place has its own minCPUNum)
    assert all("--cpus-per-task=8 " in x for x in log.read_text().splitlines())
    assert all("--cpus-per-task=4 " in x for x in cluster.lines)
    assert len(log.read_text().splitlines()) == 3
    assert "Their jobs go to another place" in capsys.readouterr().err
    assert len(cluster.lines) == 3 and all(other in x for x in cluster.lines)
    same_results(tmp_path, plain, range(3))


@pytest.mark.parametrize("most", [0, 1, 2])
def test_max_job_num_limits_the_direct_jobs(tmp_path, cluster, plain, most):
    """it counts volumes: one that is done gives its place to the next, also while its job still
    ends (here each ends only after that, whichever is done first): there can be a job more per
    finished volume"""
    make_data(tmp_path, 4)
    cluster.ask("linger", times=max(1, most) + 1)
    cluster.gpus = 4
    decon(tmp_path, **configs(tmp_path, cluster.launch, maxJobNum=most))
    assert cluster.peak == max(1, most) and len(cluster.lines) == 4
    assert cluster.most_jobs > max(1, most) and not cluster.twice
    same_results(tmp_path, plain, range(4))


def test_a_failed_volume_gives_its_place_to_the_next(tmp_path, cluster, plain):
    make_data(tmp_path, 3)
    cluster.ask("fail", f"{name(0)}.zarr")
    cfg = configs(tmp_path, cluster.launch, maxJobNum=1, maxTrialNum=1)
    decon(tmp_path, **cfg, max_trial_num=1)
    assert cluster.peak == 1 and len(cluster.lines) == 4
    same_results(tmp_path, plain, [1, 2], clean=False)


def test_max_job_num_does_not_limit_the_controllers(tmp_path, fake_slurm, monkeypatch):
    """(no job runs: the first round's submissions)"""
    from petakit5d.jobs import files

    class RoundOver(Exception):
        pass

    def stop(groups, seconds):
        raise RoundOver

    make_data(tmp_path, 4, {1: LARGE, 2: LARGE})
    monkeypatch.setattr(files, "wait_for_files", stop)
    with pytest.raises(RoundOver):
        decon(tmp_path, **configs(tmp_path, sys.executable, maxJobNum=1))
    sent = [x for x in fake_slurm.calls("sbatch") if "--test-only" not in x]
    assert ["--gres=gpu" in x for x in sent] == [True, False, False]


def test_volumes_waiting_for_a_place_go_on_when_one_is_done(tmp_path, cluster, monkeypatch):
    """not only when every running volume is done, or after the round's 30 s"""
    from petakit5d.jobs import files

    make_data(tmp_path, 4)
    real, waits = files.wait_for_files, []

    def wait(groups, seconds):
        waits.append(groups)
        return real(groups, seconds)

    monkeypatch.setattr(files, "wait_for_files", wait)
    decon(tmp_path, **configs(tmp_path, cluster.launch, maxJobNum=2))
    result = [f"{name(t)}.zarr" for t in range(4)]
    first = [[os.path.basename(x) for x in g] for g in waits[0]]
    assert first == [result, [result[0]], [result[1]]]
    # (none waits for a place)
    assert len(waits[-1]) == 1


# --- the launch command, and the limit of 20 batches ---------------------------------------------


def test_a_gpu_file_without_launch_command_gets_the_cpu_files(tmp_path, cluster, plain):
    """as before, when the controllers, started with it, submitted the GPU jobs"""
    make_data(tmp_path, 1)
    cfg = configs(tmp_path, cluster.launch)
    gpu = json.loads((tmp_path / "gpu.json").read_text())
    del gpu["PythonLaunchStr"]
    (tmp_path / "gpu.json").write_text(json.dumps(gpu))
    decon(tmp_path, **cfg)
    assert len(cluster.lines) == 1 and cluster.launch in cluster.lines[0]
    same_results(tmp_path, plain, [0])


def test_volumes_of_20_batches_are_direct_and_of_21_not(tmp_path, cluster):
    make_data(tmp_path, 2, {0: BATCHES_20, 1: BATCHES_21})
    decon(tmp_path, **configs(tmp_path, cluster.launch))
    assert cluster.on_gpus() == [True, False, True, True]
    assert sorted(x["n"] for x in cluster.blocks()) == [1, 20, 20]
