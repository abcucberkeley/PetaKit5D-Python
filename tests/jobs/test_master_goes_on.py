"""A process that computes tasks itself (``master_compute``) goes on with the next waiting task at
once, up to the next look at Slurm (parity row J11), and never runs one that a job has.
And ``maxJobNum`` counts a job as long as Slurm has it, also one that goes on with other batches'
tasks."""

from __future__ import annotations

import os
import sys
from collections import Counter

import pytest

from petakit5d.jobs import config, single
from petakit5d.jobs.framework import run_tasks
from petakit5d.jobs.tasks import Task
from petakit5d.testing import slurm_fake
from petakit5d.testing.slurm_fake import hide_slurm
from petakit5d.testing.slurm_run import JobRunner

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Task runners are Linux only."),
    pytest.mark.timeout(300),
]

WORK = """
import os, time
def work(out, seconds, log):
    with open(log, "a") as fh:
        fh.write(f"{os.path.basename(out)} {os.getpid()}\\n")
    time.sleep(seconds)
    with open(out + ".part", "w") as fh:
        fh.write(out)
    os.replace(out + ".part", out)
"""


@pytest.fixture(autouse=True)
def fresh_session(tmp_path_factory, monkeypatch):
    hide_slurm(monkeypatch, tmp_path_factory.mktemp("no_slurm"))
    for name in ("SLURM_CPUS_PER_TASK", "PETAKIT5D_RUNNER_STATE"):
        monkeypatch.delenv(name, raising=False)
    single.reset()
    config.clear_cache()


def run(tmp_path, fake, n, seconds, delay, at_once=2, **kw):
    """n tasks whose jobs stay pending for ``delay`` s: who ran each (process ids)"""
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "pace_work.py").write_text(WORK)
    for d in ("logs", "out", "jobs"):
        (tmp_path / d).mkdir()
    (tmp_path / "in").write_text("x")
    outs = [str(tmp_path / "out" / f"o{k}") for k in range(n)]
    log = tmp_path / "ran.txt"
    tasks = [
        Task("pace_work:work", [o, seconds, str(log)], path=[str(tmp_path / "work")]) for o in outs
    ]
    runner = JobRunner(fake, tmp_path / "jobs", at_once=at_once, delay=delay)
    runner.start()
    try:
        done = run_tasks([str(tmp_path / "in")] * n, outs, tasks, slurm_param="-p cpu_test",
                         job_log_dir=str(tmp_path / "logs"), python_launch_str=runner.launch,
                         **kw)  # fmt: skip
    finally:
        runner.end()
    assert all(done) and all(os.path.isfile(o) for o in outs)
    ran = [x.split() for x in log.read_text().splitlines()]
    assert Counter(x[0] for x in ran).most_common(1)[0][1] == 1, ran
    limit = kw.get("max_job_num")
    assert limit is None or runner.largest <= limit, f"{runner.largest} jobs"
    return [int(x[1]) == os.getpid() for x in ran]


def test_short_tasks_are_not_one_per_look_at_slurm(tmp_path, fake_slurm):
    here = run(tmp_path, fake_slurm, 12, 0.2, 120)
    assert here == [True] * 12
    # (a query per task before)
    assert len(fake_slurm.calls("squeue")) <= 6
    # the last batch never gets a job; those of the others were pending, and are cancelled
    assert len(fake_slurm.calls("sbatch")) == 11
    cancelled = {x.split()[-1] for x in fake_slurm.calls("scancel")}
    assert cancelled >= {f"{1000 + k}_{k + 1}" for k in range(11)}


def test_tasks_whose_jobs_start_meanwhile_run_once(tmp_path, fake_slurm):
    here = run(tmp_path, fake_slurm, 24, 0.5, 2)
    assert True in here and False in here


def test_batches_that_the_limit_holds_back_are_taken_too(tmp_path, fake_slurm):
    here = run(tmp_path, fake_slurm, 10, 0.1, 120, max_job_num=3)
    assert here == [True] * 10
    assert len(fake_slurm.calls("squeue")) <= 6
    assert len(fake_slurm.calls("sbatch")) <= 3


def test_jobs_that_go_on_with_other_tasks_count_in_the_limit(tmp_path, fake_slurm):
    """the first tasks end just before a round looks at the jobs"""
    kw = {"max_job_num": 3, "master_compute": False, "query_interval": 0.2}
    here = run(tmp_path, fake_slurm, 40, 0.15, 0, at_once=3, **kw)
    assert here == [False] * 40
