"""Submissions that Slurm refuses (jobs.refusals): those that can't pass by themselves end the call,
or go to another place or to the process that computes tasks itself; the others are waited for.

Python only: MATLAB submits a refused job again in every round, for ever (parity row J4). The
fake Slurm refuses with sbatch's own texts (Slurm 25.05). Every test that could loop for ever
without the fix has a watchdog on the loop's pauses."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from petakit5d.jobs import alternatives, config, framework, refusals, single
from petakit5d.jobs.framework import run_tasks
from petakit5d.jobs.refusals import (
    PASSES,
    REFUSED,
    UNSURE,
    JobRefusedError,
    PendingWatch,
    Refusals,
    SlurmSubmitError,
)
from petakit5d.jobs.slurm import CommandResult, pending_reasons
from petakit5d.jobs.tasks import Task
from petakit5d.testing import slurm_fake
from petakit5d.testing.slurm_fake import SLURM_JOB_VARIABLES

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")

FAILED = "sbatch: error: Batch job submission failed: "
PARTITION = (
    "sbatch: error: invalid partition specified: nosuch\n" + FAILED + "Invalid partition name "
    "specified"
)
POLICY = (
    FAILED + "Job violates accounting/QOS policy (job submit limit, user's size and/or time limits)"
)
SUBMIT_LIMIT = "sbatch: error: QOSMaxSubmitJobPerUserLimit\n" + POLICY
NO_NODE = FAILED + "Requested node configuration is not available"
ACCOUNT = FAILED + "Invalid account or account/partition combination specified"
GROUP = FAILED + "User's group not permitted to use this partition"
SOMETHING = FAILED + "Something this port has never seen"
MAIN = "-p nosuch --qos qos_normal -n1 --mem-per-cpu=21418M"
OTHER = "-p gpu8 --qos qos_normal -n1 --mem-per-cpu=7800M"


TASKS = """
def work(path):
    with open(path, "w") as fh:
        fh.write("made here")
"""


class Endless(AssertionError):
    """the watchdog: the loop didn't end"""


class Clock:
    """a clock the loops' pauses move, with things to do at given times"""

    def __init__(self, limit: float) -> None:
        self.now, self.limit = 1000.0, 1000.0 + limit
        self.at: list[tuple[float, object]] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.5)
        for item in [x for x in self.at if x[0] <= self.now - 1000.0]:
            self.at.remove(item)
            item[1]()
        if self.now > self.limit:
            raise Endless(f"the call still runs after {self.now - 1000:.0f} s")


@pytest.fixture
def clock(monkeypatch):
    # (the module run_tasks takes now: test_cluster_fake_slurm forgets the one imported before it)
    from petakit5d.jobs import cluster

    c = Clock(3600)
    monkeypatch.setattr(cluster, "_clock", c.clock)
    monkeypatch.setattr(cluster, "_sleep", c.sleep)
    monkeypatch.setattr(single, "_clock", c.clock)
    for name in (*SLURM_JOB_VARIABLES, "PETAKIT5D_RUNNER_STATE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(framework, "_slurm_available", lambda: True, raising=False)
    single.reset()
    alternatives.reset()
    config.clear_cache()
    alternatives.default_session().set_timing(view_age=0)
    yield c
    single.reset()
    alternatives.reset()
    config.clear_cache()


def files(folder: Path, n: int) -> tuple[list[str], list[str], list[Task]]:
    (folder / "out").mkdir()
    ins = [str(folder / f"in_{k}.txt") for k in range(1, n + 1)]
    outs = [str(folder / "out" / f"out_{k}.txt") for k in range(1, n + 1)]
    for fn in ins:
        Path(fn).write_text("x")
    (folder / "refused_tasks.py").write_text(TASKS)
    return ins, outs, [Task("refused_tasks:work", [o], path=[str(folder)]) for o in outs]


def call(folder: Path, lists, **params) -> list[bool]:
    settings = {
        "master_compute": False,
        "parse_cluster": True,
        "slurm_param": MAIN,
        "query_interval": 5,
        "job_log_dir": str(folder),
        "task_runner": False,
        **params,
    }
    return run_tasks(*lists, **settings)


# --- the two kinds ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (PARTITION, REFUSED),
        # (a name with a word of the other kind)
        (FAILED + "invalid partition specified: busy", REFUSED),
        (FAILED + "Invalid account or account/partition combination specified", REFUSED),
        (FAILED + "Invalid qos specification", REFUSED),
        (FAILED + "Invalid generic resource (gres) specification", REFUSED),
        (FAILED + "Invalid feature specification", REFUSED),
        (NO_NODE, REFUSED),
        ("sbatch: error: CPU count per node can not be satisfied\n" + NO_NODE, REFUSED),
        (FAILED + "Requested time limit is invalid (missing or exceeds some limit)", REFUSED),
        (FAILED + "User's group not permitted to use this partition", REFUSED),
        (FAILED + "Memory required by task is not available", REFUSED),
        ("sbatch: unrecognized option '--nosuch'", REFUSED),
        ("sbatch: error: Invalid --time specification", REFUSED),
        ("sbatch: error: QOSMaxCpuPerJobLimit\n" + POLICY, REFUSED),
        ("sbatch: error: QOSMaxWallDurationPerJobLimit\n" + POLICY, REFUSED),
        ("sbatch: error: AssocMaxNodePerJobLimit\n" + POLICY, REFUSED),
        ("sbatch: error: QOSMinGRES\n" + POLICY, REFUSED),
        (SUBMIT_LIMIT, PASSES),
        ("sbatch: error: AssocMaxSubmitJobLimit\n" + POLICY, PASSES),
        ("sbatch: error: AssocGrpSubmitJobsLimit\n" + POLICY, PASSES),
        ("sbatch: error: QOSMaxCpuPerUserLimit\n" + POLICY, PASSES),
        (FAILED + "Socket timed out on send/recv operation", PASSES),
        (FAILED + "Unable to contact slurm controller (connect failure)", PASSES),
        (FAILED + "Slurm backup controller in standby mode", PASSES),
        (FAILED + "Resource temporarily unavailable", PASSES),
        (FAILED + "Rate limit exceeded, please retry momentarily", PASSES),
        (FAILED + "Requested partition configuration not available now", PASSES),
        (FAILED + "Required partition not available (inactive or drain)", PASSES),
        (FAILED + "Required node not available (down, drained or reserved)", PASSES),
        # (a submit limit or a job's size: Slurm doesn't say which)
        (POLICY, UNSURE),
        (SOMETHING, UNSURE),
        ("", UNSURE),
    ],
)
def test_refusal_kinds(text, kind):
    result = CommandResult(("sbatch",), 1, "", text)
    assert refusals.refusal_kind(result)[0] == kind


def test_a_killed_sbatch_is_no_refusal():
    for result in (
        CommandResult(("sbatch",), -9, "", PARTITION),
        CommandResult(("sbatch",), None, "", "", error="no such file"),
        CommandResult(("sbatch",), None, "", PARTITION, timed_out=True),
    ):
        assert refusals.refusal_kind(result)[0] == UNSURE


def refuse(text: str) -> CommandResult:
    return CommandResult(("sbatch",), 1, "", text)


def asked(r: Refusals, options: tuple, text: str, times, array_id: int = 1, **kw) -> list[bool]:
    """whether the options are given up after a refusal at each of the times"""
    return [r.failed(options, array_id, refuse(text), t, **kw).given_up for t in times]


@pytest.fixture
def new_process():
    refusals.forget_accepted()
    yield
    refusals.forget_accepted()


def test_only_the_same_refusal_in_a_row_counts(new_process):
    r = Refusals()
    options = (2, MAIN, "", "-t 1:00:00")
    assert asked(r, options, PARTITION, (0, 30)) == [False] * 2
    assert asked(r, options, NO_NODE, (60, 90)) == [False] * 2
    assert asked(r, options, SUBMIT_LIMIT, (120,)) == [False]
    assert not r.waits(options, 1, 120)
    assert asked(r, options, NO_NODE, (150, 180, 210)) == [False, False, True]
    assert "not available" in r.given_up(options, 7, 211)
    # other CPUs are another question; a wrong partition is the same one
    assert r.given_up((4, *options[1:]), 1, 211) is None
    assert asked(r, options, PARTITION, (300, 330, 360))[-1]
    assert r.given_up((4, *options[1:]), 1, 361)
    # a later job of the call asks again after 10 minutes, once
    assert r.given_up(options, 1, 360 + 600) is None
    assert asked(r, options, PARTITION, (960,)) == [True]


def test_what_slurm_took_before_is_asked_for_2_hours(new_process):
    options = (2, "-p a --account=b --qos c -n1", "", "-t 1:00:00")
    Refusals().accepted(options, 1)
    # (in a later call too; the same partition, account and QOS in other words and another size)
    same = (8, "--partition=a -A b -q c -n1 --mem-per-cpu=5G", "", "-t 9:00:00")
    times = (0, 30, 60, *range(660, 7860, 600))
    for text in (ACCOUNT, GROUP):
        r = Refusals()
        assert asked(r, same, text, times) == [False] * (len(times) - 1) + [True]
        assert times[-1] == 7260
    # another cluster
    for o in ("-M z", "--clusters=z"):
        assert asked(Refusals(), (2, f"-p a -A b -q c {o}"), ACCOUNT, (0, 30, 60))[-1]
    # another QOS, or a size Slurm never took
    assert asked(Refusals(), (2, "-p a -A b -q d"), ACCOUNT, (0, 30, 60))[-1]
    assert asked(Refusals(), same, NO_NODE, (0, 30, 60))[-1]
    assert not any(asked(Refusals(), options, NO_NODE, (0, 30, 60)))


def test_a_process_that_computes_asks_for_ever(new_process):
    r = Refusals()
    options = (2, MAIN, "", "-t 1:00:00")
    assert not any(asked(r, options, PARTITION, range(0, 90000, 600), computes=True))
    assert r.held(options, 1, 89500) and not r.waits(options, 1, 90000)


def test_a_refused_array_index_counts_for_itself(new_process):
    r = Refusals()
    options = (2, MAIN, "", "-t 1:00:00")
    r.accepted(options, 1)
    bad = FAILED + "Invalid job array specification"
    assert asked(r, options, bad, (0, 30, 60), array_id=4000) == [False, False, True]
    assert r.given_up(options, 4000, 61) and r.given_up(options, 1, 61) is None


@pytest.mark.parametrize(
    ("reason", "warns"),
    [
        ("PartitionConfig", True),
        ("BadConstraints", True),
        ("AccountNotAllowed", True),
        ("InvalidQOS", True),
        ("JobHeldAdmin", True),
        ("QOSMaxCpuPerJobLimit", True),
        ("AssocMaxNodePerJobLimit", True),
        ("PartitionTimeLimit", True),
        ("Priority", False),
        ("Resources", False),
        ("QOSMaxCpuPerUserLimit", False),
        ("AssocGrpCpuLimit", False),
        ("JobHeldUser", False),
        ("ReqNodeNotAvail", False),
    ],
)
def test_reasons_that_may_never_pass(reason, warns):
    w = PendingWatch()
    assert w.look(["1_1", "2_2"], {"1_1": reason, "2_2": reason}, 0) == ""
    assert w.look(["1_1", "2_2"], {"1_1": reason, "2_2": reason}, 599) == ""
    text = w.look(["1_1", "2_2"], {"1_1": reason, "2_2": reason}, 600)
    assert (
        "job 1_1 (and 1 more)" in text and reason in text and "may never start" in text
    ) == warns
    assert w.look(["1_1"], {"1_1": reason}, 6000) == "" or not warns


def test_each_reason_warns_once():
    w = PendingWatch()
    jobs = {"1_1": "PartitionConfig", "2_2": "InvalidQOS", "3_3": "PartitionConfig"}
    assert w.look(jobs, jobs, 0) == ""
    text = w.look(jobs, jobs, 600)
    assert text.count("may never start") == 2
    assert "1_1 (and 1 more)" in text and '"InvalidQOS"' in text
    assert w.look(jobs, jobs, 1200) == ""
    later = {"4_4": "BadConstraints", "5_5": "InvalidQOS"}
    assert w.look(later, later, 2000) == ""
    text = w.look(later, later, 2600)
    assert text.count("may never start") == 1 and '"BadConstraints"' in text


def test_only_the_same_reason_all_the_time_warns():
    w = PendingWatch()
    for t, reason in ((0, "PartitionConfig"), (300, "Priority"), (400, "PartitionConfig")):
        assert w.look(["1_1"], {"1_1": reason}, t) == ""
    assert w.look(["2_2"], {}, 700) == "" and w.look(["1_1"], {"1_1": "InvalidQOS"}, 990) == ""
    assert w.look(["1_1"], {}, 1600) == "", "a job that runs"


def test_reasons_are_read_from_squeue():
    text = (
        "             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)\n"
        "            1000_1 cpu_queue     wrap     user PD       0:00      1 (PartitionConfig)\n"
        "            1000_2 cpu_queue     wrap     user  R       0:07      1 node12\n"
        "              1003 cpu_queue PD (x) y     user PD       0:00      1 (Priority)\n"
        "            1000_4 cpu_queue     wrap     user PD       0:00      1 "
        "(ReqNodeNotAvail, UnavailableNodes:node12)\n"
    )
    want = {"1000_1": "PartitionConfig", "1003": "Priority", "1000_4": "ReqNodeNotAvail"}
    assert pending_reasons(text) == want


# --- cluster mode -------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [PARTITION, NO_NODE])
def test_a_refusal_that_cannot_pass_ends_the_call(fake_slurm, tmp_path, clock, text, capsys):
    fake_slurm.fail("sbatch", text)
    with pytest.raises(SlurmSubmitError) as err:
        call(tmp_path, files(tmp_path, 4), cpus_per_task=3)
    said = str(err.value)
    assert " ".join(text.split()) in said
    assert "--cpus-per-task=3 -p nosuch" in said and " -t " in said
    assert "4 of 4 batches (4 tasks)" in said
    assert err.value.identifier == "petakit5d:jobs:submissionRefused"
    # one batch tried three times over a minute; the others have the same options
    assert fake_slurm.call_count("sbatch") == 3
    assert 60 <= clock.now - 1000 < 120
    assert capsys.readouterr().err.count("Slurm refuses jobs with these options") == 1


def test_the_error_names_the_config_file_and_gpu_jobs(fake_slurm, tmp_path, clock):
    fake_slurm.fail("sbatch", PARTITION)
    fn = tmp_path / "gpu.json"
    fn.write_text(json.dumps({"SlurmParam": MAIN}))
    with pytest.raises(SlurmSubmitError, match="refuses the GPU jobs of 2") as err:
        call(tmp_path, files(tmp_path, 2), gpu_job=True, config_file=str(fn))
    assert str(fn) in str(err.value)


def test_the_error_says_what_a_new_call_goes_on_from(fake_slurm, tmp_path, clock):
    # results are kept; the flags of a large file's blocks are in a folder named by the uuid
    ins, outs, tasks = files(tmp_path, 3)
    fake_slurm.fail("sbatch", PARTITION)
    Path(outs[0]).write_text("done")
    with pytest.raises(SlurmSubmitError, match="run it again: finished results are kept") as err:
        call(tmp_path, (ins, outs, tasks))
    assert err.value.tasks == (1, 2) and "uuid" not in str(err.value)
    flags = [f"{tmp_path}/DSR//zarr_flag/x_u1//block_{k}.mat" for k in range(3)]
    with pytest.raises(
        SlurmSubmitError, match="only by a call with the same uuid and settings"
    ) as err:
        call(tmp_path, (ins, flags, tasks))
    assert "are kept" not in str(err.value) and err.value.tasks == (0, 1, 2)


def test_a_refusal_that_passes_is_waited_for(fake_slurm, tmp_path, clock, capsys):
    lists = files(tmp_path, 2)
    fake_slurm.fail("sbatch", SUBMIT_LIMIT)
    fake_slurm.set_job_states("1000_1", ["R", "done"], lists[1][:1])
    fake_slurm.set_job_states("1001_2", ["R", "done"], lists[1][1:])
    clock.at.append((1800, lambda: fake_slurm.recover("sbatch")))
    assert call(tmp_path, lists) == [True, True]
    assert clock.now - 1000 > 1800
    text = capsys.readouterr()
    assert "it is tried again in the next round" in text.out
    assert "Warning: no job could be submitted" not in text.err


def test_an_unknown_refusal_is_waited_for_with_one_warning(fake_slurm, tmp_path, clock, capsys):
    lists = files(tmp_path, 2)
    fake_slurm.fail("sbatch", SOMETHING)
    fake_slurm.set_job_states("1000_1", ["R", "done"], lists[1][:1])
    fake_slurm.set_job_states("1001_2", ["R", "done"], lists[1][1:])
    clock.at.append((1800, lambda: fake_slurm.recover("sbatch")))
    assert call(tmp_path, lists) == [True, True]
    err = capsys.readouterr().err
    assert err.count("Warning: no job could be submitted for 10 minutes") == 1
    assert SOMETHING in err and "-p nosuch" in err


def test_a_short_refusal_is_no_reason_to_give_up(fake_slurm, tmp_path, clock):
    # (a controller that reads its configuration again)
    lists = files(tmp_path, 1)
    fake_slurm.fail("sbatch", PARTITION)
    fake_slurm.set_job_states("1000_1", ["R", "done"], lists[1])
    clock.at.append((45, lambda: fake_slurm.recover("sbatch")))
    assert call(tmp_path, lists) == [True]


@pytest.mark.parametrize("tries", [1, 3])
def test_running_jobs_end_before_the_error(fake_slurm, tmp_path, clock, tries):
    # batch 1 runs when Slurm begins to refuse; its job ends, with its output, much later
    lists = files(tmp_path, 3)
    fake_slurm.set_job_states("1000_1", ["R"] * 40 + ["done"], None)
    from petakit5d.jobs import cluster

    real = cluster._ClusterLoop._submitted

    def submitted(self, b, *a):
        fake_slurm.fail("sbatch", PARTITION)
        refusals.forget_accepted()  # (as if batch 1 had other options)
        real(self, b, *a)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cluster._ClusterLoop, "_submitted", submitted)
        clock.at.append((150, lambda: Path(lists[1][0]).write_text("by the job")))
        with pytest.raises(SlurmSubmitError, match=r"2 of 3 batches \(2 tasks\)"):
            call(tmp_path, lists, max_trial_num=tries)
    assert Path(lists[1][0]).read_text() == "by the job"
    assert clock.now - 1000 >= 150, "the call didn't wait for its running job"
    assert fake_slurm.call_count("sbatch") == 4


def test_an_output_seen_late_is_there_before_the_error(fake_slurm, tmp_path, clock):
    # batch 1's only job ends, and shared storage shows its output 20 s later: the caller, which
    # may go on with what is there, gets the error after that
    lists = files(tmp_path, 2)
    fake_slurm.set_job_states("1000_1", ["R"] * 20 + ["done"], None)
    from petakit5d.jobs import cluster

    real, query, ended = cluster._ClusterLoop._submitted, cluster._ClusterLoop._query, []

    def submitted(self, b, *a):
        fake_slurm.fail("sbatch", PARTITION)
        refusals.forget_accepted()  # (as if batch 1 had other options)
        real(self, b, *a)

    def queried(self, *a):
        query(self, *a)
        if self.trials[0] and self.cur[0] < 0 and not ended:
            ended.append(clock.now)
            late = clock.now - 1000 + 20
            clock.at.append((late, lambda: Path(lists[1][0]).write_text("by the job")))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cluster._ClusterLoop, "_submitted", submitted)
        mp.setattr(cluster._ClusterLoop, "_query", queried)
        with pytest.raises(SlurmSubmitError, match=r"1 of 2 batches \(1 tasks\)") as err:
            call(tmp_path, lists, max_trial_num=1)
    assert ended and err.value.tasks == (1,) and Path(lists[1][0]).is_file()


@pytest.mark.parametrize("gone", [False, True])
def test_a_late_input_in_cluster_mode(fake_slurm, tmp_path, clock, monkeypatch, capsys, gone):
    # shared storage shows task 2's input 60 s late, or it is gone; a list of inputs is looked at
    # again only when no job of its task is there
    from petakit5d.jobs import files as jfiles

    monkeypatch.setattr(jfiles, "_pause", clock.sleep)
    monkeypatch.setattr(jfiles, "_clock", clock.clock)
    ins, outs, tasks = files(tmp_path, 3)
    os.remove(ins[1])
    if not gone:
        clock.at.append((60, lambda: Path(ins[1]).write_text("x")))
    fake_slurm.set_job_states("1000_1", ["R", "done"], outs[:1])
    for k, j in ((2, 1001), (3, 1002), (3, 1001)):
        fake_slurm.set_job_states(f"{j}_{k}", ["R"] * 5 + ["done"], [outs[k - 1]])
    clock.at.append((130, lambda: os.path.exists(ins[2]) and os.remove(ins[2])))
    assert call(tmp_path, ([ins[0], ins[1], [ins[2]]], outs, tasks)) == [True] * 3
    assert [os.path.exists(o) for o in outs] == [True, not gone, True]
    lines = [x for x in capsys.readouterr().err.splitlines() if "not run" in x]
    assert len(lines) == gone and all(ins[1] in x and ins[2] not in x for x in lines)


def test_a_running_job_may_still_make_a_refused_batch(fake_slurm, tmp_path, clock):
    # (batch 1 is done, but its job goes on: its task runner took batch 2's task)
    lists = files(tmp_path, 2)
    fake_slurm.set_job_states("1000_1", ["R"], lists[1][:1])
    from petakit5d.jobs import cluster

    real = cluster._ClusterLoop._submitted

    def submitted(self, b, *a):
        fake_slurm.fail("sbatch", PARTITION)
        refusals.forget_accepted()  # (as if batch 1 had other options)
        real(self, b, *a)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cluster._ClusterLoop, "_submitted", submitted)
        clock.at.append((200, lambda: Path(lists[1][1]).write_text("by the runner")))
        assert call(tmp_path, lists) == [True, True]
    assert clock.now - 1000 >= 200


def take_one_then_refuse(fake, clock, monkeypatch, text: str, seconds: float | None) -> list[float]:
    """from now on Slurm takes one job and then refuses for seconds (None: for ever); a job makes
    its outputs at once. Returns the list of the times of the submissions it took"""
    from petakit5d.jobs import cluster

    real = cluster._ClusterLoop._submitted
    took: list[float] = []

    def submitted(self, b, fs, *a):
        if not took:
            fake.fail("sbatch", text)
            if seconds is not None:
                clock.at.append((clock.now - 1000 + seconds, lambda: fake.recover("sbatch")))
        took.append(clock.now - 1000)
        for f in fs:
            Path(self.call.outputs[f]).write_text("by a job")
        real(self, b, fs, *a)

    monkeypatch.setattr(cluster._ClusterLoop, "_submitted", submitted)
    return took


@pytest.mark.parametrize("text", [ACCOUNT, GROUP, NO_NODE])
@pytest.mark.parametrize("seconds", [45, 300, 600, 3600])
def test_a_run_slurm_took_jobs_of_survives_a_refusal(
    fake_slurm, tmp_path, clock, monkeypatch, capsys, text, seconds
):
    clock.limit = 1000 + 7200
    lists = files(tmp_path, 3)
    took = take_one_then_refuse(fake_slurm, clock, monkeypatch, text, seconds)
    assert call(tmp_path, lists) == [True] * 3
    assert len(took) == 3 and seconds <= took[1] <= seconds + 660
    err = capsys.readouterr().err
    assert err.count("It took such jobs before") == (seconds > 60)


@pytest.mark.parametrize("text", [ACCOUNT, NO_NODE])
def test_a_refusal_for_ever_after_an_acceptance_ends_after_2_hours(
    fake_slurm, tmp_path, clock, monkeypatch, text
):
    clock.limit = 1000 + 4 * 3600
    lists = files(tmp_path, 3)
    take_one_then_refuse(fake_slurm, clock, monkeypatch, text, None)
    with pytest.raises(SlurmSubmitError, match="2 of 3 batches"):
        call(tmp_path, lists)
    assert 7200 <= clock.now - 1000 <= 7200 + 700
    assert Path(lists[1][0]).exists()
    # 1 taken, 3 in the first minute, then one every 10 minutes
    assert 14 <= fake_slurm.call_count("sbatch") <= 17


def test_the_master_asks_slurm_again(fake_slurm, tmp_path, clock, monkeypatch, capsys):
    # (never taken before: a process that computes doesn't give up asking either)
    from petakit5d.jobs import cluster

    fake_slurm.fail("sbatch", ACCOUNT)
    clock.at.append((300, lambda: fake_slurm.recover("sbatch")))
    lists = files(tmp_path, 30)
    real, took = cluster._ClusterLoop._master_run, []

    def master_run(self, *a):
        real(self, *a)
        clock.now += 60

    def submitted(self, b, fs, *a):
        took.append(b)
        for f in fs:
            Path(self.call.outputs[f]).write_text("by a job")

    monkeypatch.setattr(cluster._ClusterLoop, "_master_run", master_run)
    monkeypatch.setattr(cluster._ClusterLoop, "_submitted", submitted)
    assert all(call(tmp_path, lists, master_compute=True))
    here = sum(Path(o).read_text() == "made here" for o in lists[1])
    assert 5 <= here <= 15 and here + len(took) == 30
    assert capsys.readouterr().err.count("This process computes their tasks itself") == 1


def show_reasons(fake) -> None:
    """squeue lists a pending job's reason in its default output, as Slurm's does"""
    fn = fake.folder / "squeue"
    old = "       0:01      1 "
    text = fn.read_text()
    i = text.index(old) + len(old)
    end = text.index('"', i)
    fn.write_text(text[:i] + '$([ $st = PD ] && echo "($reason)" || echo node12)' + text[end:])


@pytest.mark.parametrize(
    ("reason", "n"), [("PartitionConfig", 1), ("QOSMaxCpuPerJobLimit", 1), ("Priority", 0)]
)
def test_a_job_that_may_never_start_gives_one_warning(
    fake_slurm, tmp_path, clock, capsys, reason, n
):
    show_reasons(fake_slurm)
    lists = files(tmp_path, 2)
    for k in (1, 2):
        fake_slurm.set_job_states(f"{999 + k}_{k}", [f"PD:{reason}"])

    def made():
        for o in lists[1]:
            Path(o).write_text("made")

    clock.at.append((3000, made))
    assert call(tmp_path, lists) == [True, True]
    err = capsys.readouterr().err
    assert err.count("may never start") == n and (reason in err) == bool(n)
    assert clock.now - 1000 >= 3000 and fake_slurm.call_count("sbatch") == 2
    before = [c for c in fake_slurm.history() if c.startswith("scancel")]
    assert len(before) <= 1, "only the end of the call cancels"


@pytest.mark.parametrize("extra", [False, True])
def test_the_master_computes_what_slurm_refuses(fake_slurm, tmp_path, clock, capsys, extra):
    fake_slurm.fail("sbatch", PARTITION)
    lists = files(tmp_path, 5)
    params = {}
    if extra:  # (jobs of several tasks at once, which run in processes of their own)
        params = {"run_extra_tasks": True, "gnu_parallel": True, "para_job_num": 2}
    assert all(call(tmp_path, lists, master_compute=True, **params))
    assert all(Path(o).read_text() == "made here" for o in lists[1])
    err = capsys.readouterr().err
    if extra:
        # (batch 1, with the most tasks, is a job's while Slurm takes jobs)
        assert err.count("This process computes their tasks itself") == 1


def alternatives_config(folder: Path) -> str:
    fn = folder / "alt.json"
    conf = {
        "SlurmParam": MAIN,
        "memPerCPU": 20.9,
        "maxCPUNum": 24,
        "SlurmAlternatives": [
            {"SlurmParam": OTHER, "memPerCPU": 7.6, "maxCPUNum": 32, "cpuJobs": True}
        ],
    }
    fn.write_text(json.dumps(conf))
    return str(fn)


def refuse_partition(fake, partition: str) -> None:
    """from now on sbatch refuses the jobs of one partition"""
    fn = Path(fake.path_with("").split(os.pathsep)[0]) / "sbatch"
    real = fn.with_name("sbatch_real")
    fn.rename(real)
    fn.write_text(
        f'#!/bin/bash\ncase " $* " in *" --test-only "*) ;; *" -p {partition} "*)\n'
        f'echo "$*" >> "{fake.folder}/refused.log"; echo "{PARTITION}" >&2; exit 1;; esac\n'
        f'exec "{real}" "$@"\n'
    )
    fn.chmod(0o755)


def test_other_places_are_tried_first(fake_slurm, tmp_path, clock, capsys):
    refuse_partition(fake_slurm, "nosuch")
    lists = files(tmp_path, 2)
    # (batch 2 finds the other place in the round in which batch 1 is refused for the third time)
    fake_slurm.set_job_states("1000_2", ["R", "done"], lists[1][1:])
    fake_slurm.set_job_states("1001_1", ["R", "done"], lists[1][:1])
    assert call(tmp_path, lists, config_file=alternatives_config(tmp_path)) == [True, True]
    assert len((fake_slurm.folder / "refused.log").read_text().splitlines()) == 3
    sent = [x for x in fake_slurm.calls("sbatch") if "--test-only" not in x]
    assert len(sent) == 2 and all("-p gpu8 " in x for x in sent)
    assert "Their jobs go to another place" in capsys.readouterr().err


def cpus_and_places(fake) -> list[tuple[str, str]]:
    sent = [x for x in fake.calls("sbatch") if "--test-only" not in x]
    return [re.search(r"--cpus-per-task=(\d+) -p (\S+)", x).groups() for x in sent]


def test_a_retry_with_more_cpus_goes_to_the_other_place(fake_slurm, tmp_path, clock):
    # (the main place refuses all jobs: also those of another size)
    refuse_partition(fake_slurm, "nosuch")
    lists = files(tmp_path, 1)
    fake_slurm.set_job_states("1000_1", ["R", "done"])
    fake_slurm.set_job_states("1001_1", ["R", "done"], lists[1])
    conf = alternatives_config(tmp_path)
    assert call(tmp_path, lists, config_file=conf, cpus_per_task=2) == [True]
    assert cpus_and_places(fake_slurm) == [("2", "gpu8"), ("4", "gpu8")]
    assert len((fake_slurm.folder / "refused.log").read_text().splitlines()) == 3


def test_single_jobs_of_other_sizes_go_to_the_other_place(fake_slurm, tmp_path, clock):
    refuse_partition(fake_slurm, "nosuch")
    conf = alternatives_config(tmp_path)
    for cpus in (5, 6):
        assert rounds(clock, tmp_path, cpus_per_task=cpus, config_file=conf)[-1][2] == 1
    assert cpus_and_places(fake_slurm) == [("5", "gpu8"), ("6", "gpu8")]
    assert len((fake_slurm.folder / "refused.log").read_text().splitlines()) == 3


@pytest.mark.parametrize("kind", ["cluster", "single"])
def test_a_new_size_does_not_wait_for_a_place_that_took_jobs(fake_slurm, tmp_path, clock, kind):
    # the main place took such jobs before and refuses them now: after the first minute nothing
    # waits the 10 minutes until it is asked again
    refusals.Refusals().accepted((1, MAIN, "", ""), 1)
    refuse_partition(fake_slurm, "nosuch")
    conf = alternatives_config(tmp_path)
    if kind == "single":
        for cpus in (5, 6):
            out = rounds(clock, tmp_path, cpus_per_task=cpus, config_file=conf)
            assert out[-1][2] == 1
        assert len(out) == 1
        sizes = ["5", "6"]
    else:
        lists = files(tmp_path, 1)
        fake_slurm.set_job_states("1000_1", ["R", "done"])
        fake_slurm.set_job_states("1001_1", ["R", "done"], lists[1])
        assert call(tmp_path, lists, config_file=conf, cpus_per_task=2) == [True]
        sizes = ["2", "4"]
    assert clock.now - 1000 < 300
    assert cpus_and_places(fake_slurm) == [(n, "gpu8") for n in sizes]


@pytest.mark.parametrize("kind", ["a retry with more CPUs", "one size", "a new size"])
def test_a_place_that_took_jobs_is_asked_on_when_the_other_gives_up(
    fake_slurm, tmp_path, clock, monkeypatch, kind
):
    # the main place took such jobs before, the other one never did, and for 20 minutes neither
    # takes any: the other place's refusal is final, the main one's is not
    clock.limit = 1000 + 7200
    monkeypatch.setattr(alternatives.default_session(), "clock", clock.clock)
    conf = alternatives_config(tmp_path)

    def outage():
        fake_slurm.fail("sbatch", ACCOUNT)
        clock.at.append((clock.now - 1000 + 1200, lambda: fake_slurm.recover("sbatch")))

    if kind == "a retry with more CPUs":
        from petakit5d.jobs import cluster

        real = cluster._ClusterLoop._submitted

        def submitted(self, *a):
            real(self, *a)
            if len(cpus_and_places(fake_slurm)) == 1:
                outage()

        monkeypatch.setattr(cluster._ClusterLoop, "_submitted", submitted)
        # (batch 2 is refused with 2 CPUs; batch 1's job fails minutes later, its retry has 4)
        lists = files(tmp_path, 2)
        fake_slurm.set_job_states("1000_1", ["R"] * 40 + ["done"])
        for job in range(1001, 1003):
            for b in (1, 2):
                fake_slurm.set_job_states(f"{job}_{b}", ["R", "done"], lists[1][b - 1 : b])
        assert call(tmp_path, lists, config_file=conf, cpus_per_task=2) == [True, True]
        assert {c for c, _ in cpus_and_places(fake_slurm)} == {"2", "4"}
    else:
        refusals.Refusals().accepted((1, MAIN, "", ""), 1)
        outage()
        last = 5 if kind == "one size" else 6
        sizes = {"cpus_per_task": 5, "config_file": conf}
        assert rounds(clock, tmp_path, n=20, **sizes) == [(-1, -1, 0)] * 20
        sizes["cpus_per_task"] = last  # (a new size: during the outage)
        assert rounds(clock, tmp_path, n=20, **sizes) == [(-1, -1, 0)] * 20
        for at, do in list(clock.at):
            clock.now = max(clock.now, 1000 + at)
            do()
        clock.at.clear()
        # (asked again 10 minutes after its last refusal at the latest)
        assert rounds(clock, tmp_path, n=61, **sizes)[-1][2] == 1
        assert cpus_and_places(fake_slurm)[-1] == (str(last), "nosuch")
    assert {p for _, p in cpus_and_places(fake_slurm)} == {"nosuch", "gpu8"}
    assert clock.now - 1000 >= 1200


def test_refused_places_are_named_once(fake_slurm, tmp_path, clock, capsys):
    refuse_partition(fake_slurm, "nosuch")
    lists = files(tmp_path, 20)
    for k in range(1, 21):
        fake_slurm.set_job_states(
            f"{998 + k if k > 1 else 1019}_{k}", ["R", "done"], [lists[1][k - 1]]
        )
    assert all(call(tmp_path, lists, config_file=alternatives_config(tmp_path)))
    assert capsys.readouterr().out.count("Slurm refuses them elsewhere") == 1


def test_a_new_call_tries_the_places_again(fake_slurm, tmp_path, clock):
    lists = files(tmp_path, 1)
    fake_slurm.fail("sbatch", PARTITION)
    conf = alternatives_config(tmp_path)
    with pytest.raises(SlurmSubmitError):
        call(tmp_path, lists, config_file=conf)
    assert alternatives.default_session().refused
    fake_slurm.recover("sbatch")
    fake_slurm.set_job_states("1000_1", ["R", "done"], lists[1])
    assert call(tmp_path, lists, config_file=conf) == [True]
    assert not alternatives.default_session().refused
    assert "-p nosuch " in fake_slurm.calls("sbatch")[-1], "the main place was left out"


def test_without_another_place_the_one_that_took_jobs_is_asked(fake_slurm, tmp_path, clock):
    # the main place never took a job, the other one did, and for a while neither takes any
    fake_slurm.fail("sbatch", ACCOUNT)
    refusals.Refusals().accepted((1, OTHER, "", ""), 1)
    lists = files(tmp_path, 1)
    clock.at.append((900, lambda: fake_slurm.recover("sbatch")))
    monkey = pytest.MonkeyPatch()
    monkey.setattr(alternatives.default_session(), "clock", clock.clock)
    fake_slurm.set_job_states("1000_1", ["R", "done"], lists[1])
    try:
        assert call(tmp_path, lists, config_file=alternatives_config(tmp_path)) == [True]
    finally:
        monkey.undo()


def test_no_place_left_ends_the_call(fake_slurm, tmp_path, clock):
    fake_slurm.fail("sbatch", PARTITION)
    with pytest.raises(SlurmSubmitError):
        call(tmp_path, files(tmp_path, 2), config_file=alternatives_config(tmp_path))


# --- single jobs --------------------------------------------------------------------------------


def rounds(clock, folder: Path, n: int = 40, **params) -> list[tuple[int, int, int]]:
    """a caller's loop: the task submitted again in every round while it has no job"""
    out = []
    for _ in range(n):
        out.append(
            single.submit_single_job(
                Task("refused_tasks:work", [str(folder / "o.txt")], path=[str(folder)]),
                -1,
                7,
                job_log_dir=str(folder),
                max_trial_num=params.pop("max_trial_num", 1),
                slurm_param=MAIN,
                **params,
            )
        )
        if out[-1][2]:
            break
        clock.now += 10
    return out


def test_a_refused_single_job_ends_the_callers_loop(fake_slurm, tmp_path, clock):
    fake_slurm.fail("sbatch", NO_NODE)
    with pytest.raises(SlurmSubmitError, match="node configuration is not available") as err:
        rounds(clock, tmp_path, cpus_per_task=5)
    assert re.search(r"--cpus-per-task=5 -p nosuch", str(err.value))
    assert fake_slurm.call_count("sbatch") == 3 and clock.now - 1000 >= 60
    # a later call tries again (the cluster may have been put right)
    fake_slurm.recover("sbatch")
    assert rounds(clock, tmp_path)[-1][2] == 1


def test_a_single_job_of_a_call_with_other_jobs_is_given_up_alone(fake_slurm, tmp_path, clock):
    assert rounds(clock, tmp_path)[-1][2] == 1
    fake_slurm.fail("sbatch", NO_NODE)
    with pytest.raises(JobRefusedError, match="wait for the jobs that still run") as err:
        rounds(clock, tmp_path, cpus_per_task=5)
    assert "a second time" in str(err.value)


def test_a_single_job_slurm_took_before_waits(fake_slurm, tmp_path, clock, capsys):
    assert rounds(clock, tmp_path)[-1][2] == 1
    single.end(single.mark())  # (another call of the process)
    fake_slurm.fail("sbatch", ACCOUNT)
    assert rounds(clock, tmp_path, n=700) == [(-1, -1, 0)] * 700
    fake_slurm.recover("sbatch")
    assert rounds(clock, tmp_path, n=61)[-1][2] == 1
    assert capsys.readouterr().err.count("It took such jobs before") == 1
    fake_slurm.fail("sbatch", ACCOUNT)
    t0 = clock.now
    with pytest.raises(JobRefusedError):
        rounds(clock, tmp_path, n=900)
    assert 7200 <= clock.now - t0 <= 7900


def test_a_single_job_that_may_never_start_gives_one_warning(fake_slurm, tmp_path, clock, capsys):
    show_reasons(fake_slurm)
    fake_slurm.set_job_states("1000_7", ["PD:BadConstraints"])
    fake_slurm.set_job_states("1001_8", ["PD:Priority"])
    for look in (
        lambda: single.job_states([1000, 1001], [7, 8]),
        lambda: [single.check_single_job_status(1000, 7)],
    ):
        for _ in range(100):
            assert set(look()) == {0}
            clock.now += 10
        assert capsys.readouterr().err.count('"BadConstraints": it may never start') == 1
        single.end(single.mark())


def test_a_single_job_waits_for_a_limit(fake_slurm, tmp_path, clock, capsys):
    fake_slurm.fail("sbatch", SUBMIT_LIMIT)
    assert rounds(clock, tmp_path, n=100) == [(-1, -1, 0)] * 100
    fake_slurm.fail("sbatch", SOMETHING)
    assert rounds(clock, tmp_path, n=100) == [(-1, -1, 0)] * 100
    assert capsys.readouterr().err.count("Warning: no job could be submitted") == 1


def test_a_caller_that_computes_gets_no_error(fake_slurm, tmp_path, clock, capsys):
    fake_slurm.fail("sbatch", PARTITION)
    assert rounds(clock, tmp_path, n=200, caller_computes=True) == [(-1, -1, 0)] * 200
    # three times in the first minute, then every 10 minutes
    assert fake_slurm.call_count("sbatch") == 3 + 3
    assert capsys.readouterr().err.count("This process computes their tasks itself") == 1
    # a task it can't compute (its memory) ends the loop
    with pytest.raises(SlurmSubmitError):
        rounds(clock, tmp_path, n=90)


def test_a_single_job_goes_to_the_other_place(fake_slurm, tmp_path, clock):
    refuse_partition(fake_slurm, "nosuch")
    out = rounds(clock, tmp_path, config_file=alternatives_config(tmp_path))
    assert out[-1][2] == 1
    sent = [x for x in fake_slurm.calls("sbatch") if "--test-only" not in x]
    assert len(sent) == 1 and "-p gpu8 " in sent[0]
