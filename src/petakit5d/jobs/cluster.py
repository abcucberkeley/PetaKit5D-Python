"""The cluster loop of the job framework: tasks as Slurm jobs.

``run_cluster(call)`` is run_tasks' cluster mode, the parseCluster branch of MATLAB's
slurm_cluster_generic_computing_wrapper, with the batch shaping of
generic_computing_frameworks_wrapper and, for jobs of whole nodes or with GNU parallel, the
variants of mcc_slurm_cluster_generic_computing_wrapper (in-job slots of
``petakit5d.jobs.slots`` replace GNU parallel). The decisions and timings are MATLAB's:

- one ``sbatch --array=<batch mod 5000> -o/-e <jobLogDir>/job_%A_%a.out/.err
  --cpus-per-task=N <SlurmParam> <SlurmConstraint> -t H:MM:00 --wrap=...`` per batch; the wrap
  names only the call folder and the batch (``python -m petakit5d.jobs.exec <folder> <b>``);
- a round of the loop per queryInterval: one batched ``squeue -j`` of the jobs, the outputs
  looked for by folder listing, then the batches in order;
- a batch whose job left the queue without its outputs is submitted again after 45 s (30 s
  with master compute), up to maxTrialNum tries, CPU jobs with CPUs x (try + 1);
- at most maxJobNum batches with a job at once (a batch counts until all its tasks are done);
- master compute: the master runs the last batch that waits (cancelling its pending job);
- a pending job whose outputs all exist is cancelled; the final output ends the run; the
  outputs are looked at once more after the loop; the call's jobs are cancelled at the end.

What differs from MATLAB, on purpose:

- A Slurm query that fails or times out is "unknown": the jobs keep their last known states
  (MATLAB read it as "all jobs gone" and submitted them again after the grace period).
- A submission without an answer (a timeout, or a lost connection to the controller, after
  which Slurm may have made the job) is "unknown": the batch is left alone, and counts against
  maxJobNum, until a query finds its job (by its ``--comment``, which every job of a call gets)
  or a query 30 s or more after the submission still lists none (Slurm may make a job after
  sbatch gave up on its answer); MATLAB's window since its fix. A query that fails decides
  nothing. At the end the jobs listed with the comment of such a batch are cancelled too, also
  one Slurm listed only after the window (MATLAB left it in the queue).
- A refused submission is tried again in the next round, not at once with the tasks saved to a
  file (the wrap no longer holds the tasks, which was why MATLAB retried that way). A refusal
  that can't pass by itself (a wrong partition, a configuration no node has; ``jobs.refusals``)
  is tried three times over a minute, then the other places of SlurmAlternatives. After that a
  master that computes does the tasks and Slurm is asked again every 10 minutes; else, if Slurm
  took such jobs before, it is asked again for up to 2 hours; else, or then, the call ends with
  SlurmSubmitError once its other jobs have ended (MATLAB submits for ever; parity row J4).
- The call's jobs are cancelled also when the loop ends with an exception, and on SIGTERM
  (the master then exits with status 143); MATLAB left them in the queue.
- In-job slots give GPU slot k the k-th device of the job's CUDA_VISIBLE_DEVICES, and a job
  that lists fewer devices than slots runs fewer slots, as MATLAB since its fix (before it,
  MATLAB used device k - 1, another job's GPU where Slurm doesn't renumber them). The master's
  own slots do the same with its CUDA_VISIBLE_DEVICES (without a list: GPUs 0 to n - 1 of
  those it can use), as MATLAB's slot_gpus.
- Timing only: a pause ends once the outputs of all tasks not done exist (MATLAB saw them at
  its next query, up to two query intervals later); and while only jobs of last tries are left,
  the loop pauses until its next query (MATLAB looped without a pause).
- A last try (maxTrialNum 1: the only one) is waited for as the others are (parity row J5): for 45 s
  (30 s with master compute) for outputs that show late, looked for by folder listing after the
  last round, and for a task runner of another job that took its task; and the master takes its
  pending job too. MATLAB gives such tasks up, or waits for ever for a job that can't start. In
  slot mode with runExtraTasks the master leaves batch 1 to its job, as in MATLAB: if that job
  can't start, the call waits until it is cancelled as often as the batch has tries.
- With ``stop_without_output`` (off by default) the call ends once its first jobs, as many as run
  at once, have all ended without one output (``_first_jobs_failed``).
- The last waiting batch is left out of the submissions only when the master takes it (MATLAB
  left out batch 1 with runExtraTasks too, which then never ran again).
"""

from __future__ import annotations

import importlib
import math
import os
import shlex
import shutil
import signal
import sys
import threading
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from petakit5d.jobs import framework
from petakit5d.jobs.config import default_python_launch_str
from petakit5d.jobs.files import batch_file_exist, fileparts
from petakit5d.jobs.refusals import (
    HELD_LIMIT,
    HELD_PAUSE,
    REFUSAL_PAUSE,
    REFUSED,
    PendingWatch,
    Refusals,
    SlurmSubmitError,
    options_text,
)
from petakit5d.jobs.shapes import (
    ARRAY_ID_MODULUS,
    TIME_FORMAT_BATCH,
    TIME_FORMAT_MCC,
    job_cpus,
    retry_cpus,
    time_str,
)
from petakit5d.jobs.slurm import (
    GONE,
    PENDING,
    RUNNING,
    CommandResult,
    Slurm,
    check_slurm_cluster,
    job_key,
    parse_key_values,
    split_options,
)
from petakit5d.jobs.tasks import Call, describe, new_call_folder, write_call

__all__ = [
    "GRACE_AFTER_JOB",
    "GRACE_MASTER_COMPUTE",
    "JobShape",
    "job_shape",
    "run_cluster",
]

# --- timing constants (MATLAB's) ---------------------------------------------------------------

# s a batch whose job left the queue without its outputs waits for them (NFS shows a file made
# on another node late) before it is submitted again; with master compute 15 s less
GRACE_AFTER_JOB = 45.0
GRACE_MASTER_COMPUTE = 15.0
# the master takes a batch whose job left the queue (while no job is pending) only after
# max(MASTER_WAIT_MIN, MASTER_WAIT_FACTOR x the time of its last batch) s, at most MASTER_WAIT_MAX
MASTER_WAIT_MIN = 30.0
MASTER_WAIT_MAX = 180.0
MASTER_WAIT_FACTOR = 0.5
# s after a submission without an answer that its job is looked for before the batch is
# submitted again (Slurm may list a job late)
LOST_SUBMISSION_WINDOW = 30.0
# the shortest pause of a round (s), and MATLAB's pause margin
PAUSE_MIN = 0.001
PAUSE_MARGIN = 0.001
# the outputs and jobs are looked at again every this many batches within a round (n_status_check)
STATUS_CHECK_BATCHES = 10000
# a pause ends once the outputs of all tasks not done exist: they are looked at every
# OUTPUT_LOOK_INTERVAL s, or OUTPUT_LOOK_COST_FACTOR x the time of a look if that is longer
# (MATLAB saw them only at its next query, up to two query intervals later)
OUTPUT_LOOK_INTERVAL = 0.5
OUTPUT_LOOK_COST_FACTOR = 10.0
# a submission prints its batch's task with the function text every this many batches
PRINT_FUNCTION_EVERY = 50

# --- Slurm answers -----------------------------------------------------------------------------

# errors of a failed sbatch after which Slurm may have made the job (the reply was lost)
SUBMIT_UNKNOWN_ERRORS = (
    "Socket timed out",
    "Unable to contact slurm controller",
    "Zero Bytes were transmitted or received",
    "Connection timed out",
    "Connection refused",
    "Transport endpoint is not connected",
    "Communication connection failure",
)
# the job script's clock (MATLAB's date_cmd_str): "Start time: " first and "End time: " last
DATE_CMD = 'date "+%Y-%m-%d %H:%M:%S.%6N"'
# (stop_without_output) the states of a job that ran to its own end: not one that was pre-empted,
# requeued or cancelled, never started, or lost its node
RAN_TO_ITS_END = frozenset(("COMPLETED", "FAILED", "OUT_OF_MEMORY", "TIMEOUT"))
# those of them that a larger next try can still help
ENDED_BY_A_LIMIT = frozenset(("OUT_OF_MEMORY", "TIMEOUT"))
# s for which a job that runs on beside the ended first ones holds the submissions back
BESIDE_LIMIT = 600.0
# exit status of a master stopped by a signal (after it cancelled its jobs)
SIGNAL_EXIT_BASE = 128

# the loop's clock and pause (tests replace them)
_clock = time.monotonic
_sleep = time.sleep


# --- the shape of the jobs ---------------------------------------------------------------------


@dataclass(frozen=True)
class JobShape:
    """CPUs and batches of a call's jobs (generic_computing_frameworks_wrapper)

    cpus_per_task  : CPUs of a batch's first try
    task_batch_num : tasks per batch (one job per batch)
    para_job_num   : tasks at once in a job (its in-job slots)
    slot_mode      : jobs of whole nodes or with GNU parallel (MATLAB's compiled mode): the
                     jobs run their tasks with petakit5d.jobs.slots, one process each
    parallel       : GNUparallel and para_job_num > 1 (several tasks at once)
    """

    cpus_per_task: int
    task_batch_num: int
    para_job_num: int
    slot_mode: bool
    parallel: bool


def _round(x: float) -> int:
    # MATLAB's round of a scalar (half away from zero)
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def _rem(x: float, y: float) -> float:
    # MATLAB's rem (rem(x, Inf) is x)
    if math.isinf(y):
        return x
    return math.fmod(x, y) if y != 0 else math.nan


def job_shape(settings: dict[str, Any], n_tasks: int) -> JobShape:
    """The CPUs, batch size and slots of the jobs, as generic_computing_frameworks_wrapper
    shapes them for cluster jobs: job_cpus (rounded to a factor of maxCPUNum unless jobs take
    whole nodes); whole-node jobs run floor(maxCPUNum / cpusPerTask) tasks at once (at most
    GPUNum GPU tasks) in maxCPUNum CPUs; batches are a multiple of the tasks at once, at least
    minBatchNum and paraJobNum x paraBatchNum tasks, split into minTaskJobNum jobs or more
    (whole-node jobs: at most twice the tasks at once), and with runExtraTasks a multiple of
    maxJobNum (+ 1 with master compute) jobs."""
    s = settings
    whole = bool(s.get("whole_node_job", False))
    gpu = bool(s.get("gpu_job", False))
    max_cpu = s.get("max_cpu_num", 24)
    cpus = job_cpus(
        s.get("cpus_per_task", 1),
        s.get("mem_allocate"),
        s.get("mem_per_cpu", 20.9),
        s.get("min_cpu_num", 1),
        max_cpu,
        not whole,
    )
    para = s.get("para_job_num", 1)
    if whole:
        para = math.floor(max_cpu / cpus)
        cpus = max_cpu
        if gpu:
            para = min(para, s.get("gpu_num", 0))
    if para < 1:
        raise ValueError(
            f"jobs would run {para} tasks at once (whole-node GPU jobs need gpu_num of 1 or more)"
        )
    n = n_tasks
    master = 1 if s.get("master_compute", True) else 0
    max_job = s.get("max_job_num", math.inf)
    min_task_job = s.get("min_task_job_num", 1)
    tb = max(s.get("task_batch_num", 1), s.get("min_batch_num", 1))
    tb = math.ceil(tb / para) * para
    tb = max(tb, para * s.get("para_batch_num", 1))
    if n / tb < min_task_job / para:
        tb = max(math.ceil(n / min_task_job), 1)
    if whole:
        jobs = max_job + master
        if s.get("run_extra_tasks", False) and _rem(math.ceil(n / tb), jobs) != 0:
            rounds = max(1, math.floor(n / (jobs * tb)))
            tb1 = math.ceil((n + tb * 0.1 * master) / (rounds * jobs)) if math.isfinite(jobs) else 0
            tb = max(min(tb, n), tb1)
        if gpu:
            tb = math.ceil(tb / para) * para
        else:
            tb = min(2 * tb, math.ceil(tb / para) * para)
            if math.ceil(n / tb) < min_task_job:
                tb = math.ceil(n / min_task_job)
    parallel = bool(s.get("gnu_parallel", False)) and para > 1
    return JobShape(int(cpus), max(int(tb), 1), int(para), whole or parallel, parallel)


# --- the seams of other tasks ------------------------------------------------------------------


def _plugin(module: str) -> Any | None:
    # an optional module of the framework (task runners, SlurmAlternatives), None if absent
    name = f"petakit5d.jobs.{module}"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as err:
        if err.name == name:
            return None
        raise


class _NoRunners:
    """The master side of the task runners (J06) when there are none. A runner object has:

    call_extra() -> dict              keys for call.json (e.g. "runner")
    waiting(flags, timestamp)         after each query: per task, whether it waits for a job
    keep(indices, retry) -> bool      before a batch is submitted again: True while runners
                                      of other jobs hold its tasks
    master_tasks(indices) -> list     the tasks of its batch the master runs itself
    take(indices) -> bool | None      the master takes all of them, if no runner has one, without
                                      a look at Slurm; None: there are no claims to take them by
    held(indices) -> list             those that runners of other jobs may still run
    close()                           at the end
    """

    def call_extra(self) -> dict[str, Any]:
        return {}

    def waiting(self, flags: Sequence[bool], timestamp: float) -> None:
        pass

    def keep(self, indices: Sequence[int], retry: bool) -> bool:
        return False

    def master_tasks(self, indices: Sequence[int]) -> list[int]:
        return list(indices)

    def take(self, indices: Sequence[int]) -> bool | None:
        return None

    def held(self, indices: Sequence[int]) -> list[int]:
        return []

    def close(self) -> None:
        pass


class _OnePlace:
    """The places of the jobs (SlurmAlternatives, J09) when there is one. A places object has:

    choose(cpus, trial, batch) -> (cpus, slurm_param, slurm_constraint, time_str)
    move(job_keys)                    pending jobs that can start now elsewhere move there
    submitted(job_id, array_id, trial, batch)
    refused(batch, may_pass) -> bool  Slurm refuses the jobs of the batch's last choice (it took
                                      such jobs before: may_pass): that choice isn't made for a
                                      while; whether another one is left
    forget(job_keys)                  at the end
    """

    def __init__(self, slurm_param: str, slurm_constraint: str, time_option: str) -> None:
        self.place = (slurm_param, slurm_constraint, time_option)

    def choose(self, cpus: int, trial: int, batch: int = 0) -> tuple[int, str, str, str]:
        return (cpus, *self.place)

    def move(self, job_keys: Sequence[str]) -> None:
        pass

    def submitted(self, job_id: int, array_id: int, trial: int, batch: int = 0) -> None:
        pass

    def refused(self, batch: int = 0, may_pass: bool = False) -> bool:
        return False

    def forget(self, job_keys: Sequence[str]) -> None:
        pass


# --- signals -----------------------------------------------------------------------------------


class MasterTerminated(SystemExit):
    """The master got SIGTERM; its jobs were cancelled (exit status 128 + the signal)."""


class _TermGuard:
    """SIGTERM raises MasterTerminated in the master (main thread only), so that the loop's
    finally cancels the call's jobs; further signals are ignored until it is done."""

    def __init__(self) -> None:
        self.previous: Any = None
        self.active = False

    def __enter__(self) -> _TermGuard:
        if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
            try:
                self.previous = signal.signal(signal.SIGTERM, self._handler)
                self.active = True
            except (ValueError, OSError):
                self.active = False
        return self

    def _handler(self, signum: int, frame: Any) -> None:
        signal.signal(signum, signal.SIG_IGN)
        raise MasterTerminated(SIGNAL_EXIT_BASE + signum)

    def __exit__(self, *exc: Any) -> None:
        if self.active:
            signal.signal(signal.SIGTERM, self.previous)
            self.active = False


# --- the loop ----------------------------------------------------------------------------------


def run_cluster(call: Call, slurm: Slurm | None = None) -> list[bool]:
    """Runs a call's tasks as Slurm jobs until their outputs exist; returns the done flags.

    Without Slurm (sinfo fails) the tasks run here (framework.run_local), with MATLAB's
    warning. The jobs of the call are cancelled at the end, also after an exception and on
    SIGTERM (then MasterTerminated, exit status 143, after the jobs are cancelled).
    """
    loop = _ClusterLoop(call, Slurm() if slurm is None else slurm)
    return loop.run()


class _ClusterLoop:
    """The state machine of slurm_cluster_generic_computing_wrapper (parseCluster true).

    Per task (0-based): done, out_exist, in_exist, trials, job id, status (now and in the
    previous query: RUNNING 1, PENDING 0, GONE -1) and the time of the last query that saw its
    job. Batches are 1-based (b), as in MATLAB; a batch's array id is b mod 5000.
    """

    def __init__(self, call: Call, slurm: Slurm) -> None:
        self.call = call
        self.slurm = slurm
        self.s = call.settings
        self.n = call.n
        self.job_ids: list[int] = []
        self.unknown: dict[int, str] = {}  # batch -> marker of a submission without answer
        self.unknown_since: dict[int, float] = {}  # batch -> time of that submission
        # batch -> marker of every batch that had a submission without answer: their jobs that
        # Slurm lists only after the window are looked for and cancelled at the end
        self.lost: dict[int, str] = {}
        self.cancelled = False
        self.refusals = Refusals()
        # the batches Slurm refuses for good: (their options, sbatch's message)
        self.refused: dict[int, tuple[tuple, str]] = {}
        # the batches held back since Slurm refuses their jobs, which the master may take
        self.held: set[int] = set()
        self.pending = PendingWatch()
        # (stop_without_output) the first jobs, as many as run at once: (batch, job id); the tasks
        # the master made; whether a job made an output (None: the setting is off); since when the
        # first ones have all ended without one, and since when no job is submitted for that
        self.first_jobs: list[tuple[int, int]] = []
        self.by_master: set[int] = set()
        self.job_worked: bool | None = False if self.s.get("stop_without_output") else None
        self.first_ended: float | None = None
        self.no_more_since: float | None = None

    # -- set-up ----------------------------------------------------------------------------

    def run(self) -> list[bool]:
        call, s, n = self.call, self.s, self.n
        final_out = s.get("final_out_fullpath", "")
        if final_out and batch_file_exist([final_out])[0]:
            print(f"The final output file {final_out} already exists!\n")
            return [True] * n

        first_in = call.inputs[0] if isinstance(call.inputs[0], str) else call.inputs[0][0]
        data_path = fileparts(first_in)[0]
        check = check_slurm_cluster(data_path, s.get("job_log_dir") or "../job_logs", self.slurm)
        if not check.parse_cluster:
            s["parse_cluster"] = False
            return framework.run_local(call)
        self._warn_options()

        self.shape = job_shape(s, n)
        # (the places shape their jobs from the CPUs asked for, as MATLAB's do)
        requested_cpus = s.get("cpus_per_task", 1)
        self.task_mem = self._task_memory(requested_cpus)
        s["cpus_per_task"] = self.shape.cpus_per_task
        s["task_batch_num"] = self.shape.task_batch_num
        s["para_job_num"] = self.shape.para_job_num
        self.bs = self.shape.task_batch_num
        self.nb = math.ceil(n / self.bs)
        fmt = TIME_FORMAT_MCC if self.shape.slot_mode else TIME_FORMAT_BATCH
        self.time_option = time_str(s.get("job_time_limit"), s.get("slurm_param", ""), fmt)
        self.log_out, self.log_err = check.job_log_fname, check.job_log_error_fname
        self.log_dir = check.job_log_dir

        outputs = call.outputs
        self.out_exist = batch_file_exist(outputs, None, True)
        if all(self.out_exist):
            print(f"All output files ({n} / {n}) already exist(s)!\n")
            return [True] * n
        self.done = list(self.out_exist)
        self.there_before = list(self.out_exist)
        self.began = time.time()
        self.in_exist = framework.input_exist(call, self.out_exist)

        self.master_compute = bool(s.get("master_compute", True))
        self.gpu = bool(s.get("gpu_job", False))
        self.max_trial = s.get("max_trial_num", 3)
        self.max_job = s.get("max_job_num", math.inf)
        self.query_interval = s.get("query_interval", 3)
        self.extra_tasks = self.shape.slot_mode and bool(s.get("run_extra_tasks", False))
        self.launch = s.get("python_launch_str") or default_python_launch_str()

        self.runners = self._runners()
        self.places = self._places(requested_cpus)
        parent = s.get("tmp_dir") or self.log_dir
        self.folder = new_call_folder(parent, s.get("uuid") or "call")
        self.marker_base = os.path.basename(self.folder)
        extra = dict(self.runners.call_extra())
        if self.shape.slot_mode:
            extra["slots"] = {
                "extra_tasks": self.extra_tasks,
                "outputs_existed": any(self.out_exist),
            }
        write_call(call, self.folder, extra)

        self.trials = [0] * n
        self.job_ids = [-1] * n
        self.cur = [GONE] * n
        self.prev = [GONE] * n
        self.job_ts = [0.0] * n
        # when the job of a task's last submission was last in the queue or found gone (or the
        # runner of another job that had the task); -inf after a run by the master
        self.job_seen = [-math.inf] * n
        # whether squeue answered in this round (a job counts as pending from its submission on)
        self.answered = False
        # the batches whose jobs the last query found pending
        self.seen_pending: set[int] = set()
        # the tasks without tries left that a runner of another job has
        self.taken: set[int] = set()
        self.task_ids = [((i // self.bs) + 1) % ARRAY_ID_MODULUS for i in range(n)]
        if self.shape.slot_mode:
            print(
                f"Task number : {n}, task batch size : {self.bs}, task parallel number : "
                f"{self.shape.para_job_num}, job number : {self.nb} "
            )
        else:
            print(f"Task number : {n}, task batch size : {self.bs}, job number : {self.nb}")

        with _TermGuard():
            try:
                self._loop()
                self._finish()
            finally:
                if not self.cancelled:
                    self._cancel_all()
                self.runners.close()
        return self.done

    def _warn_options(self) -> None:
        # jobs that go out without the options they need
        from petakit5d.jobs.config import warn_no_config, warn_no_gpu

        s = self.s
        if s.get("gpu_job", False):
            options = {
                "SlurmParam": s.get("slurm_param", ""),
                "SlurmConstraint": s.get("slurm_constraint", ""),
                "SlurmAlternatives": s.get("slurm_alternatives"),
            }
            warn_no_gpu(s.get("config_file", ""), options, repeat=False)
        warn_no_config(s)

    def _runners(self) -> Any:
        s = self.s
        if not (s.get("task_runner", True) and sys.platform.startswith("linux")):
            return _NoRunners()
        mod = _plugin("runner")
        if mod is None:
            return _NoRunners()
        return mod.cluster_runners(self.call, self.shape)

    def _places(self, requested_cpus: float = 1) -> Any:
        s = self.s
        one = _OnePlace(s.get("slurm_param", ""), s.get("slurm_constraint", ""), self.time_option)
        if s.get("slurm_alternatives") in (None, [], {}) or s.get("whole_node_job"):
            return one
        mod = _plugin("alternatives")
        if mod is None:
            warnings.warn(
                "SlurmAlternatives needs petakit5d.jobs.alternatives; the jobs go to the main "
                "place",
                stacklevel=3,
            )
            return one
        places = mod.cluster_places(self.call, self.shape, self.time_option, requested_cpus)
        return places or one

    # -- the rounds ------------------------------------------------------------------------

    def _loop(self) -> None:
        n, s = self.n, self.s
        final_out = s.get("final_out_fullpath", "")
        self.t_start = _clock()
        ts = self.t_start
        self.qts = ts
        self.timestamp = 0.0
        self.pending_flag = False
        self.t1 = 0.0
        self.look_every = OUTPUT_LOOK_INTERVAL
        self.loop_counter = 0
        n_done = 0
        while self._more():
            query = self.loop_counter == 0 or _clock() - self.qts > self.query_interval
            self.answered = False
            if query:
                self._query()
            if self.loop_counter > 0 and query:
                self._look_at_outputs([i for i in range(n) if not self.done[i]])
                if self.job_worked is False and self._first_jobs_failed():
                    # (what is still in the queue is cancelled, and not waited for)
                    self.job_seen = [-math.inf] * n
                    break
            self._round()
            self._go_on()
            if self.refused and not self.master_compute:
                self._stop_if_only_refused()

            # (MATLAB pauses only while a task has tries left, and otherwise loops without a
            # pause until the jobs of the last tries leave the queue)
            if self._more():
                wt = max(PAUSE_MIN, self.query_interval - (_clock() - self.qts) - PAUSE_MARGIN)
                # all jobs pending: wait another interval
                if not self.master_compute and all(
                    self.cur[i] == PENDING for i in range(n) if not self.done[i]
                ):
                    wt += self.query_interval
                self._pause(wt)
            if n_done < sum(self.done):
                n_done = sum(self.done)
                if n_done == n:
                    print()
                print(
                    f"Time {_clock() - ts:0.2f} s: {n_done} / {n} "
                    f"({n_done / n * 100:0.2f}%) are finished!"
                )
            # batch_file_exist sees a final output another node just made
            if final_out and batch_file_exist([final_out])[0]:
                self.done = [True] * n
                print(
                    f"Time {_clock() - ts:0.2f} s: The final output file {final_out} "
                    "already exists!"
                )
                break
            self.loop_counter += 1

    def _first_jobs_failed(self) -> bool:
        """(stop_without_output, after each query) whether the first jobs of the call, as many as
        run at once, have all ended by themselves without one output of a job. Once they are gone
        no job is submitted until that is decided: their outputs may show late, and a job that
        runs beside them may make one (not for longer than BESIDE_LIMIT: it isn't like them, or it
        hangs). A job that Slurm ended or never started doesn't count, nor one whose end Slurm
        doesn't tell, nor one ended by its memory or time limit where the batch's next try has more
        CPUs: another one takes its place."""
        since, self.no_more_since = self.no_more_since, None
        if any(
            self.out_exist[i] and not self.there_before[i] and i not in self.by_master
            for i in range(self.n)
        ):
            self.job_worked = True
            return False
        if not self.first_jobs or not self.answered or self.unknown:
            self.no_more_since = since
            return False
        for b, job in self.first_jobs:
            f = self._batch(b)[-1]
            if self.job_ids[f] == job and self.cur[f] != GONE:
                return False
        if len(self.first_jobs) < min(self.max_job, self.nb):
            had = {b for b, _ in self.first_jobs}
            if any(b not in had and not self._batch_done(b) for b in range(1, self.nb + 1)):
                return False
        # (the output of the last job that ran may show late, too)
        runs = any(self.cur[i] == RUNNING for i in range(self.n) if not self.done[i])
        if self.first_ended is None:
            self.first_ended = self.timestamp
        if runs and self.timestamp - self.first_ended > BESIDE_LIMIT:
            return False
        self.no_more_since = self.timestamp if since is None or runs else since
        if self.timestamp - self.no_more_since < self._grace():
            return False
        ended = self._job_ends([job_key(j, b % ARRAY_ID_MODULUS) for b, j in self.first_jobs])
        kept = [
            x
            for x, st in zip(self.first_jobs, ended, strict=True)
            if st in RAN_TO_ITS_END and not (st in ENDED_BY_A_LIMIT and self._next_is_larger(x[0]))
        ]
        if len(kept) < len(self.first_jobs):
            self.first_jobs, self.first_ended, self.no_more_since = kept, None, None
            return False
        n_left = self.done.count(False)
        print(
            f"The first jobs ({len(kept)}) have all ended without an output: no more are "
            f"submitted, and {n_left} of {self.n} tasks are given back as not done "
            f"(stop_without_output). The job logs are in {self.log_dir}."
        )
        return True

    def _next_is_larger(self, b: int) -> bool:
        """whether batch b's next try has more CPUs (and with them memory), or runs fewer tasks at
        once, than its last one"""
        t = self.trials[self._batch(b)[-1]]
        if not 0 < t < self.max_trial:
            return False
        return (
            self._job_cpus(t) > self._job_cpus(t - 1)
            or self._job_slots(t)[0] < self._job_slots(t - 1)[0]
        )

    def _job_ends(self, keys: Sequence[str]) -> list[str]:
        """Slurm's state of each job that has left the queue ('': not known), from the accounting,
        or, where there is none or it isn't up to date, from the controller, which still knows it"""
        rows = self.slurm.accounting(keys, ("JobID", "State"), since=self.began) or []
        states = {r["JobID"]: (r["State"].split() or [""])[0] for r in rows}
        for key in keys:
            if states.get(key, "") in ("", "PENDING", "RUNNING", "COMPLETING"):
                text = self.slurm.show_job(key)
                if text is None and not rows:
                    break  # (no answer from either: not asked for each job)
                states[key] = parse_key_values(text or "").get("JobState", "")
        return [states.get(key, "") for key in keys]

    def _pause(self, seconds: float) -> None:
        """MATLAB's pause of a round; it ends early once the outputs of all tasks not done
        (or the final output) exist, which then count as done"""
        end = _clock() + seconds
        while True:
            left = end - _clock()
            if left <= 0:
                return
            _sleep(min(left, self.look_every))
            if _clock() >= end:
                return
            t0 = time.perf_counter()
            if self._all_outputs_now():
                return
            cost = time.perf_counter() - t0
            self.look_every = max(OUTPUT_LOOK_INTERVAL, OUTPUT_LOOK_COST_FACTOR * cost)

    def _all_outputs_now(self) -> bool:
        final_out = self.s.get("final_out_fullpath", "")
        if final_out and batch_file_exist([final_out])[0]:
            return True
        undone = [i for i in range(self.n) if not self.done[i]]
        if not undone:
            return True
        found = batch_file_exist([self.call.outputs[i] for i in undone], None, True)
        if not all(found):
            return False
        for i in undone:
            self.out_exist[i] = True
            self.done[i] = True
        return True

    def _more(self) -> bool:
        # a task is not done and has tries left, or its job of the last try is in the queue, or
        # that of the runner that has it
        return not all(self.done[i] or self._tried(i) for i in range(self.n))

    def _tried(self, i: int) -> bool:
        return self.trials[i] >= self.max_trial and self.cur[i] < 0 and i not in self.taken

    def _grace(self) -> float:
        return GRACE_AFTER_JOB - self.master_compute * GRACE_MASTER_COMPUTE

    def _query(self, indices: Sequence[int] | None = None) -> None:
        """squeue -j of the jobs of the tasks (default: those not done); an unknown answer
        keeps their last states"""
        n = self.n
        undone = [i for i in range(n) if not self.done[i]] if indices is None else list(indices)
        if indices is None:
            for i in undone:
                self.prev[i] = self.cur[i]
        states = self.slurm.batch_status(
            [self.job_ids[i] for i in undone], [self.task_ids[i] for i in undone]
        )
        lost = False
        for i, st in zip(undone, states, strict=True):
            if st is None:
                lost = True
            else:
                self.cur[i] = st
        if lost:
            print(
                "Warning: squeue did not answer; the jobs keep their last known states.",
                file=sys.stderr,
            )
        self.answered = not lost
        asked = [f"{self.job_ids[i]}_{self.task_ids[i]}" for i in undone if self.job_ids[i] > 0]
        warning = "" if lost else self.pending.look(asked, self.slurm.reasons, _clock())
        if warning:
            print(warning, file=sys.stderr)
        if self.unknown:
            self._find_unknown()
        self.timestamp = _clock() - self.t_start
        for i in undone:
            # (also when it left the queue since the last look: the grace counts from here)
            if self.cur[i] >= 0 or self.prev[i] >= 0:
                self.job_seen[i] = self.timestamp
        if indices is None:
            for i in range(n):
                if self.cur[i] >= 0:
                    self.job_ts[i] = self.timestamp
            undone_now = [i for i in range(n) if not self.done[i]]
        else:
            for i in undone:
                self.job_ts[i] = self.timestamp
            undone_now = [i for i in range(n) if not self.done[i]]
        self.pending_flag = any(self.cur[i] == PENDING for i in undone_now)
        self.seen_pending = {
            i // self.bs + 1 for i in undone_now if self.answered and self.cur[i] == PENDING
        }
        self.qts = _clock()
        if indices is None:
            if self.pending_flag:
                keys, seen = [], set()
                for i in undone_now:
                    if self.cur[i] == PENDING and self.job_ids[i] > 0:
                        key = f"{self.job_ids[i]}_{self.task_ids[i]}"
                        if key not in seen:
                            seen.add(key)
                            keys.append(key)
                if keys:
                    self.places.move(keys)
            self.runners.waiting(
                [
                    not self.done[i] and (self.cur[i] == PENDING or self.job_ids[i] < 0)
                    for i in range(n)
                ],
                self.timestamp,
            )
            # (a last try whose task a runner of another job has: that job is its job)
            last = [i for i in undone_now if self.trials[i] >= self.max_trial and self.cur[i] < 0]
            for i in self.taken:  # (some may just have lost their runner)
                self.job_seen[i] = self.timestamp
            self.taken = set(self.runners.held(last)) if last else set()

    def _look_at_outputs(self, indices: Sequence[int]) -> None:
        if not indices:
            return
        found = batch_file_exist([self.call.outputs[i] for i in indices], None, True)
        for i, ok in zip(indices, found, strict=True):
            self.out_exist[i] = ok
            self.done[i] = ok

    def _batch(self, b: int) -> range:
        return range((b - 1) * self.bs, min(b * self.bs, self.n))

    def _batch_done(self, b: int) -> bool:
        return all(self.done[f] for f in self._batch(b))

    def _last_waiting_batch(self) -> int:
        # the batch of the last task not done, with tries left, whose job doesn't run. A pending
        # job hasn't used its try, but the master takes a last try's only if squeue said in this
        # round that it is pending: a job that started would be cancelled in its only try
        for i in range(self.n - 1, -1, -1):
            if (
                not self.done[i]
                and (self.trials[i] < self.max_trial or (self.answered and self.cur[i] == PENDING))
                and self.cur[i] < RUNNING
                and (i // self.bs) + 1 not in self.unknown
            ):
                return (i // self.bs) + 1
        return -1

    def _round(self) -> None:
        n, call = self.n, self.call
        self.master_ran = False
        lastp = self._last_waiting_batch()
        fsnames = [""] * n
        active = None
        if self.nb > self.max_job:
            active = self._active_counter()
        for b in range(1, self.nb + 1):
            fs = self._batch(b)
            task_id = b % ARRAY_ID_MODULUS
            undone = [f for f in fs if not self.done[f]]
            if undone:
                mc = min(self.cur[f] for f in undone)
                mp = min(self.prev[f] for f in undone)
                for f in fs:
                    self.cur[f] = mc
                    self.prev[f] = mp
                if active is not None:
                    active.refresh(b)

            if b % STATUS_CHECK_BATCHES == 0 and b + STATUS_CHECK_BATCHES * 0.5 < self.nb:
                lastp = self._status_check(b, lastp)
                if active is not None:
                    active = self._active_counter()

            # (a last try's pending job, which the master takes: it gives its try back)
            last_pending = (
                self.master_compute
                and b == lastp
                and self.trials[fs[-1]] >= self.max_trial
                and self.cur[fs[-1]] == PENDING
            )
            if not last_pending and all(
                self.done[f] or self.trials[f] >= self.max_trial for f in fs
            ):
                continue

            for f in fs:
                inp = call.inputs[f]
                if isinstance(inp, list):
                    # (a queued or running job may still make the output)
                    if not (self.done[f] or self.out_exist[f]) and self.cur[f] == GONE:
                        undone = [i for i in range(n) if not self.done[i] and self.cur[i] == GONE]
                        self.done[f] = framework.input_gone(call, f, undone)
                elif not self.in_exist[f]:
                    self.done[f] = True
                _, fsname, ext = fileparts(call.outputs[f])
                fsnames[f] = fsname if fsname or not ext else ext
                if self.out_exist[f]:
                    self.done[f] = True
                    # a pending job whose outputs all exist is cancelled
                    if (
                        (len(fs) == 1 or all(self.out_exist[x] for x in fs))
                        and self.job_ids[f] > 0
                        and self.cur[f] == PENDING
                    ):
                        self._scancel([f"{self.job_ids[f]}_{task_id}"])
            if active is not None:
                active.refresh(b)

            if all(
                self.done[f] or (self.trials[f] >= self.max_trial and not last_pending) for f in fs
            ):
                continue
            f = fs[-1]
            names = [fsnames[x] for x in fs]
            # (never a batch whose submission got no answer: its job may exist; MATLAB skips
            # such batches before the master's step)
            master_batch = (
                self.master_compute
                and b == lastp
                and not (self.extra_tasks and self.nb > 1 and b == 1 and b not in self.held)
                and b not in self.unknown
            )

            skip_submission = active is not None and active.count >= self.max_job
            # the master takes the last waiting batch: its pending job is cancelled (at maxJobNum
            # only a last try's, which else would have the master run its batch in every round)
            if (
                self.cur[f] == PENDING
                and master_batch
                and self.job_ids[f] > 0
                and (last_pending or not skip_submission)
            ):
                self._scancel([f"{self.job_ids[f]}_{task_id}"])
                self.pending_flag = True
                for x in fs:
                    self.trials[x] -= 1
                    self.cur[x] = GONE
                    self.prev[x] = GONE
                if active is not None:
                    active.refresh(b)
            if not skip_submission:
                if self.cur[f] == RUNNING:
                    continue
                # a job that just left the queue: its outputs may show late
                if (
                    self.loop_counter > 0
                    and self.trials[f] > 0
                    and self.cur[f] == GONE
                    and self.timestamp - self.job_ts[f] < self._grace()
                ):
                    continue
                # (MATLAB leaves out the last waiting batch also when the master doesn't take
                # it, batch 1 with runExtraTasks, which then never ran again)
                if (
                    self.cur[f] == GONE
                    and self.prev[f] == GONE
                    and not master_batch
                    and b not in self.unknown
                ):
                    if self.loop_counter > 0 and self.runners.keep(
                        [x for x in fs if not self.done[x]], self.trials[f] > 0
                    ):
                        continue
                    self._submit(b, fs, task_id, names)
                    if active is not None:
                        active.refresh(b)

            if master_batch:
                if self.loop_counter > 0 and not self.pending_flag:
                    wait = min(max(MASTER_WAIT_MIN, self.t1 * MASTER_WAIT_FACTOR), MASTER_WAIT_MAX)
                    if self.timestamp - self.job_ts[f] < wait:
                        continue
                    if all(self.done[x] for x in fs):
                        continue
                self._master_run(b, fs, names)

    def _go_on(self) -> None:
        """after the master's batch of a round, until the next query is due: the master goes on
        with the next waiting batches (MATLAB's pauses first: one batch a round, however short its
        tasks). Only those that the round could give it as well: from the last one backwards, a
        batch without a job yet (held back by maxJobNum), or whose job the last query found
        pending, which is cancelled if it still is. That query is up to queryInterval old: a job
        that started since keeps running, and the claims of the task runners say who has the tasks
        (without them, as in slot mode, the master waits for the next round)."""
        if not self.master_ran or self.shape.slot_mode:
            return
        for b in range(self.nb, 0, -1):
            if _clock() - self.qts > self.query_interval:
                return
            fs = self._batch(b)
            f = fs[-1]
            new = self.job_ids[f] < 0 and self.trials[f] == 0
            if (
                b in self.unknown
                or not (new or b in self.seen_pending)
                or self.cur[f] >= RUNNING
                or self.trials[f] >= self.max_trial
                or any(self.done[x] or not self.in_exist[x] for x in fs)
                or any(os.path.exists(self.call.outputs[x]) for x in fs)
            ):
                continue
            took = self.runners.take(list(fs))
            if took is None:
                return
            if not took:
                continue
            if self.cur[f] == PENDING:
                key = f"{self.job_ids[f]}_{self.task_ids[f]}"
                self.slurm.run(["scancel", "--state=PENDING", key])
                for x in fs:
                    self.trials[x] -= 1
                    self.cur[x] = self.prev[x] = GONE
            names = [fileparts(self.call.outputs[x])[1] for x in fs]
            self._run_batch(list(fs), fs, names)
            for x in fs:
                # (this process made it: no look at the folder)
                self.done[x] = self.out_exist[x] = os.path.exists(self.call.outputs[x])

    def _active_counter(self) -> _ActiveJobs:
        return _ActiveJobs(self)

    def _status_check(self, b: int, lastp: int) -> int:
        """the look at outputs and jobs within a round (every STATUS_CHECK_BATCHES batches),
        as MATLAB has it (its batch numbers index the tasks there)"""
        if not _clock() - self.qts > self.query_interval:
            return lastp
        n = self.n
        self.prev = list(self.cur)
        job_inds = [i for i in range(n) if not self.done[i] and self.cur[i] > GONE]
        self._look_at_outputs(job_inds)
        self._query(job_inds)
        if self.master_compute:
            if b + STATUS_CHECK_BATCHES * 1.5 > self.nb:
                check = range(b, self.nb + 1)
            else:
                check = range(b, min(self.nb, b + STATUS_CHECK_BATCHES - 1) + 1)
            for k in reversed(check):
                i = k - 1
                if (
                    i < n
                    and not self.done[i]
                    and self.trials[i] < self.max_trial
                    and self.cur[i] < PENDING
                ):
                    return k
        return lastp

    # -- submission --------------------------------------------------------------------------

    def _job_cpus(self, trial: int) -> int:
        cpus, max_cpu = self.shape.cpus_per_task, self.s.get("max_cpu_num", 24)
        if self.shape.slot_mode:
            # compiled mode: CPU jobs keep their CPUs and run fewer tasks at once, GPU jobs
            # get more CPUs
            return int(min(max_cpu, cpus * (trial + 1) if self.gpu else cpus))
        return int(retry_cpus(cpus, max_cpu, trial, self.gpu))

    def _job_slots(self, trial: int) -> tuple[int, int, bool]:
        """(tasks at once, tries per task, GPU per slot) of a slot job's try"""
        para = self.shape.para_job_num
        if not self.shape.parallel or trial > 1:
            return 1, 1, False
        if self.gpu:
            return para, 2, True
        return max(1, _round(para / (trial + 1))), 2, False

    def _marker(self, b: int) -> str:
        return f"{self.marker_base}:{b}"

    def _wrap(self, b: int, trial: int) -> str:
        folder = shlex.quote(self.folder)
        if self.shape.slot_mode:
            slots, tries, gpu = self._job_slots(trial)
            cmd = (
                f"{self.launch} -u -m petakit5d.jobs.slots {folder} {b} --slots {slots} "
                f"--tries {tries}" + (" --gpu" if gpu else "")
            )
        else:
            cmd = f"{self.launch} -u -m petakit5d.jobs.exec {folder} {b}"
        where = "echo $PWD; " if self.shape.slot_mode or self.call.language == "bash" else ""
        return (
            f'printf "Start time: "; {DATE_CMD}; {where}echo Python command: '
            f'{shlex.quote(cmd)}; {cmd}; echo; printf "End time: "; {DATE_CMD}'
        )

    def _submit(self, b: int, fs: range, task_id: int, names: list[str]) -> None:
        f = fs[-1]
        trial = self.trials[f]
        place = None
        if b in self.refused or self.no_more_since is not None:
            return
        if self.refusals:
            now = _clock()
            while True:
                place = self.places.choose(self._job_cpus(trial), trial, b)
                message = self.refusals.given_up(place, task_id, now)
                if message is None and not self.refusals.held(place, task_id, now):
                    break
                # (refused there with jobs of another size: this one goes to another place too)
                if not self.places.refused(b, message is None):
                    if message is not None:
                        # (none is left: one that took such jobs before is asked on, if any)
                        place = self.places.choose(self._job_cpus(trial), trial, b)
                        message = self.refusals.given_up(place, task_id, now)
                    break
            if message is not None:
                self.refused[b] = (place, message)
                return
            if self.refusals.waits(place, task_id, now):
                if self.refusals.held(place, task_id, now):
                    self.held.add(b)
                return
        text = ";".join(describe(self.call.records[x]) for x in fs)
        if b % PRINT_FUNCTION_EVERY == 0 or b == 1:
            print(f"Task {b: 4d}:    Process {', '.join(names)} with function {text}... ")
        else:
            print(f"Task {b: 4d}:    Process {', '.join(names)} ... ")
        if place is None:
            place = self.places.choose(self._job_cpus(trial), trial, b)
        cpus, slurm_param, constraint, time_option = place
        argv = [
            "sbatch",
            f"--array={task_id}",
            "-o",
            self.log_out,
            "-e",
            self.log_err,
            f"--cpus-per-task={int(cpus)}",
        ]
        if self.shape.slot_mode and self.shape.parallel and trial <= 1:
            argv.append("--ntasks=1")
        argv += split_options(slurm_param) + split_options(constraint) + split_options(time_option)
        argv += [f"--comment={self._marker(b)}", f"--wrap={self._wrap(b, trial)}"]
        r = self.slurm.sbatch(argv)
        out = r.result.output
        if out:
            print(out, end="" if out.endswith("\n") else "\n")
        state = r.state
        if state == "failed" and any(e in out for e in SUBMIT_UNKNOWN_ERRORS):
            state = "unknown"
        if state == "submitted":
            self.refusals.accepted(place, task_id)
            self.held.clear()
            self._submitted(b, fs, int(r.job_id), PENDING, trial)
        elif state == "unknown":
            print(
                f"Warning: sbatch gave no answer for batch {b}; its job is looked for before "
                "it is submitted again.",
                file=sys.stderr,
            )
            self.unknown[b] = self._marker(b)
            self.unknown_since[b] = _clock()
            self.lost[b] = self._marker(b)
        else:
            self._not_submitted(b, place, task_id, r.result)

    def _not_submitted(self, b: int, place: tuple, task_id: int, result: CommandResult) -> None:
        """sbatch refused batch b's job: tried again, held or given up (jobs.refusals)"""
        now = _clock()
        r = self.refusals.failed(place, task_id, result, now, self.master_compute)
        if r.kind != REFUSED:
            print("Unable to submit the job; it is tried again in the next round.")
            warning = self.refusals.warning(place, result, now)
            if warning:
                print(warning, file=sys.stderr)
            return
        if not r.held:
            print(f"Slurm refuses the job; it is tried again in {REFUSAL_PAUSE:.0f} s.")
            return
        elsewhere = self.places.refused(b, not r.given_up)
        again = f"it is asked again every {HELD_PAUSE / 60:.0f} minutes"
        if elsewhere:
            then = "Their jobs go to another place"
        elif self.master_compute:
            then = f"This process computes their tasks itself, one batch at a time; {again}"
        elif r.given_up:
            then = (
                "They are not submitted there again; the call ends once its other jobs have ended, "
                "unless another place takes them"
            )
        else:
            then = f"It took such jobs before: {again}, for up to {HELD_LIMIT / 3600:.0f} hours"
        if r.first or r.given_up:
            text = f"Warning: Slurm refuses jobs with these options: {options_text(place)}. {then}."
            print(text, file=sys.stderr)
        else:
            print(f"Slurm still refuses these jobs. {then}.")

    def _stop_if_only_refused(self) -> None:
        """ends the call with SlurmSubmitError once nothing but batches that Slurm refuses for
        good is left (their tasks may still be made by a task runner of a running job)"""
        for b in range(1, self.nb + 1):
            left = [f for f in self._batch(b) if not self.done[f]]
            if not left or b in self.refused:
                continue
            if b in self.unknown or any(not self._tried(f) for f in left):
                return
        ids = [i for i in range(self.n) if self.job_ids[i] > 0]
        states = self.slurm.batch_status(
            [self.job_ids[i] for i in ids], [self.task_ids[i] for i in ids]
        )
        # (a status without an answer: looked at again in the next round)
        if any(st is None or st >= 0 for st in states) or self._all_outputs_now():
            return
        self._look_at_outputs([i for i in range(self.n) if not self.done[i]])
        # (the caller may go on with what is there: jobs that just ended have their time for it)
        self._await_late_outputs()
        batches = [b for b in sorted(self.refused) if not self._batch_done(b)]
        if not batches:
            return
        place, message = self.refused[batches[0]]
        tasks = [f for b in batches for f in self._batch(b) if not self.done[f]]
        kind = "GPU jobs" if self.gpu else "jobs"
        config = self.s.get("config_file") or ""
        # (the flags of a large file's blocks are in a folder with the call's uuid)
        flags = os.path.basename(os.path.dirname(os.path.dirname(self.call.outputs[tasks[0]])))
        if flags.startswith("zarr_flag"):
            kept = (
                "Correct them and run it again. The blocks made so far are used only by a call "
                "with the same uuid and settings; another one starts at the first block."
            )
        else:
            kept = "Correct them and run it again: finished results are kept."
        err = SlurmSubmitError(
            f"Slurm refuses the {kind} of {len(batches)} of {self.nb} batches "
            f"({len(tasks)} tasks), "
            f'and this doesn\'t pass by itself. sbatch says for batch {batches[0]}: "{message}". '
            f"Its options: {options_text(place)}"
            + (f" (config file {config})" if config else "")
            + f". {kept}"
        )
        err.tasks = tuple(tasks)
        raise err

    def _submitted(self, b: int, fs: range, job_id: int, state: int, trial: int) -> None:
        for x in fs:
            self.job_ids[x] = job_id
            self.cur[x] = state
            self.trials[x] += 1
        if self.job_worked is False and len(self.first_jobs) < min(self.max_job, self.nb):
            self.first_jobs.append((b, job_id))
        self.places.submitted(job_id, b % ARRAY_ID_MODULUS, trial, b)

    def _find_unknown(self) -> None:
        """looks for the jobs of submissions without answer by their comments; a batch whose
        job isn't listed stays unknown until LOST_SUBMISSION_WINDOW s after its submission"""
        listed = self._lookup()
        if listed is None:
            return
        now = _clock()
        by_comment: dict[str, list[tuple[int, int]]] = {}
        for c, j, st in listed:
            by_comment.setdefault(c, []).append((j, st))
        for b in sorted(self.unknown):
            fs = self._batch(b)
            # (not the batch's job before the lost submission, which squeue may still list, e.g.
            # completing; the newest other job of the batch's comment: != and not >, since
            # Slurm's ids wrap around)
            prev = self.job_ids[fs[-1]]
            hits = [h for h in by_comment.get(self.unknown[b], []) if h[0] != prev]
            hit = max(hits) if hits else None
            if hit is None and now - self.unknown_since[b] < LOST_SUBMISSION_WINDOW:
                continue
            del self.unknown[b], self.unknown_since[b]
            if hit is not None:
                print(f"Batch {b}: its job {hit[0]} was submitted.")
                self._submitted(b, fs, hit[0], hit[1], self.trials[fs[-1]])

    def _lookup(self) -> list[tuple[str, int, int]] | None:
        # squeue --me -h -r -o '%i|%t|%k': (comment, job id, state) of this user's jobs
        r = self.slurm.run(["squeue", "--me", "-h", "-r", "-o", "%i|%t|%k"])
        if not r.ok:
            return None
        listed: list[tuple[str, int, int]] = []
        for line in r.stdout.splitlines():
            parts = line.strip().split("|", 2)
            if len(parts) != 3 or not parts[0].split("_")[0].isdigit():
                continue
            st = RUNNING if parts[1].strip() == "R" else PENDING
            listed.append((parts[2].strip(), int(parts[0].split("_")[0]), st))
        return listed

    def _scancel(self, keys: Sequence[str]) -> None:
        r = self.slurm.cancel(keys)
        if r.output:
            print(r.output, end="" if r.output.endswith("\n") else "\n")

    # -- the master's batch ------------------------------------------------------------------

    def _task_memory(self, requested_cpus: float) -> float:
        """GB of one task of a job (master_fit's; with GNUparallel alone the call's memory is
        that of a job's paraJobNum tasks); NaN (unknown, as for the local pool's size) outside
        a Slurm job without mem_allocate"""
        from petakit5d.jobs.coordinator import master_fit

        s = self.s
        if s.get("mem_allocate") is None and not os.environ.get("SLURM_JOB_ID"):
            return math.nan
        mem = master_fit(
            s.get("mem_allocate"),
            requested_cpus,
            s.get("mem_per_cpu", 20.9),
            s.get("max_cpu_num", 24),
            s.get("min_cpu_num", 1),
            math.inf,
        ).task_mem
        return mem if s.get("whole_node_job", False) else mem / self.shape.para_job_num

    def _slots_that_fit(self, n_slots: int) -> int:
        """n_slots, at most the CPU tasks that this process's share of its memory holds"""
        from petakit5d.jobs.coordinator import memory_slots
        from petakit5d.jobs.slots import job_share

        sharing = job_share()
        fit = memory_slots(self.task_mem, sharing)
        if fit >= n_slots:
            return n_slots
        among = f", shared by {sharing} processes," if sharing > 1 else ""
        print(
            f"The memory here{among} holds {fit:.0f} of the tasks ({self.task_mem:.1f} GB each) at "
            f"once: {fit:.0f} slots instead of {n_slots}."
        )
        return int(fit)

    def _master_run(self, b: int, fs: range, names: list[str]) -> None:
        # (with task runners, the tasks of the batch that no job's runner has)
        indices = self.runners.master_tasks(list(fs))
        if not indices:
            return
        if self.shape.slot_mode:
            from petakit5d.jobs import slots

            text = ";".join(describe(self.call.records[x]) for x in fs)
            print(f"\nProcess task batch {b} ... ")
            print(f"\nProcess {', '.join(names)} with function {text}... ")
            para, factor = self.shape.para_job_num, self.s.get("master_para_factor", 1)
            gpus: list[str] = []
            if not self.shape.parallel:
                n_slots, tries = 1, 1
            elif self.gpu:
                n_slots, tries = max(1, min(para, _round(para * factor))), 2
                # a GPU per slot, the k-th of this process's, and no more slots than GPUs
                gpus = _slot_gpus(n_slots)
                if gpus:
                    n_slots = len(gpus)
            else:
                trial = self.trials[fs[-1]]
                n_slots = max(1, min(para - 1, _round(para * factor / (trial + 1))))
                n_slots = self._slots_that_fit(n_slots)
                tries = 2
            t0 = time.perf_counter()
            slots.run_batch(self.folder, b, n_slots, tries=tries, gpu=bool(gpus))
            self.t1 = time.perf_counter() - t0
            self._master_did(fs, indices)
        else:
            self._run_batch(indices, fs, names)

    def _run_batch(self, indices: list[int], fs: range, names: list[str]) -> None:
        self.t1 = framework.run_batch_in_process(
            self.call, indices, [names[x - fs[0]] for x in indices], mode="master"
        )
        self._master_did(fs, indices)

    def _master_did(self, fs: range, indices: list[int]) -> None:
        self.master_ran = True
        if self.job_worked is False:
            # (one that it failed at may be a job's later)
            self.by_master.update(x for x in indices if os.path.exists(self.call.outputs[x]))
        for x in fs:
            self.trials[x] += 1
            self.job_seen[x] = -math.inf
        # (the tasks left out are done, or runners of other jobs have them: the next query tells)
        self.taken.update(x for x in fs if x not in indices)
        print(f"Done! Elapsed time is {self.t1:f} seconds.")

    # -- the end -----------------------------------------------------------------------------

    def _finish(self) -> None:
        n = self.n
        # a batch the master ran in its last try ran after the round looked at its outputs
        if not all(self.done):
            self._look_at_outputs([i for i in range(n) if not self.done[i]])
            self._await_late_outputs()
        self._cancel_all()
        pairs = zip(self.job_ids, self.task_ids, strict=True)
        keys = sorted({f"{j}_{a}" for j, a in pairs if j > 0})
        self.places.forget(keys)
        if all(self.done):
            framework.print_finished(self.call, self.out_exist, _clock() - self.t_start)
            try:
                shutil.rmtree(self.folder)
            except OSError as err:
                warnings.warn(
                    f"The task files in {self.folder} could not be removed: {err}", stacklevel=3
                )

    def _await_late_outputs(self) -> None:
        """the grace of a last try: the outputs of tasks whose job left the queue without them are
        looked for (NFS shows a file made on another node late), without asking Slurm"""
        late = [i for i in range(self.n) if not self.done[i] and self.job_seen[i] >= 0]
        if not late:
            return
        end = self.t_start + max(self.job_seen[i] for i in late) + self._grace()
        left = end - _clock()
        if left > 0:
            print(
                f"{len(late)} outputs are missing after their jobs' last try; they are looked for "
                f"for {left:.0f} s more."
            )
        while late and (left := end - _clock()) > 0:
            _sleep(min(left, self.look_every))
            t0 = time.perf_counter()
            # (every missing output: a runner's may still come for a task the master ran after it)
            self._look_at_outputs([i for i in range(self.n) if not self.done[i]])
            cost = time.perf_counter() - t0
            self.look_every = max(OUTPUT_LOOK_INTERVAL, OUTPUT_LOOK_COST_FACTOR * cost)
            late = [i for i in late if not self.done[i]]

    def _cancel_all(self) -> None:
        """scancel of every job of the call (MATLAB: at a normal end only), with the jobs that
        squeue lists of batches that had a submission without answer (also those it listed
        only after the window, which the call doesn't know; MATLAB left them)"""
        self.cancelled = True
        self.unknown.clear()
        self.unknown_since.clear()
        # (the known jobs first: an interrupt during the lookup must not leave them)
        ids = sorted({j for j in self.job_ids if j > 0})
        if ids:
            self._scancel([str(j) for j in ids])
        if self.lost:
            lost, self.lost = self.lost, {}
            listed = self._lookup()
            if listed is None:
                for b, marker in sorted(lost.items()):
                    print(
                        f"Warning: a job of batch {b} may be left in the queue (comment {marker}).",
                        file=sys.stderr,
                    )
            else:
                markers = set(lost.values())
                extra = sorted({j for c, j, _ in listed if c in markers} - set(ids))
                if extra:
                    self._scancel([str(j) for j in extra])


def _slot_gpus(n: int) -> list[str]:
    """MATLAB's slot_gpus: the GPUs of up to n slots of this process, one each, as
    CUDA_VISIBLE_DEVICES values: the first n of its own CUDA_VISIBLE_DEVICES, else GPUs 0 to
    n - 1 of those it can use; fewer if there are fewer, none if none is found (the slots then
    get no GPU of their own)"""
    from petakit5d.jobs import slots

    devices = slots.gpu_devices(os.environ.get("CUDA_VISIBLE_DEVICES"))
    if devices:
        return devices[:n]
    return [str(k) for k in range(min(n, _usable_gpu_num()))] if n >= 1 else []


def _usable_gpu_num() -> int:
    """MATLAB's usable_gpu_num (gpu.device); tests replace it"""
    from petakit5d.gpu.device import usable_gpu_count

    return usable_gpu_count()[0]


class _ActiveJobs:
    """the count of batches with a job and tasks to do (MATLAB counts it for every batch over
    all batches; here each batch's part is updated when the round changes it)"""

    def __init__(self, loop: _ClusterLoop) -> None:
        self.loop = loop
        self.part = [False] * (loop.nb + 1)
        for b in range(1, loop.nb + 1):
            self.part[b] = self._active(b)
        self.count = sum(self.part)

    def _active(self, b: int) -> bool:
        lp = self.loop
        first = (b - 1) * lp.bs
        return (lp.cur[first] >= 0 or b in lp.unknown) and not lp._batch_done(b)

    def refresh(self, b: int) -> None:
        now = self._active(b)
        if now != self.part[b]:
            self.count += 1 if now else -1
            self.part[b] = now
