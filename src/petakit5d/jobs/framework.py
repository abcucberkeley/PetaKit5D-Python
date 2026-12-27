"""run_tasks: the job framework's entry point (MATLAB's generic_computing_frameworks_wrapper),
and its sequential local mode (slurm_cluster_generic_computing_wrapper with parseCluster
false).

Area wrappers build lists of inputs, outputs and tasks (``tasks.Task`` records, or bash
commands with ``language='bash'``) and call run_tasks; they never call Slurm themselves.
A task is done when its output exists; run_tasks returns one done flag per task.

Backends: the sequential loop here; the local process pool (``jobs.local.run_pool``, task
J04), which runs first when ``local_worker_num > 1`` and leaves what it didn't finish to
the loop; the cluster loop (``jobs.cluster.run_cluster``, task J03). Each gets a
``tasks.Call``.
"""

from __future__ import annotations

import math
import numbers
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from petakit5d.jobs.coordinator import settings_master_fit as _master_task_fits
from petakit5d.jobs.files import batch_file_exist, exist, fileparts, marker_time, slash_path
from petakit5d.jobs.tasks import Call, Task, describe, in_job_process, run_record, task_record
from petakit5d.params import Param as _Param
from petakit5d.params import register

# the local loop sleeps this long after a round that ran nothing (it waits for another
# caller's .tmp marker); MATLAB loops without a pause
LOCAL_IDLE_WAIT = 0.2
# seconds between two looks for inputs that are not there (look_for_inputs)
INPUT_LOOK_INTERVAL = 2.0
# the inputs whose tasks this process gave up: one can be there again when the results of the tasks
# are put together (resume.Resumable.refuse_missing)
inputs_given_up: set[str] = set()
# the local loop also looks at the outputs every this many batches (MATLAB's n_status_check)
STATUS_CHECK_BATCHES = 10000
# the default job log folder (relative to the current folder; see J01 for the fallback)
DEFAULT_JOB_LOG_DIR = "../job_logs"


class Param(NamedTuple):
    """One parameter: MATLAB name, Python name, default, kind (bool, num, num_or_none,
    int, str, any), meaning: the settings run_tasks checks and config files override (the
    registration of run_tasks below declares the same parameters to the registry)."""

    matlab: str
    python: str
    default: Any
    kind: str
    doc: str


# the parameters of generic_computing_frameworks_wrapper that keep a meaning, MATLAB's
# order, names and defaults (site defaults are empty: they come from the config file)
RUN_TASKS_PARAMS: tuple[Param, ...] = (
    Param(
        "finalOutFullpath",
        "final_out_fullpath",
        "",
        "str",
        "stop (all tasks done) once this path exists",
    ),
    Param(
        "clusterType",
        "cluster_type",
        "slurm",
        "str",
        "'slurm' (cluster jobs or local) or 'parfor' (local process pool)",
    ),
    Param(
        "parseCluster",
        "parse_cluster",
        True,
        "bool",
        "run the tasks as Slurm jobs (if there is a cluster); else in this process",
    ),
    Param(
        "masterCompute",
        "master_compute",
        True,
        "bool",
        "this process runs tasks too (in cluster mode: the last waiting batch)",
    ),
    Param(
        "jobLogDir",
        "job_log_dir",
        DEFAULT_JOB_LOG_DIR,
        "str",
        "folder of the job logs (empty: the default)",
    ),
    Param(
        "tmpDir",
        "tmp_dir",
        "",
        "str",
        "folder of the .tmp markers of local runs and the call folders (empty: the "
        "output folder / the job log folder)",
    ),
    Param("maxCPUNum", "max_cpu_num", 24, "num", "most CPUs of a job"),
    Param("minCPUNum", "min_cpu_num", 1, "num", "fewest CPUs of a job"),
    Param("cpusPerTask", "cpus_per_task", 1, "num", "CPUs of a task's job"),
    Param("memPerCPU", "mem_per_cpu", 20.9, "num", "GB of memory per CPU of the jobs"),
    Param(
        "memAllocate",
        "mem_allocate",
        None,
        "num_or_none",
        "GB of memory a task needs (None: unknown); sets the CPUs of its job",
    ),
    Param(
        "wholeNodeJob",
        "whole_node_job",
        False,
        "bool",
        "jobs take whole nodes and run several tasks at once (in-job slots)",
    ),
    Param("uuid", "uuid", "", "str", "id of this call (empty: a new one)"),
    Param("GPUJob", "gpu_job", False, "bool", "the tasks use a GPU"),
    Param("GPUNum", "gpu_num", 0, "num", "GPUs of a whole-node job"),
    Param("maxTrialNum", "max_trial_num", 3, "num", "tries of a task"),
    Param(
        "unitWaitTime",
        "unit_wait_time",
        3,
        "num",
        "minutes a local run leaves a task to another caller whose .tmp marker is newer",
    ),
    Param("maxJobNum", "max_job_num", math.inf, "num", "most jobs pending or running"),
    Param(
        "minTaskJobNum",
        "min_task_job_num",
        1,
        "num",
        "split the tasks into at least this many jobs (whole-node jobs)",
    ),
    Param("taskBatchNum", "task_batch_num", 1, "num", "tasks per batch (one job per batch)"),
    Param("minBatchNum", "min_batch_num", 1, "num", "fewest tasks per batch (whole-node jobs)"),
    Param("paraBatchNum", "para_batch_num", 1, "num", "batches per slot of a whole-node job"),
    Param(
        "runExtraTasks",
        "run_extra_tasks",
        False,
        "bool",
        "whole-node jobs: shape batches to a multiple of maxJobNum",
    ),
    Param(
        "PythonLaunchStr",
        "python_launch_str",
        "",
        "str",
        "how a job starts Python: module loads, environment activation, exports, then "
        "the interpreter (empty: the interpreter of this process)",
    ),
    Param(
        "BashLaunchStr",
        "bash_launch_str",
        "",
        "str",
        "shell commands a job runs before its bash tasks",
    ),
    Param(
        "SlurmParam",
        "slurm_param",
        "",
        "str",
        "sbatch options of the jobs (partition, QOS, memory per CPU); from the config",
    ),
    Param("SlurmConstraint", "slurm_constraint", "", "str", "sbatch constraint of the jobs"),
    Param("jobTimeLimit", "job_time_limit", 24, "num_or_none", "hours of a job (None: no limit)"),
    Param("queryInterval", "query_interval", 3, "num", "seconds between looks at the jobs"),
    Param(
        "language",
        "language",
        "python",
        "str",
        "'python' (task records; 'matlab' is taken for it) or 'bash' (commands)",
    ),
    Param(
        "GNUparallel",
        "gnu_parallel",
        False,
        "bool",
        "run several tasks at once in a job (in-job slots; GNU parallel in MATLAB)",
    ),
    Param("paraJobNum", "para_job_num", 1, "num", "tasks at once in a job"),
    Param(
        "masterParaFactor",
        "master_para_factor",
        1,
        "num",
        "fraction of the in-job slots on the master",
    ),
    Param(
        "ConfigFile",
        "config_file",
        "",
        "str",
        "cluster configuration file (JSON or .mat) whose values override these",
    ),
    Param(
        "localWorkerNum",
        "local_worker_num",
        1,
        "num",
        "without cluster, run up to this many tasks at once in a local process pool",
    ),
    Param(
        "taskMetrics",
        "task_metrics",
        False,
        "bool",
        "record each task's resources in <jobLogDir>/task_metrics/",
    ),
    Param(
        "taskRunner",
        "task_runner",
        True,
        "bool",
        "cluster jobs run several tasks per process and take waiting tasks of others",
    ),
    Param(
        "SlurmAlternatives",
        "slurm_alternatives",
        None,
        "any",
        "other places for the jobs (see jobs.alternatives)",
    ),
    Param(
        "gpuHeadroom",
        "gpu_headroom",
        None,
        "num_or_none",
        "with SlurmAlternatives: CPUs and GB per idle GPU that CPU jobs leave free",
    ),
    Param("nice", "nice", 0, "num", "lower the jobs' priority by this (sbatch --nice)"),
    Param(
        "coordinatorCompute",
        "coordinator_compute",
        True,
        "bool",
        "masterCompute of the CPU calls that the framework's own jobs make, the jobs that submit "
        "jobs and wait for them (theirs is not read); set it in the config file",
    ),
    Param(
        "stopWithoutOutput",
        "stop_without_output",
        False,
        "bool",
        "cluster jobs: once the first jobs (as many as run at once) have all ended without one "
        "output, submit no more and give the tasks back as not done",
    ),
)

# MATLAB-only parameters and config keys: accepted and ignored
MATLAB_ONLY_PARAMS: tuple[Param, ...] = (
    Param("mccMode", "mcc_mode", False, "any", "MATLAB only (compiled jobs); ignored"),
    Param("MatlabLaunchStr", "matlab_launch_str", "", "any", "MATLAB only; ignored"),
    Param("MCRCacheRoot", "mcr_cache_root", "", "any", "MATLAB only; ignored"),
    Param("MCRParam", "mcr_param", "", "any", "MATLAB only; ignored"),
    Param("MCCMasterStr", "mcc_master_str", "", "any", "MATLAB only; ignored"),
)

_BY_PYTHON = {p.python: p for p in RUN_TASKS_PARAMS + MATLAB_ONLY_PARAMS}
_DOC = {p.matlab: p.doc for p in RUN_TASKS_PARAMS + MATLAB_ONLY_PARAMS}
_IGNORED = "MATLAB only: accepted and ignored"


def _p(matlab: str, validator: str, **kw: Any) -> _Param:
    """a parameter of the registration below, with its meaning from the tables above"""
    return _Param(matlab, validator, _DOC[matlab], **kw)


@register(
    "generic_computing_frameworks_wrapper",
    _Param(
        "inputFullpaths",
        "@(x) iscell(x) || ischar(x)",
        "Per task a path, or a list of paths; a task whose input is missing is not run.",
        py="input_paths",
    ),
    _Param(
        "outputFullpaths",
        "@(x) iscell(x) || ischar(x)",
        "Per task the path whose existence means the task is done.",
        py="output_paths",
    ),
    _Param(
        "functionStrs",
        "@(x) iscell(x) || ischar(x)",
        "Per task a Task (a record dict, a callable without arguments), or with "
        "language='bash' a command string; one Task is a list of one.",
        py="tasks",
        convert="task_list",
    ),
    _p("finalOutFullpath", "@(x) ischar(x)"),
    _p("clusterType", "@ischar"),
    _p("mccMode", "@islogical"),
    _p("parseCluster", "@islogical"),
    _p("masterCompute", "@islogical"),
    _p("jobLogDir", "@ischar"),
    _p("tmpDir", "@ischar"),
    _p("maxCPUNum", "@isnumeric"),
    _p("minCPUNum", "@isnumeric"),
    _p("cpusPerTask", "@isnumeric"),
    _p("memPerCPU", "@isnumeric"),
    _p("memAllocate", "@isnumeric"),
    _p("wholeNodeJob", "@islogical"),
    _p("uuid", "@ischar"),
    _p("GPUJob", "@islogical"),
    _p("GPUNum", "@isnumeric"),
    _p("maxTrialNum", "@isnumeric"),
    _p("unitWaitTime", "@isnumeric"),
    _p("maxJobNum", "@isnumeric"),
    _p("minTaskJobNum", "@isnumeric"),
    _p("taskBatchNum", "@isnumeric"),
    _p("minBatchNum", "@isnumeric"),
    _p("paraBatchNum", "@isnumeric"),
    _p("runExtraTasks", "@islogical"),
    _p("MatlabLaunchStr", "@ischar", differs=_IGNORED),
    _p("PythonLaunchStr", "@ischar", python_only=True),
    _p("BashLaunchStr", "@ischar"),
    _p("SlurmParam", "@ischar", differs="site-specific MATLAB default (from the cluster config)"),
    _p("SlurmConstraint", "@ischar"),
    _p("MCRCacheRoot", "@ischar", differs=_IGNORED),
    _p("MCRParam", "@ischar", differs=_IGNORED),
    _p("MCCMasterStr", "@ischar", differs=_IGNORED),
    _p("jobTimeLimit", "@isnumeric"),
    _p("queryInterval", "@isnumeric"),
    _p(
        "language",
        "@ischar",
        differs="the tasks are Python records ('matlab', MATLAB's default, is taken as 'python')",
    ),
    _p("GNUparallel", "@islogical", py="gnu_parallel"),
    _p("paraJobNum", "@isnumeric"),
    _p("masterParaFactor", "@isnumeric"),
    _p("ConfigFile", "@ischar"),
    _p("localWorkerNum", "@isnumeric"),
    _p("taskMetrics", "@islogical"),
    _p("taskRunner", "@islogical"),
    _p("SlurmAlternatives", "@(x) isempty(x) || isstruct(x) || iscell(x)"),
    _p("gpuHeadroom", "@isnumeric"),
    _p("nice", "@isnumeric"),
    _p("coordinatorCompute", "@islogical", python_only=True),
    _p("stopWithoutOutput", "@islogical", python_only=True),
    task="J02",
)
def run_tasks(
    input_paths: Sequence[str | Sequence[str]] | str,
    output_paths: Sequence[str] | str,
    tasks: Sequence[Any] | str,
    *,
    final_out_fullpath: str = "",
    cluster_type: str = "slurm",
    mcc_mode: Any = False,
    parse_cluster: bool = True,
    master_compute: bool = True,
    job_log_dir: str = DEFAULT_JOB_LOG_DIR,
    tmp_dir: str = "",
    max_cpu_num: float = 24,
    min_cpu_num: float = 1,
    cpus_per_task: float = 1,
    mem_per_cpu: float = 20.9,
    mem_allocate: float | None = None,
    whole_node_job: bool = False,
    uuid: str = "",
    gpu_job: bool = False,
    gpu_num: float = 0,
    max_trial_num: float = 3,
    unit_wait_time: float = 3,
    max_job_num: float = math.inf,
    min_task_job_num: float = 1,
    task_batch_num: float = 1,
    min_batch_num: float = 1,
    para_batch_num: float = 1,
    run_extra_tasks: bool = False,
    matlab_launch_str: Any = "",
    python_launch_str: str = "",
    bash_launch_str: str = "",
    slurm_param: str = "",
    slurm_constraint: str = "",
    mcr_cache_root: Any = "",
    mcr_param: Any = "",
    mcc_master_str: Any = "",
    job_time_limit: float | None = 24,
    query_interval: float = 3,
    language: str = "python",
    gnu_parallel: bool = False,
    para_job_num: float = 1,
    master_para_factor: float = 1,
    config_file: str = "",
    local_worker_num: float = 1,
    task_metrics: bool = False,
    task_runner: bool = True,
    slurm_alternatives: Any = None,
    gpu_headroom: float | None = None,
    nice: float = 0,
    coordinator_compute: bool = True,
    stop_without_output: bool = False,
) -> list[bool]:
    """Runs tasks until their outputs exist; returns one done flag per task.

    input_paths  : per task a path, or a list of paths; a task whose input is missing is
                   not run and counts as done (MATLAB's behavior).
    output_paths : per task the path whose existence means the task is done.
    tasks        : a list with per task a ``Task`` (or its record dict, a callable without
                   arguments, a functools.partial), or with ``language='bash'`` command
                   strings (one task: a ``Task``, or a string).

    The other parameters are those of MATLAB's generic_computing_frameworks_wrapper in
    snake_case and its order, with its defaults (RUN_TASKS_PARAMS lists them with their
    meaning), and ``python_launch_str``, which takes the place of ``matlab_launch_str``.
    A config file's values override them, its keys matched without regard to case (but for a
    call's own slurm_constraint and slurm_alternatives, which go before those of the
    environment's file). The MATLAB-only parameters (mcc_mode, matlab_launch_str,
    mcr_cache_root, mcr_param, mcc_master_str) are accepted and ignored.

    Local mode (no cluster, or one task with master_compute) runs the tasks in order in
    this process, as MATLAB does: a ``<output name>.tmp`` marker in the output folder (or
    tmp_dir) leaves a task to another caller for unit_wait_time minutes; a task that raises
    is retried once at once, and a second exception propagates; a task that ends without
    its output is tried again in the next round, up to max_trial_num times; outputs are
    looked at once more at the end.
    """
    del mcc_mode, matlab_launch_str, mcr_cache_root, mcr_param, mcc_master_str
    given = dict(locals())
    settings = {p.python: given[p.python] for p in RUN_TASKS_PARAMS}
    inputs, outputs, task_list = _as_lists(input_paths, output_paths, tasks)
    _check_types(settings)
    own: dict[str, Any] = {}
    if parse_cluster and cluster_type == "slurm" and not (config_file or slurm_param):
        # (neither a config file nor Slurm options: the environment's file)
        from petakit5d.jobs.config import default_config_file, gpu_config

        settings["config_file"] = gpu_config("", "") if gpu_job else default_config_file()
        # what the call says of the jobs' places goes before that file (a constraint: before the
        # file's other places too, which need not meet it)
        if slurm_constraint:
            own = {"slurm_constraint": slurm_constraint,
                   "slurm_alternatives": slurm_alternatives or None}  # fmt: skip
        elif slurm_alternatives:
            own = {"slurm_alternatives": slurm_alternatives}
    if settings["config_file"]:
        settings = {**apply_config(settings, settings["config_file"]), **own}
        _check_types(settings)
    # in a job of the framework (a coordinating job) its own switch, but for GPU tasks (it goes
    # into master_compute: the call's files keep their settings)
    computes = settings.pop("coordinator_compute")
    if in_job_process() and not settings["gpu_job"]:
        settings["master_compute"] = computes
    settings = _derived_settings(settings)
    language = settings["language"]

    records = [task_record(t, language) for t in task_list]
    outputs = [_strip_output(p) for p in outputs]
    call = Call(inputs, outputs, records, settings)
    if call.n == 0:
        return []

    # in cluster mode, a master in a Slurm job runs tasks itself only if they fit its memory
    if settings["parse_cluster"] and settings["master_compute"]:
        fits, task_mem, master_mem = _master_task_fits(settings)
        if not fits:
            from petakit5d.jobs.slots import job_share

            n = job_share()
            shared = f", shared by {n} processes" if n > 1 else ""
            print(
                f"The tasks ({_f1(task_mem)} GB) do not fit this job ({_f1(master_mem)} GB"
                f"{shared}), so the master computes none of them."
            )
            settings["master_compute"] = False
    # (a caller outside Slurm's jobs, say on a login node: MATLAB's default computes there too)
    if (
        settings["parse_cluster"]
        and settings["master_compute"]
        and settings["cluster_type"] == "slurm"
        and not os.environ.get("SLURM_JOB_ID")
    ):
        from petakit5d.core.threads import available_cpus

        n_cpus = f"{available_cpus()} CPU{'s' * (available_cpus() > 1)}"
        print(
            f"This process computes the one task itself, on {n_cpus}, and submits no job "
            "(master_compute=False submits it)."
            if call.n == 1
            else f"This process computes tasks too, on {n_cpus} (master_compute=False: only jobs)."
        )
    # one task with master compute runs here
    if call.n == 1 and settings["master_compute"]:
        settings["parse_cluster"] = False
    call.settings = settings

    cluster_type = settings["cluster_type"]
    if cluster_type == "parfor":
        from petakit5d.jobs import local

        return local.run_parfor(call)
    if cluster_type != "slurm":
        raise ValueError(f"cluster_type must be 'slurm' or 'parfor', not {cluster_type!r}")

    # without cluster, a local process pool first (it leaves what it didn't finish here),
    # as many workers at once as half of the memory holds
    pool_workers = 0
    if not settings["parse_cluster"] and settings["local_worker_num"] > 1 and call.n > 1:
        from petakit5d.jobs import local

        workers = local.pool_worker_num(settings["local_worker_num"], settings["mem_allocate"])
        pool_workers = workers if workers > 1 else 0

    metrics = _metrics_module() if settings["task_metrics"] else None
    if metrics is not None:
        metrics.run_start(call, "python", poolWorkerNum=pool_workers)
    if settings["parse_cluster"]:
        # (without Slurm, sinfo fails and the cluster loop runs the tasks here)
        from petakit5d.jobs import cluster

        done = cluster.run_cluster(call)
    else:
        if pool_workers:
            local.run_pool(call, worker_num=settings["local_worker_num"])
        done = run_local(call)
    if metrics is not None:
        metrics.run_end(call, done)
    return done


def apply_config(settings: dict[str, Any], config_file: str) -> dict[str, Any]:
    """The settings with the values of a cluster config file: its keys match the MATLAB
    parameter names regardless of case (MemPerCPU sets mem_per_cpu); MATLAB-only and
    unknown keys are ignored."""
    from petakit5d.jobs import config

    # the file is read again only when it changed (MATLAB's persistent variables; J01's
    # cache, which config.clear_cache() empties as MATLAB's clear of the wrapper does)
    cfg, read_now = config._CACHE.load(config_file)
    if read_now:
        print(f"Set up cluster configuration according to {config_file}...")
        print("Cluster configuration:")
        for key, value in cfg.entries:
            print(f"    {key}: {value}")
        print()
    by_matlab = {p.matlab: p for p in RUN_TASKS_PARAMS}
    out = dict(settings)
    for name, value in cfg.overrides(by_matlab).items():
        param = by_matlab[name]
        # MATLAB's jsonencode writes an empty value as [] (jsondecode reads it back as [])
        if isinstance(value, list) and not value and param.kind in ("num_or_none", "any"):
            value = None
        out[param.python] = value
    return out


def run_local(call: Call) -> list[bool]:
    """The sequential local mode of MATLAB's framework, for a Call (also the cluster
    backend's fallback when there is no cluster). Returns the done flags."""
    s = call.settings
    n = call.n
    outputs = call.outputs
    final_out = s.get("final_out_fullpath", "")
    max_trial = s.get("max_trial_num", 3)
    unit_wait = s.get("unit_wait_time", 3)
    tmp_dir = s.get("tmp_dir", "")
    bs = call.task_batch_num

    if final_out and batch_file_exist([final_out])[0]:
        print(f"The final output file {final_out} already exists!\n")
        return [True] * n
    out_exist = batch_file_exist(outputs, None, True)
    if all(out_exist):
        print(f"All output files ({n} / {n}) already exist(s)!\n")
        return [True] * n
    done = list(out_exist)
    in_exist = input_exist(call, out_exist)

    print(f"Task number : {n}")
    trials = [0] * n
    loop = 0
    n_done = 0
    ts = time.monotonic()
    fsnames = [""] * n

    def recheck() -> None:
        undone = [i for i in range(n) if not done[i]]
        for i, ok in zip(
            undone, batch_file_exist([outputs[i] for i in undone], None, True), strict=True
        ):
            out_exist[i] = ok
            done[i] = ok

    while not all(done[i] or trials[i] >= max_trial for i in range(n)):
        if loop > 0:
            recheck()
        ran = False
        # (MATLAB loops over nF batches in local mode; those past the last are empty)
        for b in range(1, n + 1):
            fs = range((b - 1) * bs, min(b * bs, n))
            if b % STATUS_CHECK_BATCHES == 0 and b + STATUS_CHECK_BATCHES * 0.5 < n:
                recheck()
            if all(done[f] or trials[f] >= max_trial for f in fs):
                continue
            for f in fs:
                inp = call.inputs[f]
                if isinstance(inp, list):
                    if not (done[f] or out_exist[f]):
                        done[f] = input_gone(call, f, [i for i in range(n) if not done[i]])
                elif not in_exist[f]:
                    done[f] = True
                out_dir, fsname, ext = fileparts(outputs[f])
                if not fsname and ext:
                    fsname = ext
                fsnames[f] = fsname
                cur_tmp_dir = tmp_dir or out_dir
                tmp = f"{cur_tmp_dir}/{fsname}.tmp"
                if out_exist[f]:
                    done[f] = True
                    _remove(tmp)
            if all(done[f] or trials[f] >= max_trial for f in fs):
                continue

            # the marker of the batch is that of its last task. A new marker is made only if
            # none exists (one of two callers that look at once gets it; MATLAB's look and
            # write could give it to both), and the caller that has it looks at the batch's
            # outputs again: another caller may have finished it, and removed its marker,
            # since this round looked
            if os.path.exists(tmp):
                age = _marker_age(tmp, 60 * unit_wait)
                if age is not None and age / 60 < unit_wait:
                    continue
                _touch(tmp)
            elif os.path.isdir(cur_tmp_dir):
                if not _new_marker(tmp):
                    continue
            todo = [f for f in fs if not done[f]]
            if todo and all(batch_file_exist([outputs[f] for f in todo], None, True)):
                for f in todo:
                    out_exist[f] = True
                    done[f] = True
                _remove(tmp)
                continue

            ran = True
            t1 = run_batch_in_process(call, fs, [fsnames[f] for f in fs])
            for f in fs:
                trials[f] += 1
            if os.path.exists(outputs[fs[-1]]) and os.path.exists(tmp):
                _remove(tmp)
            print(f"Done! Elapsed time is {t1:f} seconds.")

        if n_done < sum(done):
            n_done = sum(done)
            if n_done == n:
                print()
            print(
                f"Time {time.monotonic() - ts:0.2f} s: {n_done} / {n} "
                f"({n_done / n * 100:0.2f}%) are finished!"
            )

        # batch_file_exist sees a final output another node just made
        if final_out and batch_file_exist([final_out])[0]:
            done = [True] * n
            print(
                f"Time {time.monotonic() - ts:0.2f} s: The final output file {final_out} "
                "already exists!"
            )
            break
        loop += 1
        if not ran and not all(done[i] or trials[i] >= max_trial for i in range(n)):
            time.sleep(LOCAL_IDLE_WAIT)

    # a batch run in its last try ran after this round looked at its outputs: look once more
    if not all(done):
        recheck()
    if all(done):
        print_finished(call, out_exist, time.monotonic() - ts)
    return done


def print_finished(call: Call, out_exist: Sequence[bool], seconds: float) -> None:
    """The last line of a run whose tasks are all done. (A task whose input is not there counts as
    done, MATLAB's rule, but it made nothing; with the final output there, nothing is missing.)"""
    n = call.n
    final_out = call.settings.get("final_out_fullpath", "")
    made_all = bool(final_out) and batch_file_exist([final_out])[0]
    late = [] if made_all else [i for i in sorted(call.no_input) if not out_exist[i]]
    n_not = batch_file_exist([call.outputs[i] for i in late], None, True).count(False)
    took = f"Time {seconds:0.2f} s:"
    if n_not:
        print(
            f"{took} {n - n_not} / {n} output files are finished; the others are not made, "
            "since the inputs of their tasks are not there.\n"
        )
    else:
        print(f"{took} All output files ({n} / {n}) are finished!\n")


def run_batch_in_process(
    call: Call, indices: Sequence[int], names: Sequence[str] = (), mode: str = "local"
) -> float:
    """Runs the tasks at ``indices`` (0-based) in this process as MATLAB's master does and
    returns the seconds they took. Python tasks run in order; if one raises, the batch runs
    once more from its first task, and a second exception propagates. Bash tasks run as one
    shell command (joined by ';'), their exit status ignored. ``mode`` ('local' or 'master')
    goes to the task metrics."""
    recs = [call.records[i] for i in indices]
    text = ";".join(describe(r) for r in recs)
    print(f"\nProcess {', '.join(names)} with function {text}... ")
    tm = _metrics_start(call, indices, mode)
    t0 = time.perf_counter()
    if call.language == "bash":
        status = run_shell(text)
        t1 = time.perf_counter() - t0
        _metrics_stop(tm, status)
        return t1
    try:
        for rec in recs:
            run_record(rec)
    except Exception:
        traceback.print_exc(file=sys.stdout)
        t0 = time.perf_counter()
        try:
            for rec in recs:
                run_record(rec)
        except Exception as err:
            _metrics_stop(tm, err)
            raise
    t1 = time.perf_counter() - t0
    _metrics_stop(tm, None)
    return t1


_metrics_warned = False


def _metrics_module() -> Any:
    # petakit5d.jobs.metrics, or None (one warning) if it can't be imported: the tasks run
    # without their records
    global _metrics_warned
    try:
        from petakit5d.jobs import metrics
    except ImportError:
        if not _metrics_warned:
            print(
                "Warning: task metrics are not available (petakit5d.jobs.metrics)", file=sys.stderr
            )
            _metrics_warned = True
        return None
    return metrics


def _metrics_start(call: Call, indices: Sequence[int], mode: str) -> Any:
    # task metrics: metrics.task_start(call, indices, mode) -> record, and
    # metrics.task_stop(record, outcome) with None, the exception or the shell's status
    if not call.settings.get("task_metrics"):
        return None
    metrics = _metrics_module()
    if metrics is None:
        return None
    return (metrics, metrics.task_start(call, list(indices), mode))


def _metrics_stop(tm: Any, outcome: Any) -> None:
    if tm is not None:
        tm[0].task_stop(tm[1], outcome)


def run_shell(command: str) -> int:
    """Runs a command in bash (cmd.exe on Windows) with this process's output; returns its
    exit status."""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        return subprocess.run(command, shell=True).returncode
    import shutil

    bash = shutil.which("bash")
    return subprocess.run(command, shell=True, executable=bash).returncode


def input_exist(call: Call, out_exist: Sequence[bool]) -> list[bool]:
    """Whether each task's input exists, looked at for the tasks without output (the others
    count as having it), as MATLAB does; for a list of inputs its first path. An input that is
    not there is looked for again (``look_for_inputs``)."""
    flags = list(out_exist)
    todo = [i for i in range(call.n) if not out_exist[i] and i not in call.no_input]
    if not todo:
        return flags
    paths = [call.inputs[i] if isinstance(call.inputs[i], str) else call.inputs[i][0] for i in todo]
    for i, ok in zip(todo, batch_file_exist(paths, None, True), strict=True):
        flags[i] = ok
    for i in look_for_inputs(call, [i for i in todo if not flags[i]]):
        flags[i] = True
    return flags


def look_for_inputs(call: Call, tasks: Sequence[int]) -> set[int]:
    """Tasks whose input a look missed: they are looked for until all their inputs are there,
    their output is, or files.LATE_FILE_TIME has passed (shared storage can show a file late, or
    fail to look at one for a moment). The tasks still without an input then are not run (they
    count as done, MATLAB's rule), and one warning names their inputs. Returns the tasks whose
    inputs are there."""
    from petakit5d.jobs import files

    left = [i for i in tasks if i not in call.no_input]
    there: set[int] = set()
    if not left:
        return there
    paths = {i: [x] if isinstance(x := call.inputs[i], str) else list(x) for i in left}
    final_out = call.settings.get("final_out_fullpath", "")
    end = files._clock() + files.LATE_FILE_TIME
    pause = INPUT_LOOK_INTERVAL
    while left and (rest := end - files._clock()) > 0:
        files._pause(min(rest, pause))
        t0 = time.perf_counter()
        if final_out and batch_file_exist([final_out])[0]:
            return there
        flat = [p for i in left for p in (call.outputs[i], *paths[i])]
        seen = iter(batch_file_exist(flat, None, True))
        late = []
        for i in left:
            made, *inputs = [next(seen) for _ in range(1 + len(paths[i]))]
            if made:
                continue
            if all(inputs):
                there.add(i)
            else:
                late.append(i)
        left = late
        # (many files: at most a fifth of the time is spent on looking)
        pause = max(INPUT_LOOK_INTERVAL, 4 * (time.perf_counter() - t0))
    if left:
        call.no_input.update(left)
        inputs_given_up.update(p for i in left for p in paths[i])
        gone = [next((p for p in paths[i] if not exist(p)), paths[i][0]) for i in left]
        what = "1 task is" if len(left) == 1 else f"{len(left)} tasks are"
        print(
            f"Warning: {what} not run, since the input is not there: {files.name_some(gone)}.",
            file=sys.stderr,
            flush=True,
        )
    return there


def input_gone(call: Call, f: int, undone: Sequence[int]) -> bool:
    """whether an input of a task with a list of inputs is gone (``undone``: the tasks not done,
    whose lists are looked at with it)"""

    def complete(i: int) -> bool:
        return all(exist(x) for x in call.inputs[i])

    if f in call.no_input:
        return True
    if complete(f):
        return False
    if batch_file_exist([call.outputs[f]])[0]:
        return True
    late = [i for i in undone if i != f and isinstance(call.inputs[i], list) and not complete(i)]
    return f not in look_for_inputs(call, [f, *late])


def _as_lists(input_paths, output_paths, tasks):
    def paths(x, what):
        # (with '/' on every system, F10)
        if isinstance(x, (str, os.PathLike)):
            return [slash_path(x)]
        out = []
        for p in x:
            if isinstance(p, (str, os.PathLike)):
                out.append(slash_path(p))
            elif what == "input" and isinstance(p, (list, tuple)):
                out.append([slash_path(q) for q in p])
            else:
                raise TypeError(
                    f"an {what} path must be a str or os.PathLike, not {type(p).__name__}"
                )
        return out

    if isinstance(tasks, (str, Mapping, Task)) or callable(tasks):
        tasks = [tasks]
    return paths(input_paths, "input"), paths(output_paths, "output"), list(tasks)


def _strip_output(path: str) -> str:
    # MATLAB: strip(..., 'right', filesep), then strip(..., 'right', '/')
    return path.rstrip(os.sep).rstrip("/")


def _check_types(settings: dict[str, Any]) -> None:
    # MATLAB's inputParser validators (islogical, isnumeric, ischar)
    for name, value in settings.items():
        kind = _BY_PYTHON[name].kind
        ok = True
        if kind == "bool":
            ok = isinstance(value, bool) or type(value).__name__ == "bool_"
        elif kind in ("num", "num_or_none"):
            ok = (value is None and kind == "num_or_none") or (
                isinstance(value, numbers.Real) and not isinstance(value, bool)
            )
        elif kind == "str":
            ok = isinstance(value, str)
        if not ok:
            matlab = _BY_PYTHON[name].matlab
            raise TypeError(
                f"The value of '{matlab}' ({name}) is invalid: expected "
                f"{kind.replace('_or_none', ' or None')}, got {value!r}"
            )


def _derived_settings(settings: dict[str, Any]) -> dict[str, Any]:
    s = dict(settings)
    s["parse_cluster"] = bool(s["parse_cluster"])
    s["master_compute"] = bool(s["master_compute"])
    # an empty job log folder (as "jobLogDir": "" in a config file) is the default one
    if not s["job_log_dir"]:
        s["job_log_dir"] = DEFAULT_JOB_LOG_DIR
    # (the folders with '/' on every system, F10)
    s["job_log_dir"] = slash_path(s["job_log_dir"])
    s["tmp_dir"] = slash_path(s["tmp_dir"])
    lang = s["language"].lower()
    s["language"] = "python" if lang == "matlab" else lang
    if s["language"] not in ("python", "bash"):
        raise ValueError(f"language must be 'python' or 'bash', not {settings['language']!r}")
    if s["nice"] > 0:
        s["slurm_param"] = f"{s['slurm_param']} --nice={_round_half_away(s['nice'])}"
    s["task_batch_num"] = int(s["task_batch_num"])
    if s["task_batch_num"] < 1:
        raise ValueError("task_batch_num must be at least 1")
    if not s["uuid"]:
        s["uuid"] = _get_uuid()
    return s


def _remove(path: str) -> None:
    if os.path.isfile(path) or os.path.islink(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _touch(path: str) -> None:
    # MATLAB's fclose(fopen(path, 'w')): makes the file empty and new
    try:
        with open(path, "w"):
            pass
    except OSError:
        pass


def _new_marker(path: str) -> bool:
    """makes a marker that doesn't exist yet (O_EXCL, atomic also on NFS); False if another
    caller made it first. Another error leaves the batch to this caller without a marker, as a
    marker that can't be written does in MATLAB."""
    try:
        with open(path, "x"):
            pass
    except FileExistsError:
        return False
    except OSError:
        pass
    return True


def _marker_age(path: str, limit: float) -> float | None:
    # seconds since the marker's modification time, whole seconds as MATLAB's dir().date;
    # None if it went away. From limit on by the server's time (files.marker_age_minutes)
    now = time.time()
    try:
        age = now - math.floor(os.stat(path).st_mtime)
        return age if age < limit else now - marker_time(path) // 10**9
    except OSError:
        return None


def _f1(x: float) -> str:
    # %0.1f as MATLAB prints it (NaN, Inf)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return f"{x:0.1f}"


def _round_half_away(x: float) -> int:
    """MATLAB's round of a scalar (core.dtypes.mround takes arrays and loads NumPy)."""
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def _get_uuid() -> str:
    from petakit5d.core.ids import get_uuid

    return get_uuid()
