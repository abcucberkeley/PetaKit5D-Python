# The job framework: run_tasks, task records, the job entry point, local, pool and cluster modes

`petakit5d.jobs` runs a list of tasks until their outputs exist: in this process (local
mode), on a local process pool, or as Slurm jobs. It is the port of MATLAB's
`generic_computing_frameworks_wrapper` and keeps its behavior; what changes is that a task is
a record, not MATLAB code text. Area wrappers build lists of inputs, outputs and tasks, call
`run_tasks`, and never call Slurm themselves.

## run_tasks

```python
from petakit5d.jobs.framework import run_tasks
from petakit5d.jobs.tasks import Task

tasks = [Task("petakit5d.tools.mip:mip_file", [inp, out], {"axis": [0, 0, 1]}) for inp, out in ...]
done = run_tasks(input_paths, output_paths, tasks, mem_allocate=20, config_file=config_file)
```

`run_tasks(input_paths, output_paths, tasks, **params) -> list[bool]`, one done flag per task.

- `input_paths[i]`: a path, or a list of paths. A task whose input is missing is not run
  and counts as done (MATLAB's behavior), once the input has been away for two minutes (shared
  storage can miss a file for a moment); one warning names such inputs. A task whose output is
  there doesn't need its input.
- `output_paths[i]`: the path whose existence means task i is done (a file or a folder;
  trailing separators are removed). Tasks publish it last, by one rename.
- `tasks[i]`: a `Task`, its record (a dict), a callable without arguments or a
  `functools.partial`; with `language='bash'` a shell command string.

The parameters are those of MATLAB's `generic_computing_frameworks_wrapper` in snake_case
with MATLAB's defaults (`framework.RUN_TASKS_PARAMS` lists the MATLAB name, Python name,
default and meaning of each):

| MATLAB | Python | default |
|---|---|---|
| finalOutFullpath | final_out_fullpath | `""` |
| clusterType | cluster_type | `"slurm"` (or `"parfor"`) |
| parseCluster | parse_cluster | `True` |
| masterCompute | master_compute | `True` |
| jobLogDir | job_log_dir | `"../job_logs"` (empty: the default) |
| tmpDir | tmp_dir | `""` |
| maxCPUNum, minCPUNum, cpusPerTask | max_cpu_num, min_cpu_num, cpus_per_task | 24, 1, 1 |
| memPerCPU, memAllocate | mem_per_cpu, mem_allocate | 20.9, `None` |
| wholeNodeJob | whole_node_job | `False` |
| uuid | uuid | `""` (a new one) |
| GPUJob, GPUNum | gpu_job, gpu_num | `False`, 0 |
| maxTrialNum | max_trial_num | 3 |
| unitWaitTime | unit_wait_time | 3 (minutes) |
| maxJobNum | max_job_num | `inf` |
| minTaskJobNum, taskBatchNum, minBatchNum, paraBatchNum | min_task_job_num, task_batch_num, min_batch_num, para_batch_num | 1, 1, 1, 1 |
| runExtraTasks | run_extra_tasks | `False` (can wait for ever, see "Slot mode" below) |
| PythonLaunchStr (new; was MatlabLaunchStr) | python_launch_str | `""` (this interpreter) |
| BashLaunchStr | bash_launch_str | `""` |
| SlurmParam | slurm_param | `""` (MATLAB's default named its site: it comes from the config) |
| SlurmConstraint | slurm_constraint | `""` |
| jobTimeLimit | job_time_limit | 24 (hours; `None`: no limit) |
| queryInterval | query_interval | 3 (seconds) |
| language | language | `"python"` (`"matlab"` is taken for it) or `"bash"` |
| GNUparallel, paraJobNum, masterParaFactor | gnu_parallel, para_job_num, master_para_factor | `False`, 1, 1 |
| ConfigFile | config_file | `""` |
| localWorkerNum | local_worker_num | 1 |
| taskMetrics | task_metrics | `False` |
| taskRunner | task_runner | `True` |
| SlurmAlternatives, gpuHeadroom | slurm_alternatives, gpu_headroom | `None`, `None` |
| nice | nice | 0 |
| coordinatorCompute (new) | coordinator_compute | `True` |
| stopWithoutOutput (new) | stop_without_output | `False` |

`mcc_mode`, `matlab_launch_str`, `mcr_cache_root`, `mcr_param` and `mcc_master_str` (and the
same keys in config files) are accepted and ignored. Types are checked as MATLAB's
inputParser checks them (`parse_cluster=1` is an error).

A config file (JSON; `.mat` through `petakit5d.io.matfile`) overrides the parameters, but for a
call's own `slurm_constraint` and `slurm_alternatives`, which go before those of the environment's
file (`PETAKIT5D_CONFIG_FILE`, `PETAKIT5D_GPU_CONFIG_FILE`): its keys
match the MATLAB names without regard to case (`MemPerCPU` sets `mem_per_cpu`), and `[]`
(MATLAB's empty) is `None` where a parameter takes `None`.

Order of decisions, as in MATLAB: config file; `jobLogDir` empty is the default; `nice > 0`
adds `--nice=<round(nice)>` to `slurm_param`; in cluster mode a master in a Slurm job runs
tasks only if they fit its memory; one task with `master_compute` runs here; `cluster_type
'parfor'` goes to the process pool; with `task_metrics`, the run's metrics folder and its
run_start record; cluster mode goes to the cluster loop, which runs the tasks locally (with
MATLAB's warning) when sinfo fails; without cluster and with `local_worker_num > 1` the
process pool runs first and the local loop finishes what it left; with `task_metrics`, the
run_end record after the backend returns (not after an exception, as in MATLAB).

## Local mode, as MATLAB runs it

`framework.run_local(call)`, the `parseCluster = false` path of
`slurm_cluster_generic_computing_wrapper`:

1. If `final_out_fullpath` exists, all tasks are done. If all outputs exist, all are done.
2. Inputs are looked at once (for tasks without output); a list of inputs is looked at in
   every round, each path.
3. Rounds until every task is done or tried `max_trial_num` times. Each round looks at the
   outputs again (from the second round), then goes through the batches in order
   (`task_batch_num` tasks each):
   - tasks with a missing input count as done; a task whose output exists is done and its
     marker removed;
   - the batch's marker is `<tmp_dir or output folder>/<output name without extension>.tmp`
     of its last task. If it exists and is younger than `unit_wait_time` minutes (whole
     seconds of its modification time), the batch is left to the other caller; else the
     marker is renewed and the batch runs. Without the output folder there is no marker;
   - the batch runs in this process: its tasks in order; if one raises, the whole batch
     runs once more from its first task, and a second exception propagates (markers stay).
     A bash batch is one shell command (`cmd1;cmd2`), its exit status ignored;
   - each task of the batch counts a try; the marker is removed if the output exists.
   - After the round: progress (`Time ... s: k / n (...%) are finished!`); if the final
     output exists, all tasks are done.
4. A last look at the outputs after the loop (a batch run in its last try counts).

Two callers on the same data share the work through the markers: each leaves the batches
whose markers are fresh to the other and waits for their outputs. The markers are not
atomic (as in MATLAB): two callers that start the same task within milliseconds both run it.

The one change in timing: a round that ran nothing (it waits for another caller's marker)
sleeps `LOCAL_IDLE_WAIT` (0.2 s); MATLAB loops without a pause.

## Local process pool

Without cluster and with `local_worker_num > 1`, `jobs.local.run_pool` runs the tasks on a pool
of worker processes before the sequential loop, as MATLAB's matlab_pool_generic_computing_wrapper
does; the loop then retries what the pool left (a task that failed there runs once more here).
Workers: `min(local_worker_num, floor(memory / 2 / (mem_allocate + 2)))` (the memory cap only
when mem_allocate is given; one or fewer: no pool), at most one per task to run. Each worker is
a fresh interpreter with this process's environment, current folder and sys.path; it gets
`floor(CPUs / workers)` threads (thread variables of OpenMP and BLAS; on Linux its own block of
CPUs) and runs one task at a time, in task order. A task's output is printed when it ends.
`jobs.local.worker_info()` tells a task which worker it runs on. `cluster_type='parfor'` runs the
tasks on the pool only (`max_trial_num` rounds); a GPU job gets one worker per usable GPU, each
with its own CUDA_VISIBLE_DEVICES. The pool runs Python and bash tasks.

**A pool of your own** (`multiprocessing`, `concurrent.futures`) doesn't divide the CPUs: each of its
processes sees all of them, and a call without `num_threads` uses them all. Give each call its share:
`num_threads=max(1, petakit5d.core.threads.available_cpus() // workers)`. How to start the
processes: [guide/index.md](guide/index.md).

## Cluster mode

`jobs.cluster.run_cluster(call)` is the parseCluster branch of
slurm_cluster_generic_computing_wrapper, a state machine with MATLAB's decisions and timings
(named constants in `jobs.cluster`). It checks Slurm once (sinfo, J01's `check_slurm_cluster`;
without it the tasks run here through `run_local`), shapes the jobs (`job_shape`: job_cpus,
whole-node slots, minBatchNum, paraBatchNum, minTaskJobNum, runExtraTasks, GPUNum), writes the
call folder in `tmp_dir` or the job log folder, and then goes round by round, in MATLAB's order:

- a query when `query_interval` has passed (one batched `squeue -j`); a failed or timed-out
  query is "unknown", never "gone", so nothing is submitted again on it;
- the outputs looked at with `batch_file_exist`;
- the batches in order: missing inputs done; `max_job_num` (a batch counts while its job is
  listed and not all its tasks are done; before another batch is submitted at a limit below the
  number of batches, one `squeue --me` counts the call's jobs as long as Slurm has them, since a job
  whose own tasks are done may go on with other batches'); with `master_compute` the master takes the last
  waiting batch (scancel of its pending job; that try is not counted); running jobs left
  alone; a grace of 45 s (30 s with master compute) after a job left the queue; then one
  `sbatch --array=<b mod 5000> -o <logs>/job_%A_%a.out -e <logs>/job_%A_%a.err
  --cpus-per-task=N <SlurmParam> <SlurmConstraint> -t H:MM:00 --comment=<call>:<b> --wrap=...`
  per batch. CPU jobs get CPUs x (try + 1) on a retry, GPU jobs keep theirs;
- a submission without an answer (a timeout, a lost connection to the controller) is looked for
  by its `--comment` (`squeue --me`; not the batch's job before it, which may still be listed
  while it completes) and counts against `max_job_num` while its tasks aren't done; the
  master doesn't take its batch. It is submitted again only when a query 30 s or more after it
  still lists no job (MATLAB's window: Slurm may list a job late). As in MATLAB, the window
  counts from the submission also while the lookups fail, and a submission without an answer
  is not a try, so a batch whose submissions keep getting no answer is submitted about every
  30 s. At the end the call also cancels the jobs `squeue --me` lists with the comment of a
  batch that had such a submission, including one Slurm listed only after the window (which
  ran the batch a second time; MATLAB left it in the queue);
- a submission that Slurm refuses is not a try either (as in MATLAB). `jobs.refusals` tells from
  sbatch's message whether that can pass by itself. A submit limit, a busy controller or a
  partition that is down for now is waited for, round after round. A wrong partition, account, QOS,
  GRES or feature, a configuration no node has or a time limit over the partition's is tried three
  times, 30 s apart, with no other batch of the same options submitted meanwhile. Then the jobs go
  to the other places of `SlurmAlternatives`, if there are any. Without one it depends:
  - a process that computes tasks itself (`master_compute`, or a waiting job whose blocks fit it)
    computes them, one batch at a time, and asks Slurm again every 10 minutes, for as long as it
    takes;
  - if Slurm took such jobs from this process before (the same partition, account, QOS and
    reservation; for a refused size or time, the same options), it is asked again every 10 minutes,
    for up to 2 hours: a controller that restarted while it couldn't look up users can refuse a good
    account for up to an hour, and a group for 10 minutes;
  - else, and after the 2 hours, the call submits its other batches, waits for its running jobs and
    ends with `SlurmSubmitError`, which quotes sbatch's message and the options.

  Any other message is waited for, with one warning after 10 minutes. MATLAB submits for ever (parity
  row J4). Single jobs (`jobs.single`) do the same, but a file whose job is given up doesn't end
  the call: its tries are used up, with a warning, and the other files go on. Only a call from
  which Slurm took no job at all ends with the error;
- a batch's last try (with `max_trial_num=1` its only one; parity row J5): the call waits for it as
  long as a task runner of another job has its task, and the master takes its pending job too,
  once `squeue` says it is pending, since a pending job hasn't used its try. MATLAB ends the call in
  the first case, which cancels that runner's job, and waits for ever in the second if the job
  can't start;
- a job that Slurm takes and may never start (some clusters take what no node or limit allows:
  `EnforcePartLimits=NO`) is waited for, as in MATLAB. A job pending for 10 minutes with the same
  reason that doesn't pass by itself (`PartitionConfig`, `BadConstraints`, a limit per job,
  `InvalidAccount`, `JobHeldAdmin`, ...; read from the same `squeue`) gives one warning per reason
  and call;
- the master runs its batch with `run_batch_in_process(..., mode="master")` (or in slots in
  slot mode), after `min(max(30, t1 / 2), 180)` s when no job pends. After it the master goes on
  with the next waiting batches until the next query is due (parity row J11; not in slot mode, nor
  without task runners): from the last one backwards, those that `max_job_num` holds back or whose
  job the last query found pending, each taken by its claims, so that no job runs it too. MATLAB's
  runs one batch per round, so one per 3 s however short its tasks are;
- with `stop_without_output` (the port's, off by default; the Imaris conversion's volume tasks set
  it), the call ends early when its jobs can't work: once the first jobs, as many as run at once
  (`max_job_num`, or a job per batch), have all ended without one output of a job, nothing more is
  submitted. 45 s after the last running job ended (30 s with master compute), if still no output is
  there, the jobs in the queue are cancelled, a line says so and the tasks count as not done. Only
  jobs that ran to their own end count (`COMPLETED`, `FAILED`, `TIMEOUT`, `OUT_OF_MEMORY`, by
  `sacct`, else `scontrol show job`): one that was pre-empted, requeued or cancelled, lost its node
  or never started is replaced by the next one submitted, and so is one ended by its memory or time
  limit whose next try has more CPUs, and with them memory. Another job that still runs may make an
  output: it is waited for, for up to 10 minutes after the first jobs ended, and then the submissions
  go on beside it. If Slurm tells neither, or once a job has
  made an output, every task has its `max_trial_num` tries as without the setting;
- a pause of `query_interval` minus the round's time (doubled when all jobs pend and the
  master doesn't compute); progress; the final output.

After the loop (its last line counts the tasks whose input is not there apart, as in local mode): a
last look at the outputs; those that a last try's job left missing are looked for
by folder listing until 45 s (30 s with master compute) after the job was found gone from the
queue, the grace of the other tries (J5; MATLAB gives them up at once); then `scancel` of all the call's jobs (also after an
exception and on SIGTERM, which MATLAB leaves to orphans), and the call folder removed when all
tasks are done.

The wrap is MATLAB's job log layout: `printf "Start time: "; date ...; echo Python command:
'<cmd>'; <cmd>; echo; printf "End time: "; date ...`, with `<cmd>` =
`<PythonLaunchStr> -u -m petakit5d.jobs.exec <call folder> <b>`. No task text is in the
command line.

Slot mode (MATLAB's compiled mode: `whole_node_job`, or `gnu_parallel` with `para_job_num > 1`)
runs `python -m petakit5d.jobs.slots <call folder> <b> --slots P --tries T [--gpu]` in place of
GNU parallel: one process per task, up to P at once, starts 0.2 s apart, a failing task run
twice, tasks whose output (or the final output) exists skipped, `PARALLEL_JOBSLOT` and
`PARALLEL_SEQ` set, and in GPU jobs a GPU per slot (`CUDA_VISIBLE_DEVICES`). Tries 1 and 2 of a
CPU job keep its CPUs with P and then round(P / 2) slots, try 3 runs one task at a time; GPU
jobs keep P slots and get CPUs x (try + 1). The master runs its batch with P - 1 slots
(`master_para_factor`), in GPU jobs with P slots and a GPU each: the k-th of its own
`CUDA_VISIBLE_DEVICES` (without a list, GPUs 0 to n - 1 for the n GPUs it can use, as MATLAB's
slot_gpus: by number, so a GPU the count leaves out, such as GPU 0, can still be given), and no
more slots than GPUs.

With `run_extra_tasks` in slot mode the master never takes batch 1 from its job (MATLAB's rule: that
job runs other batches' tasks too), unless Slurm refuses the job. **If batch 1's job can't start,
such a run waits for ever.** It goes on when the job starts, or when it is cancelled (`scancel`): the
batch is then submitted again, and once it was cancelled `max_trial_num` times the call ends without
its outputs. Stopping the call itself cancels its jobs; a new call without `run_extra_tasks` makes
the missing outputs.

The master runs no more CPU tasks at once than its memory holds (parity row J2): its Slurm job's
memory, or outside Slurm the machine's (a container's own limit when lower), divided among the
task processes that share the job (the slots its own process is one of), over a task's memory,
up to 5% over as in `master_task_fits`; at least one task. A task that is larger than this
process's share of the job runs in a job of its own instead (MATLAB's check compares it with the
whole job, whoever shares it). A task's memory is `mem_allocate`, or in a Slurm job without it
that of the task's CPUs; with `gnu_parallel` alone the job's memory over `para_job_num`.
MATLAB's P - 1 slots stay where the memory of the job or, outside Slurm, of a task (no
`mem_allocate`) is not known: nothing then keeps the master from running more than its memory
holds. GPU batches are not limited by memory.

## Jobs that wait for jobs (coordinatorCompute)

A large volume's job (stitching, large-file deskew/rotation, in-place decon, large-file crop
and MIP) submits block jobs and waits for them: a coordinating job. The port's coordinating
jobs compute CPU blocks themselves while they wait, whatever `masterCompute` says:
`masterCompute` only says whether the caller's own process computes tasks.

In MATLAB `masterCompute` is one switch for both. With it off, each coordinating job holds a
CPU and computes nothing; when as many volumes are submitted as the user can get CPUs, they
hold every CPU while their block jobs stay pending, and the run does not move until a job's
time limit ends it. The port's jobs go on without their block jobs, if their blocks fit their
memory (parity row J1). The results are the same either way.

A coordinating job computes only tasks that fit its memory (`master_task_fits`). If they don't,
it only waits, as MATLAB's does, and the run can still stall. That happens to

- blocks tried again with more memory: the functions run a block that failed again with twice
  the memory, which can be more than the coordinating job has, or than its share where
  several coordinating jobs run in one whole-node job;
- volumes larger than the dataset's first one: every volume's job is sized from the first
  volume (stitching: from the first tile);
- steps that ask for more memory than a block: the distance map of a stitched tile asks for 40
  bytes a voxel (as in MATLAB), which a large tile's coordinating job may not have;
- jobs whose memory can't be read (no cgroup limit, and no answer from `scontrol`);
- GPU blocks (below).

Such a block goes to a job of its own and the run goes on as soon as that job gets its CPUs.
If a run may meet these, submit fewer volumes at a time than there are CPUs, so that it does.

A stitching job that is killed keeps the blocks it finished for its next try, but only until its
blending has ended: the blocks' flags are removed before the MIP is made, so one killed during
the MIP may stitch every block again.

A task that asks for more than `maxCPUNum` x `memPerCPU` counts as that much, all its own job
could get (MATLAB's rule), so give `maxCPUNum` enough memory for the largest task.

So with `masterCompute` off such a job now asks for a block job's CPUs and memory, as with
`masterCompute` on, where MATLAB's asks for one CPU and what it holds itself. (In both cases
the port counts a stitching batch in whole blocks, as it is stitched, and a chromatic
correction's batch at least as large as crop's jobs do, which can ask for somewhat more
memory than MATLAB.) `"coordinatorCompute": false` in the config file brings back the jobs
that only wait: one CPU each, also with `masterCompute` on. Use it only when the block jobs
are sure to get CPUs of their own.

- The switch counts in the jobs the framework submitted (`tasks.in_job_process()`), whichever
  job submitted them, and in every call they make; a caller in a Slurm job of the user's own
  follows `masterCompute`.
- GPU tasks keep MATLAB's rule: `master_compute`, or `masterCompute` of the call's config file,
  decides, and `coordinatorCompute` is not read (but by the in-place decon, below). The in-place
  decon's coordinating jobs leave GPU blocks to their jobs, unless the GPU config file sets
  `masterCompute` to true. So do those of the
  large-file deskew/rotation with `gpu_job`, which follow that setting only where they have a usable
  GPU themselves (on a CPU node they would compute the blocks without one). If they and the
  GPU jobs draw on the same CPUs, submit fewer volumes at a time than there are CPUs.

### The in-place decon's direct GPU jobs

A volume of the in-place GPU decon that is one GPU task (at most 20 batches) has no waiting job:
`decon_dataset` submits the GPU job itself, as a single job with the GPU config file, and the job
computes the volume in its own process (parity row J6). MATLAB submits a job with one CPU that
submits the GPU job. The batches, their order and the published files are the same.

- **Options:** those of the GPU job of before: 4 CPUs, or what `minCPUNum` or a batch's memory
  (`edge_fill`) asks for; more only if the merge of the MIPs needs the memory. No `nice`.
- **Task runners:** from the second volume on the jobs are a pool of single jobs, so a job goes on
  with the volumes of pending jobs in the same process. The first volume, and one submitted again,
  have a process of their own. A job with other CPUs than it asked for (`SLURM_CPUS_PER_TASK`: one
  moved to another place of `SlurmAlternatives`, or a `--cpus-per-task` in `SlurmParam`) takes no
  other job's volume.
- **A failure or a kill:** a block that raises is tried once more in the job; then the job fails. A
  volume whose job failed or was killed gets a new job with the same options, up to
  `max_trial_num` x 2 x `maxTrialNum` of the GPU config file jobs (18 by default, as many as the
  waiting jobs submitted). Nothing is published before the volume and its MIPs are done. If Slurm
  took a job although its `sbatch` failed, the volume's next job waits for that one, with its GPU.
- **Refused jobs** are single jobs' (above): the other places of the GPU file's
  `SlurmAlternatives`, then the volume is given up, or the call ends if Slurm took none of its jobs.
- **`PythonLaunchStr`**: the GPU config file's, or without one the CPU config file's.
- **`maxJobNum`** of the GPU config file limits the volumes that are not done and have a direct job
  pending or running. A volume counts until its result is there, not until its job has left the
  queue: the next one's job is submitted at once, so for a moment there can be a job more for each
  volume just done. (A waiting job is not limited by it, as in MATLAB.)
- **Waiting jobs as before** with `"coordinatorCompute": false` in the GPU config file (default
  `true`), and for volumes of more than 20 batches, with `wholeNodeJob` or `parse_parfor`, and
  without a GPU config file.

## Jobs on more than one place (SlurmAlternatives)

A cluster config may list other places for its jobs after its main settings, in order of
preference (`jobs.alternatives`, the port of MATLAB's slurm_alternatives; the module docstring
has the rules):

```json
{
  "SlurmParam": "-p cpu --qos normal -n1 --mem-per-cpu=21418M",
  "memPerCPU": 20.9,
  "SlurmAlternatives": [
    {"SlurmParam": "-p gpu --qos normal -n1 --mem-per-cpu=7800M", "memPerCPU": 7.6,
     "maxCPUNum": 32, "cpuJobs": true}
  ]
}
```

- An entry has any of SlurmParam, SlurmConstraint, memPerCPU, maxCPUNum, minCPUNum,
  gpuHeadroom and cpuJobs (any case); keys it leaves out are the main settings', except
  memPerCPU (its `--mem-per-cpu`, else the smallest memory per CPU of its nodes) and cpuJobs
  (false). Without the key, or with `[]` or `{}`, nothing changes: no Slurm command is added.
  Jobs of whole nodes use the main place only.
- A job goes to the first place where Slurm can start it now: the nodes and the user's pending
  jobs (read at most every 20 s; jobs placed since are taken from that view), then `sbatch
  --test-only`. It is shaped for that place: at a place with as much memory per CPU as the job's
  shape, the CPUs a config of only that place gives it; at one with less, its CPUs and memory.
  With no room anywhere it waits at the first place that isn't of GPU nodes only.
- A pending job that waited 2 minutes in its place moves to a place that can start it now, by
  one `scontrol update` (partition, QOS, account, CPUs, memory, GRES, features, node lists, job
  name). Only the call's own jobs are looked at, each at most once a minute.
- `nice` is the call's: its jobs get it at every place (in place of a place's own `--nice`), it
  doesn't keep jobs from moving between places, and a moved job keeps it.
- GPU nodes are for jobs that need a GPU: a CPU-only job goes to an alternative of GPU nodes
  only if its entry says `"cpuJobs": true`, leaves each idle GPU its share (gpuHeadroom: [CPUs,
  GB] per idle GPU, by default the node's share; 0 for none), never goes to a partition where
  GPU jobs of the user are pending (held ones too), and doesn't wait in the queue of GPU nodes.
- If Slurm doesn't answer the view's queries, jobs go to the main place and none moves until
  the next view.

## Task runners

On by default in cluster mode on Linux (`task_runner=False` turns them off); bash tasks and jobs
with in-job slots have none (`jobs.runner`, `jobs.claims`, `jobs.isolation`). call.json names
`petakit5d.jobs.runner:run` as the runner of the job entry point. A job's process runs its own
batch's tasks in order, then unclaimed tasks of the call's other batches, from the last task
backwards, while it has twice its longest task and a minute left (SLURM_JOB_END_TIME): only of
batches whose jobs get the same CPUs and GPU (call.json's keys), never of the batch the master
runs itself, of a batch the master submitted again, or a task whose output existed or whose
input was missing when the call started. A claimed task whose output (or the final output)
exists is skipped.

- Claims are symbolic links in `<call folder>/claims/`: `t<task>` (1-based) points to its
  owner `<job>_<array task>:<node>:<pid>:<slot>`; `f<task>` marks a task that failed there,
  `r<batch>` a batch the master submitted again, `s<job>_<array task>` a job that took tasks
  of other batches. A claim is live while its owner's job is running or pending (one
  `squeue -j` of the owners' jobs per round of the master), or, outside a job, while the
  owner's process runs on this node; when squeue doesn't answer, nothing is released.
- Between tasks the process state is given back (`jobs.isolation.ProcessState`: folder,
  environment, sys.path, warning filters, CPU affinity, floating-point environment, umask,
  locale, signal handlers, stdio, ...; a task runs in a copy of the context, so NumPy's print
  options and error state stay with it). The job goes on in a new process (`os.execv`, same
  pid) after a failed task (marked failed; the job takes no more tasks of other batches),
  when the process holds more than 0.5 GB above its memory after its first task
  (PETAKIT5D_RUNNER_MEM_GB), has 64 more open files or 256 more threads, or has run tasks for
  10 minutes (PETAKIT5D_RUNNER_MINUTES).
- The master (`jobs.runner.cluster_runners`, the cluster loop's runner object) leaves a batch
  while live runners hold its tasks (a first submission: all of them), removes the claims of
  owners that ended before it submits a batch again (and marks it resubmitted: its job runs
  it as without runners), claims the tasks of its own batch before it runs them, keeps the
  call's jobs in the queue to maxJobNum while jobs run other batches' tasks, and cancels the
  pending jobs of batches whose tasks are done or taken (`scancel --state=PENDING`).
- The isolation harness (`python -m petakit5d.jobs.isolation run <spec> <work> <results>`)
  runs task records in fresh processes and in one process in random orders and compares the
  outputs (`jobs.isolation.run_harness`).

## After a zarr decode error

In cpp-zarr 1.7.0 to 1.9.0, a blosc chunk with a damaged header, or one in blosc2's own
format, could make arrays read later in the same process wrong without an error, in any thread.
With cpp-zarr below 1.10.0 the package therefore does this when a cpp-zarr read into host memory
raises a decompression error, or says that a chunk can't be opened or read, which can hide one: a read
tells only its last error (parity row J8; errors of a missing array, of writes and of the GPU don't
count):

- It calls `cppzarr.release_buffers()`, which ends the fault, as soon as none of its zarr reads runs.
  No new read starts before that; it waits for the running ones. Only then: without such an error no
  read waits.
- A read that ran in another thread at that moment is done again, alone.
- A read that ended while the failing one still ran can't be called back. The warning
  `petakit5d:io:zarrDecodeState` says so: read it again.
- Writes, also into parts of chunks, and reads into GPU memory use other decoders: they don't wait and
  stay right.
- A child made by `fork()` while a read ran in another thread calls `release_buffers()` before its
  first read.
- A job or a pool's worker runs its next task in a new process, also if the task caught the error. The
  task itself ends as it would. A job goes on in its place (`os.execv`), with or without task runners;
  if that can't be started, it ends as failed and its other tasks are submitted again. A local
  pool's worker ends and is replaced. In-job slots have a process per task anyway.

Calls of `cppzarr` that a script makes itself aren't seen: after a decompression error there, start a
new process, or call `cppzarr.release_buffers()` when nothing else is reading, and read again what
followed.

**What it can't notice:** a chunk that does this without an error: a damaged one that reads as wrong
values (small chunks can, e.g. 32x32x32 uint16), or a sound one in blosc2's own format that reads
right (chunks of zeros did it to arrays with chunks of 1 MB or more). The next arrays read in that
process can then be wrong. If you suspect damaged files, or read files
that blosc2-based software wrote, read them in a process of their own.

## Task records

```python
Task("package.module:function", args=[...], kwargs={...}, path=[...])
Task.of(function, *args, **kwargs)  # import path from the function; partials too
```

A task record is JSON:

```json
{"func": "package.module:qualified.name", "args": [...], "kwargs": {...}, "path": ["/import/root"]}
{"bash": "command"}
```

- `func` names a callable that the job can import: module, a colon, the qualified name.
  `Task.of` fills `path` with the import root of a module outside `petakit5d`, which a job
  adds to `sys.path` only if the module can't be imported without it. A function of the
  script run as `__main__` is imported by the script's name (guard its top-level code with
  `if __name__ == "__main__":`, as for multiprocessing). Lambdas and nested functions can't
  be tasks.
- Arguments are JSON data: `None`, bool, int, float, str, lists, dicts with str keys.
  Tuples become lists, `os.PathLike` strings, NumPy values Python numbers (`tolist()`).
  Every record goes through a JSON round trip, so a task gets the same values in local mode
  and in a job; floats keep every bit, and inf and NaN are kept.
- Values that MATLAB passed as text keep MATLAB's rounding: the area wrapper rounds them
  (`%.10f`, `mat2str`) before it makes the task, with the helpers of `petakit5d.core`.

## Call folders and the job entry point

The cluster backend writes the call into a folder (`tasks.write_call`;
`tasks.new_call_folder(parent, uuid)` makes `<parent>/pk5d_call_<yyyyMMdd_HHmmss_SSS>_<uuid6>`):

```
<folder>/call.json     {"format": "petakit5d.jobs.call", "version": 1, "n_tasks", "language",
                        "task_batch_num", "final_out_fullpath", "bash_launch_str", "uuid",
                        "created", "python", "settings", "offsets": [byte offset of each line]}
<folder>/tasks.ndjson  one line per task: {"index": i (1-based), "input", "output", "task": record}
```

`call.json` is written last, by rename. A job runs

```
<PythonLaunchStr> -m petakit5d.jobs.exec <call folder> <batch>
```

with `batch` 1-based (the real batch number; Slurm's array index is `batch mod 5000`). The
entry point runs the batch's tasks in order and stops at the first exception (traceback on
stderr, exit status 1), as a MATLAB job stops at an error; a bash batch is one shell command,
`<BashLaunchStr>; cmd1;cmd2`, with the shell's exit status. Its last line is
`Elapsed time is <s> seconds.` Exit status 2: wrong arguments or no call folder. If
`call.json` has `"runner": "package.module:function"`, the batch goes to
`runner(call_folder, batch)` instead (the task runners plug in there). The entry point
imports only the standard library and the task's own module before the task.

Before any task, the entry point sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`,
`MKL_NUM_THREADS` and `NUMEXPR_NUM_THREADS` to the CPUs the process may use (affinity and
cgroup quota), each only if it isn't set already: importing NumPy with 24 CPUs otherwise
spends 1.4 to 2.0 CPU-s on OpenBLAS's thread pool, which task processes packed on a node take
from each other. A slot manager that gives a process fewer CPUs than it may use sets them
itself.

**Huge pages (Linux).** NumPy asks the kernel for 2 MB pages for its large arrays (`madvise`). On a
machine with no free 2 MB blocks left, the first use of such an array waits while the kernel
compacts memory. On some busy machines that took seconds to minutes per GB, and a task 2 to 100
times as long; where only file cache filled the memory it cost little. Free blocks go fast: one
stitching of 43 GB of tiles used up 40 GB of them in half a minute, with its own arrays and the
file cache. So the port's own processes (jobs, slot tasks, pool workers, `pk5d` and `pk5d-master`)
don't look at the free blocks: they set `NUMPY_MADVISE_HUGEPAGE=0`, which turns NumPy's request off.
What that costs depends on `/sys/kernel/mm/transparent_hugepage/enabled`:

- `always`: nothing where blocks are free, since huge pages come without the request too.
- `madvise` (Ubuntu's default): NumPy's arrays get no huge pages. With this setting imitated on
  cluster nodes, deskew/rotation and stitching of whole files took up to about 1.2 times as long,
  deconvolution and a conversion about the same. An administrator who sets `always` gets both: huge
  pages where they are free, and no stall.

`NUMPY_MADVISE_HUGEPAGE` set by you, in your shell or in `PythonLaunchStr`, always wins: `1` keeps
NumPy's request.

## For the backends

- `tasks.Call(inputs, outputs, records, settings)`: what every backend gets; `settings` are the
  effective parameters by Python name (config applied, derived values set, `uuid` set).
  `call.batch(b)` gives the 0-based task indices of batch `b`, `call.batch_num` the batches.
- `framework.run_local(call)`: the local loop (also the fallback when there is no cluster).
- `framework.run_batch_in_process(call, indices, names)`: runs tasks in this process as the
  master does (retry once, then raise); returns the seconds.
- `framework.input_exist(call, out_exist)`: MATLAB's input check for the tasks without output.
- `files.batch_file_exist(paths)`, `files.wait_for_files(groups, wait_time)`.
- Cluster mode calls `petakit5d.jobs.cluster.run_cluster(call) -> list[bool]`; the local pool
  `petakit5d.jobs.local.run_pool(call, worker_num=...)` and, for `cluster_type='parfor'`,
  `local.run_parfor(call) -> list[bool]`.

## Task metrics

With `task_metrics=True` every task run leaves a record of what it used, in MATLAB's folders
and format, which MATLAB's read_task_metrics reads (`jobs.metrics`; the full record format is
in its docstring). Off by default, and then the metrics module isn't imported. A metrics error
never fails a task: it is one warning per process, and the task has no record.

- The run folder is `<jobLogDir>/task_metrics/<yyyyMMdd_HHmmss>_<function>_<id8>/` when
  jobLogDir is an existing absolute folder, else `<first input folder>/job_logs/task_metrics/...`.
  run_tasks makes it before any backend (`metrics.run_start(call, "python",
  poolWorkerNum=...)`, which sets `call.settings["task_metrics"]` to the folder, so call.json
  carries it into the jobs) and writes the run_end record after the backend returns
  (`metrics.run_end(call, done)`).
- Records: `task_<node>_<pid>_<process start ticks>.ndjson`, one JSON line per task (per batch
  for batches run in this process), one file per process; `run.ndjson` (the master's run_start,
  run_end and submit lines).
- Modes: `local` and `master` (`run_batch_in_process`), `pool` (pool workers), `slurm_python`
  (the job entry point: one record per Python task, one per bash batch with the shell's
  status). The hooks are `metrics.task_start(call, indices, mode) -> record` and
  `metrics.task_stop(record, outcome)`, outcome None, the exception or an exit status.
- Reading: `metrics.read_task_metrics(path, slurm_accounting=False) -> (tasks, runs)`, lists of
  dicts with MATLAB's columns. A cluster's job numbers can start over: of the records that sacct has
  for a number, a task gets the newest one submitted before it started (asked for with `-S`, a day
  before the first task).

## Publishing results and duplicate writers

A task is done when its output exists, so a task makes its secondary outputs first (MIPs,
flags, info files) and publishes its main result last, by one rename from a temporary name
(`<final>_<uuid>`). `petakit5d.jobs.publish` does that as MATLAB's publish_result and
keep_other_result do: `publish_result` moves the temporary result into place without ever
replacing or deleting a published one (`rename_no_replace`: a hard link for files, a rename
for folders, so that of two writers the first wins and the second keeps the other result),
`keep_other_result` removes a writer's own temporary result when another was published.
`petakit5d.jobs.writers` keeps records of who writes a result
(`zarr_flag/<name>_<uuid>/writer.txt`): `recorded_writer` (a context manager: registered,
released in `finally`), `wait` (a second writer waits while the first is alive, from squeue
and the process), `wait_same` (two jobs of one task, as after an sbatch that failed though Slurm
took the job: one step looks for the other's record and makes this one's, so that one of them
works and the other waits; at most 3 minutes for a job that Slurm is ending or has suspended, or
doesn't answer about), `one_job` (the same around a task without such a record: the stitching of
a volume; the caller, where it takes over a volume, waits for such a job too), and `orphaned` (block
jobs of a writer that is gone skip their work).
The job entry point turns SIGTERM into an exception, so that the record of a cancelled job is
released at once. The module docstrings hold the rules.

A large result is made in blocks, and a call that is started again with the same `uuid` (a
coordinating job that Slurm runs again) goes on with the blocks that have no flag. The flags hold
batch numbers only, so `petakit5d.jobs.resume` names the temporary result and the flag folder
after the settings too (parity row J7): `<uuid>_<8 hex>`, a digest of the function's parameters,
the input's path, size and class and the time it was written (of a zarr or N5 array: its metadata
file), the contents of the PSF and masks, and the package's version.
- **Left out:** what only says how the work runs (CPUs, jobs, logs, configuration files; where the
  GPU gives the CPU's voxels, that choice). A new parameter counts unless it is named there.
- **An input that was touched or copied again** (without its times) counts as another one, though its
  voxels may be the same: the result is started anew.
- **Not noticed:** chunks of a zarr or N5 input that were rewritten in place, as its metadata file
  keeps its time. Remove the result's temporary folder and flags after such a change.
- **Other settings, or a run begun by 1.0.0rc3 or earlier** (which named the folders after the
  `uuid` alone): the result is started anew, with one printed line. The earlier work is not used
  and not removed, since its jobs may still run: delete its `<name>_<uuid>...` folders yourself.
- **Two processes of the same call** share the work: the temporary result is made under a private
  name and renamed, so only one makes it and neither empties the other's.
  A temporary result that is given up is renamed away before it is removed
  (`publish.remove_at_once`), so the other process finds it whole or gone, never in part.
- **MIPs** beside a result that isn't there yet (of a call that stopped before it published, or of
  a result that was removed) are made again if they are older than the temporary result.
- `settings.json` in the flag folder holds what the digest was made of.

A zarr result that is written in one piece keeps no flags. Each process writes its own array,
`<temporary name>_<8 hex>`, so that two processes of one call can't damage each other's, and a
published result is always whole:
- **Without overwriting,** the first one published is kept.
- **With it** (the Bio-Formats converter, cropping), and for the eroded masks of the deconvolution,
  the old result is renamed away, the new one renamed into place, and then the old one is removed
  (`publish.replace_result`). A result that equals the new one (another process of the call made it)
  is kept: other tasks may be reading it, and for a reader on another node, whose view of the folder
  is some seconds old, an array that is being replaced can have missing chunks, which read as zeros.
- **A write that fails,** or that the end of its job stops (`scancel`, the time limit: SIGTERM),
  removes its own array.
- **What a killed process leaves** (out of memory, a lost node: `<name>_<uuid>.zarr_<8 hex>`; the old
  result too, `<name>.zarr_<8 hex>`, if it was just being replaced) isn't used or removed, as the
  process may still run elsewhere, and isn't taken for data. Each can be as large as the result, one
  for each killed try, also when a later try made the result: delete them once no job of the call is
  left.

## File checks

`files.batch_file_exist(paths, out_fullpath=None, use_parpool=False, use_java=True)` gives
MATLAB's `exist(path, 'file') > 0` for each path (files and folders, symbolic links followed,
trailing separators ignored, `~` expanded). On Linux each parent folder is opened (more than
100 paths in it: listed) before its paths are checked by name, so that files other nodes
made are seen at once on NFS; elsewhere the paths are checked one by one. A relative path is
relative to the current folder (MATLAB also finds names on its path). With a list of lists
the first path of each is checked. `out_fullpath` saves the result as a .mat file; MATLAB's
known issue is kept: a call of more than one path with an existing result file fails. With one
path the check is made and an existing result file is left as it is.

`files.wait_for_files(groups, wait_time) -> bool` waits up to `wait_time` seconds until all
files of one group exist, looking after each second (less often when a look takes more than
a tenth of a second); a name with `*` is a pattern, matched as MATLAB's dir matches it
(`*` only; `?` is a plain character there).
