# Running on a Slurm cluster

Every dataset-level function (deskew/rotation, decon, stitching, the tools, the pipeline) runs
its per-file or per-block tasks through the job framework (`petakit5d.jobs.run_tasks`, the port
of MATLAB's `generic_computing_frameworks_wrapper`), and takes its parameters:

| Python | MATLAB | Default | Meaning |
|---|---|---|---|
| `parse_cluster` | `parseCluster` | `True` | submit Slurm jobs; without Slurm (no `sinfo`) the tasks run in this process |
| `config_file` | `configFile` | `""` | a cluster configuration file (below) |
| `master_compute` | `masterCompute` | `True` | the calling process runs tasks too (the jobs of large volumes compute blocks either way: `coordinatorCompute`, below) |
| `cpus_per_task`, `mem_allocate` | `cpusPerTask`, `memAllocate` | per function | what a task needs |
| `job_log_dir` | `jobLogDir` | `"../job_logs"` | the job logs, and the call folders of the jobs |
| `gpu_job` | `GPUJob` | `False` | GPU jobs (decon, and the blocks of the large-file deskew and rotation, with `gpu_job=True`); `decon_dataset`'s default, `None`, is `False` for jobs and decides by itself without them ([index.md](index.md)) |

`parse_cluster=False` runs the tasks in this process (local mode), as in MATLAB;
`local_worker_num` > 1 runs them on a pool of local processes first. The full list of the
framework's parameters, with MATLAB's names and defaults, and its exact behaviour are in
[jobs.md](../jobs.md).

One step differs from MATLAB's local mode by default: the tiff-to-zarr conversion
(`io.convert.tiff_to_zarr_dataset`) and the stitching's tile preparation, which converts its
tiles through it, can run without the cluster on a local pool of worker processes, each with its
share of the CPUs that the process may use (its CPU affinity and cgroup quota, i.e. a Slurm job's
allocation): for files on network storage one per 4 of those CPUs from 24 on and one per 8
below, and one per 8 for files on local or unknown storage. MATLAB converts the files one after
another. Whether the pool runs
depends on where the files are, since that decides whether it pays:

- **Network storage** (on Linux, the input files' mount in `/proc/self/mountinfo` is NFS, SMB,
  Lustre, GPFS, BeeGFS, Ceph, GlusterFS or another type in `io.convert.NETWORK_FSTYPES`): the pool
  runs from 32 MiB of data on (`NETWORK_POOL_MIN_BYTES`, the files' bytes uncompressed). One
  file's conversion there waits on the storage at any thread count, so files converted side by
  side finish sooner (measured with one worker per 8 CPUs on NFS from 50 MB to 7.5 GiB on 16 to
  48 CPUs: 0.4 to 0.9 of the time); below 32 MiB, two to four small files took 0.06 to 0.12 s
  longer on the pool. One worker per 4 CPUs (`NETWORK_WORKER_CPUS`) from 24 CPUs on
  (`NETWORK_WORKER_MIN_CPUS`): on 48 CPUs with 12 tiles per channel on two network storages,
  12 workers of 4 threads converted in 0.85-0.86 and 0.93-0.95 of the time of 6 workers of 8,
  while 3, 4 and 8 workers were as fast or slower; on 24 CPUs, 6 workers of 4 converted in
  0.81-0.83 and 0.98-0.99 of the time of 3 of 8. Fewer CPUs and other tile counts were not
  measured, so below 24 CPUs the pool keeps one worker per 8.
- **Local or unknown storage** (a local disk, tmpfs, or a system without a mount table, such as
  macOS and Windows): the pool runs only for 4 GiB of data or more (`LOCAL_POOL_MIN_BYTES`, the
  files' bytes uncompressed) on 40 CPUs or more (`LOCAL_POOL_MIN_CPUS`); otherwise one file after
  another in this process, as before. On fast local storage one process uses up to about 24
  threads well, and the pool's start (about 0.1 to 0.25 s) costs more than it gains on fewer
  CPUs or less data.

The pool takes at most one worker per file and as many as half of the memory holds (each worker
needs the conversion's memory per file plus 2 GB; the memory is MATLAB's getSystemMemory, or the
process's cgroup memory limit when that is lower, as in a container). `local_worker_num`
(`localWorkerNum` of the conversion, the stitching frame and the stitching wrapper) sets the
number when the user gives it, whatever the storage, size or CPUs; on a node whose memory is
short, give 1 to convert the files one after another in this process, as MATLAB does. The
stitching wrapper without `localWorkerNum` picks its own number for large datasets (up to 8
workers, one per 3 CPUs, for 32 or more tiles per volume to register or 32 G voxels in all, as
MATLAB's wrapper does for the stitching's tasks); that number is for the stitching's tasks only,
and the tiles take the default above. The results are the same either way. One thing changes
for two local callers on the same files (a way to share work without Slurm): the pool writes no
`.tmp` markers, so both now convert every file (the first result is kept, so the outputs stay
right; only the work doubles).

The file tools and the frame-parallel detection have the same option, `local_worker_num`
(`localWorkerNum`), with defaults of their own. All give the same results as one file after another,
the pool holds as many workers as half of the memory (as above), and jobs are as before:

| function | the pool runs by itself | workers |
|---|---|---|
| `mip_dataset` | for files on network storage, from 64 files or 3 GiB of data on; files above 128 MiB on 24 CPUs or more only; on local storage from 200 files of up to 4 MiB on (`io.convert.tool_workers`) | one per CPU, one per 4 CPUs from 24 CPUs on, at most 8 |
| `crop_dataset`, `resample_dataset` | the same, but for files up to 128 MiB only, and up to 32 MiB with 9 to 15 or 17 to 23 CPUs (the pool would leave some of them over) | the same |
| `unmix_channels_dataset`, `zarr_to_tiff_dataset` | as for the crop, for files above 16 MiB on 24 CPUs or more only | the same |
| `generate_mip_masks` | on any storage, from 32 MIPs or 8 million pixels on | one per CPU up to 8, then one per 2 CPUs |
| `run_detection_frame_parallel`, and `run_detection_tracking` with `'lock_distributed'` | on any storage, for movies of at least 8 frames and 100 million voxels (all frames and channels), on 8 CPUs or more | the same |

Sizes are the files' bytes uncompressed. On local storage one process keeps the CPUs busy with
files that are not small, so a pool there takes longer (up to 1.7 times on 8 and 24 CPUs), and so do
large files on network storage. Many small files gain most: 800 files of 4 MB on network storage
took 0.14 to 0.5 of the time. The calls with `large_file` do their blocks in this process. The
workers are Python processes of their own, started without `multiprocessing`: a script needs no
`if __name__ == "__main__"`, and a notebook works as a script does, on Linux, macOS and Windows.

A pool that starts by itself takes at most as many workers as half of the memory that is free then
holds, for the largest file of the call. None starts by itself in a worker of a pool, in a program
that has Python built in (its workers would be that program), for a detection with `num_threads`
(which limits the call's CPUs) and for a zarr to tiff conversion with a function that is defined in
the calling script (a worker can't import it). As with the conversion above, a pool writes no
`.tmp` markers: two local callers on the same files share the work only with `local_worker_num=1`;
with a pool each does every file. If a file fails, the others are done before the call stops with
its error.

MIPs of a zarr file are read in slabs along z, at least 64 chunks at a time. If a slab of a file
takes more than half of the memory that is free then, a call without jobs does this file in batches,
as with `large_file=True`, and says so in one line. The MIPs are the same, and nothing else stays
beside them.

## The configuration file

The cluster configuration is the JSON file MATLAB PetaKit5D uses (a `.mat` file also works). Its
keys are the framework's parameters in MATLAB's names, matched without regard to case, and
override the caller's (but for a call's own `slurm_constraint` and `slurm_alternatives`, which go
before those of the environment's file, below). Two keys are new: **`PythonLaunchStr`**, what a job
runs to start Python, in place of MATLAB's `MatlabLaunchStr` and the compiled master, and the optional
**`coordinatorCompute`** (below).

```json
{
  "PythonLaunchStr": "source /opt/envs/petakit5d/bin/activate; python",
  "BashLaunchStr": "module load parallel",
  "SlurmParam": "-p compute --qos normal -n1 --mem-per-cpu=21418M",
  "jobLogDir": "/mnt/projects/job_logs",
  "maxCPUNum": 24,
  "minCPUNum": 1,
  "wholeNodeJob": true,
  "memPerCPU": 20.9,
  "GNUparallel": true,
  "jobTimeLimit": 12,
  "maxJobNum": 5000
}
```

- **`PythonLaunchStr`**: shell text before the interpreter (module loads, activating the
  environment, exports) followed by the interpreter. Each job runs
  `<PythonLaunchStr> -u -m petakit5d.jobs.exec <call folder> <batch>`. Empty or left out: the
  interpreter of the process that submits, which works when the environment is on storage every
  node sees.
- **`SlurmParam`**: partition, QOS, account, memory per CPU, as passed to `sbatch`. The port has
  no site default: it comes from the file.
- **`jobLogDir`**: a folder every node sees. The framework writes each call's task list there
  (`pk5d_call_*`, or in `tmpDir` when given) and removes it when the call is done.
- **`memPerCPU`, `maxCPUNum`, `minCPUNum`**: the memory per core in GB and the CPUs per job,
  which shape the jobs as in MATLAB.
- **`wholeNodeJob`, `GNUparallel`, `paraJobNum`**: several tasks per job, one process per task
  (the port's slot manager replaces GNU parallel; `BashLaunchStr` still runs first). A process
  that computes tasks itself runs at most as many at once as its memory holds, where that is
  known.
- **If Slurm refuses the jobs** for a reason that doesn't pass by itself (a wrong partition,
  account or QOS, more CPUs than a node has, a time limit over the partition's), the run ends after
  three tries over a minute, with `sbatch`'s message and the options; finished results are kept. If
  Slurm took such jobs of the run before, it is asked again every 10 minutes for up to 2 hours,
  since a restarted controller can refuse a good account for up to an hour. Where each file has a
  job of its own (deconvolution, stitching, the live pipeline), a file whose job is refused is
  given up with a warning and the others go on; wait for the running jobs before you start again.
  The files that need a given-up file's result are given up with it (the first time point's edge
  mask in the deconvolution), after two minutes in which that result could still show up. The live
  pipeline doesn't stitch a dataset again once its stitching is given up, also not for tiles that
  come later: run it again to stitch them.
  With `masterCompute` the block and task calls and the stitching compute the tasks themselves
  meanwhile, one at a time; the deconvolution with a job per file and the live pipeline don't.
  Limits that pass, such as the number of jobs you may submit, are waited for.
- **If a job may never start:** some clusters accept a job that no node can hold and leave it
  pending. After 10 minutes with such a reason (`squeue` shows e.g. `PartitionConfig`) there is one
  warning; the run waits for the job.
- **`jobTimeLimit`** (hours), **`SlurmConstraint`**, **`nice`**: as in MATLAB.
- **`maxJobNum`**: the most jobs of a call in the queue at once. The deconvolution with a job per
  file, the stitching and the live pipeline keep to it too (in MATLAB they don't): each counts the
  jobs that it submitted itself, those of its GPU config file apart. The jobs of a large volume's
  blocks are not among them: the volume's job counts those, up to `maxJobNum` of its own. So a
  small number never stops a run, but the queue can hold more jobs than `maxJobNum` in all.
- **`coordinatorCompute`** (optional, default `true`): the job of a large volume submits jobs for
  its blocks and waits for them, and computes blocks itself meanwhile, also when `masterCompute`
  is `false` (which then only keeps the calling process from computing). Such a job asks for a
  block job's CPUs and memory. In MATLAB, with `masterCompute` off, it only waits, with one CPU;
  many such jobs can take every CPU you may use, so that no block job starts and the run stalls.
  The port's jobs go on without their block jobs if the blocks fit their memory; a block tried
  again with doubled memory, a volume larger than the dataset's first, a large tile's distance
  map, or a job whose memory can't be read may not, and then the job only waits. GPU blocks are
  left to their jobs unless the GPU config file sets `masterCompute` to true (for the large-file
  deskew/rotation the job also needs a usable GPU); in the GPU file of a decon the key has a meaning
  of its own ("GPU jobs", below). `false` gives jobs that only wait, also with
  `masterCompute` on ([jobs.md](../jobs.md), "Jobs that wait for jobs").
- **`SlurmAlternatives`**: other partitions to place jobs on, in order of preference
  ([jobs.md](../jobs.md), "Jobs on more than one place").
- **Ignored keys:** `MatlabLaunchStr`, `MCRParam`, `MCCMasterStr`, `MCRCacheRoot` and `mccMode`
  are accepted and have no effect, so one file can serve MATLAB and Python. MATLAB, in turn,
  keeps `PythonLaunchStr` and `coordinatorCompute` as unused fields.

Pass the file to any dataset function:

```python
from petakit5d.decon import decon_dataset

decon_dataset(
    ["/mnt/projects/embryo_2024/DSR/"],
    psf_fullpaths=["/mnt/projects/psfs/488.tif"],
    xy_pixel_size=0.108,
    dz=0.3,
    decon_iter=2,
    parse_cluster=True,
    config_file="/mnt/projects/configs/cluster_cpu.json",
)
```

or from the command line, `pk5d decon_dataset ... --config-file /mnt/projects/configs/cluster_cpu.json`,
or as MATLAB's string arguments through `pk5d-master` (the GUI's form).

Or name the files once, for every call that gets none:

```
export PETAKIT5D_CONFIG_FILE=/mnt/projects/configs/cluster_cpu.json
export PETAKIT5D_GPU_CONFIG_FILE=/mnt/projects/configs/cluster_gpu.json
```

A file given in the call goes first (and `slurm_param`, in calls that take it; a call's own
`slurm_constraint` or `slurm_alternatives` goes before the values of the environment's file). A name
of a file that isn't there is an error.

Without a configuration file the jobs go to Slurm's default partition without a memory request; one
warning per process says so (not where `SBATCH_MEM_PER_CPU` or the like is set). A call that ends
without all of its results prints which are missing and where the job logs are, and gives the same
line as a warning; `pk5d` then ends with exit status 1.

A process outside Slurm's jobs that submits tasks with `masterCompute` on (the default) computes
tasks too, on all the CPUs it may use, and a single task without a job: one line says so. On a shared
login node pass `master_compute=False`.

## How the jobs run

As in MATLAB: tasks are grouped into batches, each batch is one array job (`sbatch --array`),
the caller watches the outputs and the queue, resubmits failed batches with more CPUs (up to
`maxTrialNum` tries), and runs batches itself when `masterCompute` is on. A task is done when
its output exists; outputs are published by one rename at the end, so a half-written result
never counts. The job logs keep MATLAB's layout (`job_<jobid>_<taskid>.out`), with
`Python command:` where MATLAB's said `Matlab command:`.

The differences from MATLAB's framework are all in speed: a task starts in about 0.1 s (the
compiled master took 3 to 4 s), a job's process runs several tasks, and on Linux idle jobs take
waiting tasks of other batches with the same resources (task runners; `task_runner=False` turns
them off). Details: [jobs.md](../jobs.md).

**A few large volumes:** the deskew and rotation of large files (`large_file=True`, on the CPU) runs on
jobs of 4 CPUs where all the volumes still to be made have few batches (at most 16 volumes of up to 4
batches of `batch_size` rows, or one of 64), and else on jobs of 1 CPU, since more volumes fill the CPUs
themselves. `cpus_per_task` or `task_size` in the call goes first (parity row DR2), and `cpusPerTask` in the
configuration file. A script that makes many calls at once, one for each volume, should pass
`cpus_per_task=1`: each call sees only its own volume.

A process that shows nearly all its CPU time as system time may be stalled in the kernel's memory
compaction: see [platforms.md](../platforms.md), "Known problems". Jobs avoid it; Python that you
start yourself on a node doesn't.

## Copying a folder

`petakit5d.tools.parallel_rsync(source, dest, config_file=...)` copies with many rsync jobs, at most 32 at
once (`num_stream`; more streams on one file server rarely copy faster), then with one rsync of the whole
folder in the calling process. Without Slurm, with `parse_cluster=False`, or from or to a folder on another
machine (`host:/folder`) that one rsync does it all. A copy that rsync can't complete ends with an
`RsyncError` that quotes rsync; call it again to go on. If only times, owners or permissions couldn't be
set (the destination is somebody else's folder, say), or files went away meanwhile, that is a warning.

## GPU jobs

GPU work (decon with `gpu_job=True`, and the blocks of the large-file deskew and rotation with
`gpu_job=True`) runs as GPU jobs with a configuration file of its own, as
in MATLAB: its `SlurmParam` names the GPU partition and the GPUs (`--gres=gpu:1`), and `GPUNum`
the GPUs per job. A job without GPUs of its own uses none. Without a `gpu_config_file` (or
`PETAKIT5D_GPU_CONFIG_FILE`) the GPU jobs get `config_file`'s options if these ask for a GPU; a
warning says when the jobs ask Slurm for none. In jobs with several slots each task
gets its own GPU (`CUDA_VISIBLE_DEVICES`). CPU jobs may also use GPU nodes through
`SlurmAlternatives` entries with `"cpuJobs": true`, which leave each idle GPU its share of the
node.

**SIM reconstructions** (`sim_recon_dataset`, `sim_recon_automatic_processing`) are GPU jobs by default
(`use_gpu=True`): give them `gpu_config_file` too, or a `config_file` that asks for a GPU; the choice is the
decon's. Without a GPU request there is a warning, the jobs go out with `config_file`'s options, and a job
that gets no GPU reconstructs on the CPU, with a warning in its log. Their deskew and rotation
(`deskew_phases_dataset`, `rotate_3d_dataset`) are CPU jobs and take `config_file`.

```python
from petakit5d.sim import sim_recon_dataset

sim_recon_dataset(
    ["/mnt/projects/lattice_sim/DS/"],
    ["/mnt/projects/psfs/sim_488.tif"],
    channel_patterns=["CamA"],
    ds=True,
    gpu_config_file="/mnt/projects/configs/cluster_gpu.json",
)
```

In the in-place decon of large files (`large_method='inplace'`) the job of a volume that needs one
GPU job, that is of at most 20 batches, is that GPU job: it has the options of the GPU file, and
makes the volume's MIPs too. On Linux such a job goes on with the volumes whose jobs are still
pending, in the same process, so they don't wait in the queue or start the GPU again. (MATLAB has a
job for each volume that submits the GPU job and waits for it; the results are the same.)

- Every volume then has a job in the GPU queue from the start. `maxJobNum` in the GPU file limits
  how many volumes that are not done have a job pending or running. Set it above the number of GPUs
  you get, so that running jobs find pending ones to go on with.
- A volume that fails is tried in up to 18 jobs (`max_trial_num` x 2 x the GPU file's `maxTrialNum`),
  as many as the waiting jobs submitted.
- `"coordinatorCompute": false` in the GPU file gives each volume MATLAB's waiting job, submitted with
  `config_file`. Volumes of more than 20 batches, GPU files with `wholeNodeJob` and calls without a
  GPU file always have one.

On Linux a GPU job's decon reads its files into GPU memory and writes its results from it
([gpu_io.md](gpu_io.md)). cpp-tiff and cpp-zarr then keep GiB of GPU memory outside CuPy's pool
between the files of a call, and some pinned host memory (about 0.3 GiB for a cpp-zarr read of
a 0.92 GB tile), which counts in the job's memory; the in-place large-file decon's block tasks
peak higher on the GPU than without them. By default each job decides from its own timings
whether a result is written from GPU memory, and prints a `GPU I/O:` line at its first decision
and at each change. `export PETAKIT5D_GPU_IO=off` (or `read`, which keeps the reads) in the GPU
configuration file's `PythonLaunchStr` turns the writes from GPU memory off for its jobs (the CPU
writer's bytes in every zarr result), and `export PETAKIT5D_GPU_IO=on` writes results from GPU
memory wherever the write can run.

## Testing a cluster setup

The test suite has tests that submit real jobs (`cluster` marker). They run when
`PETAKIT5D_TEST_SLURM_CONFIG` names a configuration file and `PETAKIT5D_TEST_SLURM_SCRATCH` a
folder every node sees:

```
PETAKIT5D_TEST_SLURM_CONFIG=/mnt/projects/configs/cluster_cpu.json \
PETAKIT5D_TEST_SLURM_SCRATCH=/mnt/projects/scratch \
python -m pytest tests -m cluster
```
