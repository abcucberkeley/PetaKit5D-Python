# End-to-end benchmarks against MATLAB

How the port's workflows are timed against MATLAB PetaKit5D as a whole: the demos and a large
dataset, in local and cluster mode, on CPU and GPU nodes, with the time of every stage apart
(compute, process start-up and teardown, framework waiting, queue wait), peak memory and CPU
hours. The per-function harness is in `benchmarks.md`; this page adds the files in
`benchmarks/e2e/` and the method for whole workflows.

| File | What |
|---|---|
| `benchmarks/e2e/task_costs.json` | one framework task as a process, three implementations on one node (harness spec) |
| `benchmarks/e2e/task_probe.py` | the Python side of it: a tile's deskew/rotation or a tiny crop, marked; or a call folder for `python -m petakit5d.jobs.exec` |
| `benchmarks/e2e/e2e_cluster_workflow.m` | a workflow in MATLAB, local or cluster mode (MATLAB jobs, or compiled jobs with `mccMode`) |
| `benchmarks/e2e/e2e_cluster_workflow.py` | the same workflow in the port, with the same steps and parameters |

## One task as a process

`task_costs.json` runs each task the way a job runs it, interleaved on one node:

| Variant | Process |
|---|---|
| `ml_dsr`, `ml_tiny` | `matlab -batch` (the framework's flags), `setup([])`, the function string |
| `mcc_dsr`, `mcc_tiny` | the compiled master (`run_mccMaster.sh <Runtime> <function> <arguments>`), when `PK5D_MCC_MASTER` and `PK5D_MCR` name a build and a Runtime |
| `py_dsr`, `py_tiny` | `task_probe.py`: the task's imports, `mark("ready")`, the task |
| `pyexec_dsr`, `pyexec_tiny` | `python -u -m petakit5d.jobs.exec <call folder> 1`, the job entry point on a call folder of the same task |

`dsr` is the deskew/rotation of one demo tile (500 frames, tiff in and out), `tiny` a crop of a
32³ box (nothing but the process). The harness gives start-up (launch to the first line of the
work), the task and teardown (the last line to the end of the process) for the marked
variants, and the total for the others; a compiled or entry-point task's overhead is its total
minus the marked task's time on the same node. The gate is start-up plus teardown at most 1 s
per CPU task (`process_costs_gpu.json` has the GPU side: at most 3 s).

## Workflows in local and cluster mode

`e2e_cluster_workflow.{m,py} WORKFLOW DATA CONFIG ...`:

| Workflow | Steps |
|---|---|
| `generic` | demo_generic_computing_framework: crop and deskew/rotate each of the 16 tiles, one task each, `memAllocate` 20 |
| `dsr` | demo_geometric_transformation's dataset step: the combined deskew/rotation of the 16 tiles, zarr results |
| `dsr_large` | the large-file deskew/rotation of zarr volumes (two channels), with the parameters of a real pipeline |

An empty config runs the workflow in this process (local mode); a config file runs it as the
framework's jobs. The three implementations get the same config apart from the launcher:
MATLAB jobs use `MatlabLaunchStr`, compiled jobs `MCCMasterStr` and `MCRParam` (with
`GNUparallel` and `wholeNodeJob` false, so each task is one job as in the others), Python jobs
`PythonLaunchStr` (the interpreter with its environment). `taskMetrics: true` in the config
gives every task a record (`jobs.metrics`; MATLAB writes the same format), from which the stage
times come:

| Stage | From |
|---|---|
| compute | the tasks' `wallSec` |
| process start-up | `start - processStart` of each task (the interpreter or MATLAB started to the task's first line) |
| teardown | the job's end (the job log's `End time`, or Slurm's) minus the task's `end` |
| queue wait | Slurm's `Start - Submit` per job; for the workflow, the time with jobs pending and none running |
| framework waiting | the rest of the workflow's wall time: polling, the grace periods, the master's own steps |
| peak memory, CPU hours | the tasks' `rssPeakGB` and `cpuSec`, and Slurm's `MaxRSS`, `TotalCPU` and allocated CPUs x elapsed |

## Method

- **Interleave on one node.** Local-mode comparisons run all implementations in one job on one
  node, in the order A B B A (or A B C, C B A), each on a fresh copy of the data; a cluster-mode
  comparison runs its masters from one job and pins the worker jobs to one node type (named in
  the job name), with the implementations rotated between rounds. Queue wait depends on the
  cluster's load at that moment and is reported apart, never in a ratio.
- **Fresh copies.** Each run gets its own copy of the inputs (hard links are enough when the
  inputs are only read) and its own result folders, so no run skips work another did.
- **Same inputs, each side's layout.** Tiff inputs are shared; zarr inputs written by MATLAB are
  read by both, as existing data would be.
- **Steps of one side only.** A step that only one side has (a method the port left out, for
  example) is left out of that side's time, and the results name it.
- **Memory state.** Record `/proc/buddyinfo` (free 2 MB blocks per NUMA node) at the start of
  each run. A fresh process on a node whose free memory is fragmented can stall for seconds in
  the kernel's compaction when NumPy asks for huge pages (`madvise`, NumPy's default on Linux).
  Run Python with its defaults: the job entry point sets `NUMPY_MADVISE_HUGEPAGE=0` itself, a
  script of your own keeps NumPy's default unless you set the variable.
- **Shared storage.** A file read right after it was written can come from the server rather
  than the client's cache, at a third of the speed; when a demo reads a file it has just
  written, compare that step only with a side that did the same.

## Results of 2026-12-28

The numbers of the README's "Speed" section, in full, measured on 2026-12-27 and 28 for 1.0.0.
They replace those of 2026-11-18.

- **PetaKit5D-Python:** a wheel with the package code of `a974ea2`, Python 3.12, NumPy 2.5.5,
  cpp-tiff 1.9.1 and cpp-zarr 1.9.0, all settings at their defaults.
- **MATLAB:** R2024b with MATLAB PetaKit5D at `0114e4a`.
- **Compiled MATLAB:** the Linux package of MATLAB PetaKit5D's release v1.4.6, older than the MATLAB
  jobs' code. In cluster mode its master is v1.4.6's own code in MATLAB.
- **Nodes:** two Intel Xeon Gold 6146 (24 cores), CPU only, data on network storage.
- **Three places** for each comparison, with no node in two of them (for the demos, no node in two
  places of the same demo), all arms interleaved in one job and their order rotated. The first
  run of each arm doesn't count; the counted runs are warm (the input files were read before).
- **A/A:** the spread of identical arms (two copies of the same Python environment, or the two
  counted runs of a demo). A side is faster or slower only if it differs by more than the A/A spread
  in at least 2 of the 3 places (slower also needs more than 1.05 times); otherwise "no difference".

**One task as a process** (`task_costs.json`; 24 CPUs; 3 counted rounds a place; the medians of the
three places, seconds; the two copies of each Python arm in one cell each):

| process | whole task | start-up + teardown |
|---|---|---|
| MATLAB job (`matlab -batch`, `setup([])`, the task) | 7.66, 7.61, 7.71 | 6.64, 6.57, 6.66 |
| compiled job (`run_mccMaster.sh`) | 5.60, 5.63, 5.60 | 4.57, 4.59, 4.55 |
| PetaKit5D-Python, marked (`task_probe.py`) | 0.86, 0.86, 0.90; copy: 0.87, 0.88, 0.91 | 0.17, 0.16, 0.17; copy: 0.16, 0.17, 0.16 |
| PetaKit5D-Python job (`python -u -m petakit5d.jobs.exec`) | 0.89, 0.89, 0.94; copy: 0.89, 0.88, 0.90 | 0.19, 0.19, 0.21; copy: 0.18, 0.17, 0.15 |

The task itself took 1.04-1.05 s in MATLAB and 0.70-0.75 s in Python. The compiled job's and the
job entry point's start-up is their whole time minus the marked task's of the same language, so the
compiled job's holds any difference between v1.4.6's task and `0114e4a`'s. The deskewed and rotated
tile is the same bit for bit in Python and MATLAB `0114e4a`.

**Cluster mode** (`e2e_cluster_workflow.{m,py}`; a master job with 8 CPUs, at most 16 worker jobs
with 1 CPU on nodes of the same type, other jobs beside them possible; 3 counted rounds a place;
the median wall seconds of the three places, all counted rounds' range in brackets):

| workflow | PetaKit5D-Python | the same, second copy | MATLAB jobs | compiled jobs |
|---|---|---|---|---|
| `generic` | 15.3, 15.3, 14.8 [14.3-16.8] | 15.8, 15.8, 15.3 [14.8-17.8] | 34.2, 31.2, 28.2 [28.2-34.2] | 31.0, 31.0, 37.2 [31.0-52.2] |
| `dsr` | 13.0, 12.5, 14.5 [11.4-16.5] | 13.5, 12.0, 13.6 [12.0-14.6] | 28.7, 25.6, 28.7 [25.6-31.7] | 31.5, 31.5, 31.7 [31.5-46.8] |
| `dsr_large` | 31.5, 32.6, 34.1 [29.1-36.1] | 31.1, 32.2, 34.8 [29.9-34.8] | 84.0, 84.1, 86.4 [81.0-90.1] | no number |

- The walls include the queue wait, which was 0 to about 3 s a run.
- `dsr_large` ran on generated data (a demo tile per channel, mirrored to 10,700 x 1,481 x 763), so
  its times can't be compared with those of 2026-11-18, which were of real data.
- `dsr_large` has no number for the compiled jobs: v1.4.6's master ended each run before the maximum
  projections were written. `0114e4a` writes them.
- Start-up / teardown of a job, medians: PetaKit5D-Python 0.06-0.08 / 0.03-0.05 s, MATLAB
  8.7-8.8 / 1.6-2.1 s. v1.4.6's jobs don't record theirs.
- A task's own time, medians: `generic` 11.7-12.1 s in Python and 14.8-16.2 s in MATLAB, `dsr`
  9.3-10.9 s and 11.1-12.6 s, `dsr_large` 25.5-29.0 s and 56.6-57.3 s.

**The demos in local mode** (24 CPUs, 500 GB; each run its own process on a fresh copy of the data,
in the order M P (not counted), M P P M; seconds, the mean of the two counted runs in each of the three
places; "A/A" is the largest ratio of two identical runs):

| demo | MATLAB | PetaKit5D-Python | ratio | A/A | Python faster |
|---|---|---|---|---|---|
| generic_computing_framework | 13.6, 14.0, 12.8 | 12.8, 11.8, 10.9 | 0.95, 0.84, 0.85 | 1.42 | no (one place) |
| fast_tiff_zarr_readers_writers | 16.6, 17.5, 16.4 | 17.2, 19.3, 18.3 | 1.03, 1.10, 1.11 | 1.22 | no |
| geometric_transformation | 27.2, 27.8, 31.1 | 24.2, 26.2, 26.4 | 0.89, 0.94, 0.85 | 1.18 | yes |
| RL_deconvolution | 955.4, 988.1, 1,070.8 | 340.7, 338.9, 398.0 | 0.36, 0.34, 0.37 | 1.04 | yes |
| zarr_stitching | 87.0, 78.2, 70.6 | 57.8, 53.6, 51.8 | 0.66, 0.69, 0.73 | 1.20 | yes |
| large_scale_processing | 327.1, 336.4, 327.2 | 133.3, 139.6, 121.4 | 0.41, 0.41, 0.37 | 1.11 | yes |
| useful_tools | 330.6, 316.8, 314.7 | 205.4, 214.4, 197.4 | 0.62, 0.68, 0.63 | 1.09 | yes |
| phase_and_2photon_stitching | 46.1, 42.3, 42.1 | 32.2, 30.6, 30.8 | 0.70, 0.72, 0.73 | 1.12 | yes |
| widefield_and_confocal_deconvolution | 72.3, 77.1, 72.7 | 14.8, 16.1, 16.2 | 0.20, 0.21, 0.22 | 1.19 | yes |
| microscope_pipeline_single_dataset | 55.1, 58.7, 54.8 | 34.5, 39.9, 37.1 | 0.63, 0.68, 0.68 | 1.07 | yes |
| microscope_pipeline_single_dataset_nostitch | 16.5, 17.5, 18.1 | 11.8, 12.0, 13.1 | 0.72, 0.68, 0.72 | 1.15 | yes |
| the eight paper demos without fast_tiff_zarr_readers_writers | 1,859.2, 1,880.7, 1,942.1 | 821.2, 831.1, 852.8 | 0.44, 0.44, 0.44 | 1.02 | yes |

The times leave out the steps that only MATLAB has: the old separate deskew and rotation
(geometric_transformation), the Wiener-Butterworth back projector and its deconvolution
(RL_deconvolution), and the conventional tiff reader and writer (fast_tiff_zarr_readers_writers, whose
two conventional writers are not the same). Everything else is computed on both sides, the
stitching registration included. MATLAB's time includes `setup`, Python's its imports.
useful_tools runs both of the port's example scripts, so it can't be compared with the row of
2026-11-18.

**Voxels** (one place, 769 volumes that both sides wrote, tiff and zarr):

- 475 are equal bit for bit: everything but the deconvolutions, what is made from their results, and
  the estimated phase flat field.
- 132 uint16 volumes differ by 1 grey level in at most 0.18% of their voxels, and 62 float volumes
  (PSFs and spectra) by at most 3.5e-5 of their maximum. Those are the PSFs, and the deconvolutions without
  padding with what is made from their results.
- 100 differ by more, all in places where the port differs from MATLAB by a documented choice:

| result | largest difference (volume's maximum) | voxels that differ | relative L2 | choice |
|---|---|---|---|---|
| large_scale_processing: OMW, 2 iterations | 115 (65,535) | up to 3.3% | up to 4.9e-3 | padded FFT domain (parity row DC2) |
| the same, deskewed and rotated | 77 (65,418) | up to 2.6% | up to 5.1e-3 | the same |
| confocal: OMW, 3 iterations | 1,414 (13,183) | 2.0% | 2.0e-2 | the same |
| widefield: OMW, 20 iterations | 48,379 (65,535) | 49% | 1.8e-1 | the same |
| phase tiles corrected with the estimated flat field | 736 (65,535) | up to 98.6% | up to 6.5e-3 | BaSiCPy for BaSiC (parity row N8) |

The maximum projections of these volumes differ alike.

With MATLAB's FFT domain (`fft_padding='none'`) all volumes of these two demos are equal or within 1
grey level (in at most 0.15% of a volume's voxels), the PSFs within 3e-7, except the widefield's 20
iterations: 0.35% of its voxels differ by 1 and 4,586 by more, at most by 1,782, relative L2 1.7e-3.
That and its z projection are the known exception of parity row P3: the many iterations amplify the
rounding.

**The two demos with a padded deconvolution, on both FFT domains.** The padding makes the FFTs
faster, so their times above hold for the port's defaults. A run of 2026-12-29 timed both domains in the same
jobs (three nodes, in the order none (not counted), none, default, default, none; seconds, the mean of
the two counted runs in each place):

| demo | `none` (MATLAB's domain) | default (padded) | `none` / default | A/A | `none` / MATLAB | default / MATLAB |
|---|---|---|---|---|---|---|
| large_scale_processing | 119.1, 146.2, 130.6 | 112.1, 139.2, 123.7 | 1.06, 1.05, 1.06 | 1.05 | 0.36, 0.43, 0.40 | 0.34, 0.41, 0.38 |
| widefield_and_confocal_deconvolution | 23.6, 25.3, 25.6 | 14.3, 17.0, 17.7 | 1.65, 1.49, 1.45 | 1.16 | 0.33, 0.33, 0.35 | 0.20, 0.22, 0.24 |

MATLAB's times are those of the table above, from another run, so the last two columns are less
certain than `none` / default: large_scale_processing's default took 133 s in one place in the first
run and 112 s in this one. The eight demos' total above is that of the defaults.

**Single steps.** No demo was slower in any place by the rule above. Two of its steps were, in all three
places:

| step | MATLAB | PetaKit5D-Python | ratio |
|---|---|---|---|
| fast_tiff_zarr_readers_writers: read 10,000 frames with cpp-tiff | 1.86, 1.97, 1.86 | 4.36, 4.17, 4.42 | 2.35, 2.11, 2.37 |
| geometric_transformation: combined deskew and rotation of 2,000 frames, tiff in and out | 2.60, 2.56, 2.60 | 2.99, 2.98, 3.12 | 1.15, 1.16, 1.20 |

In MATLAB's demo the conventional method reads the same file just before the timed step; the Python
example, which has no conventional method, reads a file it has just written. A test of 2026-12-29
with the same steps on both sides (three nodes, 24 CPUs, 3 counted rounds, the medians of the three
places, seconds) shows that this is the whole difference: right after the write both sides were
slow, and read alike Python was not slower. The node's page cache, looked at in two of the four
rounds of each place, held none of the file before the first read and all of it before the second:

| step | MATLAB | PetaKit5D-Python | ratio |
|---|---|---|---|
| read 10,000 frames, first read after the write | 5.01, 4.77, 5.42 | 4.48, 3.95, 4.53 | 0.89, 0.83, 0.84 |
| second read | 1.80, 2.06, 1.98 | 1.28, 1.32, 1.32 | 0.71, 0.64, 0.67 |
| second read of the file that the other side wrote | 1.76, 1.97, 1.80 | 1.24, 1.23, 1.23 | 0.71, 0.62, 0.68 |
| deskew and rotation of 2,000 frames, first run after the write | 3.22, 3.61, 3.52 | 2.96, 3.40, 3.47 | 0.92, 0.94, 0.99 |
| second run | 2.61, 2.83, 2.85 | 2.34, 2.67, 2.76 | 0.90, 0.95, 0.97 |

Both sides used 24 threads. MATLAB PetaKit5D at `0114e4a` has cpp-tiff 1.7.3, the Python environment
1.9.1.
