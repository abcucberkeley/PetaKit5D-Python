# GPU deconvolution: reads and writes on the GPU

The GPU deconvolution reads its input straight into GPU memory and writes its results from GPU
memory where it can, with cpp-tiff's and cpp-zarr's GPU reads and writes, instead of reading
into host memory, copying to the GPU and back, and writing from there. It is on by default
(`PETAKIT5D_GPU_IO`, [below](#the-switch-petakit5d_gpu_io)) and changes no parameter and no
result: the voxels are the same, tiff files are the same byte for byte, and zarr files have the
same metadata and voxels ([The files](#the-files)). Reads go through the GPU wherever they can;
by default a result is written from GPU memory when the job's own timings say that is faster
than the CPU writer ([How `auto` decides](#how-auto-decides)). Wherever the GPU path can't run,
the file is read and written on the CPU, as without it. A GPU is still optional
([install.md](install.md#gpu)). Why it is built this way:
[decisions/0013](../decisions/0013-gpu-io.md).

## What is read and written on the GPU

**A file deconvolved in one piece** (`decon_file` with `gpu_job=True`, MATLAB's
`XR_RLdeconFrame3D` with `GPUJob`, which the decon wrapper `decon_dataset` runs; `rl_decon_file`
with `use_gpu` True, or left at None when a GPU is usable), with the method `'omw'` or
`'simplified'`, at least one iteration and no `flip_zstack`:

- **The input** is read into GPU memory when it is a tiff of one sample per pixel (uint16, single
  or double, not an ImageJ hyperstack) or a 3D zarr array (uint16, single or double) in the
  port's native layout (`(z, y, x)`, order C) or in MATLAB's (`[ny, nx, nz]`, order F, as MATLAB
  PetaKit5D writes zarr: read on the GPU, then turned into `(z, y, x)` there), of 64 MiB or more
  decoded. In a GPU job with several files,
  when the GPU has room for the decon twice over, the next file is read into GPU memory while the
  GPU deconvolves the current one.
- **The result** may be written from GPU memory when it is uint16 (`save_16bit`), saved
  (`save_3d_stack`), a volume of 64 MiB or more, and nothing after the decon needs it in host
  memory: a zarr result by cpp-zarr, a tiff result (LZW, the default) by cpp-tiff. Under the
  default `auto` it is, when the write rule expects that to save time
  ([How `auto` decides](#how-auto-decides)); under `on` wherever the write can run. Its MIPs
  are then taken on the GPU.
- **Results needed in host memory go the CPU way**: with the deskew or rotation after the decon
  (`deskew`, `rotate`, the DSR results), with an eroded mask file (`erode_maskfile`, and the
  first time point's mask that `save_maskfile` makes), and single results (`save_16bit=False`).
  Their inputs are still read on the GPU.

**The block tasks of a large file** (the in-place large-file decon, `large_method='inplace'`,
whose block tasks `decon_zarr_block` run on GPUs): each batch's box of the input zarr is read
into GPU memory (the next batch's on the task's reader thread, when the GPU has room for it
beside the running decon), and each uint16 batch result may be written into the result zarr from
GPU memory on the task's writer thread (under `auto` by the same rule, with the batches left in
the task), with its block MIPs taken on the GPU. Single results are
read on the GPU and written by the CPU writer. The in-memory large-file decon reads and writes as
before.

## Large-file deskew and rotation

`deskew_rotate_dataset(..., large_file=True, gpu_job=True)` (and `deskew_rotate_zarr(...,
gpu_job=True)`; `'GPUJob', true` in the MATLAB-name layer, which MATLAB's wrapper does not have)
runs the blocks of large zarr files on a GPU. It is off by default. Each batch's box of the input
is read into GPU memory (the next one's meanwhile), interpolated, deskewed and rotated there, and
written into the result zarr from GPU memory, with its block MIPs taken on the GPU. The voxels, the
metadata, the chunk files (the all-zero ones left out: [parity/index.md](../parity/index.md), F11)
and the MIPs are the CPU path's; the chunks written from GPU memory hold
nvCOMP's bytes ([The files](#the-files)). `parameters.mat` and `parameters.json` do not name the
option.

- **What the GPU computes:** uint16 input and result, `interp_method='linear'`, no
  `resample_factor`, no z flip, and an x step large enough for the interpolation in skewed space
  (`dz * cos(angle) / xy_pixel_size` above 2). Everything else runs on the CPU, after a line that
  says why; so does every file that is not `large_file`. A batch whose input is below the size bound
  of the GPU reads (64 MiB, about 30 rows of 1441 x 767) runs on the CPU too, after a line.
- **When it can't run** ([below](#when-it-runs); also no usable GPU, no room in GPU memory for a
  batch, or a CUDA error while the GPU is set up), the CPU path does the blocks, with the same
  files. That also happens in the middle of a task: out of GPU memory or after a CUDA error, the
  task's other batches, and those not written yet, are done on the CPU. A write from GPU memory that fails is done again from host memory. An
  error of the storage fails the task, as on the CPU.
- **`PETAKIT5D_GPU_IO`:** `auto` and `on` write from GPU memory wherever the write can run (the
  timing rule below is the decon's: this option is asked for); `read` writes with the CPU writer
  (its bytes); `off` runs the CPU path; `required` raises where options and class have a GPU kernel
  but a batch would run on the CPU. Batches below the size bound are an exception: they run on the
  CPU, unless all batches of a task are that small; then `required` raises before the task starts
  its work.
- **Time:** about 35-50 s against about 106 s for one timepoint (2 channels) with 4 CPUs, every chunk
  stored, on one shared A100 node (one job; the CPU times are single runs).
  One volume of 767 x 7147 x 1441 (z, y, x; warm input, medians of three jobs a machine) took 7-9 s
  against 17-22 s with 4 CPUs and about 7 s against 8-10 s with 16 CPUs on a B200. On an A100
  node shared with other jobs it took 35 s against 40 s with 4 CPUs, but 36 s against 18 s with 16:
  the writes from GPU memory were slow there for minutes at a time, in several jobs, for a reason
  not found, while the CPU path kept its speed. `gpu_job` neither notices this nor goes back to the
  CPU by itself: on a shared machine, time one volume both ways first.
- **GPU memory:** about 6 to 7 times a batch of the input (2.3 GB for 1024 rows of 1441 x 767),
  three parts of its result (up to 4 GiB each) and up to 6 GiB for each of two writes at a time.
  With less free memory the parts get smaller, then there is one write at a time, then the next
  batch is no longer read ahead; a smaller `batch_size` needs less. If a batch still doesn't fit, the
  memory that earlier work of the process keeps on the GPU (a deconvolution's OTFs and FFT plans, in
  local mode) is given back before the CPU path is taken.
- **On a cluster** the blocks are GPU jobs with `gpu_config_file` ([cluster.md](cluster.md#gpu-jobs));
  the file's own job then computes none of them, unless that config file sets `masterCompute` to
  true and the job has a usable GPU.

The kernel can be used alone on a volume that is in GPU memory already:
`petakit5d.kernels.deskew_gpu.SkewedWarp`.

## When it runs

All of these must hold, else the CPU reads and writes run:

- **Linux.** The libraries' GPU paths run on Linux only for now; on macOS and Windows every file
  is read and written on the CPU.
- **An NVIDIA GPU of compute capability 7.0 (Volta) or newer**, the one the decon uses.
- **cpp-tiff 1.9.0 or newer** for tiff files and **cpp-zarr 1.9.0 or newer** for zarr files (the
  package's requirements), whose `gpu_available()` says the GPU path can run here.
- **nvCOMP for zarr files.** The port reads and writes compressed zarr arrays on the GPU only
  with nvCOMP: cpp-zarr 1.9.0's GPU path can run without it, but then compresses and decompresses
  the chunks on the CPU, which gains nothing for the decon, so without nvCOMP zarr files are read
  and written on the CPU. Tiff needs no nvCOMP for LZW and uncompressed files (the decon's usual
  input and its results); cpp-tiff decodes zstd and deflate tiff strips on the CPU inside its GPU
  read without it.
  [Getting nvCOMP](#getting-nvcomp) is below.
- **The size bound:** inputs and results of at least 64 MiB (`PETAKIT5D_GPU_IO_MIN_BYTES`,
  [below](#the-switch-petakit5d_gpu_io)). Below it one copy to the GPU costs as little.
- **Not a forked child:** CUDA does not work in a process forked after its parent used CUDA, so a
  forked child reads and writes on the CPU. Use the spawn or forkserver start method for workers
  that use the GPU.

When a condition fails for a reason worth knowing (no nvCOMP, a GPU below 7.0, a failed GPU
read), the process prints one line per kind, for example
`Zarr files are read on the CPU (...); the results are the same.` or
`Results are written from host memory (...); the results are the same.`

### Getting nvCOMP

On Linux x86-64 the `gpu` extra installs nvCOMP: it takes the `gpu` extras of cpp-tiff and
cpp-zarr 1.9.0, which add `nvidia-libnvcomp-cu12>=5,<7`.

```
pip install "petakit5d[gpu]"
```

The GPU tests of this release ran with `nvidia-libnvcomp-cu12==6.1.0.15`, the version pip resolves
for the extra today; `pip install nvidia-libnvcomp-cu12==6.1.0.15` pins it. Both libraries find it
by themselves, with no setting. `CPPTIFF_NVCOMP_LIBRARY` and `CPPZARR_NVCOMP_LIBRARY` name a
`libnvcomp` file installed some other way, and `CPPTIFF_NVCOMP=0` and `CPPZARR_NVCOMP=0` leave it
unused. nvCOMP comes under NVIDIA's license, as the CUDA libraries of the `gpu` extra do. The
[self-test](#checking-a-gpu-environment) shows whether the libraries load it.

## The switch: `PETAKIT5D_GPU_IO`

| Value | Reads | Writes |
|---|---|---|
| `auto` (the default; also when unset or empty) | on the GPU where the rules above hold | from GPU memory where the rules above hold and the write rule expects a gain ([How `auto` decides](#how-auto-decides)) |
| `on` | as `auto` | from GPU memory wherever the rules above hold (no write rule); as under `auto`, a result without GPU memory for its write, or after a failed GPU write, is the CPU writer's |
| `read` | on the GPU where the rules hold | the CPU writers: every file is the CPU path's, byte for byte |
| `off` (also `0`, `false`) | on the CPU | on the CPU (as in 1.0.0rc1) |
| `required` | a file the rules take must be read on the GPU | a result the rules take must be written from GPU memory |

The value is read at each call, in any case. Another value gives one `GPUIOSettingWarning` (a
`UserWarning`) per process and value, and means `auto`; it never stops a call.

`required` is for tests and benchmarks. Where a file or result that the rules take (the right
kind and size, in a GPU decon) can't go through the GPU (the library has no GPU path, no nvCOMP,
not Linux, a GPU read or write failed, or the GPU path was turned off after a failure), it
raises instead of using the CPU (for the large-file deskew and rotation also when all batches of a
task are below the size bound, [above](#large-file-deskew-and-rotation)):

| Error | Identifier | Raised for |
|---|---|---|
| `petakit5d.gpu.tiff.GPUTiffReadError` | `petakit5d:gpu:tiffReadRequired` | a tiff input |
| `petakit5d.gpu.zarr.GPUZarrReadError` | `petakit5d:gpu:zarrReadRequired` | a zarr input or batch |
| `petakit5d.gpu.io.GPUWriteError` | `petakit5d:gpu:writeRequired` | a result (raised before the decon when its size is known) |

All three are subclasses of `petakit5d.gpu.io.GPUIORequiredError`
(`petakit5d:gpu:ioRequired`), a `RuntimeError`. Files and results the rules don't take (under
the size bound, another class, a result that goes on to the deskew) go the CPU way without an
error, also under `required`.

`PETAKIT5D_GPU_IO_MIN_BYTES` sets the size bound in bytes (default 67108864, 64 MiB); the tests
set it to 0 so that their small files go through the GPU too. A value that isn't a whole number
warns once in the same way and the default is used.

To turn the GPU reads and writes off for a run, set the variable in the environment the decon
runs in; for Slurm jobs, the GPU configuration file's `PythonLaunchStr` can export it
([cluster.md](cluster.md)):

```
export PETAKIT5D_GPU_IO=off    # or read: GPU reads, CPU writers; on: every result from GPU memory
```

## How `auto` decides

**Reads** go to the GPU wherever the rules above hold: in nearly every measurement a GPU read was as
fast as the CPU read or faster, and the read of the next file runs beside the decon either way. The
exceptions are calls with a single read at 16 threads, where nothing hides the GPU read's set-up: a
block task of one batch on a Titan V (2-6% slower), and a call of one file on an A100 server shared
with other jobs (1.1 to 1.3 times `off`'s time for zarr, 0.2 to 0.5 s; up to 1.2 times for LZW
tiff). On two Titan V machines and an A100 machine without other jobs, a call of one file took
about as long as with `off`, which avoids the cost where it matters.

**Writes** are decided per result. Writing from GPU memory saves the copy of the result to the
host and the CPU writer's compression, but the libraries set up their GPU write buffers at a
call's first write and give them back at its end (0.3 to 0.4 s on an A100), and the CPU writer
gets faster with more CPU threads while the GPU write does not. So whether it pays depends on the
GPU, the number of CPU threads, the host and how many results the call still writes. `auto`
estimates both ways for each result:

- **the CPU way**: the copy to the host plus the CPU writer, from this process's own timings of
  the CPU writer at this thread count, or before any, from the speed of a fast host (so that it
  leans toward the CPU writer);
- **the GPU way**: from this process's own timings of its writes from GPU memory, or before any,
  from a speed measured for this kind of GPU (zarr results on the Titan V, A100 and B200); for
  other GPUs and for tiff results it has no estimate at first;
- **the one-time cost** of a call's first write from GPU memory and the release at its end, and
  **the results left** in the call (the files of a `decon_file` call from this one on, a block
  task's batches left; a direct `rl_decon_file` call writes one).

A result is written from GPU memory when the time it is expected to save over the results left,
less a 10% margin, is more than the one-time cost. Once a call writes from GPU memory it stays
there until its writes take more than 1.11 times as long as the CPU way (the same 10% margin),
so timings that differ by noise never flip it back and forth. With no estimate for the GPU, the
first result is the CPU writer's, and once that was timed one result is written from GPU memory
to time it, if three results or more are left and they could repay the one-time cost even at the
most such a write was measured to save (for LZW tiff results, whose LZW cpp-tiff encodes on the
host, a quarter of the CPU way: it saved at most 22% at 4 and 16 threads, though about 60-70% at
2, where the bound can only forfeit a trial, so that the results are written as under `read`;
for zarr, the whole CPU way); the timings decide from then on. That
trial pays the set-up of the call's first GPU write, so it costs at most that set-up plus one
result's difference, and only where the results left could earn it back. Without timings and
without an estimate for the GPU the results are the CPU writer's, as under `read`.

**Block tasks.** A block task's batch is written on its writer thread while the next batch is
deconvolved, so how long the write takes is neither its cost nor its time alone: the two share
the GPU. In a task of 3 batches or more on a GPU of compute capability 7.0 or 8.0 (block tasks
were timed on the Titan V and the A100, at 4 and 16 CPUs, where `on` was no slower than `off`),
`auto` writes the batches from GPU memory, as `on` does, without timing them. The task's batch
count decides, so a long task never switches midway. Shorter tasks, whose last write and release
nothing hides, and other GPUs (the B200's block tasks are not timed yet) follow the rule above,
with the batches left in the task and its timings (there a batch is decided before the batch
before it has been written and timed, so the first decisions come one batch later than in a call
of files, and the batch after the trial stays on the GPU until the trial's time is known).

So a call of one file at 16 threads usually writes with the CPU writer (the one-time cost is not
recovered), a call of several files on an A100 writes from GPU memory, and on a GPU whose writes
are slow against the host's cores the results stay with the CPU writer. A wrong first estimate
costs at most one result's difference; the timings then replace it. A one-off slow set-up,
release or first write from GPU memory (another job sharing the node, say) keeps at most three
calls on the CPU writer that would otherwise have written from GPU memory (calls too small to repay
the set-up go to the CPU writer anyway and don't count): only a decon call's own release is timed,
the lower of the recent timings counts, at most three times its estimate, and after three calls
that only those timings kept on the CPU writer they are forgotten. A cost that is truly high is
timed again once in four such calls.
The timings are the process's own: a new process starts from the estimates again.

The decision is printed once per format at a process's first decision and again whenever it
changes, for example:

```
GPU I/O: zarr results are written by the CPU writer (0.14 s from GPU memory against 0.10 s by the CPU writer on 16 threads, 4 results left, 0.35 s of one-time costs); PETAKIT5D_GPU_IO=on, read or off overrides.
```

`PETAKIT5D_GPU_IO=on` writes results from GPU memory wherever the rules above hold and the write
can run, `read` or `off` none.

**What `auto` means for the files.** Tiff results are the CPU writer's bytes whichever way they
were written. Zarr results always have the CPU writer's metadata and voxels, but which of them
carry the GPU compressor's chunk bytes ([The files](#the-files)) depends on the decisions, so it
can differ between runs and between the results of one dataset. Where the chunk bytes must be
the same from run to run, use `read` or `off` (always the CPU writer's). `on` writes the GPU
compressor's bytes as a rule, but not always: a result is still written by the CPU writer when
the GPU has no memory for its write, after a failed GPU write, or after a repeated allocation
error (the memory check depends on what else the GPU holds at that moment, so on a GPU of
12-16 GB this can differ between runs).

**The read guard.** While cpp-zarr reads through GPUDirect Storage (below: `CPPZARR_GDS` set to
a number other than 0, or, with it unset or empty, the nvidia-fs driver loaded), its GPU reads
are timed. When two in a
row take more than three times as long as a CPU read of the file is estimated to take (with its
copy to the GPU) plus 0.3 s, zarr files are read on the CPU for the rest of the process, with one
printed line. This applies under `auto`, `on` and `read`, not under `required`. Without GPUDirect
Storage, and for tiff files always, no read is judged: slow storage slows a CPU read as much, so
it never turns GPU reads off. For the demo tile at 16 threads the bound is 0.89 s; a GPU read
beside the decon took 0.2 s on an A100.

**GPUDirect Storage.** cpp-zarr reads stored chunks straight into GPU memory with cuFile where
the nvidia-fs driver is loaded (`/proc/driver/nvidia-fs/version` readable) and cuFile loads.
`CPPZARR_GDS` set and not empty decides instead: on where it reads as a number other than 0 (as
C's `atoi`: `1`, `01`, `2` on; `0`, `yes`, `on`, `off` off). The port follows the same rule to
know when to guard, but can't see whether cuFile loaded; without it, zarr reads are guarded
although they don't use GPUDirect Storage, which costs nothing but the guard's tolerance of slow
storage. Writes and cpp-tiff never use it. It changes only the read side (no host read of the
files; the bytes come past the page cache), so it can help cold reads from fast storage and slow
down files already in the page cache. None of it has been measured: no GPU node the port is
tested on has the nvidia-fs driver. The [self-test](#checking-a-gpu-environment) shows whether
it is loaded, the setting and whether the read guard is active (`gds_in_use`).

The measured speeds of `auto`, `on`, `read` and `off` are in the release notes of the release
that measured them.

## The files

- **Inputs** read on the GPU have the values the CPU read gives (cpp-tiff's and cpp-zarr's GPU
  reads equal their CPU reads), so every result is the same.
- **Tiff results** written from GPU memory are the CPU writer's files byte for byte: cpp-tiff
  copies the strips back a part at a time and encodes them with the CPU writer's LZW encoder.
- **Zarr results** written from GPU memory have the CPU writer's `.zarray`, chunk-file set and
  decoded voxels, but their chunks are compressed on the GPU by nvCOMP: other bytes in every
  chunk (about 0.08% larger in the measurements), the same bytes run after run and on Titan V,
  A100 and B200 GPUs with nvCOMP 6.1.0.15. Every zarr reader (the port, MATLAB PetaKit5D,
  zarr-python) reads the same voxels; the port's tests compare zarr outputs by voxels and
  metadata. `PETAKIT5D_GPU_IO=read` and `off` keep the CPU writer's bytes; under `auto`, and
  under `on` where a write can't run from GPU memory, a dataset's results can have either
  ([How `auto` decides](#how-auto-decides)).
- The MIPs, the `decon_info` files and the block tasks' flags are the same either way.

## Failures and fallbacks

Every fallback gives the same results; what differs is where the work runs.

- **Out of GPU memory** (for the tile, for the transposed tile of a zarr array in MATLAB's
  layout, or a library's "could not allocate" or "not enough GPU memory"): the file is read on the
  CPU, or the write gives back CuPy's cached memory and tries
  once more, then writes from host memory. Nothing is turned off: the next file tries the GPU
  again.
- **A failure after which the library's GPU work may still run** (cpp-tiff's and cpp-zarr's
  `GpuError` with `work_may_still_run`, after a time limit ran out or a CUDA error while waiting):
  the read's tile (or the write's result) stays allocated for the life of the process, so that
  nothing else is put in memory the library may still write or read, and that library's GPU reads
  and writes are off for the rest of the process. The file is then read on the CPU (which reports
  a damaged file as before), or the result written from host memory. At most 4 such tiles or
  results are kept per process; after that all GPU reads and writes stop.
- **Another failure of the GPU path** (a `GpuError` whose work has ended: a CUDA or nvCOMP error,
  say): nothing is kept, and that library's GPU reads (or writes) are off for the rest of the
  process. **An error about the data** (a plain error, the file damaged): the file is read on the
  CPU, which reports it; when the CPU can't read it either, the GPU read stays on for the next
  files. With libraries older than 1.9.0, which have no `GpuError`, every such error is taken as
  one whose work may still run.
- **A failed transpose of a zarr array in MATLAB's layout** (its kernel failed to compile or
  launch): zarr arrays in MATLAB's layout are read on the CPU for the rest of the process, with
  one printed line (`Zarr files in MATLAB's layout are read on the CPU (...)`); native arrays
  are still read on the GPU.
- **A GPU path that fails in a way no data explains** (the libraries' refusal while the work of
  an earlier call that timed out still runs, or an error of another type than the libraries'):
  that library's GPU path is off for the process, with one `petakit5d.gpu.io.GPUIOPathWarning`.
- **A decon that doesn't fit beside the GPU I/O's memory** in a block task: the batch runs again
  on the GPU without the GPU reads and writes, which stay off for the rest of that task (a batch
  that doesn't fit with the GPU I/O off runs again on the GPU once CuPy's cached memory is given
  back). If it still doesn't fit, the task fails, as in 1.0.0rc1 and MATLAB, with an error that
  names the batch and its size: a GPU task's batch is never deconvolved on the CPU. Use a smaller
  `batch_size`, a GPU with more memory, or `fft_padding='none'` (the padded FFT domain, parity row
  DC2, can need more GPU memory: 0.80-1.28 times on the GPU loop, a few percent more on the
  half-spectrum path, up to about 1.65 times where the padded y and x are both odd; the error gives both needs). In the one-piece decon, a
  file that doesn't fit is
  deconvolved on the CPU, as before.

**Time limits.** nvCOMP can hang on damaged data, so the libraries put a limit on how long a call
waits for its GPU work (their own documentation has the details):

| Variable | Library | Default | What it limits |
|---|---|---|---|
| `CPPTIFF_GPU_TIMEOUT` | cpp-tiff | 30 s plus 1 s per 50 MB of the read's output or the write's data; `0`: no limit | the wait of a read or write for its own GPU work (not the work queued before it) |
| `CPPZARR_GPU_TIMEOUT` | cpp-zarr | 30 s plus 1 s per 50 MB of the read's output or the write's data; `0`: no limit | each wait of a read or write for its own GPU work (not the work queued before it) |

A call that runs out of time is a failure of the first kind above: the library's GPU path is off
for the process (the libraries themselves refuse new GPU calls at once while the timed-out work
runs). Since 1.9.0 both libraries run their GPU work on streams of their own and count only that
work, so the decon's queued kernels no longer use up a read's time. GPU work that truly hangs
keeps the GPU busy until the process ends, and later waits for the whole GPU (the end of a task,
CuPy's memory pool) wait for it too: such a process can no longer use its GPU and has to be
restarted.

## GPU memory

**The libraries' buffers.** cpp-tiff and cpp-zarr keep their GPU buffers (outside CuPy's memory
pool) and pinned host memory from one call to the next. For a 0.92 GB uint16 tile (500 x 1800 x
512) cpp-zarr kept about 3.1 GiB after a read and 3.2 to 4.7 GiB after a write (Titan V, A100,
B200), cpp-tiff about 1 GiB after an LZW read and a few MiB after a write; a cpp-zarr read added
about 0.3 GiB of pinned host memory to the process, which counts in a job's memory. Since
cpp-tiff 1.9.1 a tiff read that decodes its strips on the host (zstd or deflate without nvCOMP)
also keeps the pinned staging of a strip or tile too large for its parts for the next read: each
buffer at most `CPPTIFF_GPU_KEEP_MB` (cpp-tiff's default: 1024 MB or an eighth of the memory the
process may use, whichever is less), two for each read under way; the port does not set that
variable. The port gives them back at the end of a task, at the end of the outermost decon call
that read or wrote on the GPU, after an out-of-memory error, and before a decon that would not
fit otherwise.

- `decon_file` keeps them across its files. A direct `rl_decon_file` call gives them back when it
  returns, so a loop of direct calls makes them again for every file: on an A100 the next call's
  first read of an LZW demo tile took about 0.25 s instead of 0.10 s, plus 0.06 to 0.13 s for the
  release. Give `decon_file` the list of files instead.
- Before a write from GPU memory the port checks that the GPU has room for the library's buffers
  (cpp-zarr: 14 times the result plus 0.5 GiB, at most 6 GiB; cpp-tiff: a quarter of the result
  plus 0.25 GiB, at most 2 GiB; measured, with a margin), giving back CuPy's cached memory first
  when that makes room; without room the result is written from host memory, with one printed
  line.

**The decon's memory check counts the read tile as held.** Before a decon the port checks that
the GPU has room for the call's peak, less what it holds already: the cached OTFs, its own cached
FFT plan (plans of other sizes are given up when the call doesn't fit beside them), and a tile
read into GPU memory (also when the FFT domain is padded: the padded copy is counted as new, and
the tile is given back right after the pad). The read leaves blocks cached in CuPy's
pool beyond that (the tile's, in the read stream's part of the pool), so on the GPU loop the
GPU's own peak is about one tile higher, two when padded; on the half-spectrum path at most one.
CuPy gives such blocks back and tries again when an allocation fails. Measured on two A100s with
the GPU's free memory cut to just the check's figure, for a first call (nothing of another size
cached) with uint16 data: GPU-read batches with OMW and RL, on the loop and half-spectrum paths,
padded and not, all completed with their usual results. After a call of another size (a block
task's unequal batches), and for double data or single
data with a background per voxel, a call that passed the check can still run out of memory; a
block task then runs the batch again on the GPU without the GPU reads and writes, and the
one-piece decon runs on the CPU ([parity/decon.md](../parity/decon.md), DC2, "GPU memory").

**Block tasks use more GPU memory with the GPU reads and writes.** In a GPU block task with two or
more batches, one batch is read ahead and one written behind while a batch is deconvolved, and
both libraries' buffers stay. Measured on an A100 (80 GB), OMW with 2 iterations, a 1000 x 1800 x
512 uint16 zarr, device memory polled: with `batch_size` (512, 1024, 512) the peak was 21.5 GiB
under `auto` against 9.6 GiB with `off` (4 and 16 CPUs, every run), and with (1024, 1024, 1024)
22.8 GiB against 16.8 GiB (4 CPUs, one run of an earlier build). These were measured before the
decon's FFT domain was padded (DC2), so they are `fft_padding='none'`'s. `read` (no write buffers) or
`off` lowers it. A batch that doesn't fit beside them runs again without them (above). A batch of
a zarr array in MATLAB's layout is read and then transposed into a second tile, so its read-ahead
needs room for one tile more (the read-ahead runs only with free memory for about 6 times the
batch, 5 times for a native array; else the next batch is read on the CPU).

cpp-zarr also reads chunk files with at least 128 threads of its own during a GPU read
(`CPPZARR_GPU_READS`); they mostly wait on the storage.

## Checking a GPU environment

```
python -m petakit5d.gpu.selftest [--json FILE]
```

prints a JSON report of the GPU environment (CuPy, CUDA, NVRTC and cuFFT, the GPUs, a compiled
kernel and FFT round trips) with three blocks for the GPU reads and writes:

- `"tiff"`: the installed `cpp-tiff` and `nvidia-libnvcomp-cu12` versions, `nvcomp_loaded`
  (cpp-tiff's `gpu_nvcomp_version()`: the version it loads and, without one, why), `mode`
  (`PETAKIT5D_GPU_IO`), `usable` with its `reason` when false, and `roundtrip_ok` for a small LZW
  file read into GPU memory against the CPU read;
- `"zarr"`: the installed `cpp-zarr` and `nvidia-libnvcomp-cu12` versions, `mode`, `usable` and
  `reason`, and when usable `nvcomp_loaded`, `write_usable` with its `write_reason` (whether
  results are written from GPU memory here) and `roundtrip_ok` for a small blosc zstd array read
  into GPU memory and, where results would be, written from it;
- `"io_rule"`: how `auto` decides here ([How `auto` decides](#how-auto-decides)): `mode`, the CPU
  `threads`, the GPU's `compute_capability`, `deterministic_zarr`, and per library
  (`cppzarr`, `cpptiff`) the estimates it starts from (`prior_cpu_rate_per_thread`,
  `prior_gpu_rate`, none where no speed was measured for this GPU, `prior_once_s`), its decision
  for a 0.9 GB result with 1 and with 8 results left before any timing (`left_1`, `left_8`), and
  the read guard's bound for such a read (`read_guard_bound_s`, cpp-zarr only), the share of the
  one-time cost counted as set-up in a first write (`first_setup_share`); `gds_in_use` (whether
  the read guard judges cpp-zarr's reads); then `nvidia_fs_loaded` and
  `CPPZARR_GDS`, for GPUDirect Storage reads.

The exit status is 0 when every check passes, 1 when one fails (a failed round trip among them)
and 2 without a usable GPU. A GPU read or write that can't run here (`usable` false) does not fail
the self-test: such files are read and written on the CPU.
