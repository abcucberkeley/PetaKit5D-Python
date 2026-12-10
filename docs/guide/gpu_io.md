# GPU deconvolution: reads and writes on the GPU

The GPU deconvolution reads its input straight into GPU memory and writes its results from GPU
memory where it can, with cpp-tiff's and cpp-zarr's GPU reads and writes, instead of reading
into host memory, copying to the GPU and back, and writing from there. It is on by default
(`PETAKIT5D_GPU_IO`, [below](#the-switch-petakit5d_gpu_io)) and changes no parameter and no
result: the voxels are the same, tiff files are the same byte for byte, and zarr files have the
same metadata and voxels ([The files](#the-files)). Wherever the GPU path can't run, the file is
read and written on the CPU, as without it. A GPU is still optional
([install.md](install.md#gpu)). Why it is built this way:
[decisions/0013](../decisions/0013-gpu-io.md).

## What is read and written on the GPU

**A file deconvolved in one piece** (`decon_file` with `gpu_job=True`, MATLAB's
`XR_RLdeconFrame3D` with `GPUJob`, which the decon wrapper `decon_dataset` runs; `rl_decon_file`
with `use_gpu` True, or left at None when a GPU is usable), with the method `'omw'` or
`'simplified'`, at least one iteration and no `flip_zstack`:

- **The input** is read into GPU memory when it is a tiff of one sample per pixel (uint16, single
  or double, not an ImageJ hyperstack) or a zarr array in the port's native layout (`(z, y, x)`,
  order C; uint16, single or double), of 64 MiB or more decoded. In a GPU job with several files,
  when the GPU has room for the decon twice over, the next file is read into GPU memory while the
  GPU deconvolves the current one.
- **The result** is written from GPU memory when it is uint16 (`save_16bit`), saved
  (`save_3d_stack`), a volume of 64 MiB or more, and nothing after the decon needs it in host
  memory: a zarr result by cpp-zarr, a tiff result (LZW, the default) by cpp-tiff. Its MIPs are
  taken on the GPU.
- **Results needed in host memory go the CPU way**: with the deskew or rotation after the decon
  (`deskew`, `rotate`, the DSR results), with an eroded mask file (`erode_maskfile`, and the
  first time point's mask that `save_maskfile` makes), and single results (`save_16bit=False`).
  Their inputs are still read on the GPU.

**The block tasks of a large file** (the in-place large-file decon, `large_method='inplace'`,
whose block tasks `decon_zarr_block` run on GPUs): each batch's box of the input zarr is read
into GPU memory (the next batch's on the task's reader thread, when the GPU has room for it
beside the running decon), and each uint16 batch result is written into the result zarr from GPU
memory on the task's writer thread, with its block MIPs taken on the GPU. Single results are
read on the GPU and written by the CPU writer. The in-memory large-file decon reads and writes as
before.

## When it runs

All of these must hold, else the CPU reads and writes run:

- **Linux.** The libraries' GPU paths run on Linux only for now; on macOS and Windows every file
  is read and written on the CPU.
- **An NVIDIA GPU of compute capability 7.0 (Volta) or newer**, the one the decon uses.
- **cpp-tiff 1.8.2 or newer** for tiff files and **cpp-zarr 1.8.4 or newer** for zarr files (the
  package's requirements), whose `gpu_available()` says the GPU path can run here.
- **nvCOMP for zarr files.** With cpp-zarr 1.8.4 the GPU reads and writes of zarr need nvCOMP:
  without it cpp-zarr's `gpu_available()` is false and zarr files are read and written on the CPU.
  Tiff needs no nvCOMP for LZW and uncompressed files (the decon's usual input and its results);
  cpp-tiff decodes zstd and deflate tiff strips on the CPU inside its GPU read without it.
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

In 1.0.0rc2 the `gpu` extra does not install nvCOMP: install it into the same environment
yourself.

```
pip install nvidia-libnvcomp-cu12==6.1.0.15
```

6.1.0.15 is the version the GPU tests of this release ran with. Both libraries find it by
themselves, with no setting. Their own documentation describes the alternatives: cpp-tiff's
extra (`pip install "cpp-tiff[gpu]"`) installs `nvidia-libnvcomp-cu12>=5,<7`, cpp-zarr's
(`pip install "cpp-zarr[gpu]"`) the newest `nvidia-libnvcomp-cu12`, and `CPPTIFF_NVCOMP_LIBRARY`
and `CPPZARR_NVCOMP_LIBRARY` name a `libnvcomp` file installed some other way. nvCOMP comes
under NVIDIA's license, as the CUDA libraries of the `gpu` extra do. The
[self-test](#checking-a-gpu-environment) shows whether the libraries load it.

## The switch: `PETAKIT5D_GPU_IO`

| Value | Reads | Writes |
|---|---|---|
| `auto` (the default; also when unset or empty) | on the GPU where the rules above hold | from GPU memory where the rules above hold |
| `read` | on the GPU where the rules hold | the CPU writers: every file is the CPU path's, byte for byte |
| `off` (also `0`, `false`) | on the CPU | on the CPU (as in 1.0.0rc1) |
| `required` | a file the rules take must be read on the GPU | a result the rules take must be written from GPU memory |

The value is read at each call, in any case. Another value gives one `GPUIOSettingWarning` (a
`UserWarning`) per process and value, and means `auto`; it never stops a call.

`required` is for tests and benchmarks. Where a file or result that the rules take (the right
kind and size, in a GPU decon) can't go through the GPU (the library has no GPU path, no nvCOMP,
not Linux, a GPU read or write failed, or the GPU path was turned off after a failure), it
raises instead of using the CPU:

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
export PETAKIT5D_GPU_IO=off    # or read: GPU reads, CPU writers
```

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
  metadata. `PETAKIT5D_GPU_IO=read` keeps the CPU writer's bytes.
- The MIPs, the `decon_info` files and the block tasks' flags are the same either way.

## Failures and fallbacks

Every fallback gives the same results; what differs is where the work runs.

- **Out of GPU memory** (for the tile, or a library's "could not allocate" or "not enough GPU
  memory"): the file is read on the CPU, or the write gives back CuPy's cached memory and tries
  once more, then writes from host memory. Nothing is turned off: the next file tries the GPU
  again.
- **Any other failure of a GPU read or write.** With cpp-tiff 1.8.x and cpp-zarr 1.8.x (this
  release's libraries) such an error can't say whether the library's GPU work has ended, so the
  port assumes it may still run: the read's tile (or the write's result) stays allocated for the
  life of the process, so that nothing else is put in memory the library may still write or read,
  and that library's GPU reads and writes are off for the rest of the process. The file is then
  read on the CPU (which reports a damaged file as before), or the result written from host
  memory. At most 4 such tiles or results are kept per process; after that all GPU reads and
  writes stop.
- **A GPU path that fails in a way no data explains** (cpp-tiff 1.8.2's refusal while the work of
  an earlier call that timed out still runs): that library's GPU path is off for the process,
  with one `petakit5d.gpu.io.GPUIOPathWarning`.
- **Damaged or truncated inputs** (a folder still being written): with this release's libraries
  a GPU read of such a file fails as above, so it keeps one tile of GPU memory and turns that
  library's GPU reads and writes off in that process. A long-lived worker then has that much less
  GPU memory and reads that format on the CPU until it ends; restarting the process gives both
  back.
- **A decon that doesn't fit beside the GPU I/O's memory** in a block task: the batch runs again
  on the GPU without the GPU reads and writes, which stay off for the rest of that task, and on
  the CPU if it still doesn't fit. In the one-piece decon, a file that doesn't fit is deconvolved
  on the CPU, as before.

**Time limits.** nvCOMP can hang on damaged data, so the libraries put a limit on how long a call
waits for its GPU work (their own documentation has the details):

| Variable | Library | Default | What it limits |
|---|---|---|---|
| `CPPTIFF_GPU_TIMEOUT` | cpp-tiff 1.8.2 | 30 s plus 1 s per 50 MB of the read's output or the write's data; `0`: no limit | the wait of a read or write for each part's GPU work, counted from when the work queued before it on its stream is done |
| `CPPZARR_GPU_TIMEOUT` | cpp-zarr 1.8.4 | 30 s plus 1 s per 50 MB decompressed; `0`: no limit | the wait of a read for its GPU work (a write waits without a limit) |

A call that runs out of time is a failure of the kind above: the library's GPU path is off for
the process. cpp-zarr 1.8.4 also counts GPU work the read waits for first (the decon's queued
kernels), so on a busy GPU a correct read can run out of time; this only moves zarr reads and
writes to the CPU for the rest of the process. The port's GPU tests set
`CPPZARR_GPU_TIMEOUT=600` with 1.8.4. GPU work that truly hangs keeps the GPU busy until the
process ends, and later waits for the whole GPU (the end of a task, CuPy's memory pool) wait for
it too: such a process can no longer use its GPU and has to be restarted.

## GPU memory

**The libraries' buffers.** cpp-tiff and cpp-zarr keep their GPU buffers (outside CuPy's memory
pool) and pinned host memory from one call to the next. For a 0.92 GB uint16 tile (500 x 1800 x
512) cpp-zarr kept about 3.1 GiB after a read and 3.2 to 4.7 GiB after a write (Titan V, A100,
B200), cpp-tiff about 1 GiB after an LZW read and a few MiB after a write; a cpp-zarr read added
about 0.3 GiB of pinned host memory to the process, which counts in a job's memory. The port gives
them back at the end of a task, at the end of the outermost decon call that read or wrote on the
GPU, after an out-of-memory error, and before a decon that would not fit otherwise.

- `decon_file` keeps them across its files. A direct `rl_decon_file` call gives them back when it
  returns, so a loop of direct calls makes them again for every file: on an A100 the next call's
  first read of an LZW demo tile took about 0.25 s instead of 0.10 s, plus 0.06 to 0.13 s for the
  release. Give `decon_file` the list of files instead.
- Before a write from GPU memory the port checks that the GPU has room for the library's buffers
  (cpp-zarr: 14 times the result plus 0.5 GiB, at most 6 GiB; cpp-tiff: a quarter of the result
  plus 0.25 GiB, at most 2 GiB; measured, with a margin), giving back CuPy's cached memory first
  when that makes room; without room the result is written from host memory, with one printed
  line.

**Block tasks use more GPU memory with the GPU reads and writes.** In a GPU block task with two or
more batches, one batch is read ahead and one written behind while a batch is deconvolved, and
both libraries' buffers stay. Measured on an A100 (80 GB), OMW with 2 iterations, a 1000 x 1800 x
512 uint16 zarr, 4 CPUs (one run on a shared node; device memory polled every 20 ms): with
`batch_size` (512, 1024, 512) the peak was 20.7 GiB against 9.6 GiB with `off`, and with (1024,
1024, 1024) 22.8 GiB against 16.8 GiB. `read` (no write buffers) or `off` lowers it. A batch that
doesn't fit beside them runs again without them (above).

cpp-zarr also reads chunk files with at least 128 threads of its own during a GPU read
(`CPPZARR_GPU_READS`); they mostly wait on the storage.

## Checking a GPU environment

```
python -m petakit5d.gpu.selftest [--json FILE]
```

prints a JSON report of the GPU environment (CuPy, CUDA, NVRTC and cuFFT, the GPUs, a compiled
kernel and FFT round trips) with two blocks for the GPU reads and writes:

- `"tiff"`: the installed `cpp-tiff` and `nvidia-libnvcomp-cu12` versions, `nvcomp_loaded`
  (cpp-tiff's `gpu_nvcomp_version()`: the version it loads and, without one, why), `mode`
  (`PETAKIT5D_GPU_IO`), `usable` with its `reason` when false, and `roundtrip_ok` for a small LZW
  file read into GPU memory against the CPU read;
- `"zarr"`: the installed `cpp-zarr` and `nvidia-libnvcomp-cu12` versions, `mode`, `usable` and
  `reason`, and when usable `nvcomp_loaded`, `write_usable` with its `write_reason` (whether
  results are written from GPU memory here) and `roundtrip_ok` for a small blosc zstd array read
  into GPU memory and, where results would be, written from it.

The exit status is 0 when every check passes, 1 when one fails (a failed round trip among them)
and 2 without a usable GPU. A GPU read or write that can't run here (`usable` false) does not fail
the self-test: such files are read and written on the CPU.
