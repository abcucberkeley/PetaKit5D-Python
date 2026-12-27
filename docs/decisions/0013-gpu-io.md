# 0013: The GPU deconvolution reads into GPU memory and writes from it (cpp-tiff and cpp-zarr)

Status: accepted (the user's choices of 2026-12-08 and 2026-12-09: the GPU reads and writes are on
by default, zarr results are written from GPU memory by default with `PETAKIT5D_GPU_IO=read` to keep
the CPU writer's bytes, and the block tasks of large files are in the same release; and of
2026-12-09: `auto` decides each write from the process's own timings, the new value `on` writes
from GPU memory wherever the rules hold, cpp-zarr's GPUDirect Storage default is kept with a guard
on the reads, section 10); extended on 2026-12-17 (section 11: zarr arrays in MATLAB's layout read
on the GPU too, the host's all-zero check by pieces, the all-zero checks with MATLAB's NaN rule, and
the write rule's one-time cost from its lower timings, capped and aging out) and on 2026-12-21
(section 12: the large-file deskew and rotation). Sections 1 to 10 are in 1.0.0rc2, section 11 in
1.0.0rc3, on cpp-tiff 1.9.0 and cpp-zarr 1.9.0 (first built on 1.8.2 and 1.8.4; the lock file has
cpp-tiff 1.9.1 since 2026-12-10, whose GPU changes need none of the port's code:
[release.md](../release.md), checklist item 1). Measured on NVIDIA Titan V (compute capability
7.0), A100 (8.0) and B200 (10.0), Python 3.12, Linux x86-64, nvCOMP 6.1.0.15
(`nvidia-libnvcomp-cu12`). The user's side: [guide/gpu_io.md](../guide/gpu_io.md).

## Context

The GPU deconvolution of 1.0.0rc1 read each file on the CPU, copied it to the GPU, copied the
result back and wrote it on the CPU. For `decon_file` in a GPU job (OMW, 2 iterations, the demo
tile: 500 x 1800 x 512 uint16, 0.92 GB; zarr blosc zstd level 1 in 256^3 chunks; one A100, 4
CPUs, files in memory-backed storage) the steady-state file took 1.23-1.25 s from zarr to zarr, half
of it the zarr write (0.61-0.62 s), and 3.0-3.25 s from tiff to tiff, of which the LZW write took
1.9-2.0 s and the tiff read 0.61-0.65 s (read ahead, beside the GPU's work).

cpp-tiff 1.8.2 and cpp-zarr 1.8.4 read into GPU memory (`read_tiff(out=, stream=)`,
`read_zarr(out=, stream=)`) and write GPU data (`write_tiff`, `write_zarr` of a CuPy array, with
`stream=`), and say whether their GPU path can run (`gpu_available()`) and give back their buffers
(`gpu_release_buffers()`); cpp-tiff also reports the nvCOMP it loads (`gpu_nvcomp_version()`).
Single calls on the A100: the tile's zarr read 0.075-0.078 s on the GPU against 0.28-0.35 s plus a
0.08-0.15 s upload; its uint16 zarr write 0.16 s against a 0.10-0.27 s download plus 0.36-0.41 s;
its LZW tiff write 1.45-1.47 s against a 0.10-0.16 s download plus 1.77-1.84 s, the same bytes.

What had to hold: a GPU stays optional, and is used where it helps (the user's direction); the
results stay the same; no parameter changes and the MATLAB-name layer (`readtiff`, `readzarr`,
`writetiff`, `writezarr`) stays on the CPU; outside `required`, a failure of the libraries' GPU
path never fails a task that the CPU path would finish (a GPU block task's batch that fits on
the GPU without the GPU I/O still runs there; one that doesn't fails the task, as without it).

## Decision

### 1. Where: the GPU deconvolution only

- **The one-piece decon** (`decon.rl_file.rl_decon_file`, through `decon_file`): the input tile is
  read into GPU memory, and with several files in a GPU job the next file is read ahead into GPU
  memory while the GPU deconvolves (when the GPU has room for the decon twice over); a uint16
  result that nothing after the decon needs in host memory (no deskew or rotation, no eroded mask
  file) is written from GPU memory to zarr (cpp-zarr) or LZW tiff (cpp-tiff), and its MIPs are
  taken on the GPU.
- **The block tasks of the in-place large-file decon** (`decon.block.decon_zarr_block`): each
  batch's box is read into GPU memory (the read ahead on the task's reader thread), each uint16
  batch result is written into the result zarr from GPU memory on the task's writer thread, and
  the block MIPs are taken on the GPU.
- The methods the GPU decon runs (`'omw'`, `'simplified'`), at least one iteration, no
  `flip_zstack`. Nothing else: `petakit5d.io` keeps its CPU readers and writers.

### 2. The switch and the size bound

`PETAKIT5D_GPU_IO`, one execution switch as `PETAKIT5D_FFT` is, read at each call: `auto` (default;
reads where the rules hold, writes where they hold and the write rule of section 10 expects a
gain), `on` (reads and writes wherever the rules hold, with `auto`'s fallbacks: what `auto` did
before the write rule), `read` (the reads, with the CPU writers: every file the
CPU path's), `off` (`0`, `false`) and `required` (tests and benchmarks: a file or result the rules
take must go through the GPU, else `GPUTiffReadError`, `GPUZarrReadError` or `GPUWriteError`, all
`GPUIORequiredError`, with identifiers `petakit5d:gpu:tiffReadRequired`,
`petakit5d:gpu:zarrReadRequired`, `petakit5d:gpu:writeRequired` and `petakit5d:gpu:ioRequired`).
An unknown value warns once (`GPUIOSettingWarning`) and
means `auto`: a typing slip never stops a run. Inputs and results under 64 MiB
(`PETAKIT5D_GPU_IO_MIN_BYTES`, for tests) take the CPU path: below that the decon's upload is a
single copy, and there is little to gain.

### 3. The rules

- **Reads:** Linux; not a forked child; the library has the GPU API; tiff: one sample, uint16,
  single or double, not an ImageJ hyperstack; zarr: the native layout (`(z, y, x)`, order C) or,
  since 2026-12-17, MATLAB's (`[ny, nx, nz]`, order F: section 11), uint16, single or double, 3D
  (an image stored `[1, ny, nx]` or `[ny, nx, 1]` comes back `(ny, nx)`), and nvCOMP
  loaded or the array uncompressed; the decon's GPU selected (`gpu.device.select_device`) with
  compute capability 7.0 or more, and `gpu_available()` true (asked once per process, after the
  selection, since it starts CUDA).
- **Writes:** the switch `auto` (and its write rule, section 10), `on` or `required`; the GPU decon
  made the result; uint16, 3D, saved,
  and not needed in host memory afterwards; zarr: as `io.write_zarr` makes a new native array, with
  nvCOMP; tiff: LZW, cpp-tiff with `write_tiff(stream=)`. Single results keep the CPU writer.
- **Compute capability 7.0.** cpp-tiff 1.8.2's `gpu_available()` checks only the driver and a GPU,
  and the libraries' GPU code needs Volta or newer: the port refuses a selected GPU below 7.0
  itself, for both formats, with the reason (`gpu.io.cc_usable`).
- **nvCOMP.** A compressed zarr array is read and written on the GPU only with nvCOMP: without it
  cpp-zarr's own route on its GPU path decodes on the host, which was slower than the port's plain
  CPU path on the A100 (reads 0.55-0.56 s against 0.36-0.50 s, writes 0.83-0.86 s against
  0.51-0.56 s). With cpp-zarr 1.8.4 `gpu_available()` is false without nvCOMP; 1.9's
  `gpu_nvcomp_version()` is asked (its GPU path runs without nvCOMP, on the host). LZW and
  uncompressed tiff need none.
- **No fixed rule by GPU model for zarr writes.** A rule against writes on GPUs below 8.0 (Volta's
  zstd compression is slow) was dropped: on a Titan V with 4 CPUs the GPU write (0.53-0.56 s) still
  beat the download and CPU writer (0.60-0.70 s), and the balance depends on the CPUs, the node's
  load and the class. `auto` decides by timings instead (section 10); `gpu.zarr._gpu_rule` stays
  the one place for a fixed rule, which would apply in every mode.

### 4. A tile and a result in GPU memory

- **`DeviceTile`** holds a read's CuPy array down the call chain and hands it over once
  (`take()`), so no caller keeps it alive. The registry's checks of `rl_decon_file` and the decon
  functions run on a stand-in of the tile's shape and class (a broadcast view), so the tile passes
  them without a trip to the host.
- **`DeviceResult`**: inside `gpu.io.result_sink`, the GPU decon's post-processing hands its uint16
  result over in GPU memory with an event recorded after the kernel that made it (`done`), instead
  of copying it to the host. The caller writes it from there; where that fails, `host()` copies it
  to the host (on a new stream after `done`, once) for the CPU writer. `decon_file` asks for no host
  copy (`discard_results`); a direct `rl_decon_file` call returns the host copy made after the
  write.

### 5. Devices and streams

- Every read goes into a CuPy array allocated on the selected device (`out=`), so the libraries
  use the decon's device and context.
- No library call runs on the decon's stream. Per device and library there are non-blocking
  streams of the port's: the **read stream** of a file's start, which waits for the decon's queued
  work (an event) and which the decon's stream then waits for (an event); the **read-ahead
  stream**, which runs beside the decon and waits on the GPU for the kernels of the last retired
  tile (`retire`, a fence per library) before it reuses that memory from its part of CuPy's pool:
  before its first work in every array it takes there, as a tile can be retired while the read
  runs (`gpu.io.stream_empty`; "A fault in 1.0.0rc4", below); and the **write stream**, which waits for the result's `done` event. A block task has a writer
  stream of its own (cpp-zarr's write synchronizes the whole stream it is given). The libraries
  order their work after what was queued on the stream they are given and return when their work
  is done (both libraries' documented contract).
- **A fault in 1.0.0rc4 (fixed after it, 2026-12-27): wrong voxels in files.** There only the
  first array of a read-ahead waited for the retired tile. A zarr array in MATLAB's layout takes a
  second one, for its transposed planes (section 11). When the decon had retired its tile during
  the read, the second array was that tile's memory, and the next batch's data were written into it
  while the iterations on the tile were still to run: the batch was deconvolved partly from the
  next batch's data, without a message. On a Titan V and an A100, 17 of 17 decons of generated
  volumes in the exposed setting were wrong, in 17 to 75 % of their voxels; of a microscope's
  volume, 2 of 4 were (in 2 and 3 %), so equal results of two runs don't show that they are right.
  - Exposed: a GPU decon in place (`large_method='inplace'`) of a zarr array in MATLAB's layout,
    OMW on half spectra and `edge_erosion=0` (all three defaults of 1.0.0rc4), with a batch whose
    FFT isn't padded (no size with a prime factor above 13, or `fft_padding='none'`), its results
    written from GPU memory (`auto` on GPUs of compute capability 7.0 and 8.0 with 3 or more
    batches in a task and wherever it finds that faster, `on`, `required`), and free memory for the
    read-ahead.
  - Found right in 1.0.0rc4: `PETAKIT5D_GPU_IO=read` and `off`, which avoid the fault there; an
    erosion; padded batches. Full spectra, `rl_method='simplified'` and the large-file
    deskew/rotation missed the same wait, but their kernels on a tile are so short that no run was
    wrong.
  - 1.0.0rc3 missed the wait too, but ran `decon_dataset` on full spectra only (6 of 6 decons
    right); earlier candidates didn't read this layout on the GPU.
- **The known limit:** the decon itself runs on CuPy's current stream, the legacy default stream.
  cpp-zarr measured that a copy on the legacy default stream waited until stuck nvCOMP work ended,
  so a truly hung nvCOMP call can still hold up the decon's own work. Moving the decon to a
  non-blocking stream of its own is a change of every kernel, copy and FFT plan in `rl_gpu`, not
  part of this decision.

### 6. Failures: keep, lose, fall back

`gpu.io.classify` decides for every failed GPU read or write:

- **An allocation error** (CuPy's out-of-memory error, the libraries' "could not allocate" or "not
  enough GPU memory"): the library's work is done, so the array is freed; a read gives back both
  libraries' buffers and reads on the CPU, a write frees CuPy's cached blocks and tries once more,
  then writes from host memory. Not sticky.
- **Work that may still run** (cpp-zarr's and cpp-tiff's 1.9 `GpuError.work_may_still_run`, the
  libraries' timeout texts "may still write into out", "may still read the data", "did not
  finish", "timed out"; and with the 1.8 libraries, which say nothing more, every other error):
  the read's `out` or the write's data is **kept for the life of the process**, and the library is
  **lost**: its GPU reads and writes are off for the process at once (in every mode, whatever a CPU
  read of the file gives), its streams are retired, and `release()` no longer calls into it (a
  buffer free can wait for the whole device). Texts may only add keeps, never free more. Why keep:
  a review showed on a V100 that a failed read's `out`, back in CuPy's pool while cpp-tiff's
  timed-out work still wrote into it, can put another file's voxels into a result.
- **Data at fault** (1.9: a plain `RuntimeError`): the CPU read of the same file decides; a file
  the CPU can't read either is damaged and the GPU read stays on, else it is off for the process.
- **A broken GPU path** (1.9: another error type; cpp-tiff 1.8.2's refusal while an earlier call's
  timed-out work runs): off for the process, one `GPUIOPathWarning`.
- **A bound:** after 4 kept arrays (`_MAX_LOST`, reads and writes of both libraries together) every
  GPU read and write is off for the process; `required` raises without calling the library.
- **What can't be contained:** after GPU work that truly hangs, any wait for the whole device
  (CuPy's pool flushes, a task's end, the other library's buffer frees, cuFFT's plans) waits for it
  without a limit. The port adds no wait of its own behind lost work, but such a process's GPU is
  not usable any more.

### 7. Memory

- **The libraries' buffers** (outside CuPy's pool) and pinned host memory stay between calls and
  are given back by `gpu.io.release()`: at the end of the outermost decon call that read or wrote
  on the GPU (`releases_after` on `rl_decon_file`, `decon_file` and `decon_zarr_block`, never
  between the files of one call), at a task's end, when the decon's memory check would fail
  otherwise, and after an out-of-memory error. A loop of direct `rl_decon_file` calls pays a
  release and new buffers per call (0.06-0.13 s, and the next first read 0.25 s instead of 0.10 s
  on an A100): the price of not leaving GiB of GPU memory behind a direct call.
- **A write's room is checked first:** the device's free memory, counting what CuPy's pool can
  give back (given back first when that makes room), against `write_need` = min(a x bytes + b,
  cap): cpp-zarr 14 x, 0.5 GiB, 6 GiB; cpp-tiff 0.25 x, 0.25 GiB, 2 GiB (the measurements below,
  with a margin). Without room the result goes to the CPU writer, with no attempt.
- **The block tasks' read-ahead** checks the driver's free memory (not CuPy's cached blocks, which
  the running decon reuses) against 5 x the batch plus 256 MiB (the tile and cpp-zarr's read
  buffers, about 3.6 x the tile; 6 x for MATLAB's layout, whose tile is read and then transposed
  into a second one, section 11); else the CPU read. A batch whose decon doesn't fit beside the
  GPU I/O runs again on the GPU with the GPU I/O off for the rest of the task (after one pool
  flush); one that doesn't fit with the GPU I/O off runs again after a pool flush. If the retry
  doesn't fit either, the task fails with a `GPUOutOfMemoryError` that keeps the original's
  identifier and names the batch and its size, as 1.0.0rc1's and MATLAB's task fails: a GPU
  task's batch is never deconvolved on the CPU (the user, 2026-12-10). The retry exists so that a
  batch that fit in 1.0.0rc1 still runs on the GPU once the GPU I/O's buffers are given back.

### 8. Fork and release

A forked child does no GPU I/O and makes no CUDA call for it: only the module's lock is renewed in
the child (the parent's streams and events stay referenced; destroying them would be CUDA calls),
and `release()` does nothing there (decision [0012](0012-fork.md)).

### 9. The files

Tiff results written from GPU memory are the CPU writer's files byte for byte (cpp-tiff encodes
the LZW strips with the CPU writer's encoder). Zarr results written from GPU memory have the CPU
writer's `.zarray`, chunk-file set and decoded voxels, and nvCOMP's chunk bytes (about 0.08% larger;
the same on Titan V, A100 and B200, run to run and process to process): the port compares zarr
outputs by voxels and metadata ([testing.md](../testing.md)), so this keeps what the port promises,
but it changes files on disk, and the user chose it as the default, with `read` to keep the
CPU writer's bytes ([0004](0004-io-bindings.md)).

### 10. How `auto` decides writes, and the read guard (2026-12-09)

**The cause first.** A first speed check found `auto` slower than `off` at 16 CPU threads on an
A100 (1.33-1.38 times `off`'s time per file). Probes traced it to one line of the port, not the
GPU path: the all-zero check of a tile in GPU memory
(`gpu.io.any_nonzero`, MATLAB's `any(a, 'all')`), which an earlier fix had made a
`cp.ReductionKernel` to one value, to avoid a full-size temporary. CuPy runs such a reduction in a
single block of threads: 0.446 s for the demo tile on an A100 in every file, whatever the data
and the threads, against 0.004 s before that fix. It is now a kernel over a grid of blocks (the
elements' bits, the sign bit masked for floating-point classes, NaN not counted since 2026-12-17
(section 11), a 4-byte flag; the first 65536 elements first), compiled by `gpu.kernels` as the decon's kernels are: 1.4-1.5 ms for the whole
tile, 0.06 ms for a usual tile whose first elements are nonzero. Views (transposes, steps, boxes)
are walked by their strides, without a copy. The out-of-memory fallbacks are as before. The
one-piece timings of section "Measurements" were taken before that fix and still hold.

**With the check fixed** the GPU reads and writes were faster than `off` in every steady-state
cell measured on the A100 (4, 8 and 16 threads; zarr and tiff in and out; the block task): 0.37 to
0.86 of `off`'s time on memory-backed storage, 0.52 to 0.90 with cold reads from network storage
(single runs on one node). Three cases still lost, all on the write side: zarr results on a
Titan V with 8 threads or more (1.00-1.18 times `off`), a call that writes one result at 16
threads (+0.16 to +0.41 s: the libraries' set-up at a call's first GPU write and the release at
its end), and in principle any GPU whose compression is slow against the host's cores. GPU reads
alone (`read`) were never slower than `off` in these runs (0.79-1.00). Timed later, two cases at 16
threads were: a block task of one batch on a Titan V (1.02-1.06 times `off`), and calls of one file
on an A100 server shared with other jobs (the second call of a process, 8 rounds on one GPU: 1.16
for zarr, 1.08 for LZW tiff). `auto`, which leaves such a result to the CPU writer, took 1.26 and
1.17 times `off`'s time there, as 1.0.0rc2's did (1.23 and 1.17).

**The write rule** (`gpu.io_rule.WriteRule`, one per library and process; asked by
`gpu.io.plan_write` before each decon, so that a result stays in GPU memory only when it is to be
written from there). For the next result it estimates the CPU way (the copy to the host at
8 GB/s plus the CPU writer: the median of this process's last 3 timings at this thread count,
before any `bytes / (threads x 1.3 GB/s)` for zarr and `0.35 GB/s` for LZW, a fast host's rates
so that the prior errs toward the CPU writer), the GPU write (the median of its last 3 steady
timings, taken after the host polled for the result's kernel; or a call's first write less the
library's set-up share of the one-time prior, 70% for cpp-zarr and 80% for cpp-tiff, at least 30%
of it; or a rate by compute capability where one was measured:
cpp-zarr 1.7, 5.9 and 16 GB/s on 7.0, 8.0 and 10.0; none for cpp-tiff, whose LZW is encoded on
the host), the one-time cost of GPU writes in a call (0.35 s for cpp-zarr, 0.30 s for cpp-tiff
until a first and a steady write and a release were timed; 0 once the call has written from GPU
memory) and the results the call still writes (`decon_file`'s files from this one on, a block
task's batches left, 1 for a direct `rl_decon_file` call). From GPU memory when `left x (c - g) x
0.9 > once`. A call that writes from GPU memory stays there while `g x 0.9 < c` (until its writes
take more than 1.11 times the CPU way), so noise never flips it. Without an estimate for the
GPU: the CPU writer, and one trial write from GPU memory per process once a CPU write was timed,
3 results or more are left and `left x GAIN_MAX x c x 0.9 > once`, i.e. the results left could
repay the one-time cost even at the most such a write was measured to save (`GAIN_MAX`: 0.25 for
cpp-tiff, whose GPU write still encodes LZW on the host and saved 7-22% of the CPU way on the
A100 and the Titan V at 4 and 16 threads; 1 for cpp-zarr). One line per library is printed at
the first decision and at each change.

**Block tasks.** A batch's write runs on the writer thread beside the next batch's decon. In a
task of `BLOCK_MIN_BATCHES` (3) batches or more on a GPU whose compute capability is in
`BLOCK_BY_PRIOR_CC` (7.0 and 8.0, where block tasks were timed), with `BLOCK_BY_PRIOR`, `auto`
writes the batches from GPU memory as `on` does, untimed; the task's batch count decides, not the
batches left. Shorter tasks (a file's remainder task: GPU block jobs get 20 batches a task) and
other GPUs, the B200 included until its block tasks are timed, follow the rule, with the batches
left; its overlapped loop plans a batch before the batch before it is written and timed (the
decisions come one batch later, and the plan after the trial stays on the GPU until the trial is
timed, `TRIAL_BRIDGE`). The writer thread's other host waits (the copy back of a batch the GPU
write declined) poll too. After a CUDA error CuPy's `Event.done` only stays False, so a poll asks
for the event's status as well and has `synchronize` raise the error: a failed kernel fails the
task, as a blocking wait does.

Bounds: a wrong prior costs at most one result's difference per process (the timing then replaces
it). A wrong timing of the one-time cost or of a call's first GPU write (a slow set-up or
release on a shared node) is bounded since 2026-12-17 (section 11): only the release at a decon
call's end is timed (a task's end, the memory check and the out-of-memory paths are not), and every
outermost decon call counts, with or without a GPU read; the lower median of the last 3 calls'
set-ups and releases counts, at most 3 x the prior; and after 3 calls that the timings alone kept
on the CPU writer (with the priors they would have written from GPU memory; a call that writes
from GPU memory starts the count again, calls the priors would also send to the CPU writer leave
it as it is) the oldest set-up and release, and a first write that has no steady one, are dropped.
So a one-off slow set-up, release or first write keeps at most 3 calls on the CPU writer that
would otherwise have written from GPU memory, and a cost that is truly high is timed again once in
4 such calls (before, one 3.9 s release, or one slow first write, kept a process on the CPU writer
to its end). The trial costs at most the set-up of the call's first GPU write plus one result's
difference, and is made only where the results left could earn the one-time cost back; without a
timing and without a prior the rule is `read`, which was slower than `off` only in calls with a
single read at 16 threads (a block task of one batch by 2-6%; a call of one file on a shared A100
server, above). In block tasks
of 3 batches or more on compute capability 7.0 and 8.0, `auto` is `on`: its bound there is `on`'s
measured behaviour (A100 and Titan V, 4 and 16 CPUs, tasks of 4 and 16 batches: 0.65-0.89 x
`off` on machines without other work; 0.71-1.06 on an A100 server shared with other jobs, where
1.06 was within the noise); tasks of 1 or 2 batches are left to the rule, as `on` would pay the one-time cost there
(up to +0.25 s, as for one-result file calls at 16 threads). A trial of the
rule (A100 and Titan V, 8 files) followed the better way in all 8 steady cells and was never
slower than `off` (0.42-1.00 of its time; one-file calls at most +0.04 s). The campaign that
measured `auto` against `off`, `on` and `read` on the A100 and the Titan V found two misses, fixed
on 2026-12-10 (below); the B200's cells are not measured.

**The two misses and their fixes (2026-12-10)** (cpp-tiff and cpp-zarr 1.9.0; "before" is the
rule without the fixes; all arms in one job, two `off` arms for the noise, synchronized timers,
data in memory-backed storage, nothing beside the jobs):

- *A 3-file LZW call at 16 threads on a Titan V was slower than `off`:* the trial (no cpp-tiff
  prior) came on the call's first file and paid the GPU write's set-up (0.10-0.13 s on a Titan V)
  for two results that could gain about 0.015 s each. The trial now needs the results left to be
  able to repay the one-time cost (`GAIN_MAX`). A measured cpp-tiff prior by compute capability
  was not chosen: the GPU write still encodes LZW on the host with the call's threads (A100: 1.49 s
  at 4 threads, 0.42 s at 16), so a per-GPU rate doesn't describe it. Titan V, 3 places:
  before 1.058-1.062 x `off` (slower in 3 of 3), after 1.008-1.036 (same in 3 of 3), the CPU
  writer throughout; at 4 threads the trial still runs and `auto` stays 0.90-0.91 x `off`.
- *The A100's block task was slower than `on`:* the writer thread's host wait for a batch's kernel
  (CuPy's `Event.synchronize` on an event without the blocking-sync flag) slowed the next batch's
  decon from 1.11 to 1.29-1.32 s at 4 threads and from 0.77 to 0.99-1.07 s at 16 (block-task
  timelines); polling with 0.5 ms sleeps instead brought it to 1.07 s and 0.84-0.85
  s (measured). A microprobe of a CuPy FFT loop and of a Python loop beside a waiting thread on a
  Titan V showed no slowdown, so the GIL and a starved core are unlikely; the cause
  itself was not found [inferred: in how the driver serves the real decon's calls beside a
  spinning wait]. At 16 threads the last batch was also CPU-written: the batches' GPU writes, timed
  beside the next decon, took 0.47 s against 0.07 s alone, while the CPU way had only its prior.
  Block tasks of 3 batches or more on 7.0 and 8.0 now write their batches as `on` does, untimed
  (tasks of 1-2 batches, and the B200 until timed, follow the rule). A100,
  3 GPUs: `auto`/`on` 0.99-1.01 at 4 and 16 threads (before: 1.03-1.05 and
  1.12); Titan V (batches of 256 x 512 x 512): `auto` 0.79-0.89 x `off`, as `on` (before, at 16
  threads 0.97-1.00, with mostly CPU-written batches).

**What it costs.** Which zarr results carry the GPU compressor's bytes depends on the timings, so
it can differ between runs and within a dataset; voxels and metadata are always the CPU writer's
(section 9). `read` and `off` are the reproducible choices; `on` writes the GPU compressor's bytes
as a rule, but a result without GPU memory for its write (the memory check of section 7), after
a failed GPU write or after a repeated allocation error is the CPU writer's, so on a GPU of
12-16 GB its zarr bytes too can differ between runs. The user decided on 2026-12-10 that `auto`
may (U2), with the speed campaign's numbers (A100, 4 threads: 0.48 s per zarr file against 1.04 s
with zarr by the CPU writer); `gpu.io_rule.DETERMINISTIC_ZARR = True` would make `auto` write
every zarr result with the CPU writer (one printed line) while LZW tiff results, the CPU
writer's bytes either way, keep the rule.

**The read guard** (`gpu.io_rule.ReadGuard`): while GPUDirect Storage is in use
(`gpu.io_rule.gds_in_use`, cpp-zarr 1.9.0's rule: `CPPZARR_GDS` set and not empty with C's `atoi`
of it not 0, else `/proc/driver/nvidia-fs/version` readable; cpp-zarr also needs cuFile to load,
which the port can't see, and has no call that reports it), cpp-zarr's GPU reads are timed;
two in a row longer than 3 times the CPU read's estimate (`bytes / (threads x 0.7 GB/s)` plus the
upload at 8 GB/s) plus 0.3 s send its reads to the CPU for the process (one line; under `auto`,
`on` and `read`, not under `required`). The bound is 0.89 s for the demo tile at 16 threads; a
read-ahead beside the decon took 0.2 s on an A100. Other reads are not judged: the estimate is a
decode rate, and on slow storage a CPU read is as slow as the GPU read, so judging them would
turn GPU reads off for nothing. It is there for GPUDirect Storage:
cpp-zarr reads with cuFile where the nvidia-fs driver is loaded (`CPPZARR_GDS` overrides),
which removes the host file read but reads past the page cache, so it can help cold reads from
fast storage and hurt files in the page cache. No GPU node here has the driver, so nothing of it
is measured; the self-test's `"io_rule"` block shows the driver and the setting.

### 11. Zarr arrays in MATLAB's layout, and the host's all-zero check (2026-12-17)

**Why.** The decon of MATLAB-written zarr (`[ny, nx, nz]`, order F: what MATLAB PetaKit5D's
stitching writes, and so the input of a mixed MATLAB and Python pipeline) read on the CPU, with a
transposing pass into `(z, y, x)`, the copy to the GPU and the host's all-zero check. A profile of
a large-file in-place decon of a real stitched timepoint (A100, 4 CPUs, 14 batches of 1024 x 1024
x 767 plus border a channel) found MATLAB-written input slower than the same voxels written by
the port (native layout, read on the GPU): 24.9-27.1 s a channel against 23.0-23.6 s, and the host's all-zero check 0.31 s
a batch where a batch's first 65536 elements were zero: it then compared the whole batch with 0
into a full-size temporary.

**The read.** cpp-zarr's GPU read fills a Fortran-ordered `(ny, nx, nz)` CuPy array in order F
(`read_zarr(order="F", out=, stream=)`): the transposed view of a C `(nz, nx, ny)` buffer taken
from the read's stream's part of CuPy's pool, as a native read's `out` is. Each z plane is then
turned around on the GPU into a new C `(nz, ny, nx)` array, on the same stream, by a kernel
compiled by `gpu.kernels` as the decon's are (`gpu.zarr.swap_planes`: 32 x 32 tiles through
shared memory, the elements' bits copied as unsigned integers of their size, so every value
(NaN payloads, -0, subnormals) is the CPU read's); the buffer goes back to the pool behind the
kernel. Boxes `(z0, y0, x0, z1, y1, x1)` are read as `(y0, x0, z0)`-`(y1, x1, z1)` of the file.
The read stream's event then orders the decon after the transpose, as after a native read; a
read-ahead waits for its transpose by polling an event (as the block writer waits), so its tile is
whole when it is handed over, as a native read's is when cpp-zarr returns. Everything else is the
native read's: the rule, the switch, `required`'s error, the classification of cpp-zarr's
failures (a failed read keeps the C buffer it read into), the read guard and the bound. The
result goes on as a `DeviceTile` of the native read's shape, so no decon code changed.

**Its own fallbacks.** No GPU memory for the transposed tile: the CPU read of that file (not
sticky; `required` raises `GPUZarrReadError`). Any other failure of the transpose (its kernel's
compile or launch): MATLAB-layout arrays are read on the CPU for the rest of the process, with
one printed line (`required` raises); native arrays keep their GPU reads.

**Memory.** The transpose holds the tile twice for one kernel. The block tasks' read-ahead asks
for 6 x the batch plus 256 MiB of free memory for MATLAB's layout instead of 5 x; a read at a
batch's or file's start is not checked, as before (an out-of-memory error reads on the CPU). The
one-piece decon's read-ahead needs room for the decon twice over (76 bytes a voxel for OMW), so
the transpose's 2 bytes a voxel more (uint16) is within it.

**The host's all-zero check** (`decon.rl_file._any_nonzero`, MATLAB's `any(a, 'all')` before
the decon of data in host memory) now reads the array in memory order by pieces (`p != 0` and
`p == p` for floating-point and complex classes, `ndarray.any` for the others), the first 65536
elements, then pieces that double up to 1 M elements, and returns at the first nonzero piece:
no full-size temporary, and a batch whose data start after its first planes costs what it reads
up to them. An all-zero array is still read whole (about 2.5 times faster than before, without
the temporary). Views are walked by slabs of their first axis, never copied. A tile in GPU
memory keeps the GPU check of section 10.

**MATLAB's NaN rule** (a fix against 1.0.0rc2). MATLAB R2024b's `any(a, 'all')` ignores NaN:
`any(NaN)`, `any([0 NaN])`, zeros with one NaN, `any(complex(NaN, 1))` and `any(complex(1, NaN))`
are all 0; -0 is 0; subnormals and Inf are 1 (measured, Update 5). 1.0.0rc2 counted NaN in both
checks (the host's `a != 0`, the GPU kernel's bits), so a single or double input of zeros and NaN
(a file, or a block batch outside the sample of data with a NaN background) was deconvolved,
where MATLAB's `RLdecon` returns it as it is; the background subtraction makes the NaN 0, so the
result was all zeros. Both checks follow MATLAB now: the host's as above, the GPU kernel by an
element's masked bits not 0 and not above Inf's (a complex element as a pair: a part nonzero and neither part NaN),
and its host fallback as the host's. The oracle cases `file.nan_data_single` and
`file.nan_data_double` (`RLdecon` of zeros with one NaN, single and double, single results) hold
MATLAB's results.

**Measured** (synthetic skewed stacks, uint16, the first planes empty; OMW, 2 iterations, edge
erosion 12; 4 CPUs; files in memory-backed storage; all arms in one job on one GPU, a process and
a data copy each, rotating order, two `off` arms for the noise, the first call of each arm
discarded, the device synchronized before each timer stops; medians of 4 rounds, as times
`off`'s). `off` is this build's (with the new host check), so the 1.0.0rc2 column compares rc2's
`auto` with this build's `off`, not with rc2's. Before the NaN rule and the write rule's fixes
of this section. The A100 is one GPU of one node, three runs within 25 minutes, the last two
beside another user's 7-GPU job; the Titan V runs were on two nodes, two of them beside other
GPU jobs:

| cell | GPU, runs | A/A | `auto` | 1.0.0rc2's `auto` | `auto`, native input |
|---|---|---|---|---|---|
| block task, 767 x 3072 x 1441, `batch_size` (1024, 1024, 1024): 6 batches | A100, 3 | 0.3-1.5% | 0.83-0.88 | 0.88-0.93 | 0.84-0.86 |
| block task, 256 x 1536 x 1024, (256, 512, 512): 6 batches | Titan V, 3 | 0.4-1.1% | 0.90-0.94 | 0.91-0.95 | 0.90-0.95 |
| `decon_file`, 4 files of 500 x 1800 x 512 | A100, 3 | 0.6, 10.9, 13.1% | 0.51, 0.85, 0.54 | 1.05, 0.69, 0.76 | 0.50-0.54 |
| `decon_file`, 4 files of 200 x 1800 x 512 | Titan V, 3 | 0.2-2.7% | 0.82 | 1.08-1.09 | 0.81-0.83 |

In these cells (uint16, OMW, 4 CPUs) no median of `auto` was slower than `off`. Against rc2's
`auto`: faster in the A100 block task (0.91-0.97, 3 of 3 runs) and the Titan V file cell (0.75,
3 of 3), equal in the Titan V block task (its 134 MiB batches' CPU read was hidden by the reader
thread), and in the A100 file cell faster in 2 runs (0.48, 0.71) and 1.23 times slower in the
third: there `auto`'s write rule timed a one-time cost of 3.88 s once (a release of about 3 s,
beside the other user's job) and kept the CPU writer for the rest of the process. That run was
explained, not rerun; the write rule is fixed (section 10: the one-time cost from the lower timings,
capped, aging out). MATLAB-layout input took what native input took (0.98-1.02) in 11 of 12
runs. Voxels were identical in every arm. These numbers size the change; they are not release
benchmarks (one A100, shared).

Rerun with the fixes of this section (the same method, the same A100 of the same node, three runs
within 30 minutes; the first started with the node to itself, the other user's 7-GPU job came
during it and ran beside the next two; no other A100 was free): block task `auto` 0.84-0.88 x
`off` (A/A 2.8-3.4%), 0.94-0.96 of rc2's `auto`, native input 0.83-0.85; `decon_file` `auto`
0.50-0.53 x `off` (A/A 1.3-8.0%), 0.68-0.71 of rc2's `auto`, native input 0.52-0.54. The write
rule kept every process on the GPU writer (that code forgot its one-time timings at every
release, so this says little about the rule; the block task's writes are by prior on 8.0, and no
file run printed a change of decision). MATLAB-layout against native input 0.95-1.02, but one
block run at 1.06 (A/A 3.0%; one round 1.33 x `off`). Still one GPU of one node: not release
numbers.

Checked before the release at three places (2026-12-19 and 20; the same cells and method, 5 rounds;
the build that also pads the OMW FFT domain, parity row DC2, with `fft_padding='none'`, as the
figures above were measured; three A100 80 GB GPUs on two machines, one PCIe and two SXM4, each
beside other jobs' GPU work): block task `auto` 0.82-0.84 x `off` (A/A 0.5-3.6%), 0.86-0.93 of
rc2's `auto`, native input 0.83-0.86; `decon_file` `auto` 0.51-0.55 x `off` (A/A 0.2-3.6%),
0.72-0.73 of rc2's `auto` on the two SXM4 GPUs and 0.59 on the PCIe one, where rc2's arm was slower
in every round (cause not found), native input 0.52-0.56. MATLAB-layout against native input
0.96-1.02. `auto` was faster than `off` and than rc2's `auto` in both cells at all three places.
The noise between arms is larger than the A/A pair on the PCIe GPU: in the file cell `auto` and the
arm with DC2's default padding do the same work (the 500 x 1800 x 512 tiles are not padded), yet
differed by 16% there (0.5% on the SXM4 GPUs). There the write rule also sent one result to the CPU
writer in one call of three arms: rc2's, and this build's with native input and with the default
padding; the next result was written from GPU memory again. A slow timing in a process's first
calls can still do that; the rule above only keeps it from lasting. Against the one-GPU figures
above, the block task gained a little more (against `off` and rc2) and the file cell a little less;
these three-place ranges are the ones to quote. With DC2's default padding the block task's batches
are padded and took 0.61-0.67 of `auto`'s time without it (0.50-0.56 x `off`).

### 12. The large-file deskew and rotation on a GPU (2026-12-21)

An option of the block tasks (`deskew_rotate_block`'s `use_gpu`, from `gpu_job` of
`deskew_rotate_zarr` and `deskew_rotate_dataset`), off by default: `deskew_rotate.gpu`.

- **The same bits.** The CPU path of such a block is one kernel (`cpp/deskew/ml/skewed_warp.hpp`).
  Its coordinates and interpolation grid are computed on the host in double, as there
  (`kernels.deskew_gpu.warp_tables`, the same for every row), and its sums on the GPU in single,
  without fused multiply-adds. The CPU's SIMD code adds the four terms of a voxel in pairs in the
  first `floor(n / 16) * 16` of a line's `n` rows and from left to right in the rest, once for the
  lines of the input and once for those of the result. The GPU kernel takes each row's number in
  both lines and does the same, so that a batch can be computed in parts or from a slab with only
  the rows it needs. It is an exact copy, not a tolerance: no parity row.
- **Scope:** what that kernel does (uint16 to uint16, linear, no resampling, no z flip, the x step
  above the threshold). Another case is the CPU path's.
- **A failure is finished on the CPU,** unlike a decon batch (section 7): the CPU path gives the
  same voxels and takes no more memory than the job asked for (the estimate stays the CPU's).
- **No write rule:** section 10 weighs a write against the CPU writer beside a decon that runs
  either way. Here the option is asked for, and `read` keeps the CPU writer.
- **A reader thread and two writer threads,** each writer with a stream of its own (section 5) and
  each with all the task's threads. Parts share no chunk. The threads have no initializer: a CUDA
  error there would end the thread and leave the task waiting for it; each job makes the device
  current itself, where its errors are caught.
- **All-zero chunks** are left out of the result by the CPU and the GPU writer alike
  (parity F11), and the file of a chunk that is now all zero is removed; blocks share no chunk.

## Measurements

Single runs on shared nodes unless said; they size the gains and are not benchmarks.

**Correctness** (published cpp-tiff 1.8.2 and cpp-zarr 1.8.4, nvCOMP 6.1.0.15, `required` with
both libraries' strict modes, `CPPZARR_GPU_TIMEOUT=600`): the `-m gpu` suite passed on the A100
(822 tests), B200 (818) and Titan V (817), and on two A100s in one job. `off`, `read` and
`required` gave the same files on 13 `decon_file` setups for zarr and tiff inputs and results,
on `decon_bbox` and on the in-place large-file decon (OMW and simplified, edge erosion 0 and 3):
tiff, text and MAT files byte for byte (a MAT header's time and platform aside), zarr `.zarray`,
chunk-file sets and voxels equal, and `read`'s chunk bytes equal to `off`'s. GPU reads equal CPU
reads over tiff compressions, layouts, predictors and byte orders. A build of cpp-zarr 1.9.0's GPU
code passed the same suite (823), and a real `GpuError` was classified by its class; with nvCOMP
turned off, `auto` made no GPU zarr read or write and gave `off`'s results.

**One-piece decon, steady-state file** (A100, 4 CPUs, files in memory-backed storage, 4 whole demo
tiles, OMW 2 iterations, 2 rounds; `off` -> `required`):

| input -> result | `off` | GPU reads and writes |
|---|---|---|
| zarr -> zarr | 1.26 / 1.30 s | 0.50 / 0.49 s |
| tiff -> tiff | 3.04 / 2.84 s | 1.94 / 1.92 s |
| tiff -> zarr | 1.61 / 1.51 s | 0.49 / 0.49 s |
| zarr -> tiff | 2.56 / 2.58 s | 1.89 / 1.87 s |

The GPU tiff read alone (before the writes): 2.52 s per file against 3.18-3.25 s, the read ahead
0.13-0.21 s against 0.62-0.68 s on the CPU. Voxel hashes equal in every cell.

**Block tasks** (A100, 4 CPUs, a 1000 x 1800 x 512 uint16 zarr, OMW 2 iterations; device memory
polled every 20 ms):

| | `off` | `required` |
|---|---|---|
| task, `batch_size` (512, 1024, 512): 4 batches | 6.86 / 6.60 s | 6.13 / 6.35 s |
| steady batch | 0.73 s | 0.55-0.65 s |
| task, `batch_size` (1024, 1024, 1024): 2 batches | 6.19 s | 4.96 s |
| device memory peak, (512, 1024, 512), measured again on the final build | 9.6 GiB | 21.5 GiB |
| device memory peak, (1024, 1024, 1024) | 16.8 GiB | 22.8 GiB |

The batches are bound by the decon's own GPU work (about 0.5 s per batch with its border), not by
the reads and writes: the write waits 0.28-0.35 s for the batch's kernels, and cpp-zarr's write
itself takes 0.07-0.18 s.

**Peaks of the one-piece decon** (A100, the demo tile as zarr, 460.8 Mvoxel; device bytes per
voxel; the decon's memory check counts 38 for OMW and 42 for RL):

| | read on the host | GPU read, buffers given back | GPU read, buffers kept | and the result written from GPU memory, buffers kept |
|---|---|---|---|---|
| OMW | 30.05 | 30.20 | 37.19 | 40.83 |
| simplified | 34.06 | 34.20 | 41.19 | 42.72 |

With both libraries' buffers kept the peak passes the memory check's figure by up to 2.8 bytes per
voxel; the check gives the buffers back before a decon that would not fit, and a write whose
buffers don't fit gives back and retries once (section 7). A near-capacity sweep (free memory set
just above the decon's need) completed every file on the GPU and every block task with `off`'s
voxels. With the tiff read alone the peaks stayed within the check (A100 OMW 32.24, Titan V's
250-plane tile 34.20).

**What a write leaves behind** (each size in a fresh process, one write of a uint16 result; the
device memory the library holds afterwards):

| result | cpp-zarr: A100 / B200 / Titan V | cpp-tiff (all three) |
|---|---|---|
| 64 x 512 x 512 (32 MiB) | 984 / 1278 / 530 MiB | 2-4 MiB |
| 256 x 1024 x 512 (256 MiB) | 3078 / 3664 / 2170 MiB | 2-4 MiB |
| 500 x 1800 x 512 (879 MiB) | 4186 / 4772 / 3282 MiB | 4-6 MiB |
| 1000 x 1800 x 512 (1.76 GiB) | 4558 / 5144 / 3650 MiB | 4-6 MiB |

After a read of the demo tile cpp-zarr keeps about 3.1 GiB, cpp-tiff about 1 GiB (LZW).

## Consequences

- The default can change zarr results' chunk bytes (not their voxels or metadata), and under
  `auto` which results do depends on the timings (section 10); `read` and `off` keep the CPU
  writer's, `on` the GPU compressor's wherever the write can run. Tiff files are unchanged.
- More GPU memory while a call runs and between the files of a call: GiB of the libraries'
  buffers outside CuPy's pool, and in block tasks a peak about 6 to 11 GiB higher in the measured
  settings; pinned host memory (about 0.3 GiB for a cpp-zarr read of the demo tile) counts in a
  job's memory.
- nvCOMP decides whether zarr goes through the GPU; from 1.0.0rc2 the `gpu` extra installs it on
  Linux x86-64 (through the libraries' `[gpu]` extras), the only platform of the port's GPU I/O.
- A failed GPU read or write costs that library's GPU path for the rest of the process (with the
  1.8 libraries, which can't say that their work ended, a damaged or truncated input did too).
- Linux only, as the libraries' GPU paths; macOS and Windows read and write on the CPU.

## Alternatives considered

- **Off by default (opt-in):** no gain for users who don't know the switch; the results are the
  same, so the user chose on by default.
- **`read` as the default** (no change of zarr bytes): gives up most of the gain for zarr results,
  where the write was half the time; kept as a value.
- **A `gpu=` parameter** on the decon functions: a new parameter in the registry and the MATLAB
  mapping for what is an execution choice; the switch is enough, as for the FFT backend.
- **Two independent modules for tiff and zarr:** a tiff tile and a zarr tile read ahead share the
  read-ahead stream's part of CuPy's pool and its fence; two copies of that state would not order
  each other's reuse. One shared module (`gpu.io`) and one per format.
- **Freeing a failed read's `out`:** rejected (section 6).
- **Releasing the libraries' buffers after every file:** costs about 0.2-0.3 s per file; they are
  kept within a call.
- **A host-side wait before the next read-ahead** instead of the GPU-side fence: the host would
  wait for the decon's kernels before it reads the next file.
- **nvCOMP as a requirement of the port's own** (`nvidia-libnvcomp-cu12` in the `gpu` extra): two
  definitions to keep in step; the libraries' `[gpu]` extras were taken instead (from 1.0.0rc2),
  limited by a marker to Linux x86-64, though their range admits nvCOMP versions no port test ran.
- **For `auto`'s writes (section 10):** a fixed table by GPU class, threads and files
  (reproducible, but the crossover depends on the host's cores as much as on the GPU: about 9
  threads on the Titan V node, 40 on the A100 node, and the table says nothing for GPUs not in
  it); the fix alone with `auto` writing wherever it can (1.06-1.18 times `off` on a Titan V from 8
  threads, +0.2-0.4 s for one-file calls at 16 threads, unbounded on slower GPUs; kept as `on`);
  timings kept per host in the cache folder with a calibration command (one-file tasks would start
  informed; more state, later).

## What is left

- **A GPU lock file.**
- **The B200's cells** (section 10): its block tasks were not timed, so compute capability 10.0
  joins `BLOCK_BY_PRIOR_CC` only once they are.
- **Timings kept per host** (the cache folder) and a calibration command, so that one-file tasks
  start informed (up to 0.2 s a task at 4 threads on an A100).
- **GPUDirect Storage reads**, measured on a node with `nvidia_fs`; the read guard's bounds are
  judgment until then.
- **The decon on a non-blocking stream of its own** (section 5's limit).
- **A tighter write estimate** (per result size, per GPU model, and not asking again for buffers a
  library already holds): today a write can go to the CPU writer although it would have fit.
- **Block tasks:** a batch's time is the decon's GPU time; a further gain needs a shorter decon or
  no host synchronization at a batch's start (the all-zero check's read of its flag).
- **Speed numbers for section 11 on a B200.**
- **MATLAB's layout straight to the kernels** (section 11): the decon's kernels work on MATLAB's
  layout inside (`kernels.decon_gpu`, layout `"matlab"`), so a tile read in order F is already
  their internal array; handing it over as such would save the transpose here and theirs. A
  change of the decon call (`rl_gpu`), not of the read.
