# User guide

PetaKit5D-Python is the Python port of PetaKit5D: deskew and rotation, deconvolution, stitching, the
conversions and tools, the microscope pipeline, point detection and tracking, SIM reconstruction
and the cluster job framework, with MATLAB's results and MATLAB's files on disk. This guide
covers:

- [install.md](install.md): the package from PyPI or from source, the optional extras
  (`figures`, `n5`, `formats`, `basic`, `imaris`), the GPU packages, and the CPU FFT backends
  with FFTW's GPL note;
- [imaris.md](imaris.md): the Imaris conversion (the `imaris` extra);
- [examples.md](examples.md): the Python versions of the MATLAB demos, and how to run them on
  the demo datasets;
- [cluster.md](cluster.md): running on a Slurm cluster with a cluster configuration file;
- [gpu_io.md](gpu_io.md): the GPU deconvolution's reads into GPU memory and writes from it, how
  the default decides the writes, and `PETAKIT5D_GPU_IO`, which sets or turns them off; the
  large-file deskew and rotation on a GPU (`gpu_job`);
- coming from MATLAB, the GUI or PyPetaKit5D: [../migration.md](../migration.md).

The pipeline's stitching (`automatic_processing` with `stitch=True`) is the quick look during
acquisition, without registration and blending; `stitch_dataset` makes the final volume
([stitching.md](stitching.md)). For data that is complete, call the pipeline with `streaming=False`.

## Three ways to call a function

Every user-facing function is declared once, in the parameter registry, and can be called in
three forms. [MATLAB_MAPPING.md](../MATLAB_MAPPING.md) lists each function by its MATLAB name with
its Python name and parameters.

**1. The Python API** (snake_case names, Python values):

```python
from petakit5d.deskew_rotate import deskew_rotate_dataset
from petakit5d.tools import crop_dataset

deskew_rotate_dataset(
    ["/mnt/projects/embryo_2024/"],
    xy_pixel_size=0.108,
    dz=0.3,
    skew_angle=32.45,
    deskew=True,
    rotate=True,
    dsr_combined=True,
    channel_patterns=["CamA_ch0"],
    save_16bit=True,
    parse_cluster=False,
)
# the box is (z0, y0, x0, z1, y1, x1), 0-based and end-exclusive
crop_dataset(
    ["/mnt/projects/embryo_2024/"],
    (100, 200, 100, 400, 1200, 412),
    result_dir_name="Cropped",
    parse_cluster=False,
)
```

On Linux, run `export NUMPY_MADVISE_HUGEPAGE=0` before you start a Python that computes in its own
process, as here (`parse_cluster=False`): without it, making large arrays can stall for seconds to
minutes on a busy machine ([platforms.md](../platforms.md), "Known problems").

**2. MATLAB's names and values** (`petakit5d.matlab`), as a MATLAB script or PyPetaKit5D calls
them: name-value pairs with MATLAB's parameter names in any case and unique prefixes, or keyword
arguments, and inputParser's errors:

```python
from petakit5d import matlab

# the box is MATLAB's [ymin xmin zmin ymax xmax zmax], 1-based and inclusive
matlab.XR_crop_dataset(
    "/mnt/projects/embryo_2024/",
    [201, 101, 101, 1200, 412, 400],
    "resultDirName",
    "Cropped",
    parseCluster=False,
)
```

**3. The command line:** `pk5d <function> ...` takes the Python names and values (JSON);
`pk5d-master <MATLAB name> <strings>` takes the strings the compiled MATLAB master takes, for
the GUI and scripts ([cli.md](../cli.md)). `pk5d doc <function>` prints a function's parameters,
defaults and MATLAB names.

## Values: Python's or MATLAB's, depending on the layer

| | Python API, `pk5d` | `petakit5d.matlab`, `pk5d-master`, config and parameter files |
|---|---|---|
| volumes | NumPy `(z, y, x)`, C order | (passed as files) |
| boxes | `(z0, y0, x0, z1, y1, x1)`, 0-based, end-exclusive | `[ymin xmin zmin ymax xmax zmax]`, 1-based, inclusive |
| sizes and per-axis vectors (block, batch, border sizes, resample factors) | `(z, y, x)` | `[y x z]` (or what MATLAB takes for that parameter) |
| parameter names | `xy_pixel_size`, `dsr_dir_name`, `save_16bit` | `xyPixelSize`, `DSRDirName`, `save16bit` |
| defaults | MATLAB's, but the deconvolution's method and iterations (DC3), FFT domain (DC2) and, for OMW, GPU spectra (DC4) | the same as the Python API |

The registry converts between the two forms at the layer's edge, so a parameter file written by
the port holds MATLAB's values, as MATLAB writes them. Details: [conventions.md](../conventions.md).

## Results

The port's outputs are MATLAB's bit for bit on Linux x86-64 with the exact FFT backend (FFTW
libraries built elsewhere, [install.md](install.md)), apart from the exceptions listed in
[parity/index.md](../parity/index.md). With the default and supported (permissive) FFT backend,
results of FFT-based steps differ in the last bits, within the tolerances of record 0006. The
port's own arithmetic gives the same bits on Linux, macOS and Windows; where it calls the C library
or NumPy the last bits can differ (double-precision FFTs on macOS by up to 5 ulp, point
detection's Anderson-Darling statistics on Windows by up to 8.3e-13 relative):
[platforms.md](../platforms.md).

Some functions take parameters MATLAB doesn't have (marked Python-only in `pk5d doc`), among them
`num_threads`, the threads of the call, `out`, an array to reuse for the result where a function
is called frame after frame, and the deconvolution's `fft_padding` (below).

**The OMW deconvolution's FFTs are padded by default.** Every deconvolution function
(`decon_dataset`, `decon_file`, the large-file functions, `rl_decon_file`, `decon_lucy`,
`decon_lucy_omw`; CPU and GPU) takes the Python-only `fft_padding` (`'fftPadding'` in the
MATLAB-name layer and on the command line). `'mirror'` pads the data at the high end of each axis
whose size has a prime factor above 13 to the next size whose prime factors are 2, 3, 5 and 7, with
their mirror image, runs the
iterations on that size and crops the result back. It is the default for OMW (the lab's method);
RL ('simplified', MATLAB's wrappers' default method) keeps MATLAB's result unless you pass
`fft_padding='mirror'`. The padded decon is faster on an A100 and on the CPU (by about 10% on
average in a benchmark sweep), about even on a Titan V. Its GPU memory is a few percent more than the unpadded
call's on half spectra (OMW's default, below; up to about 1.65 times it where the padded y and x are both odd), and 0.80-1.28 times it on MATLAB's full ones: a block batch sized close to the GPU's memory can fail,
with an error that names `fft_padding='none'` and a smaller `batch_size` as the remedies. The result differs
from MATLAB's near the data's ends: with OMW and 2 iterations by less than a change of the batch
size does; with RL and many iterations by more, also at the seams between a large file's batches;
with many iterations on data that have signal up to their ends throughout (the widefield demo's
20-iteration OMW: about half the voxels, relative L2 0.18) (parity row DC2,
[parity/decon.md](../parity/decon.md)). `'none'` gives MATLAB's FFT domain: pass it
(for OMW on a GPU with `gpu_spectra='full'`, below) where results must match MATLAB's, for example to compare with results MATLAB made.

**The deconvolution's default method is OMW with 2 iterations.** The decon functions default to
`rl_method='omw'` (MATLAB's wrappers: `'simplified'`), and `decon_iter` defaults by the method: 2
for OMW, 15 for 'simplified' and 'original'; a value you give always wins, and the other OMW
parameters keep MATLAB's defaults. With the padding above, a call that names neither runs OMW with
2 iterations on the padded FFT domain. For MATLAB's result pass `rl_method='simplified'`,
`decon_iter=15` and `fft_padding='none'`; to `rl_decon_file` (MATLAB's RLdecon, whose default
method is 'omw') `decon_iter=15`, `fft_padding='none'` and
`gpu_spectra='full'` (parity row DC3,
[parity/decon.md](../parity/decon.md)).

**On a GPU, OMW runs on half spectra by default**, and empty voxels beside the data can be
filled (Python-only options of `decon_dataset`, `decon_file`, the large-file functions and
`rl_decon_file`):

- `edge_fill='lines'` or `'mean'` (`'edgeFill'`; also `decon_lucy`, `decon_lucy_omw`; methods 'omw'
  and 'simplified'): for volumes with empty voxels (0) beside their data, like stitched ones. The decon
  takes them for darkness, and the first tens of voxels inside the data come out too bright (up to
  about three times in a volume looked at), then too dark, then too bright again: in generated data
  OMW's defaults made a false bright band of 1.5 to 1.9 times the true light 13 planes inside an empty
  end of z. Such a band looks like structure and can break a segmentation there.
  `'lines'` fills them at all edges and in gaps between tiles, up to the PSF's reach, from the data at
  both ends of the lines through them (along the PSF's slant, then y, then x), and pads the volume's
  ends, which have the same error. It does so for data without empty voxels too, which costs larger
  FFTs. The first 3 voxels at an edge stay uncertain. The x batches, the memory and the warning about
  real zeros are those of `'mean'`, described next. In a call that subtracts no background
  (`background=0`) `'lines'` takes all zeros for real ones and only pads, with a warning: give the
  data's own offset if they have one (100 for camera data, 1 after a flat-field correction with
  `const_offset` 1). With a background above 0 a solid band of real zeros is taken for empty, along
  every axis: leave it off for an object with exact zeros around it. The pads take the data at the
  volume's ends to go on: for an object that ends there leave it off too, or 20 empty voxels around it.
  `'mean'` repairs the x edges only: the empty voxels beside a row's data are filled
  with the row's mean near its edge before the iterations, x is padded, and the filled voxels
  are 0 in the result. The large-file functions take x as one batch where that has at most 1.5 times
  the voxels of a usual batch; it then needs up to 1.5 times the memory of the decon without the
  option (on half spectra up to about 2.2 times where the FFTs' y and x are both odd). For a volume of 767 x 7147 x 1441 voxels with batches of 1024, about 33 GiB of GPU memory
  are estimated with the fill on half spectra (OMW's default), 48 with the fill on full ones and 35 on
  full ones without it (estimates, not measurements): on GPUs of 40 and 48 GB use it on half spectra. The batches, and what is filled, follow from the data and the call: neither the
  memory nor the GPU, nor whether the CPU or a GPU deconvolves, changes them. Leave it off where
  zeros are data at the edge of the field of view (a background subtracted and clipped earlier):
  scattered zeros are recognized, and the data are then padded only, with a warning, but a solid
  band of real zeros is not. Files without empty voxels at their x edges, like single tiles, are
  deconvolved as without it
  (parity row DC5).
- `gpu_job=None` (`decon_dataset`'s default; `[]` for `'GPUJob'`): with Slurm jobs the CPU, as MATLAB's
  default; without them the call takes a GPU by itself if its largest file or batch fits in the GPU's
  free memory, the GPU passes a short check, no other process keeps it busy, and the call is large
  enough for the GPU's start to pay (parity row DC11). One printed line says what was taken and why;
  `gpu_job=True` or `False` decides instead. The GPU's voxels can differ from the CPU's by 1 count, so a
  dataset with results goes on where they were made (a warning says where it can't). Give `gpu_job` where
  a run must repeat bit for bit: the choice depends on the machine and on who else uses its GPU.
- `gpu_spectra='half'` (OMW's default, off for 'simplified'; `'gpuSpectra'`): the GPU decon's FFTs on half spectra, with half the FFT
  work and at most sizes 13 to 32% less GPU memory; the results' last bits differ from those with
  `'full'`, which gives MATLAB's bits (2 to 34 uint16 voxels in a million by 1 count with 2 iterations, more in
  very bright data and with many iterations; parity row DC4). `decon_lucy` and `decon_lucy_omw` don't take it:
  called directly they run on MATLAB's full spectra on a GPU, OMW too, unless `use_mex=True`.

A dataset's `parameters.json` names what they do where it isn't MATLAB's way (`fftPadding`,
`edgeFill`, and `gpuSpectra` of a GPU call), after MATLAB's parameters, and the job logs say what ran. A
dataset resumed with another setting keeps the files it finished and makes the others with the new
one, with a warning, so name the setting a run started with.

Process pools (`multiprocessing`, `concurrent.futures.ProcessPoolExecutor`) can use the `fork`
start method (Linux's default before Python 3.14) on Linux: the workers' kernels, reads and writes
run as in the parent ([decisions/0012](../decisions/0012-fork.md); macOS and the limits:
[platforms.md](../platforms.md#known-problems)). Import `petakit5d` before cpp-zarr and cpp-tiff in
every process, and before the pool starts its workers: a process forked while their OpenMP
runtime was loaded can't use a team that came with the fork on its first thread, nor can its own
children forked from that thread, and it says so once (`petakit5d:core:forkedBeforeImport`).
Each worker's calls default to all the CPUs of the process, so pass `num_threads` (workers times
threads at most the CPUs). A fork waits for native FFTs that other threads are running.

### Files converted from ND2 and CZI before

Up to 1.0.0rc3 the Bio-Formats conversion (`petakit5d.io.bioformats`), like MATLAB's, dealt the
planes to 2 channels unless `n_channels` was given, whatever the file had. A file with another number
of channels was converted wrongly, without an error. To recognise such results, compare them with the
source file (its viewer shows the channels C, the slices Z and the time points T):

- the number of `_ch<k>` files isn't C: a file of 1 channel gave `ch0` and `ch1`, one of 3 or 4 gave
  `ch0` and `ch1` only;
- a result has another number of slices than Z x T: C x Z x T / 2 instead;
- neighbouring slices of one result look like different stains, or jump in brightness.

Files with 2 channels, and those converted with the right `n_channels`, are fine. Convert the others
again: the call stops at a result of another size (`petakit5d:bioformats:otherResult`), so remove the
old results first or choose another folder. The new default reads the number from each file
(parity row BF1, [parity/io.md](../parity/io.md)).

### A known limit of cpp-zarr

In cpp-zarr 1.7.0 to 1.9.0, a blosc chunk with a damaged header, or
one in blosc2's own format, could make arrays read later in the same process wrong without an
error. After such an error the package's own reads put this right by themselves, and
warn (`petakit5d:io:zarrDecodeState`) where they can't ([jobs.md](../jobs.md), "After a zarr decode
error"). A chunk that does it without an error (a damaged one read as wrong values, or a sound one in
blosc2's format) can't be noticed. In code that
calls `cppzarr` itself, start a new process after a decompression error, or call
`cppzarr.release_buffers()` when nothing else is reading, and read again what followed.

## Errors and warnings

Where MATLAB raises an error or gives a warning, the port raises a Python exception or gives a
Python warning whose `identifier` attribute is MATLAB's identifier, unchanged: MathWorks'
(`MATLAB:InputParser:UnmatchedParameter`, `images:imresize3:badScaleOrSize`) and those of
PetaKit5D's MATLAB code (`crop:inputError`, `PetaKit5D:mexFallback`), so code that checks them
carries over. The port's own errors and warnings, where MATLAB has none or the port refuses what
MATLAB takes, have identifiers in one style, `petakit5d:<area>:<name>`: the area is the package
or module that raises it, in lowercase, and the name is lowerCamelCase
(`petakit5d:params:conversionRefused`, `petakit5d:detection:amiraNotWritten`). `pk5d-master`
prints an error's identifier on its last line, as the compiled MATLAB master does
([cli.md](../cli.md)).
