# Moving from MATLAB PetaKit5D to PetaKit5D-Python

For users of MATLAB PetaKit5D, of PetaKit5D-GUI and of PyPetaKit5D. The port runs the same
functions with the same parameters, and writes the same folders and files, so most work moves over
without changes. The deconvolution's defaults are not MATLAB's: they are OMW with 2 iterations and
a padded FFT domain, so name `RLMethod`, `deconIter` and `fftPadding` where you need MATLAB's
result ("Behaviour change", under [Results](#results)). This page lists what to change and what is
different.

## In short

| | What to do |
|---|---|
| MATLAB scripts | call the same functions from Python, under their MATLAB names (`petakit5d.matlab`) or their Python names ([MATLAB_MAPPING.md](MATLAB_MAPPING.md)) |
| cluster configuration files | keep them; add `PythonLaunchStr` |
| PetaKit5D-GUI | replace the GUI's `run_mccMaster.sh` with the port's shim (`pk5d mcc-shim`) |
| PyPetaKit5D | the same shim; or call `petakit5d.matlab` with the same keyword arguments |
| data processed by MATLAB | read as before; zarr and N5 written by the port have another axis order (below) |
| results | MATLAB's bits with the exact FFT backend (FFTW libraries built elsewhere), apart from the listed exceptions ([parity/index.md](parity/index.md)) |

## Functions and parameters

Each MATLAB function of the port keeps its parameters, their names and MATLAB's defaults, apart
from the deconvolution's method and iterations and the few others marked "default differs from
MATLAB" in the mapping.
[MATLAB_MAPPING.md](MATLAB_MAPPING.md), generated from the parameter registry, lists every
function: its Python name, the MATLAB name, every parameter in both names with its default, and
the functions that are not ported, each with its reason. Names: the `XR_` prefix is dropped,
`Frame` functions are `*_file`, wrappers `*_dataset`, and parameters are MATLAB's names in
snake_case (`xyPixelSize` is `xy_pixel_size`, `DSRDirName` is `dsr_dir_name`).

Without `zarrFile` (`zarr_file`) the dataset functions take the raw files' format that is there, and a
call without any file to work on raises an error instead of returning as if done
([parity/pipeline.md](parity/pipeline.md), PL5). `false` and `true` mean what they do in MATLAB.

A MATLAB call carries over as it is through the MATLAB-name layer:

```python
from petakit5d import matlab

matlab.XR_deskew_rotate_data_wrapper(
    "/mnt/projects/embryo_2024/", "xyPixelSize", 0.108, "dz", 0.3, "skewAngle", 32.45
)
```

Cell arrays are lists, structs are dicts, logicals are `True`/`False`; boxes, sizes and indices
keep MATLAB's form in this layer. The snake_case API takes the Python forms instead
(`(z, y, x)` sizes, 0-based end-exclusive boxes; see [guide/index.md](guide/index.md)).

Functions that MATLAB takes as code text (a tile processing function in a `.mat` or `.txt`
file, `processFunPath`) are read, not evaluated: the standard forms (the edge erosion
`erodeVolumeBy2DProjection`, the flat-field correction `processFFCorrectionFrame`, their
composition and constant offsets, and the dark subtraction
`@(x)uint16(max(single(x)-single(imread('dark.tif')),0)+1)` with its class functions, `max`,
`min` and arithmetic) are recognized ([guide/tile_functions.md](guide/tile_functions.md));
anything else needs a Python function, given as `"package.module:function"`. The generic framework's tasks are Python functions or bash
commands, not MATLAB code strings.

Point detection, tracking and lifetime analysis (`petakit5d.detection`) and SIM reconstruction
(`petakit5d.sim`) are ported, with the deskew and rotation, deconvolution, stitching, tools,
pipeline and job framework: the mapping table lists their functions, and
[parity/detection.md](parity/detection.md), [parity/phase3.md](parity/phase3.md) and
[parity/sim.md](parity/sim.md) what differs and which options take MATLAB's default only.

Not ported (the MATLAB functions among them are in the mapping table's "Not ported" list, with
each one's reason):

| | Why | Instead |
|---|---|---|
| the Wiener-Butterworth back projector of demo_RL_deconvolution (`BackProjector`) | WBDeconvolution is GPL | OMW (`RLMethod 'omw'`) |
| the Java and Spark stitching wrappers, the cudaDecon and cppDecon wrappers | external tools | the tools themselves |
| legacy code without callers and development copies (`XR_stitching_frame_v1`, `XR_deskewRotateFrame_old`, `DGXsimReconFrame`, ...) | not used | the current functions (`DGXsimReconFrame`: `simReconFrame`) |
| point detection's methods other than `'speedup'` and `'lowSNR'` (`XR_runDetection3D_frame_parallel`'s default `'update_1'`, `'original'`, `'adaptive'`) | not ported | `'speedup'` or `'lowSNR'` (the port's default there) |
| the figures of the lifetime analysis and the intensity cohorts, and of the SIM OTF's fit (`displayFit`) | figures | the results the functions return and write (`lftRes`, the cohorts, the OTF) |
| `setup.m`, the mcc and mex machinery, MATLAB-only readers (`readtiff_matlab`, blockedImage, the zarr-python adapters) | MATLAB-only | `pip install`; `petakit5d.io` |
| `get_uuid` | a utility | `petakit5d.core.ids.get_uuid` |

## Renamed before the first release

Three modules were renamed on 2026-11-18, so that a function's module names its MATLAB folder or
kind, as the names above do (`Frame` functions in `*_file` modules;
[decisions/0010](decisions/0010-module-names.md)). The functions, their parameters and their
MATLAB names stay as they were; only these module paths changed:

| MATLAB | Was | Now |
|---|---|---|
| `XR_RotateFrame3D` | `petakit5d.deskew_rotate.volume.rotate_file` | `petakit5d.deskew_rotate.file.rotate_file` |
| `XR_RLdeconFrame3D` | `petakit5d.decon.frame.decon_file` | `petakit5d.decon.file.decon_file` |
| `RLdecon` | `petakit5d.decon.file.rl_decon_file` (and `RLDeconResult`) | `petakit5d.decon.rl_file.rl_decon_file` |
| `XR_generate_image_list_wrapper` and its generators | `petakit5d.stitch.imagelist_generate` | `petakit5d.stitch.imagelist_generation` |

The names the packages export (`petakit5d.deskew_rotate.rotate_file`,
`petakit5d.decon.decon_file`, `petakit5d.decon.rl_decon_file`,
`petakit5d.stitch.generate_image_list`, ...) and the MATLAB-name layer (`petakit5d.matlab`)
did not change. The port had not been released, so the old module paths are not kept: there are
no compatibility shims. Code or a task record that names a module by its old path
(`"petakit5d.decon.frame:decon_file"`) takes the new one; note that `petakit5d.decon.file` now
holds `decon_file`, not `rl_decon_file`.

## Cluster configuration files

The files stay as they are: JSON (or `.mat`) with the framework's parameters in MATLAB's names.
Add one key, `PythonLaunchStr`, what a job runs to start Python (module loads, the environment,
then the interpreter; empty: the submitting interpreter):

```json
{
  "PythonLaunchStr": "source /opt/envs/petakit5d/bin/activate; python",
  "SlurmParam": "-p compute --qos normal -n1 --mem-per-cpu=21418M",
  "jobLogDir": "/mnt/projects/job_logs",
  "maxCPUNum": 24, "memPerCPU": 20.9, "wholeNodeJob": true, "GNUparallel": true
}
```

`MatlabLaunchStr`, `MCRParam`, `MCCMasterStr`, `MCRCacheRoot` and `mccMode` are ignored by the
port, and MATLAB ignores `PythonLaunchStr`, so one file serves both while they run side by side.
Job logs keep their names and layout and say `Python command:` where they said
`Matlab command:`. More: [guide/cluster.md](guide/cluster.md).

## PetaKit5D-GUI and PyPetaKit5D: the switch

Both start the compiled MATLAB master as
`<install>/PetaKit5D/mcc/linux/run_mccMaster.sh <MATLAB Runtime folder> <function> <strings>`
(macOS: `mac/run_mccMaster.sh`). `pk5d-master` takes the same function names and argument
strings, and the port writes a launcher with that calling convention:

```
pk5d mcc-shim /opt/PetaKit5D-GUI/PetaKit5D/mcc/linux/run_mccMaster.sh
```

1. Keep a copy of the original file (to switch back).
2. Run `pk5d mcc-shim <path>` from the environment that has PetaKit5D-Python (or pass
   `--command`). The launcher ignores the Runtime folder, handles the callers' quoting as
   MATLAB's launcher does, and runs `python -m petakit5d.cli.master`.
3. For the GUI, do the same for `linux_with_jvm/run_mccMaster.sh`, which it uses for the OTF mask
   figures, the FSC analysis and the PSF analysis.

Nothing in the GUI changes; its jobs now run in Python. A function that is not ported (the
mapping table's "Not ported" list) gives MATLAB's "The parser for function ... does not exist!"
error with the reason: keep the original launcher for such a call. On Windows the GUI starts
`mcc/windows/mccMaster.exe` without a Runtime folder: a copy of the `pk5d-master.exe` console
script under that name has the same convention (not tested yet). The full grammar and the
tests of the GUI's and PyPetaKit5D's calls are in [cli.md](cli.md).

**PyPetaKit5D without the MATLAB Runtime:** its wrappers take MATLAB's parameter names as keyword
arguments, and so do the functions of `petakit5d.matlab`, so a script changes only its import, but
for the deconvolution's defaults, which differ (parity row DC3: OMW with 2 iterations where
PyPetaKit5D runs 'simplified' with 15): name `RLMethod` and `deconIter` to keep a script's results,
and with `'omw'` also `fftPadding='none'` and `gpuSpectra='full'` (parity rows DC2, DC4):

```python
from petakit5d.matlab import XR_decon_data_wrapper

XR_decon_data_wrapper(
    ["/mnt/projects/embryo_2024/"],
    xyPixelSize=0.108,
    dz=0.3,
    psfFullpaths=["/mnt/projects/psfs/488.tif"],
    RLMethod="simplified",  # (PyPetaKit5D's default; the port's is 'omw', DC3)
    deconIter=2,
    channelPatterns=["CamA_ch0"],
)
```

A task starts in about 0.1 s instead of the compiled master's 3 to 4 s, and the port runs on
Linux, macOS and Windows.

## Files: what stays and what differs

Everything a user, the GUI or a later stage reads keeps its name, place and format: the result
folders (`DS/`, `DSR/`, `matlab_decon/`, `matlab_stitch/`, `MIPs/`, ...), tiff files (BigTIFF,
LZW, byte for byte the mex writer's), MIP names and orientation, `parameters.json` as MATLAB's
`jsonencode` prints it, flag folders, temporary names and job logs. The differences are
deliberate choices or follow from the language:

| File | MATLAB | PetaKit5D-Python | Reading across |
|---|---|---|---|
| zarr arrays written | `(y, x, z)`: shape `[ny, nx, nz]`, `"order": "F"`, chunk files `iy.ix.iz` | native `(z, y, x)`: shape `[nz, ny, nx]`, `"order": "C"`, chunk files `iz.iy.ix` (what zarr-python, napari and OME-Zarr readers expect) | the port reads MATLAB's arrays (detected by `"order": "F"`, or in Zarr v3 by a transpose codec reversing the axes); MATLAB reads the port's with its axes permuted ([decisions/0004](decisions/0004-io-bindings.md)) |
| zarr results of the deskew and rotation (`DSR/`) | every chunk | without the chunks that are all zero (`save_zero_chunks=True` writes them; not in `automatic_processing`) | the same voxels: a missing chunk is `fill_value`, 0 ([parity/index.md](parity/index.md), F11: the readers checked); a script that counts or opens chunk files itself must allow for missing ones |
| sharded zarr (`shardSize`) | Zarr v2 `.zarray` with a `sharding_indexed` codec | standard Zarr v3 with sharding (`zarr.json`) | the port reads MATLAB's through cpp-zarr |
| N5 | `dimensions` `[nz, nx, ny]`, chunk files `iz/ix/iy` | standard N5 `[nx, ny, nz]`, x fastest (what Fiji, BigStitcher and BigDataViewer expect) | read MATLAB's N5 with `axes='yxz'` (it can't be detected); the BigStitcher XML's `data_order` defaults to `'zyx'` ([decisions/0009](decisions/0009-n5-layout.md)) |
| `.mat` files (`parameters.mat`, `stitchInfo/`, `xcorr/`, block information, flat-field and process-function files) | MATLAB's | still written, as v7.3 files MATLAB loads, for compatibility; the port reads MATLAB's | a saved inputParser object (`ip`) becomes a struct of its results; a function text (`usrFun`) is a char array, not a string object; `read_mat` gives a sparse variable as SciPy's `csc_array` (`@` is the matrix product, `*` and `**` work elementwise; a row, a column or a sum is 1-D, `x[[0]]` keeps two dimensions) |
| figures | `.png` and `.fig` | `.png` only, with the `figures` extra | |
| tiff in the `'libtiff'` and `'imwrite'` modes, and uncompressed | classic TIFF through `saveastiff` | cpp-tiff's BigTIFF; the voxels and tags are the same | both read either |
| job logs | `Matlab command:` | `Python command:` | |
| Imaris files (`XR_imaris_conversion_data_wrapper`) | the bundled converter's (Parallel_Imaris_Writer 1.1.0): the size padded to the blocks, placeholder channel names | Parallel_Imaris_Writer's (1.5.0 or newer, the file of 1.2.0 and later), with the `imaris` extra: the image's true size, the channels named after their patterns, the time points from the file names; `converterPath` is not taken; every dataset is checked before anything is made, and a conversion that fails makes the call raise (`petakit5d:imaris:notConverted`) where MATLAB's returns without a file; on a cluster the volumes of a uint8 or uint16 series are converted by several small jobs into the one file (also for a single dataset with `master_compute`, which MATLAB converts in the calling process; `task_per_volume=False`: as MATLAB); a file that clearly does not fit in the free space is refused before anything is made (`check_free_space=False`: only a warning); two datasets that would be written to one file are refused, where MATLAB leaves the second out without a word; a box works with TIFF files too, also of different sizes; macOS's `._` files are left out; a Zarr v3 array whose axes the port does not tell (a transpose codec other than the identity and the reversal) is refused | Imaris reads both; the voxels are the same ([parity/tools.md](parity/tools.md), Imaris conversion) |

**Mixing MATLAB and Python stages** on the same data: tiff passes between them unchanged; zarr
and N5 written by one are read by the other with their axes in another order. A dataset that
MATLAB processed partly may hold arrays of both layouts; the port reads each by its own
metadata. Resuming a half-finished MATLAB run in Python works where a documented input carries
it (a stitch information file), not in general.

**Tools whose results differ from MATLAB's on purpose** (bugs of MATLAB's wrappers that gave wrong data
without a word; [parity/index.md](parity/index.md)): the Bio-Formats conversion takes the number of
channels from each file (BF1), unmixing in blocks applies every option and the filter's border (UM1),
unmixing pairs the channels' files by the time point in their names (UM2: MATLAB's PetaKit5D still
pairs them by the likeness of the names, without a warning; check results unmixed there, or with the port up to
1.0.0rc4, if the names count the time points by `stack` or a channel lacks a file;
[parity/tools.md](parity/tools.md) says which unmixing again repairs), resampled large files are named
`.zarr` (RS1), the PSF wrapper's analysis gets the pixel size (PS1), and the detection wrapper deskews by
each movie's angle (W30).

**What the tools' dataset functions add** ([parity/tools.md](parity/tools.md), TL1 to TL7): without
`zarr_file` they take the format that is there, a call without a file to work on is an error, and
failed tasks, kept results of other settings, files that the default patterns leave out and a disk
that is nearly full are warned of. These warnings are `petakit5d.pipeline.datasets.DatasetWarning`.

## Results

The port reproduces MATLAB's arithmetic, including its rounding, its sums' order and its quirks, so
outputs are MATLAB's bit for bit on Linux x86-64 with the exact FFT backend, which loads FFTW
libraries built elsewhere (GPL; the project doesn't ship them,
[guide/install.md](guide/install.md)). With the default and supported backend, pocketfft (so that
the package stays BSD-licensed), FFT-based results (deconvolution, registration peaks, spectra, FSC
curves) differ in the last bits within the approved tolerances. Every known difference, with its
size and status, is in [parity/index.md](parity/index.md).

**Behaviour change: the OMW deconvolution pads its FFTs.** By default the port's OMW
deconvolution (every function that runs one, CPU and GPU) pads each axis whose size has a prime
factor above 13 to the next size whose prime factors are 2, 3, 5 and 7, with the data's mirror
image, and crops the result back
(`fft_padding='mirror'`); RL ('simplified', MATLAB's wrappers' default method) keeps MATLAB's
result unless you pass `fft_padding='mirror'`. OMW is the port's default method (below), so a call
that names no method is padded. Axes whose sizes have no prime factor above 13 are not
padded (their FFTs are about as fast). Padding is faster on an A100 and on the CPU, about even on a
Titan V (parity/decon.md). On half spectra, OMW's default on a GPU (below), its GPU memory need is a few
percent above the unpadded call's (up to about 1.65 times it where the padded y and x are both odd); on MATLAB's full spectra 0.80-1.28 times it (cuFFT's plan work
areas decide; they vary by GPU). So a block batch sized close to the GPU's memory can run out of
it with padding on: block batches never fall back to the CPU and are not made smaller. Pass
`fft_padding='none'` or a smaller `batch_size`; the error gives both figures. It changes the result near the data's ends: on a real
light-sheet timepoint (OMW, 2 iterations) 0.5-0.7% of the voxels changed (0.01 grey levels on
average over all voxels), almost all within 64 voxels of the volume's x edges; RL with many
iterations changes more, and so do many OMW iterations on data with signal up to their ends (the widefield demo's
20-iteration OMW: about half the voxels, relative L2 0.18; parity/decon.md). To get MATLAB's result, pass `fft_padding='none'` (`'fftPadding', 'none'` in
the MATLAB-name layer, `--fft-padding none` with `pk5d`; parity row DC2).

**Behaviour change: OMW with 2 iterations is the default deconvolution.** The decon functions
(`decon_dataset`, `decon_file`, the large-file functions, the block task; XR_decon_data_wrapper,
XR_RLdeconFrame3D, RLdecon_large_in_memory, RLdecon_large_in_place and RLdecon_for_zarr_block in
the MATLAB-name layer, `pk5d` and `pk5d-master`) default to `RLMethod` `'omw'` where MATLAB's default
to `'simplified'`, and the number of iterations defaults by the method: 2 for OMW, MATLAB's 15 for
'simplified' and 'original' (RLdecon, `rl_decon_file`, defaulted to OMW already; it now runs 2
iterations unless given). A value you give always wins. So a MATLAB script that leaves `RLMethod`
out now runs OMW (with 2 iterations if it leaves `deconIter` out too) and, by DC2, the mirror
padding; one that names `'RLMethod', 'simplified'` runs RL with 15 as before. For MATLAB's result
pass `'RLMethod', 'simplified', 'deconIter', 15, 'fftPadding', 'none'` (`rl_method='simplified',
decon_iter=15, fft_padding='none'`; parity row DC3); for RLdecon (`rl_decon_file`), whose MATLAB
default method is 'omw', `'deconIter', 15, 'fftPadding', 'none', 'gpuSpectra', 'full'` (below). The other OMW parameters keep
MATLAB's defaults.
The dataset wrapper keeps the results that exist: resuming a dataset started with the old default
without naming the method would deconvolve the files left with OMW while the files done stay RL,
so name the method and iterations the run started with. The
wrapper warns once when it keeps results of a call with other settings, and names what differs
(parity row DC6), also in `fft_padding`, `gpu_spectra` or `edge_fill`. 1.0.0rc3 and earlier did not
record those: an OMW dataset they left warns once about `fftPadding`, padded or not. It can't see a difference in `matlab_quirks`.

**Behaviour change: on a GPU the OMW deconvolution runs on half spectra.** `gpu_spectra='half'` (parity
row DC4) is the default of 'omw'; 'simplified', 'original' and 'cudagen' keep MATLAB's full spectra, the
CPU's results don't change, and a value you give always wins. The FFTs take about half the work, and
at most sizes the GPU memory is 13 to 32% less; the results are no longer MATLAB's bit for bit. With 2 iterations 2.0 and 4.5 voxels
in a million differed in a real timepoint's two channels and 34 in a generated stitched volume, all by 1 count; more
in very bright data and with many iterations (beads of 40,000 counts: 0.74% of the voxels, at most 9
counts, with 2 iterations; 1.7%, at most 1,193, with 20). **For MATLAB's bits pass `gpu_spectra='full'`**
(`'gpuSpectra', 'full'`; `--gpu-spectra full` with `pk5d`), with `fft_padding='none'` (DC2).

An OMW run on GPUs that an earlier version started and this one resumes keeps its finished files, makes the
others on half spectra and warns once (`gpuSpectra 'full' or not recorded (now 'half')`): to go on as it
began, pass `gpu_spectra='full'`. One file is never made both ways: the blocks of a large file belong to the
value they ran with, also under the same `uuid` (parity row J7), and block tasks already queued finish as
they were submitted. The jobs of whole files that 1.0.0rc3 or earlier queued name no `gpuSpectra`: those that
start after the upgrade run on half spectra, without a warning, so let them end before you upgrade if the
series must be made one way.

After 1.0.0rc4, OMW's half spectra are halved along x instead of y where the FFTs' length along y is odd and
the one along x even: 15 to 23% less time there on an A100, less GPU memory, and other last bits (parity
row DC4). Nothing in the records tells the two apart: an OMW run on GPUs that rc4 began and a later version
finishes can hold both roundings, also in one large file, without a warning.

**Behaviour change: copying a folder and SIM on a cluster.** `XR_parallel_rsync_wrapper` ends with an error
if rsync can't copy every file, sends at most 32 jobs at once unless `numStream` is given, and is one rsync
without Slurm (parity rows CP1 and CP2). The SIM functions take `configFile` and `GPUConfigFile`: give them,
since their jobs otherwise ask Slurm for no GPU and reconstruct on the CPU, now with a warning (R9 and R10).

**Runs started with 1.0.0rc2.** The tasks such a run left (its `call.json` files and function
strings) hold no `fft_padding`, so under this version they run with the new default: an OMW run
resumed after the upgrade would mix results made with and without padding. To continue an rc2 run
unchanged, pass `fft_padding='none'` to the wrapper that resumes it (and the method and iterations it
started with: the tasks name theirs, but a wrapper called again without them makes new tasks with
OMW and 2, DC3), and on GPUs `gpu_spectra='full'`. A padded decon says so in its
job log ("FFT domain padded (fft_padding 'mirror'): ..." with the sizes; a decon with no axis to pad
prints nothing), and `parameters.json` holds `fftPadding` 'mirror'.

**Large files that 1.0.0rc3 or earlier left unfinished.** A call with the `uuid` of such a run does
not go on with its blocks, which don't say what settings they were made with: it starts the result
anew and prints where the old work is (parity row J7). Delete that when its jobs have ended.
