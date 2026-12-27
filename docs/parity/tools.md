# Differences from MATLAB: tools

The port matches MATLAB bit for bit unless an oracle case declares a tolerance
(`petakit5d.testing.compare.tol`, see [testing.md](../testing.md)). This page lists the
tolerances of `petakit5d.tools` beyond record 0006's FFT backends, with what was measured and
why the values differ. Each case's `reason` names its row.

## FFT power spectra (`tools.fft_spectrum`, approved 2026-11-17)

| Output | Backend | Tolerance | Status | Why |
|---|---|---|---|---|
| MIPs and central slices (gamma 0.5) | exact | bit for bit | measured: every such file of the 27 exact cases identical | MATLAB's driver and FFTW, MATLAB's abs of complex single (msun's hypotf), the max and the normalization in single |
| the 3D stack (`save3DStack`: log10 of the normalized spectrum) | exact | within 2 ulp (`LOG10_ULP`) | approved | MATLAB's single `log10` is not correctly rounded: on 851,973 probe values in (0, 1] it is 1 ulp off the correctly rounded value at 13.9% and 2 ulp at 0.17%. The port's is correctly rounded (the C library's double log10, with ties decided in 40 digits), so it is the same on every platform. Measured on the stack cases: 3,692 of 226,981 voxels differ (frame.stack), all within 2 ulp. B10 found the same for the figures' log10 |
| MIPs, central slices and the 3D stack | permissive | the normalized spectrum `\|F\| / max` (the images squared, 10^ of the stack) within 0006's single tolerance: largest difference <= 1e-5, relative L2 <= 1e-6 (`GAMMA_CLOSE`, `STACK_CLOSE`) | approved | the FFT backend. Gamma 0.5 enlarges differences near 0 (the square root of a difference of 1e-9 is 3e-5), so the images are compared as the spectrum they show. Measured against the exact backend: largest difference of `\|F\| / max` 4.8e-8, relative L2 at most 2.9e-7 (cases up to 257^3); of the gamma images 1.5e-4 (the cosine's near-zero values) |

The probe case `probe.log10_sqrt_single` pins both functions: `x .^ 0.5` of single data is the
correctly rounded square root (bit for bit), `log10` is MATLAB's within 2 ulp. The closest
formula found for MATLAB's single log10 is fdlibm's single-precision `log10f`
(`k*log10_2hi + (k*log10_2lo + ivln10*logf(m))`) with fdlibm's `logf`, which reproduces
99.83% of the probe's values; correctly rounded log10 reproduces 86.1%, so the port keeps the
correctly rounded one.

## PSF analysis (`tools.psf_analysis`)

| Output | Backend | Tolerance | Status | Why |
|---|---|---|---|---|
| PSF slices (xy, xz, yz) of `Load_and_Plot_Exp_Overall_xzPSF_xzOTF_update` | both | bit for bit | measured: 8 cases, 2 dataset cases | no FFT: MATLAB's median, `imresize3` linear, `imgaussfilt3` and divisions |
| OTF slices (xy, xz, yz) and line cuts | exact | bit for bit | measured: 7 cases, 2 dataset cases | `fftn` on FFTW with MATLAB's driver, `abs` as msun's `hypot`, `interpn` linear (measured: along y, then x, then z, `(1 - t) a + t b`) |
| OTF slices and line cuts, the info files and `RW_info.mat` | permissive | record 0006's double tolerance: max <= 1e-13 of the largest value, relative L2 <= 1e-14 | record 0006 | the FFT backend. Measured: at most 7.6e-16 of the largest value, relative L2 at most 1.1e-15, in 5-12% of the values of the 1001 x 1001 slices and 40-90% of the line cuts |

## PSF detection (`tools.psf_analysis`, approved 2026-11-17)

`XR_psf_detection_and_cropping` finds the PSFs with MATLAB's `radon` at the skewed angle
`atand(tand(a) * xy / (dz * sind(a)))`, `imregionalmax`, `median` and `std`. The port's
Radon transform is written from MathWorks' documented method (four subpixels per pixel, each
split linearly between the two nearest radial bins), without its exact arithmetic:

| Step | Measured | Tolerance |
|---|---|---|
| `radon` (internal, not an output) | single-pixel probes: the radial coordinates differ from MATLAB's by up to about 8 ulps of the terms (18 of 72 probes bit for bit); sums of random images within 4e-14 of their values | none: the decisions are compared |
| `tand` and `atand` (internal) | within 1 ulp; 81% of 20,016 and 20,009 probed values bit for bit | none |
| the decisions: the peaks (`pcoords`), the crops and their MIPs, the info file | bit for bit in the 4 cases (two beads, seven beads with a close pair, one at the border, a saturated and a dim one, the defaults at another angle, an image in two parts) | exact |

A peak can come out differently only where a last-bit difference of the Radon transform decides:
a regional maximum against an equal neighbour, a peak at the local threshold, or a voxel at the
10-pixel distance from its line. None of the cases has one; real bead images are noisy enough
that such ties are rare. Not compared bit for bit; approved on 2026-11-17 without MATLAB's
`radon` to the last bit.

## Fourier shell correlation: the resolutions (`tools.fsc`, approved 2026-11-18)

`XR_FSC_resolution` smooths each FSC curve with the Curve Fitting Toolbox's
`fit(r, fsc, 'smoothingSpline')` and takes the first radius on a grid of 1e-4 where the smoothed
curve falls below the threshold (or the smoothed one-bit or half-bit curve). The toolbox's code
is not reproduced. Its documentation says the smoothing spline is based on `csaps`, which
implements de Boor's SMOOTH (*A Practical Guide to Splines*): the spline minimizing
`p sum w (y - f)^2 + (1 - p) int f''^2` (weights 1, `Normalize` off by default), with the default
`p` that "makes `p*trace(A)` equal `(1-p)*trace(B)`" for the coefficient matrix `p*A + (1-p)*B`
of the spline's linear system. The port solves that system by Reinsch's algorithm (Green and
Silverman 1994, 2.3: `(R + (1 - p)/p Q'Q) gamma = Q'y`, so `A = R`, `B = Q'Q` and
`p = trace(Q'Q) / (trace(R) + trace(Q'Q))`), evaluates the piecewise cubic (the last piece past
the last radius) and fits the quadratic fallback (`'poly2'`) by least squares in exact rational
arithmetic.

The method and its parameter are MATLAB's; the arithmetic is not MathWorks's code, so the
smoothed values differ in their last bits. A radius would differ only where the smoothed curve
meets the threshold within those bits at a grid point.

Measured on the oracle cases of `tests/tools/test_fsc.py` with FFTs (XR_FSC, the eight images of
FSCAnalysisTest and variants through XR_one_image_FSC_analysis, the frame and the wrapper): all
626 radii per backend are MATLAB's, so every resolution (`res`, the four pairs' and their
mean's, the wrapper's `res_mat` and `res_mu_mat`) equals MATLAB's. The FSC curves themselves are
bit-identical with the exact FFT backend and within 0006's double tolerance with the permissive
one (largest difference 5.9e-15 of the largest value); the radii were the same on both.

With the guide value `1/(1 + h^3/6)` the documentation gives for the "favorable range" (an
earlier version of this port), only 17.5% of the radii were MATLAB's and the resolutions differed
by up to 44%.

The tolerance, approved on 2026-11-18 (`RES` and `RES_VALUES` in `tests/tools/test_fsc.py`, and
`test_resolution_of_matlabs_fsc`, which applies the port's `XR_FSC_resolution` to MATLAB's own
curves): `comp_angles` and `thetas` exact; every radius within 1 step of 1e-4 of MATLAB's; the
resolutions within 1% relative (one step at the smallest radii); Inf and NaN at the same places.

**M13's choices, accepted on 2026-11-18.** MATLAB's fixed functions at the oracle tree
make them, the port with them, and the oracle cases compare them: an odd number of
sectors in the half circle is refused (`XR_FSC_resolution:oddSectorNumber`: no sector
lies at pi/2); the sectors the FSC lacks (inside the cones) are NaN on the full circle,
and the wrapper's saved means leave them out; images without signal raise
`XR_FSC:noSignal` (their FSC is undefined). The alternatives were a half-step angle
grid, interpolated sectors and NaN results.

## Chromatic shift estimation (`tools.chromatic`, approved 2026-11-18)

The estimation's normalized cross-correlation (`kernels.xcorr`) is bit for bit MATLAB's with the
exact FFT backend. With the default backend the estimated shifts and the corrected files are
exact; only the correlation peak values differ, by at most 1.8e-7 (measured), and the cases
compare them within an absolute 1e-4.

**M13's refusals, accepted on 2026-11-18.** MATLAB's fixed wrapper at the oracle tree
makes them, and the port with it: the correction refuses modes other than `'valid'`,
`'same'` and `'full'` (MATLAB's parser, `MATLAB:InputParser:ArgumentFailedValidation`;
the others cropped against the offsets), and a nonzero `padValue` for large zarr
files, which are cropped in batches and padded with 0.

## Copying a folder (`tools.rsync`, CP1 and CP2)

**CP1.** `XR_parallel_rsync_wrapper` copies the files in batches, each a task of the job framework, in up
to five rounds, then runs one `rsync -avP` of the whole folder, whose exit status it ignores. Without
Slurm the batches run one after another, so they only cost time, and a file that can't be copied makes
the call wait three minutes before each further try. `parallel_rsync` then runs that last rsync alone
(also with `parse_cluster=False`): the same files, and no `tmp` folder in the destination. In both ways an
rsync that leaves something out raises `RsyncError` (`petakit5d:rsync:incomplete`) with its exit status
and last messages; MATLAB returns as if the copy were complete. What was copied stays, and the next call
goes on from there. Not an error but a warning (`petakit5d:rsync:onlyAttributes`): statuses 23 and 24 where
every message is about times, permissions or owners that couldn't be set (the destination is somebody
else's folder; the contents are all there) or about files that vanished from the source meanwhile. On Slurm
a batch has one job a round (MATLAB: up to three), and the rounds end once one has copied nothing, so a
file that can't be copied is mostly tried in two jobs (MATLAB: fifteen, minutes apart), then by the last
rsync. A folder on another machine (`host:/folder`), whose files
can't be looked at, goes through the one rsync too.

**CP2.** `numStream` is empty by default: at most 32 jobs at once. With MATLAB's `Inf` every job is
submitted at once (1,000 files: 500 jobs; 100,000: 10,000), which fills the queue for everybody, while the
copies share one file server. A number given wins, `Inf` too; `maxJobNum` of the config file (or the
environment's) lowers it, but doesn't raise it (MATLAB: it wins over both).

## Cropping a folder that doesn't exist (`tools.crop`, CR1)

`XR_crop_dataset` makes each result folder first, which makes a data folder that isn't there (a
mistyped path, say) too, saves `parameters.mat` in it and then fails on the empty file list with
"Index exceeds the number of array elements". The next call finds a folder, and fails the same
way. `crop_dataset` looks at all the data paths before it makes anything and raises a `CropError`
(`petakit5d:crop:folderNotFound`) that names those that are not folders. For folders without files
to crop see TL3 below.

## A moving crop of channels with different files (`tools.crop`, CR2)

A warning, 2026-12-24 (standing permission of 2026-12-21 for reviewed fixes). With `crop_type='moving'`
the box moves in equal steps from file to file of a channel, in MATLAB and in the port: a file's time
point is its number in its channel, and the last position belongs to the last file of the channel with
the most files. If a channel lacks a time point, its later files are counted one too low, and their box
is one step behind that of the other channels. The crops are as before; `crop_dataset` warns
(`petakit5d:crop:unlikeFiles`), per folder and for each channel against the first one that has files:

- where the iteration, stack, tile and time numbers of the names show files of different time points
  at the same number;
- where the numbers of files differ and the names don't show that only the last files are missing (then
  the boxes of the others are right, and nothing is said).

Names that tell nothing and equal numbers of files give no warning. Channels in folders of their own are not
compared: each folder is a dataset, whose last file gets the last position, so a file that one of them
lacks changes all of its boxes but the first and the last.

## What the dataset functions say (`pipeline.datasets`, TL1 to TL7)

MATLAB's wrappers end the same way whether all their files were made, some failed, or none was
found. The port's dataset functions (`crop_dataset`, `mip_dataset`, `generate_mip_masks`,
`resample_dataset`, `unmix_channels_dataset`, `resave_zarr_dataset`, `tiff_to_zarr_dataset`,
`zarr_to_tiff_dataset`, `fsc_analysis_dataset`, `fft_spectrum_dataset`, `psf_analysis_dataset`,
`psf_detection_and_analysis_dataset`, `chromatic_shift_correction_dataset`,
`flatfield_background_dataset`) say it, in one line a call, as far as it applies to each.
The voxels and files don't change. TL1, TL2, TL3, TL5 and TL6 were decided on
2026-12-23 (the user's request of that day to check the defaults); TL4 is a bug fix of that day
(standing permission of 2026-12-21 for reviewed fixes).

- **Failed tasks (TL1).** A warning at the end names the first files that were not made in all
  tries and the folder of the job logs. The function returns as before; `pk5d` ends with exit
  status 1. `pk5d-master` keeps the exit status of MATLAB's master. The deconvolution, the stitching
  and the microscope pipeline, which warn of results not made at their end (J10), end `pk5d` in the
  same way after 1.0.0rc4 (up to it: 0). Among these results are those of raw files that went during
  the pipeline's run, and of volumes that the stitching skips as MATLAB's does: where the primary
  has another number of tiles (`'primaryFirst'`) or none at that time point (`'primary'`). What
  counts is what is there at the end of the run, so a volume whose last tiles come in time is none
  of them. A pipeline whose stitching was asked for and switched off, since an image list isn't there
  or their number isn't that of the data paths, processes the tiles as MATLAB's does, with its
  warning; it says at its end that nothing was stitched, and `pk5d` ends with exit status 1, also
  where the volumes are there from an earlier run and only the list has gone since. Without
  `dsr_combined` a file has two results, in `DS` and in `DSR`: each that isn't there counts, and is
  named with its folder. Before, only the one in `DSR` counted with `rotate`, and on a cluster the
  failed job of a file with an earlier result in `DSR` was taken as finished, so that the run didn't
  end. SIM results whose failed chunks were left 0 are files without all of their voxels: their
  warning (`petakit5d:sim:chunksFailed`, R8 in [sim.md](sim.md)) counts too, for `sim_recon_file`,
  `sim_recon_dataset` and the automatic processing, for the last two also in a later call that keeps
  them.
- **Results of other settings (TL2).** A result that exists is kept, whatever made it. The warning
  compares the call with the `parameters.mat` or `.json` of the last call in that result folder and
  names the settings that differ (paths, patterns, job options and the input's format don't count).
  It is given only if results of this call exist, and only once: this call's settings are then the
  last ones there. `unmix_channels_dataset` writes no such file, as
  in MATLAB: it prints how many results are kept.
- **The input's format (TL3).** `zarr_file=None`, the default of crop, MIPs, MIP masks, resampling,
  unmixing and the flat-field estimation, takes the files that are there, by the rule of the
  pipeline (PL5): if tiff and zarr files match the channel patterns, tiff is taken as before; a line
  says so and names the option. Resampling and unmixing with `large_file` can't take tiffs, so they
  take the zarr files then. The patterns are looked for as the function's own listing does it: in
  the whole path for the flat-field estimation, in the name alone, in any case, for the others. A
  folder whose name ends with `.tif` (RS1) is no tiff file. `True` or `False` is taken as given; if only the other format is there, the
  error says it. The error of a call without files names the folders, the patterns and what the
  folders hold, `.tiff` files too (only `.tif` is read). Files that the default patterns leave out
  are warned of; patterns of your own are taken as a choice.
- **The jobs of large files (TL6).** The blocks' jobs of crop, resampling and resaving log to the
  call's `job_log_dir`, and `cpus_per_task`, where it is given, reaches the blocks of large crops and
  MIPs. MATLAB's wrappers drop both: the blocks log to `../job_logs` and ask for 1 CPU, which is still
  the default.
- **One MIP (TL4).** A folder with one MIP of an axis gets its mask.
- **The local pool (TL5).** With `parse_parfor` the workers follow the CPUs of the process and the
  memory of a task.
- **Files at once without jobs (TL7).** MATLAB's functions do one file after another then. Crop,
  MIPs, MIP masks, resampling, unmixing and the zarr to tiff conversion take `local_worker_num`
  files at once on a pool of local processes, and by default do so only where it was measured
  faster ([guide/cluster.md](../guide/cluster.md)). The files are the same byte for byte
  (`tests/tools/test_local_workers.py`). The option is not written to `parameters.mat`.
- **MIPs of zarr files too large for the memory (TL7).** Without jobs, where a z slab of a file
  takes more than half of the free memory, `mip_dataset` does this file in batches as with
  `large_file`, at most of `batch_size` and at least of 512 voxels a side, and prints a line. The
  MIPs are the same bytes: it does so only for uint16 files and MIPs with a box within the image.
  The zarr files of the batches are made in a folder of the call that is removed (with `large_file`
  they stay beside the MIPs, and a later call takes them for its MIPs). A volume of 512 x 6000 x
  9000 voxels in chunks of 500 took 52.9 GB in slabs, 8.6 GB in batches of 2048 and 2.3 GB in
  batches of 512, in about the same time. `False` for `large_file` can't be told from its default.
- **The disk.** Crop, resampling, unmixing and resaving warn if the results to make, without
  compression, are larger than the free space (`petakit5d:datasets:diskNearlyFull`).
- **Default geometry.** The PSF and FSC analyses and `load_condition_data` print which of the pixel
  size, dz and angle are their defaults, since these differ from function to function (as in MATLAB)
  and nothing in the data confirms them.

`tests/pipeline/test_datasets.py` covers each of them.

## Unmixing large files (`tools.unmix`, UM1)

Bug fix, 2026-12-23 (standing permission of 2026-12-21 for reviewed fixes). `unmix_channels_dataset` unmixes a frame in memory
(`unmix_channels_file`) or, with `large_file`, in blocks (`unmix_channels_zarr`). MATLAB's two ways
give different voxels for one call, without a word:

| | MATLAB's blocks | The port's blocks |
|---|---|---|
| `constBackground`, `constOffset`, `FFCorrection` with its images and `lowerLimit` | not passed to the tasks | applied as in memory; the flat fields are prepared for the whole plane and cut to each box |
| `save16bit` | not used: the class of the channel `channelInd` | uint16 or single where it is given; without it the class of the channel, as MATLAB's |
| `borderSize` in 'gaussian' mode | `[0 0 0]`: the filter ends at each batch's side | None: the filter's reach, `ceil(2 sigma)` voxels of the widest filter used. A smaller one that is given is taken, with a warning |
| channels of factor 0 | read and multiplied | left out |

`tests/tools/test_unmix.py` compares both ways voxel for voxel, for uint8, uint16 and single data,
both result classes, linear and gaussian mode (three sigmas of its own for a channel, too), with
batches of 8 x 16 x 24 voxels. MATLAB's `imfilter` adds the products along y in an order that depends
on the row's place in the column, so the blocks filter their rows in the frame's order
(`imgaussfilt3_box`). One exception remains: `imfilter` filters an array with fewer than a tenth of
its voxels other than 0 another way, which a block can't know of its frame; the results of such
frames, filtered, differ in the last bits of single, a uint16 voxel now and then by 1. The oracle cases `ds.large_file`, `zarr.gaussian_no_border` and
`zarr.save16bit_false_ignored` hold MATLAB's results: the port gives them bit for bit when it is
called without the options that MATLAB ignores, or with a border of 0 (which isn't so for every
batch size: the order of the rows changes the last bits of single there too, at most 4e-7 of the
frame's highest value in 168 random cases, and one uint16 voxel in about 90,000 by 1); those with a border
(`zarr.gaussian_aniso_border`, `zarr.single_channels_gaussian`) when each block is filtered as an
array of its own, as MATLAB does. `large_file` with tiff input
is an error before anything is made (`petakit5d:unmix:largeFileNeedsZarr`). Results of large files
made by 1.0.0rc3 or earlier with any of these options, or with a gaussian filter, are MATLAB's:
unmix them again under another `result_dir_name`, since existing results are kept. `save_16bit` is
None by default: large files keep the class of their channel, as MATLAB's do (frames in memory are
made uint16); `save_16bit=True` rounds single channels to uint16, with a line that says so.

## Which files are unmixed together (`tools.unmix`, UM2)

Bug fix, 2026-12-24 (standing permission of 2026-12-21 for reviewed fixes). MATLAB's
`groupImageFilenamesByChannels` gives each file the free file of the other channel whose name has the
longest common start plus end. The start ends at the camera's letter, so what follows it counts from the
end only, and there the last digits of `msecAbs` come before the stack number. Two kinds of data get
wrong pairs, that is, a channel is unmixed with another time point's image:

- **The time points are counted by `stack`** (`Iter` is the same in all names) and the channels'
  `msecAbs` differ. Nothing has to be missing, and there was no message. In an example of 12 time points
  2003 ms apart, with CamB 7 ms after CamA, all 12 pairs were wrong.
- **A channel lacks a file** that is not the last one: pairs after it can be wrong, also with `Iter`.

`unmix_channels_dataset` pairs the files by the iteration, stack, tile and time numbers of their names
(`pipeline.filenames.group_channels_by_time_point`). A time point that a channel lacks is left out,
with MATLAB's warning "Some images do not have all channels and are excluded for unmixing!", to which
the port adds the folder, how many groups of files are left out and a file of the first one. MATLAB's
rule, which is `group_image_filenames_by_channels` as before, still decides where the names don't tell
the time points:

- a file has no such numbers, or two files of a channel have the same ones;
- no time point is in all channels: each camera counts its own images. With three or more channels one
  time point must be in every one of them, since only such groups are unmixed;
- the channels were taken together, by `msecAbs`, but have other numbers: these cameras count their own
  images too. A file counts as evidence where its nearest file in the other channel is at least 10 times
  nearer than the second nearest, and half or more of these files must have other numbers. This is not
  looked at where a channel has one `msecAbs` twice.

Where MATLAB's pairs were of one time point, the groups and their order are the same, but for cameras
that count their own images and are not recognized (below).

**A warning where MATLAB's rule can be wrong** (`petakit5d:unmix:unlikeFiles`, once a folder). Where a
file has no numbers or a channel has the same ones twice, and with three or more channels of which every
two share time points but not all, the port compares the numbers within MATLAB's groups and warns if they
differ. It says in how many groups, and names two files of the first one. A single stray file such as
`CamA_ch0_mean.tif`, two series in one folder, or a pattern that takes two channels (`CamA` where there
are `CamA_ch0` and `CamA_ch1`) lead to it. The groups stay MATLAB's.

**What the names can't tell.**

- Cameras that count their own images, share some numbers and whose `msecAbs` are far apart (half a period,
  say) or missing look like channels that lack files. Their files are paired by the numbers, which is
  wrong for them, and the time points that seem to be missing are left out, with the warning.
- Cameras that count their own images and are recognized get MATLAB's pairs, without a message. These can be
  wrong too: where `stack` counts and the `msecAbs` differ, MATLAB's rule is no better than above.
- A channel that comes almost a whole period after the other (more than ten elevenths of it) is nearest to
  the next time point. It is taken for a camera that counts its own images, and MATLAB's rule decides.

**Check older results** of the port up to 1.0.0rc4, and of MATLAB, if one of these is true of the raw
files' names: the time points are counted by `stack` and the channels' `msecAbs` differ, or a channel
lacks a file. Unmix such data again under another `result_dir_name`, since existing results are kept.
**This doesn't repair data for which MATLAB's rule still decides**: folders with a file without
numbers, with several series or with patterns that take several channels each (the warning above names
them; sort the files or give other patterns first), and cameras that count their own images.

## Resampling datasets (`tools.resample`, RS1 and RS2)

Bug fix, 2026-12-23 (standing permission of 2026-12-21 for reviewed fixes). `XR_resample_dataset` with `largeFile` and without
`saveZarr` writes zarr folders named `<name>.tif`, which no tiff reader opens and which a later
search for `.zarr` files misses. The port names them `<name>.zarr` (RS1). A folder with the old name
is neither taken for the result nor removed; the call names it in one line, and renaming it to
`.zarr` makes it the result. The case `ds.large.tif_names` compares the voxels with MATLAB's.
Large files keep the class of their data, as in MATLAB, whatever `save_16bit` says: a line says so
where it matters.

MATLAB's wrapper doesn't pass `blockSize` to the tasks of files that are read whole, whose zarr
results have chunks of 256 whatever is asked for; the port passes it (RS2). The case
`ds.tif.cubic.zarr_out` compares the voxels and files with MATLAB's chunks.

## PSF detection and analysis in one call (`tools.psf_analysis`, PS1)

Bug fix, 2026-12-23 (standing permission of 2026-12-21 for reviewed fixes). `XR_psf_detection_and_analysis_wrapper` runs its
detection without `parseCluster` (whose default is true) and its analysis without `xyPixelSize`
(0.108). The port passes both. For data with another pixel the figures and info files that this
function made in 1.0.0rc3 or earlier have wrong lateral axes, widths and OTFs; `psf_analysis_dataset` called
by itself was right.

## Deskew and rotation of files too large for one job (`deskew_rotate.dataset`, DR1)

A file in one piece asks for the memory of `estimate_deskew_rotate_memory`. A stitched volume can need
more than a job may have; the framework then cuts the request to `maxCPUNum` x `memPerCPU`, as
MATLAB does, and every try is killed. `large_file=True` does such zarr files in blocks. With
`save_zarr=True` the port does it by itself where the largest file doesn't fit, or without jobs where
it doesn't fit the machine (or the container, or the Slurm job, that it runs in), and prints the
estimate, the limit and the choice in one line. The decision is made once for the call, from the
largest file, so that the files of one call are done in one way.

Everything else stays in one piece, with a warning before the first job goes out: `large_file`
gives zarr results only, and takes no tiff file, separate deskew and rotation, rotation left out,
objective or z-stage scan, flat field, background or mask, other axis order or partial file. An option
given in the call is never changed: `large_file=True` is as before.

## The jobs of a few large volumes (`deskew_rotate.dataset`, DR2)

MATLAB makes tasks of at least 2 batches and gives a job 1 CPU. A volume of 4 batches is then 2 tasks:
its own job computes one, and the other waits for a job of its own, or for the first to end if that job
stays in the queue. With hundreds of volumes the other volumes use the CPUs meanwhile. With a few,
nothing does.

So where the volumes still to be made are at most 16 tasks of 4 batches (16 volumes of up to 4 batches,
or one of 64), a cluster call makes such tasks, and gives the volumes' jobs and those of their blocks
4 CPUs. The tasks hold at most 64 CPUs, in no more jobs than before. A batch took about 4.7 s on 1 CPU,
1.7 s on 4 and 1.3 s on 8.

Volumes of 76 x 4070 x 2304 voxels (4 batches), result 1232 x 4070 x 2207, `uint16`, on a shared cluster,
median of 3 rounds; the files are the same, byte for byte:

| volumes | the call before, s | now, s | CPU s held, before and now |
|---|---|---|---|
| 8, jobs start at once | 15.7 | 11.0 | 200, 290 |
| 16, jobs start at once | 17.1 | 10.9 | 400, 570 |
| 2, block jobs stay in the queue; from the start of the first job | 22 | 8 | 44, 60 |

- **Given values are obeyed:** with `cpus_per_task` or `task_size` in the call nothing is chosen
  (`cpus_per_task=1` is MATLAB's way), nor with `cpusPerTask` or a `minCPUNum` above 4 in the config
  file. `parameters.json` names 1 CPU where none is given.
- **MATLAB's jobs as before** for more tasks than that, or more volumes than `maxJobNum` (other volumes
  then wait for jobs already), for GPU blocks, and with `wholeNodeJob`, `GNUparallel`, `"coordinatorCompute": false`
  or a `maxCPUNum` below 4, and where a file can't be read (its own job then says so). Results that are
  there don't count as volumes.
- **Little memory a CPU** (`memPerCPU`) can give the jobs more CPUs than 4 anyway. The tasks are of 4
  batches there too, which is slower for volumes of many batches than MATLAB's 2: pass `task_size=2`.
- **Tries after a failure** have at most the CPUs and memory that they had before (8 CPUs, or what the
  memory needs), and a job that does its volume's only task itself doesn't wait for the marker of a try
  that was killed.
- **A stopped call** that is started again with its `uuid` goes on with the finished tasks: a volume that
  has some keeps their size, however many volumes the new call has (a flag is named after its task's
  batches). Where jobs of the first call still run, both can make the same batches, with the same voxels.
- **A call knows its own volumes only.** A script that makes many calls at once, one for each volume, gets
  4 CPUs for each, about 1.4 times the CPU time held: where the CPUs are the limit, pass `cpus_per_task=1`.
- **A caller with fewer than 4 CPUs** that computes volumes itself (`master_compute`) keeps MATLAB's task
  size, so that a job takes a part of its volume (then twice the tasks, of 4 CPUs each).
- **Without jobs** nothing changes: the batches of a volume run one after another on all CPUs, of which
  they keep about 4 of 8 and 7 of 24 busy. `parse_parfor=True` runs them side by side in local processes
  (0.9 times the time on 8 CPUs, 0.8 on 24, 0.7 on 48).

## Imaris conversion (`tools.imaris`, approved 2026-12-02)

The port calls Parallel_Imaris_Writer's Python API (the `imaris` extra: 1.5.0 or newer since
2026-12-23, 1.4.0 from 2026-12-10, 1.3.1 from 2026-12-07, after 1.3.0 earlier that day and 1.2.0 before), where MATLAB's
`XR_imaris_conversion_data_wrapper` runs the converter it bundles, 1.1.0, as a command. The
references are MATLAB's wrapper run with 1.4.0's command line as its `converterPath` (1.2.0's, then
1.3.0's, until 2026-12-07, then 1.3.1's until 2026-12-10; the port's files are 1.5.0's, below; MATLAB checks the converter's version,
which is in the cases' code and so in their keys, and the older references stay in the store), so
that the port's files can be compared with MATLAB's; MATLAB as shipped is recorded beside them.

**The comparison.** `.ims` files are compared by content (`testing.content.ims_content`, the
harness's `ims` kind): every group, every attribute, every dataset decoded, the `Data` volumes at
their true size; the start time (the first input's modification time) masked, the time points
as offsets from the first, the writer's `Version` left out. Two runs of the same conversion
write other bytes.

**Equal to MATLAB's wrapper with 1.4.0** (`tests/tools/test_imaris.py`, oracle 45b2bb1; with
1.2.0, 1.3.0 and 1.3.1 before): 20
conversion cases, every file of each (the `.ims`, `timepoints.txt`, `parameters.json` and
`parameters.mat` by content, `converterPath` left out): TIFF, MATLAB's zarr, a box, MATLAB's
defaults (three channels), voxel and block sizes that are not short decimals (MATLAB's
`'%.20f'` text kept), uint8, single and uint32 from TIFF and zarr, time stamps in the names,
four resolution levels, the patterns' order, `resultDirName` with `overwrite` and `uuid`, an
existing result, two datasets, a dataset in two folders, a box inside files of two sizes; and
MATLAB's errors (two size mismatches, a box past the smaller files, two inputParser refusals)
with their identifiers and messages. The port's `(z, y, x)` zarr gives the same content as
MATLAB's zarr and TIFF (pytest). The demo's Imaris step: [phase2.md](phase2.md), row 4.

**1.3.0 against 1.2.0.** The 28 cases of the command line made again with 1.3.0's (2026-12-07)
give the same files as 1.2.0's: every `.ims`, `timepoints.txt` and `parameters.mat` equal by
content, the 7 errors with the same identifiers and messages; `parameters.json` differs only in
`converterPath`, the launcher's temporary path, which the comparison leaves out. One conversion
through the Python API with each (two time points x two channels of TIFF, block size 16) gives
files of the same size, HDF5 superblock version 2, the same datasets, chunks, filters and stored
sizes, and the same attributes but `Version` (`1.3.0` for `1.2.0`, left out of the content):
1.3.0's HDF5 2.3.0 writes what 1.2.0's 1.14.6 wrote. Linux's file lists are the same
(`<folder>//<name>` for a folder given with its `/`); 1.3.0's change of them is Windows' (`/`
for `\`, parity row F10, where the port already wrote `/`).

**1.3.1 against 1.3.0.** 1.3.1 fails a conversion when the storage fails the read of a Zarr chunk
file that opened, where 1.3.0 could write the chunk the same thread had read before it, without
an error; it bundles the readers of cpp-zarr 1.8.4 (1.8.3 before) and cpp-tiff 1.8.1. The 28
cases of the command line made again with 1.3.1's (2026-12-07) give the same files as 1.3.0's:
every `.ims`, `timepoints.txt` and `parameters.mat` equal by content, the 7 errors with the same
identifiers and messages, `parameters.json` different only in `converterPath`. One conversion
through the Python API with each, from TIFF and from the port's Zarr (two time points x two
channels, block size 16), gives files of the same size, the same datasets, chunks, filters and
stored sizes, and the same attributes but `Version` (`1.3.1` for `1.3.0`; the TIFF file's
recording dates are its inputs' modification times). A Zarr dataset with one chunk file made a
folder, emptied, cut to half its bytes or made unreadable fails the conversion with PIW's
`could not read <array>` in both (`petakit5d:imaris:notConverted`, no `.ims`, no temporary file,
no `timepoints.txt`): the failure 1.3.1 fixes, a read error of the storage after the file
opened, was not reproduced on a local file system.

**1.4.0 against 1.3.1.** 1.4.0 converts every slice of an ImageJ stack saved as one uncompressed
TIFF directory followed by its slices (ImageJ, Fiji and tifffile's `imagej=True` for stacks of
4 GiB or more; tifffile's `truncate=True` for any), where 1.3.1 and earlier converted its first
slice only, with no error, although MATLAB's size check (`getImageSize`, the port's
`get_image_size`) counted every slice; it bundles the readers of cpp-tiff 1.9.0 and cpp-zarr
1.9.0 and their libgomp (decision 0008). The 28 cases of the command line made again with
1.4.0's (2026-12-10) give the same files as 1.3.1's: every `.ims`, `timepoints.txt` and
`parameters.mat` equal by content, the 7 errors with the same identifiers and messages,
`parameters.json` different only in `converterPath`. One conversion through the Python API with
each from the same inputs (two time points x two channels of 20 x 40 x 32 uint16, block size
16), from TIFF and from both Zarr layouts, gives files with the same datasets, chunks, filters
and stored sizes, and the same attributes but `Version` (`1.4.0` for `1.3.1`). From two such
ImageJ stacks of one directory each, 1.3.1's file holds one slice (`ImageSizeZ` 1) and 1.4.0's
all 20, equal to the input (`test_an_imagej_stack_of_one_directory_is_converted_whole`).
An `.ims` file made from such a stack
with 1.3.1 or earlier holds one slice: convert it again.
MATLAB's bundled 1.1.0 was not checked on such stacks.

**1.5.0 against 1.4.0.** 1.5.0 writes the file with code of its own (on Linux and macOS), so the
chunks lie in another order; it bundles 1.4.0's readers and libgomp. The references above were not
made again: the port's files with 1.5.0 equal those of 1.4.0's command line by content, in every
case. 21 datasets converted through the port with each (2026-12-23; uint8, uint16, uint32 and single
from TIFF and both Zarr layouts, four resolution levels, a box, `process_block_size`, one task per
volume) give the same groups, attributes, histograms, thumbnail and compressed chunks, byte for
byte, but `Version`, and the same `timepoints.txt`; the files are up to 0.4 MB larger. By its release
notes other content differs only for: the display range of single data (it keeps its fraction: the
range of values from 0 to 1 was `0.000 0.000`), the histograms of the smaller levels of single and
uint32 data (1.4.0's changed from run to run), and what 1.4.0 wrote wrong (I7; uint32 values of
4294967168 or more in the smaller levels; compressed chunks as long as their data, which Imaris and
h5py misread). Checked here with both releases: the crops of I7; volume tasks of two datasets in two
threads, which 1.4.0 swapped (360 of 720 volumes wrong; none with 1.5.0), so that the port's lock is
gone; single data with an infinity, with 1.0 but for a few values just below, or around 1e30, which
1.4.0 did not finish; a TIFF file replaced during the conversion by one of another size, number of
planes or type, and an input written again between the volume tasks, which 1.4.0 converted without a
word and which fail the conversion now.

**I1: 1.2.0's file, not 1.1.0's.** Measured against MATLAB as shipped (reference-only cases
`shipped.*`):

| Input | Attributes that differ | Datasets that differ | What |
|---|---|---|---|
| TIFF, 2 time points x 2 channels, 40 x 32 x 20, block size 16 | 22 of 75 | 13 of 13 | 1.1.0 records 48 x 32 x 24 (`size + mod(size, block)` along y and z), with `X`, `Z`, `ExtMax0`, `ExtMax2` to match; its histograms, `ColorRange` (`0.000 1600.000` for `448.438 1600.000`) and thumbnail count the zero padding; channel names `First channel`, `Second channel` for the patterns; `Creator` `TestC`; `LSMEmissionWavelength` `700` and `OtherChannelParameter`, which 1.2.0 leaves out; the second time point 1 s after the first, where 1.2.0 takes the names' `msecAbs` stamps (equal here) |
| zarr, 2 x 2, 48 x 32 x 32, block size 16 (no padding) | 8 of 75 | 0 of 13 | the names, `Creator`, the placeholders and the time point; voxels, histograms and thumbnail identical |
| the demo's two time points, 1800 x 1817 x 270, block size 64 | 41 of 108 | 31 of 31 | the padded sizes at all 5 resolution levels, as above; the level-0 voxels identical at the true size |

**I2.** A non-empty `converterPath` is refused (`petakit5d:imaris:converterPath`): the port runs
no binary, and ignoring a path would convert with another converter than the one asked for.

**I3.** A box with TIFF input is converted. MATLAB refuses it
(`XR_imaris_conversion_data_wrapper:bboxNeedsZarr`, recorded as `bbox.tiff`) because the bundled
converter cropped the output of TIFF input but not the TIFF it read; 1.2.0 and later crop TIFF as
zarr (the TIFF crop's content equals the zarr crop's, test `test_bbox_of_tiff_input_is_cropped`).

**I4.** MATLAB's bash task ignores the converter's exit status. With a pattern that matches no
file (recorded as `conv.pattern_without_files`) MATLAB makes the result folder and its
parameters files, its framework runs the failing converter three times (360 s here) and leaves
`<name>.tmp`, and the wrapper returns normally; it also makes each dataset's result folder and
parameters files before it checks the next dataset. The port checks every dataset of the call
before it makes anything for any of them, and refuses such file sets (`petakit5d:imaris:inputFiles`,
PIW's message), the types, layouts, boxes and values PIW would refuse (`unsupportedType`,
`typeMismatch`, `mixedLayouts`, `unsupportedLayout`, `badBbox`, `badValue`). A conversion that fails
anyway runs once wherever it runs in the calling process (local mode, and on a cluster one dataset
with `masterCompute`, the defaults, also when that task goes to Slurm because it does not fit
the master's memory); as Slurm jobs it gets the framework's three tries. The call then raises
`petakit5d:imaris:notConverted`, naming each missing file and its cause, in local and cluster
mode alike. It leaves the result folder with its parameters files, and no `.ims`, no
`timepoints.txt` lines and no framework marker; PIW removes its temporary file (a conversion
killed from outside can leave PIW's `<name>_<uuid>_<8 hex>.ims` and `.ims.partial`; if only
the final `timepoints.txt` line or the publish fails after a complete conversion, the finished file
is removed, and a `timepoints.txt` block may stay).

**I5.** A dataset without matching files among several: MATLAB warns (`Folder ... does not
contain any file that contains the given channel patterns!`), then passes empty paths to its
framework, which fails (`MATLAB:fileparts:MustBeChar`, recorded as `conv.no_files`, where that
dataset is the first). The port
gives the same warning, skips the dataset and converts the others. A MATLAB bug.

**I6.** A dataset in several folders (a cell inside `dataPaths`): MATLAB's path loop appends
`'/'` to the dataset's cell as one more folder, so its converter also searches the root folder
and `timepoints.txt` lists `Folder Names: <a>/,<b>/,/`. The port gives the folders as they are;
the case `conv.two_folders` masks the `,/` and is otherwise equal.

**I7**. With a box, the files of a dataset may differ in size. For TIFF files that differ in height
or width, `convert_to_ims` of 1.2.0 to 1.4.0 read the files that differ from the first one wrong and
reported success, and so did the port until 1.0.0rc3; 1.0.0rc4 converted such datasets through the
writer's cluster steps, and refused single and uint32 data and Windows. 1.5.0 reads them right, so
the port calls `convert_to_ims` again, for every type and system. Six files of six sizes at once,
and four 2D images: 5 of 6 and 2 of 4 volumes wrong with 1.4.0, none with 1.5.0, in each of the four
types. The voxels are the inputs' in the box, and the file (attributes, histograms, display range,
thumbnail, compressed chunks) equals that of the same files cropped to the box before
(`test_a_box_of_tiff_files_of_different_sizes`).

**I9**. Two different datasets of a call can name the same `.ims`: with `resultDirName` `../ims` and
first files of the same name. MATLAB's framework finds the first one's file and takes the second for
done, without a message; so did the port, and with one task per volume it raised for the second after
it had converted the first. The call is refused before anything is made
(`petakit5d:imaris:sameResult`), as the writer's own `convert_dataset` does since 1.5.0. The same
dataset given twice is converted once.

**I10**. macOS writes a file `._<name>` beside each file on a network share. MATLAB's `dir` lists them,
and its size check fails on them; the writer no longer takes them since 1.5.0. The port leaves them out
of its lists.

**I11**. A channel's files are its time points in the order of their names, and MATLAB, the port and
the writer up to 1.5.0 compare only the channels' numbers of files: where CamA lacks one time point and
CamB another, the time points between them combine images of different times. The port warns
(`petakit5d:imaris:unlikeFiles`) where the iteration, stack, tile and time numbers of the names tell
(`filenames.unlike_time_point`). The file is as before.

**Zarr v3 arrays in MATLAB's layout** (shape `[ny nx nz]` with a `transpose` codec reversing the
axes, at the top or inside the sharding codec: MATLAB writes them only with `'zarr_format', 3` or
`convertZarrToV3`, cpp-zarr with `write_zarr(order='F', zarr_format=3)`) are converted as MATLAB's
v2 arrays of the same data, as MATLAB's wrapper converts them: io's layout rule
([io.md](io.md), A2) gives the writer `input_axes='yxz'` and MATLAB's size check their sizes.
A Zarr v3 array of another axis order, or one cpp-zarr does not read, is refused
(`petakit5d:imaris:unsupportedLayout`, from io's `ZarrLayoutError`) before anything is made,
where MATLAB's wrapper would convert the array of its shape; resave it first.

**Speed** (the gate: no time added to the converter, start-up at most 1 s; 5 interleaved rounds
on a c24 node, 24 CPUs, 2 channels x 3 time points of 400 x 1024 x 1024 uint16 in `/dev/shm`):
the port 6.24 s, the command line 6.44 s (medians), start-up 0.15 s: met. On the node's disk
(600 x 1024 x 1024) both were I/O-bound and varied by 3x, and the port was slower in all 5
rounds (132 to 434 s against 127 to 184 s); not decided there.

**Not compared:** the speed on macOS and Windows (CI runs the conversions there with the wheels from
PyPI since 2026-12-02, 1.5.0's since 2026-12-23, for their results).

**I8. One task per volume** (`task_per_volume`, Python only; no MATLAB counterpart). By default on a
cluster for uint8 and uint16 data, with at most 12 jobs of 8 CPUs at once where MATLAB's wrapper has
one job per dataset ([../guide/imaris.md](../guide/imaris.md)); `False` is MATLAB's way. In cluster
mode the parameters files have the field `taskPerVolume`, which MATLAB's don't have. A faster way,
same file; 2026-12-23, standing permission.
The volumes are converted as separate tasks through Parallel_Imaris_Writer's cluster steps. For
uint8 and uint16 data the file equals the one-process conversion's: every group, attribute,
histogram and thumbnail, and every compressed chunk byte for byte; only the chunks' places in the
file differ (`test_a_task_per_volume_gives_the_one_process_file`: TIFF, both zarr layouts, a box,
three time points of two channels). single data, whose histograms and display range the cluster
steps do not reproduce exactly, are refused, as are uint32 data and Windows.