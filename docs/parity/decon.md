# Differences from MATLAB: decon

The port matches MATLAB bit for bit unless an oracle case declares a tolerance
(`petakit5d.testing.compare.tol`, see [testing.md](../testing.md)). This page lists the
tolerances of `petakit5d.decon` beyond record 0006's FFT backends, with what was measured and
why the values differ. Each case's `reason` names its row.

## deconvlucy (the 'original' method, `decon.other_methods`, B11; approved 2026-11-18)

| Output | Backend | Tolerance | Status | Why |
|---|---|---|---|---|
| single, uint8, uint16, int16 results; error ids; OTF realness | exact | bit for bit | measured: 53 of 53 such outputs identical | the iterations are MATLAB's double arithmetic; the last bits of lambda vanish in the rounding to the class |
| double results (double data; the cell form's double estimates and changes) | exact | max <= 1e-13 of the largest value, relative L2 <= 1e-13 (`DOUBLE_TOL`) | approved 2026-11-18 (parity row N2) | MATLAB's acceleration factor comes from BLAS (MKL) dot products, whose order follows the CPU's SIMD and the thread count; the port sums in a fixed order. Measured: <= 18 ulp, max 1.1e-15 of the largest value on the estimates, 1.3e-14 on the changes (relative L2 <= 1.1e-14) |
| all results | permissive | 0006 (relative L2 <= 1e-4; integers at most 1 count in at most 0.1%) | record 0006 | the FFT backend |

Not compared on the permissive backend: a PSF with negative values (relative L2 3e-4: negative
PSF values amplify FFT round-off; exact backend bit-identical).

## OMW with many iterations on the default FFT backend (P3; approved 2026-11-19)

The widefield decon of demo_widefield_and_confocal_deconvolution (`WF_raw.tif`, 501 x 571 x 501;
OMW, wienerAlpha 0.02, OTFCumThresh 0.65, hannWinBounds (0.8, 1.2), background 100, 20
iterations) is the one decon of the demos and the real-data workflow whose default-backend result
is outside record 0006 ([demos.md](demos.md), row 8). Measured iteration by iteration against
MATLAB's CPU result (task X14), as uint16 voxels off by 1 / off by more / the largest difference.
"Exact arithmetic" is the same OMW in double precision on the same single-precision PSF and back
projector (pocketfft's and SciPy's double transforms agree on it within 3.5e-13).

| Iterations | default backend | its iterations alone (MATLAB's back projector) | MATLAB's GPU result | exact arithmetic | MATLAB's bits, one PSF value 1 ulp up |
|---|---|---|---|---|---|
| 2 | 6,801 / 0 / 1 | 6,435 / 0 / 1 | 12,327 / 0 / 1 | 4,869 / 0 / 1 | 3,387 / 0 / 1 |
| 5 | 12,652 / 0 / 1 | 11,717 / 0 / 1 | 16,165 / 0 / 1 | 8,765 / 0 / 1 | 5,594 / 0 / 1 |
| 10 | 18,185 / 82 / 68 | 17,650 / 64 / 48 | 24,973 / 69 / 52 | 12,952 / 64 / 55 | 7,215 / 46 / 35 |
| 20 | 505,369 / 4,586 / 1,782 | 337,279 / 3,130 / 866 | 332,901 / 3,061 / 817 | 345,464 / 3,182 / 864 | 245,604 / 2,369 / 807 |

- **MATLAB's CPU result is the one far from exact arithmetic.** At 20 iterations it is 1.1e-3
  (relative L2) from it, with 3,182 voxels off by more than 1; MATLAB's GPU result is 1.3e-4 from
  it (123 voxels) and the default backend's iterations 9.6e-5 (75 voxels, the largest by 68). At
  the brightest differing voxel, (z, y, x) = (297, 78, 123), MATLAB's CPU result is 48,379, exact
  arithmetic 47,515, MATLAB's GPU result 47,562 and the default backend's 47,599. The difference
  to MATLAB's CPU result is that result's own rounding, amplified. The back projector, whose last
  bits differ (P4), adds about what moving one PSF value by one ulp does.
- **Users' measures.** At 20 iterations the default backend's result has a PSNR of 108 dB against
  MATLAB's (MATLAB's GPU result 112 dB), a mean SSIM of 1 - 1.3e-8 with no voxel's local SSIM
  under 0.995, and 3.3% of its z MIP's pixels differ (MATLAB's GPU result: 2.2%). The voxels off
  by more than 1 lie in 157 spots that hold 0.9% of the intensity; each spot's integrated
  intensity agrees within 3.2% (median 0.3%) and its centroid within 0.13 voxels. Changing the
  data by -1, 0 or +1 count per voxel (their noise is about 7 counts) changes the result 35 times
  as much (relative L2 5.8e-2, PSNR 77 dB).
- **When.** Up to 7 iterations at most 6 voxels are off by more than 1, by 2; from 8 on the
  differences grow, fastest from 14 to 17 (at 16 the largest is 23,789 counts), and from 17 on
  4,600 to 10,700 voxels are off by more. On the same data, hannWinBounds (0.8, 1.0) with
  wienerAlpha 0.02 gives 460 voxels off by more at 20 iterations (the largest by 1,541), and
  (0.8, 1.2) with 0.05 gives 2,049 (12,858); (0.8, 1.0) with 0.005 diverges on both backends
  (overflow from 8 iterations). Light-sheet data stay within 0006 with 20 OMW iterations
  (demo_useful_tools' debug decon: off by 1 in 0.0031% of voxels), and RL on the widefield data
  stays off by 1 at 30 iterations (in 0.134% of the voxels, above P2's 0.1% from 26 iterations
  on). That RL case is listed with P3 too (approved 2026-11-19); P2 is unchanged.
- **Not reduced by** the FFTs and OTFs in double precision (they give exact arithmetic's result:
  3,182 voxels off by more at 20 iterations, at 2.1 to 3.8 times the time per iteration) or
  pocketfft behind MATLAB's FFT driver (4,073, the largest by 1,429; 2.2 times): an accurate
  computation lands near exact arithmetic, and so as far from MATLAB's CPU result as that result
  is from exact arithmetic. The exact backend gives MATLAB's bits, at 3.0 times the default
  backend's time per iteration (24 threads).

## The decon tasks use the wrapper's generated PSF (DC1; approved by the user, 2026-12-03)

**What MATLAB does.** XR_decon_data_wrapper generates each PSF once, before its tasks, at the
data's z step `dz` (`psf_gen_new(psf, dzPSF, dz, 1.5, 'masked')`, cropped to its support when
`RLMethod` is not 'omw', a case-sensitive test), whatever `skewed` and `deconRotate` (the wrapper
has no deskew option), and writes it as `<result folder>/psfgen/<psf>_<RLMethod>.tif`, with
`RLMethod` as given. The RLdecon of its tasks (XR_RLdeconFrame3D, the in-memory batches of
RLdecon_large_in_memory, the in-place blocks of RLdecon_for_zarr_block) looks for that file under
the lower-case method name (XR_RLdeconFrame3D lowers the name). A task that does not find it
generates its own PSF, at RLdecon's z step `dz sind(|SkewAngle|)` (RLdecon has no
`objectiveScan` from these callers), and an OMW back projector from it, saved under the name the
wrapper's tasks load (its name holds the OMW parameters, not the PSF), so later tasks load it
too. XR_RLdeconFrame3D also saves its own PSF (cropped to the data) under the lower-case name;
the in-memory batches and the in-place blocks generate it again in every batch. A task misses
the wrapper's file when it starts without it (a job run alone, a file removed, or a direct call
of one of these functions from a script or the command line) and, on a case-sensitive file system
(Linux's), in every task of a wrapper run with a method name not in lower case ('OMW',
'Simplified'). On a case-insensitive one (macOS' and Windows' defaults) the two names are one
file, and MATLAB's tasks read the wrapper's file (for 'OMW' cropped).

**When the two PSFs differ.** psf_gen_new resamples only when the data's step is coarser than the
PSF's (`dz_data > dzPSF`), to `round(nz dzPSF / dz_data)` planes. With `dz <= dzPSF` neither the
wrapper (`dz`) nor RLdecon (`dz sind(|angle|)`, smaller) resamples, and a task's own PSF is the
wrapper's bit for bit when the PSF fits in the data (only the psfgen file's name differs; and for
'OMW' the crop, as MATLAB's wrapper crops it and RLdecon's 'omw' does not); with `dz > dzPSF` the
wrapper resamples and RLdecon resamples less or not at all, so the plane counts differ (unless they round alike).
Settings such as dz 0.25 um with dzPSF 0.1 um are common; `tests/decon/test_task_psf.py`'s dz 0.2
with dzPSF 0.1 gives 16 planes from the wrapper against 29 from RLdecon's step.

**The port.** Its decon tasks always use the wrapper's PSF: they read
`psfgen/<psf>_<RLMethod>.tif` under the method name as given (the name the wrapper writes, in any
case) and, where RLdecon would generate its own, first make that file with the wrapper's own
function. The wrapper's crop test ignores the name's case too (approved by the user,
2026-12-03): 'OMW' is not cropped, as 'omw'. So the PSF, the back projector and the result do not
depend on the method name's case, on how a task started or on the file system, also in a folder
that an earlier run (MATLAB's, the port's with another name or with `matlab_quirks`) left files
in: a PSF or back projector file of another PSF is made again (side effects below). Where frames
or batches crop the PSF (data smaller than the PSF along some axis), the back projector reused is
the first one made in the folder, as in MATLAB (an earlier, larger frame's back projector is
cropped to the data), so there the result can depend on which frame or block ran first, as
MATLAB's does. Against MATLAB:
with 'omw' and the other methods in lower case the port's whole runs are MATLAB's on every system,
in a fresh folder or one whose files came from runs of the same PSF and settings (the stated
differences below: a back projector of other OMW settings, or of an earlier frame of another size
smaller than the PSF, is made again where MATLAB reuses it; a hand-made PSF in `psfgen/` is
replaced; a failed read raises);
with 'OMW' they are MATLAB's 'omw' runs, so they differ from MATLAB's 'OMW' runs on macOS and
Windows (which use the wrapper's cropped PSF) and, when `dz > dzPSF`, from MATLAB's 'OMW' runs on
Linux (whose tasks make RLdecon's own PSF at `dz sind(|angle|)`); at `dz <= dzPSF` they are
MATLAB's Linux 'OMW' runs but for the two PSF files. With 'Simplified' (cropped either way) they
are MATLAB's 'simplified' runs and its macOS and Windows 'Simplified' runs, and differ from its
Linux ones only when `dz > dzPSF`. `matlab_quirks=True` gives MATLAB's Linux behaviour: the
wrapper's case-sensitive crop, the lower-case name in the tasks, and RLdecon's own PSF without
the file.

**The assumption.** `dz` as it is is the right step if the PSF is measured with the same scan as
the data (both steps then along the same axis), which the port assumes; neither MATLAB path
consults `skewed`, and the wrapper, the path every production run takes, uses `dz` as it is.

| Row | Where | MATLAB | The port (default) | Evidence |
|---|---|---|---|---|
| DC1 | `decon_file` (XR_RLdeconFrame3D), `decon_large_in_memory`, `decon_large_in_place`, `decon_zarr_block` with `psf_gen`: a task without `psfgen/<psf>_<method>.tif` (a job run alone, after the file was removed, or a direct call: scripts, the command line), and on a case-sensitive file system every task of a run with a method name not in lower case | the file looked for under the lower-case method name; without it RLdecon's own PSF at `dz sind(\|angle\|)`, and the back projector, OTF and mask made from it, the PSF saved under the lower-case name (by the frame task) | the wrapper's file read under the method name as given (`rl_decon_file`'s `task_psf`, the large-file functions' and the block's `wrapper_method`, which `decon_file` passes on); where RLdecon would generate its own, the task first makes the wrapper's file with the wrapper's own function (`rl_file.make_task_psf`, `wrapper_psf`; a temporary name, never replacing a file another writer published first), and a file of other content (another PSF, or a back projector of another PSF) is made again (below); so its PSF, back projector and result are the wrapper's run's, on every file system; the wrapper's crop test (and so the tasks') ignores the name's case ('OMW' as 'omw', not cropped), so the result does not depend on the case either. `matlab_quirks=True` (`'matlab_quirks', true` in the MATLAB-name layer; also `decon_dataset`'s, passed to its tasks) gives MATLAB's everywhere. `rl_decon_file` (RLdecon called directly) is unchanged | cases of `tests/decon/test_task_psf.py`: `wrapper.*`: MATLAB's wrapper (RL with a resampled PSF, OMW with `skewed` true and false, deconRotate, in-place RL and OMW with `skewed` true and false, in-memory) against the port's wrapper whose tasks start without the file, bit for bit on the exact backend; `wrapper_omw_upper.*` (the default with 'OMW' against MATLAB's runs with 'omw', at dz > dzPSF, MATLAB's `wrapper.omw.skewed_false` reference, and at dz = dzPSF: the same files but the PSF file's name and the method in the parameter files), bit for bit; `wrapper_case_default.omw_upper.dz_psf` (the default with 'OMW' against MATLAB's Linux 'OMW' run at dz = dzPSF: every file but the two PSF files), bit for bit; `wrapper_case_found.*` (MATLAB's runs that find the wrapper's file under the lower-case name, as on a case-insensitive file system: 'OMW' and 'Simplified' at dz > dzPSF against the default, where the crop changes nothing; 'OMW' at dz = dzPSF against `matlab_quirks` with a second, lower-case name for the wrapper's file, MATLAB's cropped PSF), bit for bit; `wrapper_case.*` (MATLAB's Linux runs with 'OMW' and 'Simplified', and 'OMW' at dz = dzPSF, the wrapper's file cropped) with `matlab_quirks`, bit for bit (these MATLAB comparisons need the golden store, and the `.exact` ones the exact backend, so CI's macOS and Windows runners skip them; there the pytest functions compare the port with itself); `lone_block.*` (RL, OMW with `skewed` true and false): MATLAB's lone block with `matlab_quirks`; in `test_file.py` the frame cases in the default mode (`dzPSF` = `dz`; `frame.method_case` with the psfgen file's name mapped, `frame.method_case.quirks` as it is; `frame.psfgen_cached`, a psfgen file that is not the wrapper's PSF, with `matlab_quirks`), and `mem.psfgen_false`, `place.psfgen_false`, `place.existing` in the default mode, the other in-memory and in-place cases with `matlab_quirks`; the pytest functions (lone tasks with 'OMW' and 'Simplified' equal to the whole run, a lone 'OMW' task at dz = dzPSF, the wrapper's 'OMW' file in both modes, the frame task and the large-file paths, a simulated case-insensitive file system in both modes, a stale back projector and a stale cropped 'OMW' PSF file made again, batches and one-plane frames that reuse the first back projector with no warning, the file check's tolerance, `psfGen` false, `wrapper_method`'s check) |

**Side effects of the default** (each tested): the task's PSF is made where RLdecon would make
its own, so a call that RLdecon skips (every result there) or refuses (an unknown method; a block
or batch with a method name not in lower case, called directly) makes no file, as MATLAB's; a PSF
the wrapper's generation fails on (all zero) leaves no file, and RLdecon's own path goes on as
MATLAB's lone task does (it prints the error and uses the raw PSF); a write or rename of the
task's file that fails (a full disk, a read-only folder) raises, so the task fails rather than
deconvolving with RLdecon's own PSF. A lone task or direct call writes
`psfgen/<psf>_<RLMethod>.tif` where MATLAB's in-memory batches and in-place blocks write none,
the frame task's file is the wrapper's (not cropped to the data), and no task writes a file under
the lower-case name when the method name is not in lower case (MATLAB's frame task does, on a
case-sensitive file system). Without `psfGen` the raw PSF a frame task saves keeps MATLAB's
lower-case name (that is not the generated PSF). Existing files are checked by their content, in the default mode only (`matlab_quirks`, as
MATLAB, reads them as they are). The wrapper's PSF file in `psfgen/` that is not the PSF the
wrapper makes under the default crop rule (a cropped 'OMW' file from MATLAB's wrapper or
`matlab_quirks`, a lone MATLAB task's own PSF, a PSF put there by hand) is made again under a
temporary name and replaces it (warning `petakit5d:decon:stalePsf`); to deconvolve with another
PSF, give it as the PSF file with `psfGen` false. An OMW back projector in `psfgen/` is reused
when its shape is the PSF's own or the PSF cropped to this task's data or to a batch of the same
file (`rl_decon_file`'s `file_shapes`, which the large-file functions and the in-place
controller pass on), and its content is the back projector of the PSF cropped to that shape, made
with this run's OMW settings. So MATLAB's reuse across the batches of a file is kept; every other
back projector is made again and replaces the file with its OTF and mask, in one rename (warning
`petakit5d:decon:staleBackProjector`): one of another PSF (a folder that MATLAB or `matlab_quirks`
processed with 'OMW' on any file system, including the support-cropped PSF's of macOS and
Windows), one of the same PSF made with OMW settings its name does not record (`skewed`, and
alpha or the threshold beyond the name's 6 decimals), and one an earlier frame of another size
made from the PSF cropped to its data, and, for a direct `decon_zarr_block` call without the
controller's `file_shapes`, one a block of another size made. MATLAB reuses each of these. A read of an existing PSF or
back projector file that fails is tried once more after 0.5 s and then raises (a file another
task is replacing); MATLAB, and `matlab_quirks`, go on with RLdecon's own PSF after a failed PSF
read. A file passes when its relative L2 difference from the one the task would make is at most
`1e-4` (`rl_file.FILE_CHECK_REL_L2`, shapes on three axes): the same PSF made by MATLAB and on the
permissive backend differs by at most 5.4e-8 (the PSF) and 2.3e-7 (the back projector) on
synthetic PSFs, and on the four demo datasets' measured PSFs (at their dz = dzPSF) not at all for
the PSF and by at most 8.4e-7 for the back projector, with no OTF mask value flipped; PSFs that
differ only in a 5% noise by at least 0.011 and 0.044, the cases above by 0.09 to 0.40. Where
the wrapper resamples (dz other than dzPSF, as at the demos' own z steps, dz/dzPSF 1.6 and 2), the
permissive backend's PSF also differs from MATLAB's in which voxels are nonzero: the Fourier
resampling leaves ringing at rounding level that the final `max(psf, 0)` keeps or zeroes, so 0.8
to 2.0 million of a demo PSF's voxels differ, each by at most 3.9e-8 of the PSF's maximum (relative
L2 at most 1.7e-7, within P1; on a 48x44x32 test frame the decon result moves by 1 count in 1
voxel, as the backend's own FFTs move it). The exact backend gives MATLAB's bits. A
check costs a PSF generation (2 to 6 ms for a 31^3 PSF) or a back projector generation (about
0.12 s), once per process for an unchanged file. `wrapper_method` must be
the method but for the case (`petakit5d:decon:wrapperMethod`; checked in both modes, then not
used with `matlab_quirks`). A lone
in-place controller on a cluster leaves the file to its blocks, so blocks that start at once may
each generate the PSF before one of them publishes it (the same PSF; a time cost only).

Not covered: a task gets `dz` and `dzPSF` through the wrapper's function string (`%.10f`); since
the PSF depends on the steps only through `dz > dzPSF` and `round(nz dzPSF / dz)`, the rounding can
change a task-made PSF only at an exact rounding tie of that plane count. The in-place and
in-memory controllers' border PSF with `Deskew` (only a direct call sets it) keeps MATLAB's
`dz sind(SkewAngle)`.

## The FFT domain padded to 7-smooth sizes (DC2; approved by the user, 2026-12-17)

**What MATLAB does.** decon_lucy_function and decon_lucy_omw_function make their OTFs at the
data's own size and run the iterations' FFTs there, on the CPU and the GPU. A large file's batches
have sizes such as 767 x 1072 x 1143 (z, y, x), whose prime factors (13 x 59, 67, 127) make slow
FFTs, and cuFFT's work area for them is larger than for smooth sizes.

**The port.** `fft_padding` (Python-only; `'fftPadding'` in the MATLAB-name layer,
`--fft-padding` with `pk5d`) chooses the FFT domain. Its default (None) depends on the method
(`decon.padding.MIRROR_BY_DEFAULT`): **`'mirror'` for OMW, the lab's method and the port's default
method (DC3, below); RL ('simplified', MATLAB's wrappers' default) keeps MATLAB's result unless
`fft_padding='mirror'` is given, and 'original' always** (the user, 2026-12-17). So a call that
names no method runs OMW with the mirror padding. `'mirror'` pads the data at the high end of each axis whose size
has a prime factor above 13 (`decon.padding.PAD_PRIME_ABOVE`; below) to the next size whose only
prime factors are 2, 3, 5 and 7 (`decon.padding.smooth_size`: 767 = 13 x 59 to 768, 1072 = 16 x 67
to 1080, 1143 = 9 x 127 to 1152; 1100 = 4 x 25 x 11 and 1144 = 8 x 11 x 13 stay), with their mirror
image (NumPy's and CuPy's `'symmetric'`: the
edge voxel repeated, then the ones before it). The OTFs of the PSF and of the OMW back projector
are made at the padded size (the back projector itself is made from the PSF, and cropped to the
data where it is larger, as before), the iterations run on it, and the result is cropped back to
the data before the post-processing. What decides which voxels count stays the data's own: the
all-zero check (`rl_decon_file`), the background (per voxel too: the background-subtracted data
are padded), the mask of nonzero voxels that `deconOffset` and `EdgeErosion` use, the damping's
input, the box of the result (`bbox`, `deconBbox`, a batch's region), the debug outputs (the error
metric and the estimates of the data's part). The GPU's memory check and the read-ahead's room
(`decon_file`'s `gpu_has_room`) use the padded size. Not padded (MATLAB's result): axes whose
sizes have no prime factor above 13 (when no axis has one, the data are deconvolved as they are), calls without iterations, and a PSF larger than the data along an axis
(MATLAB's error, `outSizeIsSmallerThanPsfSize`, as without padding). `fft_padding='none'` gives
MATLAB's result bit for bit, as before; every oracle and golden comparison with MATLAB runs with
it. The job logs say when a decon is padded, with the data's and the padded sizes ("FFT domain
padded (fft_padding 'mirror'): (z, y, x) -> (z, y, x)"; nothing when no axis is padded); the result's
`parameters.json` holds `fftPadding` 'mirror' then (DC6).

**Which axes are padded.** The rule is fixed (a size's prime factors), so the result never
depends on the machine, and the same on the CPU and the GPU, so the two keep agreeing. It was
chosen from OMW decons (2 iterations, `'none'`, warm, medians) at real batch sizes against the same
decon at the size's 7-smooth pad, along z, y and x in turn (the other two sizes 7-smooth: (n, 384,
384), (160, n, 512), (160, 512, n)), on an A100 80 GB, a Titan V and the CPU's two backends (12
cores). Time at the padded size over time at the size:

| size (largest prime factor) -> pad | A100 z, y, x | CPU default (pocketfft) z, y, x | CPU exact (FFTW) z, y, x | Titan V z, y, x |
|---|---|---|---|---|
| 539 (11) -> 540 | 1.02, 0.99, 1.00 | 0.98, 1.00, 0.88 | 0.99, 1.00, 1.00 | 1.02, 1.00, 1.01 |
| 1056 (11) -> 1080 | 1.17, 1.03, 1.17 | 1.04, 1.07, 0.97 | 1.02, 0.94, 0.95 | 1.02, 0.94, 0.96 |
| 1078 (11) -> 1080 | 1.04, 0.99, 1.15 | 0.98, 0.97, 0.84 | 0.97, 1.08, 1.02 | 0.67, 1.01, 1.13 |
| 1100 (11) -> 1120 | 0.91, 1.01, 0.94 | 0.91, 0.95, 1.00 | 1.11, 1.18, 1.09 | 0.96, 1.02, 1.19 |
| 572 (13) -> 576 | 0.91, 0.98, 0.99 | 0.91, 0.91, 0.93 | 1.00, 1.33, 1.19 | 0.91, 1.12, 1.10 |
| 936 (13) -> 945 | 1.29, 1.02, 1.03 | 0.95, 0.99, 1.00 | 0.98, 0.96, 0.95 | 2.25, 1.01, 1.03 |
| 1040 (13) -> 1050 | 1.01, 1.01, 1.00 | 0.88, 1.01, 1.07 | 1.00, 0.88, 0.96 | 1.03, 1.04, 1.05 |
| 1144 (13) -> 1152 | 1.01, 0.98, 1.01 | 0.94, 0.96, 0.92 | 0.98, 1.21, 1.18 | 0.95, 1.13, 1.12 |
| 1020 (17) -> 1024 | 0.90, 0.92, 0.92 | 0.89, 0.99, 0.93 | 0.99, 1.46, 1.04 | 0.93, 0.96, 0.93 |
| 1088 (17) -> 1120 | 0.78, 1.03, 0.96 | 0.94, 0.92, 1.01 | 0.94, 0.91, 0.91 | 0.54, 0.99, 1.19 |
| 646 (19) -> 648 | 0.78, 0.86, 0.87 | 0.91, 0.86, 0.80 | 0.91, 0.92, 0.91 | 0.82, 0.90, 0.86 |
| 950 (19) -> 960 | 0.93, 1.01, 1.00 | 0.84, 0.88, 0.89 | 0.98, 1.16, 1.12 | 0.93, 1.10, 1.07 |
| 1064 (19) -> 1080 | 1.05, 0.95, 1.09 | 0.89, 0.98, 0.92 | 0.95, 0.90, 0.91 | 0.98, 1.02, 1.23 |
| 966 (23) -> 972 | 0.92, 0.94, 0.97 | 0.86, 0.89, 0.84 | 0.94, 0.90, 0.92 | 0.95, 0.98, 0.96 |
| 1104 (23) -> 1120 | 0.91, 1.02, 0.95 | 0.87, 0.89, 0.96 | 1.01, 0.93, 0.95 | 1.00, 0.90, 1.07 |
| 1044 (29) -> 1050 | 0.91, 1.01, 0.83 | 0.90, 0.93, 0.96 | 0.95, 0.87, 0.88 | 1.49, 0.98, 0.86 |
| 992 (31) -> 1000 | 1.01, 1.01, 0.98 | 0.88, 0.87, 0.91 | 1.03, 0.82, 0.85 | 1.22, 1.01, 0.97 |
| 1036 (37) -> 1050 | 0.90, 0.80, 0.83 | 0.92, 0.91, 0.93 | 0.71, 0.54, 0.55 | 1.45, 0.79, 0.89 |
| 1066 (41) -> 1080 | 0.87, 0.74, 0.99 | 0.85, 0.80, 0.85 | 0.69, 0.58, 0.57 | 0.98, 0.80, 1.00 |
| 767 (59) -> 768 | 0.90, 0.71, 1.01 | 0.76, 0.75, 0.62 | 0.84, 0.78, 0.95 | 0.93, 0.96, 0.98 |
| 1072 (67) -> 1080 | 0.92, 1.00, 0.98 | 0.77, 0.79, 0.85 | 0.80, 0.62, 0.65 | 1.06, 0.86, 1.10 |
| 1143 (127) -> 1152 | 0.72, 0.67, 0.99 | 0.71, 0.68, 0.63 | 0.74, 0.76, 1.02 | 1.38, 0.89, 0.99 |

Sizes whose largest prime factor is 11 or 13 gain little or lose from the pad (it adds voxels,
and some 7-smooth sizes are slow too: 936 = 8 x 9 x 13 padded to 945 = 27 x 5 x 7 took 1.29 times
as long along z on the A100, 2.25 times on the Titan V; 1100 padded took 1.09-1.18 times as long
with FFTW). Geometric means of the ratios (cells: sizes x axes), and the padded cells more than 5%
slower:

| device | largest prime factor up to 13 (24 cells) | 17 and above (42 cells) | 17 and above, cells above 1.05 |
|---|---|---|---|
| A100 | 1.024 (three A100s, below: 0.995-1.030) | 0.912 (three A100s: 0.901-0.904) | 1 (three A100s: 2, 1064 along z and x) |
| CPU, default backend (pocketfft) | 0.959 | 0.858 | 0 |
| CPU, exact backend (FFTW) | 1.035 | 0.860 | 3 (all between 17 and 31, whose mean is 0.959) |
| Titan V | 1.047 | 0.983 | 11 (z 5 of 14, x 5 of 14; up to 1.49) |

So padding the sizes with a prime factor above 13 is faster on the A100 and the CPU (0.86-0.91 on
average) and about even on the Titan V (0.98, some cells up to 1.49 slower). 13 is chosen for the
GPUs: the default CPU backend would also gain from padding sizes whose largest prime factor is 11
or 13 (0.959). Limits of the sweep: one run per device (a median of 3 calls on the GPUs, 2 on the
CPU with 12 cores), no A/A pair, so a cell's noise is not known; the A100 shared its node with
another session's GPU job; each cell varies one axis with the other two 7-smooth, where real
batches have two or three such axes; OMW with 2 iterations only.

**Rechecked on three A100s** (2026-12-19 and 20, before the release: an A100 80 GB PCIe, a second one
in the same machine, and an A100 SXM4 80 GB in another machine; the same sizes, axes and decon, as
arms in one job per GPU in rotating order: two `'none'` calls at the size (an A/A pair), `'none'`
at the padded size, and the default `'mirror'` at the size (its pad and crop included); 5 warm
rounds, each timed call after an untimed one of its own shape, the device synchronized; beside
other jobs on the machine, except the second PCIe GPU's run, alone on it). A first sweep without
the untimed calls was discarded: a call after one of another shape took about 5% longer. The padded
size against the size, geometric means: 0.995-1.030 for largest prime factors up to 13 and
0.901-0.904 for 17 and above; `'mirror'` against `'none'` for 17 and above 0.893-0.907 (two more
runs on the SXM4 GPU: padded size 0.900 and 0.903, `'mirror'` 0.895 and 0.893). The A/A pair
differed by a median of 0.2-1.4% per cell: at most 1.2% on the second PCIe GPU and 6% on the SXM4
one, but by more than 5% in 14 of the 66 cells, up to 38%, on the first PCIe one. Slower than the
size by more than 5% and beyond the A/A pair at all three places: among the padded sizes only
1064 = 8 x 7 x 19, padded to 1080, along z (1.05 and 1.08; 1.23 on the noisy first PCIe GPU, where
`'mirror'` took 1.05) and x (1.07-1.09; the default `'mirror'` along x 1.09-1.11, along z
1.03-1.05); among the sizes the rule leaves alone, 1056 along z and x (1.16-1.21) and 936 along z
(1.29-1.34), as in the sweep above, and at two of the three places 1078 along z and x and 936 along
x (in the sweep above 1078 along x only). So the A100 figures hold (about 0.90 for the padded
sizes), with two slower padded cells instead of one.

**Paths.** The padding is inside `decon_lucy` and `decon_lucy_omw` (`decon.rl.lucy`,
`lucy_omw`, and `decon.rl_gpu`'s body), so every path that deconvolves takes it the same way:
the CPU's half-spectrum kernels and MATLAB's loop on full spectra; the GPU's loop on full spectra
and its half spectra (OMW's default from files, DC4) in MATLAB's and the native layout, data read into GPU
memory (padded right after the read, before the OTFs, and the read's array given back); in memory
(`rl_decon_file` with `rawdata`), per file (`rl_decon_file`, `decon_file`), the large-file batches
in memory (`decon_large_in_memory`) and in place (`decon_large_in_place`'s block tasks,
`decon_zarr_block`), and the dataset wrapper (`decon_dataset`). The wrappers pass the switch on:
`decon_dataset` appends `'fftPadding','<value>'` to its tasks' function strings when one is given
(in local mode and in Slurm jobs alike), `decon_file` passes it to RLdecon and the large-file
functions, and the in-place controller puts it in each block task (`call.json` on a cluster). Not
padded: the `'original'` method (`deconvlucy`, MATLAB's Image Processing Toolbox function,
reproduced as it is; no caller of the decon wrappers uses it).

**Why the result changes, and by how much.** The iterations' convolutions are circular: without
padding the data's two ends along an axis touch; with it they meet through the mirrored voxels (a
few voxels: 1 to 9 for the batch above). The change starts at the ends that are padded and spreads
inward with each iteration. With OMW and few iterations it stays within about a PSF's reach of the
ends, so in a large file, whose batches each have a border of half the PSF that is cropped away,
what is left is near the volume's own edges. With RL and many iterations it reaches farther: past a
batch's border, so the seams between batches inside a large file change too (below); and with
many iterations on data that have signal up to their ends (the widefield demo, OMW with 20
iterations) through the whole volume. Neither
treatment of the ends is "right"; for OMW with 2 iterations a batch size change moves them about as
much.

**Measured.** A real light-sheet timepoint (MATLAB-stitched, both channels, in-place GPU OMW
with 2 iterations, batch 1024, edge erosion 12, an A100 80 GB; a prototype of this padding,
which this implementation reproduces bit for bit on its path):

| | CamA | CamB |
|---|---|---|
| voxels changed | 0.52% | 0.66% |
| mean change (grey levels) | 0.0067 | 0.0092 |
| mean change / 99.9th percentile | 4.5e-5 | 5.0e-5 |
| largest change | 590 (one bright object, 41 voxels from the right x edge) | 165 |
| where | almost all within 64 voxels of the volume's x edges (mean change 0.07 within 8-64 voxels, 0.0004 beyond 256) | the same |
| batch 512 against 1024 today, for scale | 0.99%, mean 0.019, largest 1,020 | 2.30%, mean 0.062, largest 1,320 |
| GPU part of a batch | 0.63-0.64 times the time | |
| a timepoint (both channels, the reads included) | 0.82-0.90 times the time | |
| GPU memory (CuPy pool peak) | 57 GB instead of 70 | |

The tables below were measured before the rule of which axes are padded (above) was added, when
every axis that was not 7-smooth was padded: the one file of 500 x 1100 x 1100 below (1100 = 4 x 25
x 11), which the GPU deconvolved more slowly padded, is no longer padded; the large file's batches
(y and x with large prime factors) and the real timepoint's batch still are.

Measured again for this implementation on the demo cell dataset: its four CamA tiles
of a time point (500 x 1800 x 512, already 7-smooth), a large volume made of its tiles
(500 x 7200 x 1100, MATLAB-layout zarr; in place, batch 1024: 16 batches, padded in z, y and x)
and a crop of it as one tiff (500 x 1100 x 1100, padded to 500 x 1120 x 1120); OMW, 2
iterations, skewed, edge erosion 12, through `decon_dataset` in local mode; GPU: an A100 80 GB
with 4 CPUs; CPU: 24 cores. The arms `'none'`, a second `'none'` (the A/A pair) and `'mirror'`,
each with its own copy of the data, in rotating order, a warm-up round discarded, 3 rounds. The
places as they ran: the GPU arms three times on one node (the same GPU slot, two of the runs beside
another session's GPU job); the CPU arms on two nodes (once on one, twice on the other). Ratios are
`'mirror'` to `'none'`, as the range over the runs; "decon" is the time in the decon calls, "call"
the whole call (reads and writes included):

| Path | decon | call | A/A (decon, call) | GPU memory (pool peak) | output against `'none'` |
|---|---|---|---|---|---|
| GPU, large file in place | 0.76-0.79 | 0.99-1.00 | 1.00, 1.00-1.01 | 37.4 GB instead of 59.7 | 1.49% of voxels changed, mean 0.022 grey levels, largest 174 (99.9th percentile 143); all 6,662 changes of 50 or more within 64 voxels of the volume's x or y ends (77% of all changes); mean change by distance from an x end: 0.33 (8-32 voxels), 0.06 (32-64), 0.018 (64-128), 0.0013 (beyond 256) |
| GPU, one file | slower: 1.21-1.23 (+0.12 s); again with the faster pad below, beside another session's GPU job: 1.10-1.12 (+0.07 s), the A/A pair 1.00 | 1.01-1.02 | 0.99-1.00, 0.98-1.00 | 21.3 GB instead of 19.5 | 1.87% changed, mean 0.025, largest 54 |
| GPU, files already 7-smooth | 0.99-1.01 | 0.99-1.01 | 0.995-1.09 | the same | none (not padded) |
| CPU, large file in place | 0.887-0.913 | 0.90-0.93 | 0.99-1.04, 1.00-1.03 | | the GPU's change (below) |
| CPU, one file | 0.97-1.04 | 0.99-1.02 | 0.97-1.09, 0.99-1.05 | | the GPU's change |
| CPU, files already 7-smooth | 1.00-1.05 | 0.99-1.02 | 0.99-1.02, 0.98-1.01 | | none |

- **CPU and GPU agree as before:** the GPU's and the CPU's `'mirror'` results differ by at most 1 in
  4.0e-6 (large file) and 5.1e-6 (one file) of the voxels; `'none'`: 4.2e-6 and 5.4e-6.
- **One call at a batch's size, warm** (synthetic data, OMW, 2 iterations; `decon_lucy_omw`):
  767 x 1072 x 1143 (the real timepoint's batch): CPU (24 cores) 9.32 s to 5.22 s (0.56), A100 1.55 s to 0.84 s
  (0.54); 500 x 1100 x 1100: CPU 3.07 s to 2.89 s, A100 0.64 s to 0.50 s. The gain depends on the
  sizes: 767 = 13 x 59, 1072 = 16 x 67 and 1143 = 9 x 127 make slow FFTs, 1100 = 4 x 25 x 11 not.
- **The one file on the GPU** was slower in the decon task's own call. Phase timers placed it in
  the pad (`cupy.pad`, 0.115 s for the 500 x 1100 x 1100 single array in MATLAB's layout, 0.5 s in
  a process's first call); the pad is now a few copies, before the background and the layout, so one array less is made. What is left, 0.11 s whether the pad copies the 1.2 GB uint16 data or the 2.4 GB single array, does not scale with the size: most likely the allocation of the padded array as a new block of CuPy's pool in a fresh process (inferred, not measured). In a large file's batches the pool's blocks are reused.
- **GPU memory.** Measured with the real cuFFT plans of an A100 80 GB (plans only, through
  `memory_need` and the decon's own plan path), batches of (512, 1024, 1024) with one axis of a size
  whose largest prime factor is 17 to 53 (15 sizes, each axis, both methods):
  - MATLAB's GPU loop (the default): the padded need is 0.80-1.28 times the unpadded one. The jumps
    come from cuFFT's plan work areas at some sizes: 1064 padded to 1080 along z needs a 9.06 GB work
    area where 1064 needs none (+28%); others drop it (1036, 1044, 1066 along y: -15 to -20%); the
    sweep's median need ratio is 1.006 (the extra voxels). The work areas vary by GPU and cuFFT version.
  - The half-spectrum path (`use_mex`): +0.3 to +3%. Not in this sweep: where the padded y and x are
    both odd the FFT's work area is four times as large (DC4), and the need can be up to about 1.65 times the
    unpadded one (computed: 768 x 1124 x 1124, padded to 768 x 1125 x 1125, 34.4 against 23.5 GiB).
  - A batch read into GPU memory: the check counts the read tile as held, padded or not, so its
    figure is the need less the tile in both modes. Padded, the padded copy is new (in the need) and
    the tile is given back right after the pad, before the OTFs (half-spectrum OMW) or the
    iterations; at the pad (tile, padded copy and mask) the call holds less than the need. In the
    sweep above the check's padded figure is 0.79-1.30 times the unpadded one on the loop path
    (median 1.006) and 1.003-1.03 on the half-spectrum path.
  - **Is the check enough?** Measured for a first call (nothing of another size cached: OTFs, FFT
    plans and CuPy's pool cleared before each call) on a real GPU-read uint16 batch (256 x 1032 x
    1066, padded to 256 x 1050 x 1080; OMW and RL, 2 iterations, edge erosion; the loop and
    half-spectrum paths; `'none'` and `'mirror'`) with the GPU's free memory cut to just the
    check's figure: at the check, a ballast taken outside CuPy's pool left the call its figure
    plus 16 MiB. Every call completed (3 each on two A100 80 GB), with the result of the same
    call without ballast; with
    `'mirror'` at the check's figure and at the larger one of the check before, which counted the
    tile on top of the padded need. CuPy's live allocations peak at the check's figure or
    below (OMW 10.42 GB on the loop path with `'none'`, 10.75 with `'mirror'`; RL 11.55 and 11.91).
    The device's peak is higher: the pool keeps freed blocks cached, the tile (in the read stream's
    part of the pool, which the decon's own allocations do not reuse) and, padded on the loop path,
    the data's copy before the background and the layout (0.56 GB and 0.58 GB here): on the loop
    path about one tile above the check's figure, two when padded; on the half-spectrum path at
    most one. When an allocation fails, CuPy's pool gives back the free blocks of every part and
    tries again: on the loop paths the pool's total dropped during the call by those blocks, and
    the call went on. So for such a first call what must fit is the live peak, which the check
    bounds. Memory outside CuPy's pool that the call makes (cuFFT's own buffers) is in the check's
    64 MiB slack; the buffers cpp-tiff and cpp-zarr keep are given back by the check when the call
    would not fit otherwise.
  - **Where the check's figure is not enough** (measured on a V100 32 GB; none of it new with the
    padding, `'none'` shows it too):
    - After a call of another size (a block task with batches of unequal sizes) blocks of CuPy's
      pool can stay split, and a call at the check's figure can still run out of memory: up to
      between 1 and 1.5 tiles short. The same size again (its OTFs, plan and pool cached)
      completed, padded and not. Part of that was the kept OTFs of the other size: the check
      counted their memory as the call's, but a reference kept them while the new ones were
      made. Since a second fix of 2026-12-22 they are given up before the call allocates. In 384
      calls with the free memory cut near the check's figure, after one or two calls of other
      sizes (48, 60 and 30 planes of 1050 x 540, no padding), 131 ran out of memory after a
      passed check before that fix and 66 since (RTX 6000 Ada); in all 66 the split blocks and the
      free memory together would have held the array asked for. Called again once the kept memory
      is given back, as the block tasks do, such calls complete with the usual bits (all 54 of the
      same trial on a Titan V, the other memory still taken).
    - With an FFT plan of another size cached, the check counted that plan's work area as held,
      so it asked for too little by that work area (`'none'`, 48 then 60 planes of the batch
      above: 204 MB short). Since the fix of 2026-12-22 it counts the call's own plan only, and
      gives the others up when the call doesn't fit beside them (tested with stand-ins for the
      GPU, `tests/decon/test_gpu_memory_check.py`; measured on an A100 and an RTX 6000 Ada:
      of 96 calls with room for their own plan only, 33 completed before the fix, 54 since, and
      76 with the one above; the split pool is what is left).
    - double data, and single data with a background per voxel: the check asks for too little,
      padded or not (OMW: the live peak 28 bytes per voxel above the check's figure for double
      data, 12-13 for single data with such a background). uint16 data (measured here) and
      single data with a scalar background were enough.
    - Then a block task gives back the kept OTFs, the FFT plans and the pool's cached blocks and
      runs the batch again on the GPU, without the GPU reads and writes, and fails if it still
      doesn't fit; the one-piece decon deconvolves the file on the CPU. The check before, which
      asked for the tile's bytes more on the padded paths, refused some of these calls instead;
      in a block task either outcome leads to the same rerun.
  - The real timepoint's batch, 767 x 1072 x 1143 padded to 768 x 1080 x 1152 (A100 80 GB, a batch read into GPU
    memory; the check's figures): OMW on the loop path 27.7 GB instead of 34.8 (the unpadded plan's
    7.5 GB work area goes), on the half-spectrum path 23.9 instead of 23.5; RL 31.6 instead of 38.5
    and 31.6 instead of 31.0: about 50 GB left on an 80 GB GPU.
  - So a block batch sized close to the GPU's memory under rc2 or MATLAB can fail with padding on:
    there is no CPU fallback for block batches, and the batch is not made smaller. Its error gives
    the padded and the unpadded need and the two remedies: `fft_padding='none'` (MATLAB's FFT
    domain) or a smaller `batch_size`. Sizes without a prime factor above 13 are not padded: their
    check is rc2's.
- The padding itself (threads, on the host): 0.06 s and its crop 0.1 s for 500 x 1100 x 1100 on 24
  cores.

**RL and many iterations (the opt-in).** The same demo-made volumes, `'mirror'` against `'none'`, with each case's large-file border (half the PSF plus the
erosion: 56 x 85 x 261 for the cell PSF) as the line between
"near the ends" and "beyond the border" (what a batch keeps inside a large file). Changed voxels,
mean and largest change (grey levels), relative L2 change; GPU (A100) results, the CPU's agree:

| Data, method, iterations | near the ends | beyond the border | decon time, GPU / CPU |
|---|---|---|---|
| one file, OMW 2 | 2.8%, mean 0.038, max 54, 1.7e-2 | 0.005%, max 1, 2.8e-4 | (above) |
| one file, RL 15 | 3.5%, mean 0.046, max 78, 1.9e-2 | 0.24%, mean 0.002, max 16, 1.9e-3 | 1.04 / 1.00 |
| one file, RL 50 | 3.5%, mean 0.12, max 395, 4.4e-2 | 0.62%, mean 0.006, max 32, 1.9e-3 | 0.92 / 0.98 |
| large file in place, RL 15 | 2.9%, mean 0.040, max 140, 2.0e-2 | 0.14%, mean 0.0014, max 23, 1.3e-3 | 0.63 / 0.85 |
| large file in place, RL 50 | 2.6%, mean 0.10, max 543, 4.5e-2 | 0.48%, mean 0.005, max 70, 1.6e-3 | 0.62 / 0.83 |
| large file in place, OMW 2 | 2.5%, mean 0.036, max 174, 2.2e-2 | 0.019%, mean 0.0002, max 11, 4.4e-4 | (above) |
| for scale: RL 15, batch 512 against 1024, both `'none'` | 6.7%, mean 0.10, max 643, 4.2e-2 | 4.4%, mean 0.045, max 596, 8.4e-3 | |

- With RL the change reaches past a batch's border, so the seams inside a large file change too:
  at 15 iterations in 0.14% of those voxels (largest 23), at 50 in 0.48% (largest 70); a batch size of 512
  instead of 1024 changes 4.4% of them (largest 596).
- Single runs (one round each, beside another GPU job) for the large-file RL and OMW times; the
  one-file rows 2 rounds.

**The widefield and confocal demos (OMW, the demo's settings).**
demo_widefield_and_confocal_deconvolution's decons (OMW; widefield 20 iterations, Wiener alpha
0.02, OTF threshold 0.65, `hann_win_bounds` (0.8, 1.2); confocal 3 iterations, 0.004, 0.875;
`skewed` true, background 100, on the CPU), `'mirror'` against `'none'`, "near" within 32 voxels of
an end:

| Volume (padded to), 99.9th percentile | region | changed | mean | max | relative L2 |
|---|---|---|---|---|---|
| widefield 501 x 571 x 501 (504 x 576 x 504), 1,573 | all | 49% | 4.0 | 47,599 | 1.8e-1 |
| | near | 53% | 8.3 | 9,680 | 3.4e-1 |
| | inside | 47% | 1.9 | 47,599 | 6.7e-2 |
| confocal 231 x 551 x 551 (231 x 560 x 560: z not padded) | all | 2.0% | 0.073 | 1,414 | 2.0e-2 |
| | near | 3.8% | 0.16 | 1,414 | 1.0e-1 |
| | inside | 0.69% | 0.008 | 40 | 9.6e-4 |

- **A 20-iteration widefield OMW changes about half its voxels** (relative L2 1.8e-1): the volume
  has signal up to its ends and a PSF of a third of its size, and 20 OMW iterations there amplify any
  change (this is the decon whose default-backend result is already outside record 0006, P3). In
  the MIPs and slices side by side the two results look the same; the differences follow the
  cell's structure, mostly at a tenth of the image's scale or less, but a few bright objects change
  by the full scale or more: the |difference| MIP at the 99.9th percentile's scale shows a ring
  and a spot inside the volume, and the largest change, 47,599 (30 times the 99.9th percentile of
  1,573), is inside the volume.
- **The confocal interior barely changes** (0.69% of voxels, by at most 40 of a 99.9th percentile of
  1,086); its edges change more.
- `fft_padding='none'` gives MATLAB's result for both.

Not measured: the real timepoint again (no longer at hand when this implementation
was measured), a B200, other GPU models' timings (the tests ran on a Titan V, a V100 and an A100).

## The GPU decon on half spectra (DC4; default for OMW on a GPU, an option for 'simplified'; approved)

**What MATLAB does.** On the GPU MATLAB's loop runs full complex FFTs. The data are real, so half
of each spectrum repeats the other half.

**The port.** `gpu_spectra` (Python-only; `'gpuSpectra'`, `--gpu-spectra`; `decon.spectra`) of the
decon functions of files (`rl_decon_file`, `decon_file`, `decon_large_in_memory`,
`decon_large_in_place`, `decon_dataset`; the block task `decon_zarr_block`: below): None is the method's default, **`'half'`
for OMW**, `'full'` for the others; a value given wins. `'full'` is MATLAB's loop, bit for bit; `'half'` runs the same iterations on half
spectra (`decon_lucy(use_mex=True)`'s kernels) for 'omw' and 'simplified', with about half the FFT
work and at most sizes 13 to 32% less GPU memory: 26 bytes per voxel of the FFTs against 30 to 38 for
OMW on uint16 data without a mask, where 38 are the sizes at which cuFFT's complex plan needs a work
area (256 x 1792 x 512) and 30 those at which it needs none (500 x 1800 x 512: measured peaks 11.9
against 14.4 GiB). With an odd length of the axis that is halved (y and x both odd for OMW: below) cuFFT's
real plans need more, 38 bytes against 30 at 210 x 525 x 525; the memory check before a decon counts the plan's real size. Data those kernels don't take (double data, a background per voxel, `debug`, an axis of one
voxel) run on full spectra. With 'original' and 'cudagen', which have no such FFTs, `'half'` is an
error (`petakit5d:decon:gpuSpectra`). No effect on the CPU, whose kernels work on half spectra
already. A block task that runs out of GPU memory advises `gpu_spectra='half'` only where its decon
could run so and doesn't.
The in-place controller resolves the option and passes it to its block tasks, so a task's record
says what it runs; the block task itself takes None as `'full'`, which a record without the option ran.
The dataset wrapper names the value in a GPU run's function strings where it is given or not
MATLAB's, and a GPU call's `'half'` in `parameters.json`. The id of a large file's temporary result and
flags (J7) holds the resolved value, so the blocks of one file never mix the two, also when a version with another
default goes on with a `uuid`; on the CPU, where the option does nothing, it changes neither the id nor `parameters.json`. `decon_lucy` and `decon_lucy_omw` don't take the option: on a
GPU they run MATLAB's loop unless `use_mex=True`. Every comparison with MATLAB runs with `'full'`.

**Which axis is halved.** The half spectra are halved along y, as those of MATLAB's GPU mex, with one
exception: OMW from files runs on half spectra halved along x where the FFTs' length along y is odd and
the one along x even (`spectra.layout_by_size`; the lengths after `fft_padding` and `edge_fill`, not the
data's). It is always on and has no option. The reason is cuFFT: at an odd length of the halved
axis its real FFTs are slower and need a work area of 16 bytes per voxel instead of 4 (at small sizes,
such as 96 x 125 x 250, 4 as well), so a decon needs 38 bytes per voxel instead of 26 (peaks measured on
an A100 at 256 x 525 x 1024, uint16 without a mask: 38.0 halved along y, 26.0 along x). OMW with 2
iterations (uint16, data and result as a call has them, sizes up to 767 x 1029 x 1050 voxels), time halved
along x over time halved along y:

| Lengths | A100 | B200 | Titan V |
|---|---|---|---|
| y odd, x even (7 sizes; Titan V 5) | 0.77-0.85 | 0.66-0.87 | 0.77-0.89 |
| y and x even | 0.97-1.05 | no difference shown (one size) | 0.95-0.96 (one size) |
| y even, x odd (one size) | 1.25 | about 1.8, few and noisy calls | not measured |

(Medians. The same way run twice differed by at most 2% on the A100, once by 9%. On the B200, which other
jobs shared, it differed by up to 11% at the odd y and by 18 and 23% with y and x even; of the fastest calls
the odd y took 0.72-0.87 there. The Titan V, with 12 GB, ran sizes up to 160 x 1029 x 1024; the same way
run twice differed by less than 1% there.)

So the other sizes stay as they are: with y even there is nothing to gain, and with y and x both odd either
axis has the slow FFTs and the larger work area. `'simplified'`, `'full'`, the CPU, and direct calls of
`decon_lucy_omw(use_mex=True)`, which keep the mex's bits, don't change either.

The two differ by rounding only. Two blocks of a real light-sheet timepoint (76 x 525 x 1024 and 76 x 540
x 1024 voxels, two channels), uint16 results halved along x against along y: with 2 iterations 50 to 793
voxels in a million differ, all by 1, and both are about equally far from the iterations in double
precision (rms 3e-6 to 6e-6 of the value). With 10 iterations 115 to 1,915 in a million differ, by at most
26, and the rms error halved along x is up to 1.7 times that along y; on one block both ways are 5 to 8
times farther from the double-precision iterations than `'full'` (rms 3.5e-5 of the value along x, 2.3e-5
along y, 4.5e-6 with `'full'`).

The size alone decides, so a result repeats within one version. The option, the records and the id of a large
file's temporary result are the same for both axes: a file begun with 1.0.0rc4 or earlier and finished
with a later version can have blocks of both roundings (its odd batches), and so can the files of a dataset.

**The difference** is rounding: both ways are single precision, and against the same iterations in
double precision each is off by about as much (in 56 small generated volumes, dim to very bright, with and
without empty voxels, odd and even sizes and large prime factors, `'half'` 1.1 times as much as `'full'`). uint16 results, half against full, on an A100
(synthetic beads of the brightness given, and blocks of a real light-sheet timepoint; 256 x 512 x
512):

| Data | OMW 2 iterations | OMW 20 | RL 15 |
|---|---|---|---|
| real, two channels | 9 and 10 voxels in a million, by 1 | 17 in a million, by 1 (one channel) | 28 in a million, by 1 (one channel) |
| beads of 300 counts | 5 in a million, by 1 | 0.03%, at most 11 | 9 in a million, by 1 |
| beads of 3,000 | 0.011%, by 1 | 0.19%, at most 38 | 0.005%, by 1 |
| beads of 40,000 | 0.74%, at most 9 | 1.7%, at most 1,193 | 0.05%, at most 10 |

A whole timepoint (7.9e9 voxels a channel, OMW, 2 iterations, in place): 2.0 and 4.5 voxels in a
million, all by 1; with `'full'` none differs from the build without the option.

**Where.** In data without very bright spots the difference follows the brightness, not the position. In a
generated stitched volume (512 x 1600 x 1441 with gaps and steps, OMW, 2 iterations, 7.0e8 data voxels; the
same on an A100 and a B200) 34 uint16 voxels in a million differ, all by 1: 0.1 in a million where the
result is at most 1, 15 at 10-30 counts, 113 at 300-1,000, 458 above 3,000. Within 12 voxels of an empty
one it is 50 in a million, 120 voxels and farther away 32; mostly because the voxels there are brighter: at the
same brightness it is 1.0 to 2.2 times as many. Before the
rounding to uint16 no voxel above 1 count differs by more than 4e-5 of its value there. Beside very bright
voxels the dim ones change too, since an FFT's rounding is set by the brightest: with beads of 62,000
counts single voxels above 1 count were up to 13% off the double-precision iterations with `'full'`, 11% with `'half'`.

**Speed and memory.** A volume of 767 x 7147 x 1441 uint16 voxels, in place, time with `'half'` over time
with `'full'`, on one shared node of each GPU model (in brackets `'full'` run twice, the noise): on an A100
(80 GB) 0.75 (0.87) with the files in memory, 0.80 (0.98) on network storage read cold and 0.79 (1.00) warm;
on a B200 0.82 (0.97), 0.95 (0.95: no gain shown) and 0.83 (0.97). A batch's decon needs less GPU memory, but
a call can hold as much as before at its peak, or more: what is free is used to prepare the next batch. On the
A100 the first call of a process held 70 GiB at its peak instead of 75 and later calls 70 instead of 60; on the
B200 71 instead of 76, then 66 instead of 71; on a 48 GB card (batches of 1024 x 1056 x 1024) 46 instead of 42-43 of
the 47 free. A batch that has no room beside that runs again without it, so a call that fits with `'full'` fits
with `'half'`, except where the FFTs' y and x are both odd, which need more with `'half'` (above; checked with 47, 41 and 5 to 7 GiB free). For files in one piece the memory check of `'half'` is closer: with
free memory less than about 3 bytes per voxel above what it asks for (where `'full'` doesn't fit at all), a later
file of a call can be deconvolved on the CPU (its last bits can differ from the GPU's).

## Empty voxels beside the data (DC5; an option, off by default)

**What MATLAB does.** A stitched volume has empty voxels (0, no tile there) beside its data. The
iterations take them for darkness and move light to the data's border, which comes out too bright
and, farther in, too dark. The FFT's circular convolution also joins the ends of x (of a
batch or of the volume), which have nothing to do with each other. MATLAB's decon and the port's
default do both. In a real volume the first voxels kept after an edge erosion of 12 were 1.6-3.4 times
too bright relative to the interior, and it took about 48 voxels to settle. Empty voxels along y and
z, gaps between tiles and the volume's own ends (also of data without an empty voxel) do the same.

**The error comes back farther in**, as weaker and weaker bands: too bright, too dark, too bright
again. The second bright band looks like structure, and a segmentation can break there. Brightness of
all data at one depth against the truth's, in %, in generated light-sheet volumes (two scenes, a PSF of
43 and one of 67 planes) with empty voxels at both ends of one axis (depth 1: the outermost data voxel;
planes 0.3 um apart along the scan, pixels of 0.108 um; background 100, no erosion):

| empty ends of | at the edge | darkest | second bright band | within 5% from depth | with `'lines'`, from depth 10 on |
|---|---|---|---|---|---|
| z, OMW, 2 iterations | 402-519, depth 3 | 13-53, depth 8-9 | **154-188, depth 13** | 20-29 | 98-104 |
| y, OMW, 2 iterations | 300-433, depth 2 | 68-84, depth 3-4 | 109-116, depth 11 | 16-17 | 99-104 |
| x, OMW, 2 iterations | 416-572, depth 5-7 | 15-67, depth 17 | **131-180, depth 26-27** | about 40 | 97-105; 75-124 in the sparse scene |
| z, `'simplified'`, 20 iterations | 199-314, depth 5-6 | 39-68, depth 11 | **113-132, depth 17** | 26-34 | 99-102 |
| y, `'simplified'`, 20 iterations | 185-225, depth 2 | 68-84, depth 3 | none above 105 | 8-11 | 100 |
| x, `'simplified'`, 20 iterations | 166-282, depth 11-13 | 57-85, depth 21-25 | 108-118, depth 38-40 | over 40 | 95-102; 89-102 in the sparse scene |

- **The bands lie at the same depth with the short and the long PSF**: it is not half the PSF's length.
  In other data they should move with the voxel size and the resolution along the axis (not measured).
- **With `'lines'`** there is no second band at the ends of z and y. In the sparse scene a false band of up
  to 1.24 times the light stays at x ends, 16-18 voxels inside, with OMW (without the option 1.3-1.6 times,
  26-27 voxels inside, and 4-5 times at the edge).

**The port.** `edge_fill` (Python-only; `'edgeFill'`, `--edge-fill`; `decon.edges`) of every decon
function, for 'omw' and 'simplified'. `'none'` or None (**the default**) is MATLAB's, bit for bit as
before. `'lines'` repairs all edges and ends, `'mean'` the x edges only.

### `edge_fill='lines'`

Before the iterations:

- **Pads.** z is padded to the next 7-smooth size at least a quarter of the reach larger, y by all of it,
  x by half of it, half at each end. The reach is the large-file decon's border on each axis
  (`border_size`: the PSF's support and the erosion). A batch of a large file is padded along an axis
  only where it holds an end of the volume; along the others it keeps `fft_padding`'s size.
- **Lines.** Every empty voxel within the reach of the data gets a value from the data at both ends of
  the line through it: first along z, moved in x from plane to plane as the PSF is slanted (skewed
  data; an upright PSF gives upright lines), then along y, then along x, each for the voxels that still
  have none. Each side counts with the mean of the 3 voxels where the data begin (each the mean of the
  data in the 5 x 5 voxels around it in its plane) and with 1 / distance. A pad is filled in the same
  way, as one more gap between the data's two ends: the FFT joins them there. Only along y, where large
  files are cut into batches, each end's half of the pad is filled from that end alone, so that a
  batch with one of the ends has the pad that the whole volume has.
- **The slant** is the least-squares line through the PSF's centre, weighted by its squares, over the
  voxels above 2% of its peak.
- **Data without an empty voxel** are padded and their pads filled too: their ends have the same error.
  **That costs a larger FFT**: for a tile of 80 x 512 x 1800 voxels 1.28 times the voxels.
- **Mask.** What is data is what the raw data say: filled voxels and pads are 0 in the result or cut off,
  and the edge erosion starts at the raw data's border.
- **The guard** is that of `'mean'` below (scattered zeros along x, more than 0.1%): then no zero of the
  data is filled, only the pads, with the warning.
- **Without a background the data's zeros are real.** A solid band of real zeros looks like an empty edge,
  along every axis. A call that subtracts no background says that its data begin at 0, so a zero is a
  value there: no zero is filled, only the pads, with a warning. That is `background=0`, and in
  `decon_lucy`, `decon_lucy_omw` and `rl_decon_file` also a call that gives none; `decon_file`,
  `decon_dataset` and the large-file functions subtract 100 then. For a function that takes `edge_zeros`
  (these three), that parameter goes first.
    - **What the rule costs**: stitched or cut data whose offset was removed, deconvolved with
      background 0, keep the error of their gaps (in the table never more than without the option). If such
      data have an offset above 0, give it, for example 1 after a flat-field correction with
      `const_offset` 1.
    - **Leave room around an object that ends by itself.** The pads take the data at the volume's ends to go
      on. A complete object in exact zeros that is cropped to its size is worse off than without the option:
      32% against 20% for a box-shaped one (OMW; 19% against 14% with `'simplified'`), 22% against 10% (18%
      against 9%) with 1 voxel around it, as well off with 4 (OMW; 3.0% against 1.3% with `'simplified'`, 0.7%
      against 0.4% with 8), without an error with 20. So are data of isolated bright spots with 97-98% zeros
      (OMW: 9-10% against 7%).
    - **What it doesn't see**: exact zeros in a call with a background above 0. They are taken for empty
      **without a warning** (the job log has their number): right for a mask that cuts through tissue,
      wrong for an object with nothing around it (9-43% with OMW, 2-15% with `'simplified'`). Leave the
      option off for such data, or give background 0.
- **A camera's defects are no real zeros.** One dead column is more than 0.1% of rows shorter than 1000 voxels,
  and so are some hundred dead pixels. Scattered zeros at a (y, x) that is 0 in every plane looked at
  (at least 16 planes) don't count for the guard with `'lines'`, as long as all scattered zeros are at
  most 1%; the defects are then filled like gaps. An error of 5.3% without a defect is 5.4-5.9% with one
  or two dead columns or 200 dead pixels (28-33% when the guard tripped on them). Of 1440
  generated data sets with real zeros at random places on which the guard trips, none is taken for empty by
  this. **A mask that all planes share looks the same**: of 150 data sets cut out with such a mask (of the
  projection, with holes or a jagged edge) on which the guard tripped, 121 are filled now, which the job log
  says. Leave the option off for them. A
  defect that moves from plane to plane (deskewed data) still trips it.

  | mean error over the data, OMW, 2 iterations / `'simplified'`, 20 | background | without | all zeros filled | zeros real | `'lines'` does |
  |---|---|---|---|---|---|
  | stitched, a missing tile and a hole | 100, or 1 after a flat-field | 58 / 34 | 8.9 / 7.9 | 51 / 30 | fills |
  | the same data, called without their offset | 0 | 58-64 / 34-37 | 6-9 / 5-8 | 51-56 / 29-31 | **pads only, warns** |
  | raw camera data, no empty voxel | 100 | 18 / 13 | 7.1 / 5.9 | 7.1 / 5.9 | pads |
  | raw camera data, no empty voxel | 0 | 13 / 9.6 | 5.1 / 4.0 | 5.1 / 4.0 | pads |
  | deskewed and rotated, slanted outline | 100, or 1 after a flat-field | 20 / 14 | 6.0 / 5.0 | 11 / 7.9 | fills |
  | the same data, called without their offset | 0 | 18-20 / 12-14 | 4-6 / 3-5 | 11 / 7-8 | **pads only, warns** |
  | a mask that cuts through tissue | 100 or 1 | 43 / 23 | 7.0 / 6.4 | 33 / 17 | fills |
  | the same, offset removed | 0 | 43 / 23 | 7.0 / 6.5 | 33 / 17 | **pads only, warns** |
  | one object in exact zeros | 0 | 0.0 / 0.0 | 16-30 / 6-11 | 0.0 / 0.0 | **pads only, warns** |
  | one object masked at half its signal | 0 | 0.0 / 0.0 | 43 / 15 | 0.0 / 0.0 | **pads only, warns** |
  | one object in exact zeros | 1 or 100 | 0.0 / 0.0 | 9-16 / 2-6 | 0.0 / 0.0 | fills (wrong) |
  | one object masked at half its signal | 1 | 0.0 / 0.0 | 43 / 15 | 0.0 / 0.0 | fills (wrong) |
- **One decision per file**, from the same 16 places as for `'mean'`: whether its zeros are real. Else every
  batch fills what is empty in it, also a gap that none of the places has.
- **x batches and memory**: the rules of `'mean'` below, with these pads.
- The CPU, with any number of threads, and the GPU fill the same bytes. uint16 data are filled with
  whole counts, by rounding, so the same data as uint16 and as single differ in the result by 1e-4 to
  4e-4 of the light, up to about 160 counts at a bright voxel (without the option: not at all).

**Checked, `'lines'`** (OMW, 2 iterations, uint16; generated light-sheet volumes of 80 x 400 x 640 voxels
with a slanted PSF, cut; the truth is the decon of the uncut volume; mean absolute error over the mean
truth, all data voxels / those more than 12 voxels from any empty voxel or end):

| | without | `'mean'` | `'lines'` |
|---|---|---|---|
| stepped tiles | 62% / 14% | 51% / 11% | 6.3% / 1.7% |
| a missing tile and a hole | 67% / 16% | 55% / 12% | 6.9% / 1.9% |
| a gap of 30 rows | 39% / 9.8% | 29% / 6.6% | 6.5% / 1.7% |
| no empty voxel, only the ends | 26% / 7.2% | 26% / 7.2% | 6.4% / 1.7% |
| stepped tiles, a dim, sparse scene | 43% / 8.7% | 37% / 7.9% | 11.9% / 3.0% |

- **What stays wrong**: the first 3 voxels at an edge (10-49% in the first scene, up to 62% in the sparse
  one; without the option 40-230%), worst beside bright structure that the edge cuts through. Where the
  data are noise without structure, the row's mean of `'mean'` is the better guess at straight x edges
  (5.7 against 8.6%).
- **Where it is worse than no fill**: beside compact, very bright structure (tens of thousands of counts)
  that an edge or a volume's end cuts through, OMW is less exact 4-7 voxels from the cut than without
  the option in 1-5% of the blocks of 4 x 10 x 10 voxels (7% in a volume of 11 planes), by 1% of the
  light in all (3%); the voxels 4-6 from a cut then are 10-20% too bright on average. The mean over such
  a volume is still 2-3 times nearer to the truth with the option.
- **z ends, `'simplified'` with 20 iterations** (no erosion, background 100, the first scene; brightness of
  planes 1-6 from an end against the truth's, both ends): without empty voxels 51-57, 75-78, 109-113,
  130-143, 129-147 and 114-128% without the option and with `'mean'`, 96-109% with `'lines'`, whose
  error is 23-28% in planes 1-2 and at most 9% from plane 5 on. Where empty voxels lie beside the data
  too (stepped tiles), the planes at the far end are nearly empty without the option (6, 11 and 22% of the
  light, 75-90% of the voxels 0) and planes 5-7 have 1.7-2.2 times the light; with `'lines'` 98-108%.
- **Real data**, with a trial version of the same rule: 432 cuts inside eight volumes, 10-14% instead
  of 39-135% without a fill, and better than `'mean'` at every y, z and gap cut.
- **Batches** (a volume of 900 rows in 2 and 3 batches along y against one): 1.3e-4 to 3.9e-4 of the light
  differs (without the option 4e-3 to 8e-3), half or more of it in the last 24 rows at the volume's y
  ends, by at most 348 (on a voxel of 45,656). It is more where OMW's back projector rings farther than
  the pad; 'simplified' with 3 iterations or more also differs through its acceleration, whose step
  is one number for each batch. That is for cuts along y. **Batches cut along z differ by 1-3%** of the
  light (a volume of 96 planes in batches of 64, OMW; without the option 5-6%), since the pad at the
  volume's z ends joins the batch's own two ends, and batches cut along x, where x is not made one
  batch, by 0.5-0.8% (1.3-1.7%).
- **The CPU and a GPU** fill the same bytes; the decons agree as without the option.

**Cost.** The fill takes 0.3-0.7 s per 8e9 voxels on a GPU. A volume of 767 x 7147 x 1441 voxels, whose x
the option takes as one batch, took 0.93 times (A100) and 0.84 times (B200) as long as without it, and
0.87 times on 12 CPU cores (256 x 1200 x 1441), with 54 GiB of GPU memory in the pool against up to 64.
(These were measured with full spectra, `gpu_spectra='full'`, not with OMW's default, half spectra.)
A single tile, where the option only makes the FFTs larger, takes longer: the GPU decon of 80 planes
1.3-1.8 times as long as without it, with half and full spectra alike (reading and writing not counted).

### `edge_fill='mean'`

Before the iterations:

- **Fill.** In each row (one z, one y) the empty voxels outside its first and last nonzero voxel
  get the mean of the row's last 16 data voxels on that side, background subtracted, up to the reach:
  the large-file decon's border along x (`border_size`: the PSF's support and the erosion). Rows
  without data and zeros inside a row stay. uint16 data get whole counts whose mean over any 16
  neighbours is the row's mean (an ordered dither: exactly for rows with 16 data voxels or more, or
  8, 4, 2 or 1; within 1/16 count for the other narrow rows), so dim data are not biased. The CPU
  and the GPU fill the same values.
- **Padding.** x is padded to the next 7-smooth size at least the reach larger, half at each end, with
  the mirror image of that end. y and z keep `fft_padding`'s rule.
- **Data without empty x edges** (a single camera tile) are deconvolved as without the option, bit for
  bit: no padding, the usual batches.
- **Mask.** What is data is still what the raw data say: the edge erosion starts at their border, and
  filled voxels are 0 in the result.
- **The guard.** Where a background was subtracted and clipped earlier, zeros are data, and filling
  them is worse than leaving them. When zeros in runs shorter than 16 voxels between the rows' first and
  last nonzero voxels are more than 0.1% of the voxels there, the data are
  padded, not filled, with the warning `petakit5d:decon:edgeFillRealZeros`. Longer runs are gaps
  between tiles and don't count. **A solid band of real zeros at the edge of data without
  scattered zeros can't be told from an empty edge**: it is filled.
- **One decision per file.** Whether a large file has empty edges, and whether its zeros are real, is
  decided once, before its batches, and passed to all of them (`edge_zeros`); no batch decides by
  itself. In memory the whole file is looked at; in place the controller reads 16 places of the
  zarr, evenly spread over its chunks along z and y, all of x (up to 256 x 256 rows and 256 MiB
  each: 2.8 of the 15 GiB of a stitched volume, 2 s with 4 threads and 6.5 s with one), and the
  rows of all of them count together. So empty edges that none of the 16 places has are not seen
  (the file is then deconvolved as without the option). **The check can err the other way too**: real
  zeros that lie outside the 16 places, or are at most 0.1% over all of them, are filled in every
  batch without a warning. The filled voxels are 0 in the result all the same; only values near the
  edge change. Each channel and time point is a file of its own.
- **One x batch.** The large-file functions take all of x as one batch, where it is cut otherwise, if
  that batch has at most 1.5 times the voxels of the volume's largest usual batch (both as the FFTs
  take them, borders and padding included) and at most 2^31 - 1; else the usual batches, each filled
  and padded. Without the fill the batches are never merged.
- **Memory.** Such a batch needs up to 1.5 times the memory of a usual batch without the option; on a GPU
  on half spectra (OMW's default, DC4: 26 against 30 to 38 bytes per voxel) about that of a usual batch on full ones,
  but up to about 2.2 times that of a usual batch on half spectra where its FFTs' y and x are both odd (38 bytes
  per voxel). The cluster jobs ask for
  the host memory that their largest batch needs: 1 GB and, per voxel of its FFTs, 40 bytes on the
  CPU (120 for double data) or 16 beside a GPU. For a file in one piece MATLAB's request, 40 bytes per
  voxel of the data, doesn't count the pads: where it is less, the job asks for 32 (OMW) or 38
  (`'simplified'`) bytes per voxel of the FFTs (120 for double data; measured 24-32 and 32-37 for data of
  50 million voxels or more), and `decon_file` compares that with `cpu_max_mem`: a file that fits without the
  option can then be a large one, with other values where its batches meet, without a DSR result, and with
  `large_method` 'inplace' only from a zarr file. A warning says so. A tile of
  80 x 512 x 1800 voxels took 34 bytes per voxel of the data with OMW and 45 with `'simplified'`. A batch that does not fit on the GPU is an error, as
  without the option: use a smaller `batch_size`, or `gpu_spectra='half'` where the call runs on full spectra.
- **The result does not depend on the machine.** The batches, and what is filled, follow from the data and
  the call: neither the memory nor the GPU, nor whether the CPU or a GPU deconvolves, changes them.

**Cost.** The fill itself takes about a second per 8e9 voxels on an A100. With full spectra the padded batches
make the GPU's part somewhat longer and leave less room for GPU reads beside it, so the decon step can
take longer than without the option; on half spectra (OMW's default) it was faster than full spectra
without the option there.

Neither fill is for 'original' and 'cudagen', nor for a background per voxel
(`petakit5d:decon:edgeFill`). `'mean'` is for x only: the effect of empty voxels along y and z stays.

**Checked**, `'mean'` (OMW, 2 iterations, uint16; four stitched light-sheet volumes of two channels each, two
of them not used to choose the rule):

- **Without the option** the results are those of the build before it bit for bit: every method,
  class and post-processing option on the CPU, the same on an A100 but for 'original', and a whole
  volume.
- **Whole volumes, decon / raw by the distance from the border** (12 to 100 voxels, relative to the
  interior): 0.69-3.35 without the fill, 0.97-1.03 with it, at both ends of all eight channels.
- **Known truth** (the volumes' own edge columns put on a cut inside the data; the truth is the decon of
  the uncut data; mean absolute error over the signal, 12-24 voxels inside): mean 0.27-1.07 without
  the fill, 0.05-0.09 with it, at most 0.18; lower than without the fill in each of the 88 cuts.
- **Dim single tiles cut the same way** (96 cuts; tested when the option still padded such tiles, which it
  now leaves alone): padding x gave 0.14-0.26 against 0.23-0.42, but was worse in 12 cuts.
- **Real zeros** (a background clipped so that 30-98% of the voxels are 0): recognized, padded only,
  error 0.07-0.29 against 0.32-1.31 without the option. A band of 60 columns of real zeros is
  not recognized: 0.57-0.65 against 0.01-0.02 without the option.
- **One x batch against two, both filled**: 0.07% and 0.55% of the voxels of two channels differ, by
  1.5e-4 and 6.6e-4 of the light. In a separate check without erosion (one channel, two batches along
  y) it was 0.63% and 0.94% of the voxels, 0.1% by more than 1, at most 833 on a voxel of 48,828, all
  at the data's x ends and at the batches' cut.

**Resuming.** Like the method (DC3): files finished before keep their setting, the others get the new
one, and the wrapper warns (DC6). No file mixes the two: the temporary result and the flags of a
call belong to its settings, also when it names the `uuid` of an earlier call (J7), and a retry of
the same call makes the same batches.

## Files that wait for a mask that never comes (DC7; bug fix)

With `edge_erosion` above 0 and `erode_by_ftp`, the first time point's file of each dataset saves
the mask of its edges, and the dataset's other files wait for it.

**What MATLAB does.** The files wait for the mask without an end, also when the first file can't
make it any more. The wrapper never returns, and a job that runs it holds its node until its time
limit.

**What the port does.** It gives up the files that wait once one of these has held for 120 s and the
mask is still not there (shared storage can show a file late, or fail to look at one for a moment):
- the first file's tries (`max_trial_num`) are used up and no job of it is left;
- Slurm refuses its job (parity row J4);
- the file was removed during the run, and no job of it is left;
- its result is there, and its tries for the mask (DC9) are used up: a file that its job
  deconvolves in blocks makes no mask, so set `erode_by_ftp` to False for such files.

One warning per dataset names the files, the mask, the first file and the reason; in cluster mode
the end of the run lists them as not made. Files of other datasets go on, and so does a file whose
own job is still queued or runs. A first file that another process or call makes is waited for while
this run has tries left for it, and for the 120 s after that; MATLAB waits for it without an end.
Locally, a file whose tries are used up is not run again while others still wait.

A raw file that is not there (also without a mask): MATLAB counts it as done at the first
look that misses it, and says nothing, so a look that fails for a moment loses the file's result.
The port counts it as done at once only if its result is there. Otherwise it is given up once it has
been away for 120 s and no job of it is left, with one warning per dataset that names such files.

Tests, in `tests/decon/test_dataset.py`: each of the ways above in cluster mode, and all but the
refusal and the tiff result in local mode; a mask seen 60 s late, a mask that goes while a waiting
file's own job runs, a first file missed by one look, and an earlier try's late result.

## A finished first time point without its mask (DC9; bug fix)

**What MATLAB does.** With `edge_erosion` above 0 and `erode_by_ftp`, a first time point's file that
has its result but not its mask (an earlier call without erosion, or a mask that was removed) loses
the result: MATLAB deletes it, and the file's job makes both again. If that job fails, or the raw
file has gone, a finished result is lost. A zarr result is a folder, which `delete` leaves: the job
then finds the result and does nothing, and the other files wait for the mask for ever.

**What the port does.** It keeps the result. The file's job (`decon_file` with `save_maskfile`) makes
only the mask, by the same function and so the same as a full job's, and the other files wait for
it. The run also waits for that job when no other file needs the mask. With the raw file gone,
nothing is made; files that need the mask are given up as DC7 says. If the mask's jobs fail in all their
tries, the end of the run names the mask as not made, also where no other file waited for it, and `pk5d`
ends with exit status 1 (up to 1.0.0rc4 such a run said that all output files were finished). A first file
that is deconvolved in blocks because of its size never has a mask: that is no failure, so a finished run
that is repeated ends as before.

The first result stays as an earlier call made it. With the same settings that is what MATLAB makes
again. With other settings it is kept like every other result of the folder: a result made without
erosion keeps its edges, while the other files are eroded. DC6's warning names the settings if the
last call there had them. It says nothing if there is no readable record, or if a call since then
had this call's settings (one that was stopped, or one for another channel). So the run also names
each first result for which it makes only the mask. To have it made again, remove it.

Tests: `tests/decon/test_dataset.py` (tiff and zarr, local and with jobs, the job failing, the raw
file going) and `tests/decon/test_direct_gpu.py` (real job commands, direct GPU jobs on and off).

## An older mask of the first time point (DC8; bug fix)

**What MATLAB does.** The files that need the first time point's mask start once a mask is there.
After a run that was stopped and started again with another `edge_erosion`, that is the older one:
they are eroded with it, or, while the first file's job replaces it, with a part of it or by their
own edges, without a word.

**What the port does.** Before any file starts, the call removes the mask of a dataset's first file
that has no result yet if
- the last call in the result folder (`parameters.json`) had another `edge_erosion`, `flip_zstack` or
  `parse_setting_file`;
- there is no such record, it can't be read, or that call was for other channels: a wrong mask would
  not be noticed, and a right one is made again in the time of one file;
- or the raw file was written after the mask, by the storage's own time of the last change (`ctime`;
  NTFS's change time on Windows): a copy put in its place can have an older modification time.
  A change of the raw file's mode or owner, a hard link to it or a backup that sets its times or
  attributes counts as a write too: a right mask is then made again, once for each start of a call.

The log names the mask and the reason, and the other files wait for the new one. With the same
settings the mask is kept, as jobs may be reading it. So is one that another process of the same
call has just made: the masks are looked at before the last call's settings are read, and these are
recorded after the mask is removed. A first file with a result keeps its mask and is not made
again: the missing files are eroded with that mask, and DC6's warning says so (if the mask is
removed, the next call makes it with its own settings, DC9). `parameters.json` then records the
settings that this mask was made with (`olderMasks`, after MATLAB's fields; only for a kept mask of
other settings), since the file's other fields are this call's from then on. So a call that is stopped
and started again names the older mask at each start while files are missing
(`petakit5d:decon:olderMask`), and makes it again if the first file's result was removed meanwhile. A
call without
`erode_by_ftp`, or of large files, removes an older mask too (it would pass for one of that call
later) and makes none.

Not covered: two live calls with different `edge_erosion` in one result folder can mix their masks,
without a word, as in MATLAB: each one's first file's job replaces the mask, and the other files of
both take the one that is there (give each call its own `result_dir_name`);
jobs of the stopped run that still run can make their mask later (cancel them first);
a call started while another one with the same settings runs, after the raw file was changed (or its
change time moved): it removes the mask that the other one's jobs use, so that a job that starts
then waits for the new one, or fails and is tried again (DC12);
a raw zarr folder counts as written when files were added to it or removed from it; and an older mask
that a version before 2026-12-26 kept is not recorded, so it passes for one of that version's last call,
nor is one whose channel the last call was not for (each channel with a call of its own): it is used
again without a word.
The record is in `parameters.json` and not in the mask, whose folder stays as MATLAB writes it.

Tests, in `tests/decon/test_dataset.py`: the restart in cluster and in local mode, which masks are
kept, two processes that start together, and an older mask after a call that was stopped once.

## The memory of the in-place decon's CPU jobs (DC10)

MATLAB's block jobs ask for `cpusPerTask` CPUs and their memory. On a cluster with 20.9 GB a CPU the
default 2 CPUs hold a default batch; with 4 GB a CPU they don't, and each job is killed. The port
asks for what the largest batch of the file needs (`edges.batch_memory`; with `edge_fill` it did
already, DC5). Peaks of a block task (24-core CPU node, 5 CPUs, one batch, 2 iterations, `uint16`
result), beyond the process's 1 GB:

| method, data | batch (z, y, x) | peak (GB) | bytes per voxel of the FFTs |
|---|---|---|---|
| omw, uint16 | 1054 x 1054 x 1068 | 28.3 | 23.2 |
| omw, uint16 | 1108 x 1108 x 1108 | 31.5 | 23.3 |
| omw, single | 1054 x 1054 x 1068 | 32.9 | 27.2 |
| simplified, uint16 | 1054 x 1054 x 1068 | 33.3 | 29.2 |
| simplified, single | 1054 x 1054 x 1068 | 35.5 | 31.2 |

GPU blocks ask as before.

## The GPU without being asked (DC11)

`gpu_job` of `decon_dataset` is `None` by default (`[]` for `'GPUJob'` in the MATLAB-name layer).
With Slurm jobs that is `False`, MATLAB's default. Without them the call decides once, for all its
files, before the first one (`decon.auto_gpu`); a given value is taken as it is, and says nothing:

1. Datasets that the call goes on with (they have results and missing files, or a file that another
   process makes now) are finished where they were begun: parameters.json has `GPUJob`, always the
   device asked for. On the GPU only if it can still be used and has the memory. Datasets with nothing
   to make decide nothing and keep their `GPUJob`. Where results of the other device must be mixed in
   (the GPU can't be used any more, Slurm jobs go on with a GPU's results, one call goes on with
   datasets of both), a warning names the folders.
2. Voxels x (iterations + 1) / CPUs below 4e7 (1e7 in a process that has started CUDA already): the
   CPU, without a look at the GPU.
3. The GPU must be one that this process may use (in a Slurm job one of the job's), and pass a
   kernel and an FFT round trip.
4. Other processes must not hold more than a quarter of its memory, or compute on it at 50 % load.
   This is asked of the driver (NVML); a load only counts if it lasts a second, since it may be of
   this process's last call. In a container the driver lists no other process: all memory in use but
   this process's counts, as where it doesn't tell.
5. The largest file, or with `large_file` the largest batch, must fit in the free memory with its
   padding, edge fill and spectra (`rl_gpu.memory_need`, the decon's own check). Otherwise the CPU does the whole call.

The bounds of step 2 are from calls with one zarr file in and out, in fresh processes (medians of 3
rounds, seconds). "First" is what a script for one file sees, with the start of CUDA; "second" the next
call of the same process:

| GPU, CPUs | method, iterations | million voxels | voxels x (iterations + 1) / CPUs | first: CPU | GPU | second: CPU | GPU |
|---|---|---|---|---|---|---|---|
| Titan V, 5 | omw, 2 | 53 | 3.2e7 | 2.05 | 1.18 | 1.64 | 0.53 |
| Titan V, 5 | omw, 2 | 212 | 1.3e8 | 5.79 | 1.68 | 5.34 | 0.91 |
| Titan V, 5 | simplified, 10 | 58 | 1.3e8 | 6.75 | 1.25 | 6.36 | 0.62 |
| RTX 6000 Ada, 8 | omw, 2 | 17 | 6.3e6 | 0.58 | 0.65 | 0.40 | 0.21 |
| RTX 6000 Ada, 8 | omw, 2 | 53 | 2.0e7 | 0.96 | 0.93 | 0.84 | 0.33 |
| RTX 6000 Ada, 8 | omw, 2 | 212 | 8.0e7 | 2.27 | 1.09 | 2.00 | 0.48 |
| RTX 6000 Ada, 8 | omw, 2 | 1062 | 4.0e8 | 11.1 | 2.21 | 11.1 | 2.05 |
| RTX 6000 Ada, 8 | simplified, 10 | 15 | 2.0e7 | 0.83 | 0.55 | 0.61 | 0.12 |
| RTX 6000 Ada, 8 | simplified, 10 | 289 | 4.0e8 | 12.1 | 2.10 | 11.9 | 1.55 |
| B200, 16 | omw, 2 | 32 | 6.0e6 | 0.74 | 1.56 | 0.42 | 0.39 |
| B200, 16 | omw, 2 | 106 | 2.0e7 | 1.02 | 1.79 | 0.76 | 0.44 |
| B200, 16 | omw, 2 | 435 | 8.2e7 | 2.87 | 2.01 | 2.31 | 0.61 |
| B200, 16 | omw, 2 | 2123 | 4.0e8 | 11.9 | 3.41 | 11.9 | 1.64 |
| B200, 16 | simplified, 10 | 30 | 2.0e7 | 1.01 | 1.39 | 0.83 | 0.08 |
| B200, 16 | simplified, 10 | 115 | 7.9e7 | 2.46 | 1.66 | 2.27 | 0.27 |

The start differs more between machines than the GPUs' speed: by these numbers a first call is even at
less than 2e7 with the Titan V, at about 2e7 with the RTX 6000 Ada, and at 4e7 (simplified) to 5e7 (omw)
with the B200, whose machine has eight GPUs. 4e7 costs a first call at most about 0.3 s against the CPU
there, and leaves up to about 1 s unused on the Titan V. The very first call with a CuPy version also
compiles kernels, once for a user and machine: 2.7 to 4.9 s for the smallest file of each GPU.

More CPUs help less than the rule assumes: 212 million voxels (omw, 2) took 2.81, 2.02 and 1.75 s on 8, 16
and 24 CPUs, and 58 million (simplified, 10) 3.21, 2.25 and 1.86 s. So with 24 CPUs it goes to the GPU a
little late (320 million voxels for omw), and a Titan V is even with them there and ahead above. More than
24 CPUs were not measured.

A file that doesn't fit after all, because another process took memory during the call, goes to the
CPU with a warning, as with `gpu_job=True`.

## The marker of a decon that finds no GPU (DC13; bug fix)

**What MATLAB does.** With `GPUJob` true and no GPU to use, a run without Slurm jobs ends with an
error and leaves the `.tmp` marker of its file. The next run waits `unitWaitTime` minutes for a
process that is gone. The port did the same, and could then take a dataset without results for one
begun on the GPU.

**What the port does.** The call ends with the same error and takes its markers with it: the file's,
and that of the file read ahead. A marker that another process has written since stays, as with the
stitching's (ST7), and so does the marker after any other error, as MATLAB's: other runs then go on
with the next files. Of two processes that look at a file at once, one makes its marker and gets the
file, as in the job framework; MATLAB's look and write can give it to both.

**Not covered.** An in-place decon of a large file that does its blocks in turn leaves the marker of
the first one in `zarr_flag/`; the next call waits for it only when both are given the same `uuid`.
With `parse_parfor=True` there are no markers of blocks, but the file's own one stays.

**How it was checked.** `tests/decon/test_local_gpu_runs.py`: files that go on together, one that
makes the others' mask, a large file; a marker taken over by another process, also that of a file
read ahead; two that look at once; one that can't be removed.

## A job whose common mask is gone (DC12; bug fix)

**What MATLAB does.** The wrapper names the first time point's mask to the other files' jobs. A job
that doesn't find it (another call has removed it, or replaces it at that moment) erodes its file by
the file's own edges, without a word. On generated data 9,175 of 67,584 voxels were other ones.

**What the port does.** Where `edge_erosion` is above 0 and a mask file is named
(`rl_decon_file`, `decon_file`: `erode_maskfile`), the job waits up to 120 s for it. Then it fails
with a message that names the mask and the file (`petakit5d:decon:maskGone`), and the framework
tries it again: before the next try the run has the first file's job make the mask again (DC9). A mask
that goes while the file is deconvolved is waited for in the same way, and one that is replaced
while it is read (on another machine, too) is read again, since the chunks of a zarr that are gone
read as zeros. It is the
same on the CPU and the GPU and for `decon_large_in_memory`, whose mask file is used without
`edge_erosion` too.

Unchanged: a file that makes its own mask (the first one: `save_maskfile`), a call that names no
mask, a file whose size isn't the mask's, and a file without data or iterations. A file that
`decon_file` deconvolves as a large one (`large_file`, or over `cpu_max_mem`) is eroded by its own
edges, as in MATLAB, since these functions take no common mask; if one was named, a warning says so.

Tests: `test_a_named_mask_*` in `tests/decon/test_rl_file.py`,
`test_a_named_mask_file_that_is_gone_is_waited_for_then_an_error` in `tests/decon/test_large.py`,
`test_a_common_mask_that_is_gone_fails_the_file_and_an_own_one_does_not` in
`tests/decon/test_file.py`, `test_a_job_whose_mask_is_gone_is_tried_again` in
`tests/decon/test_dataset.py`.

## The default method: OMW with 2 iterations (DC3; approved by the user, 2026-12-17)

**What MATLAB does.** XR_decon_data_wrapper, XR_RLdeconFrame3D, RLdecon_large_in_memory,
RLdecon_large_in_place and RLdecon_for_zarr_block default to `RLMethod` `'simplified'` (RL) with
`deconIter` 15; RLdecon defaults to `'omw'` with 15. MATLAB's demo_RL_deconvolution,
demo_large_scale_processing and demo_useful_tools' first decon, and the lab's pipeline, run OMW
with 2 iterations, naming both (the widefield demo runs OMW with 20, the confocal one with 3,
demo_useful_tools' FSC decon with 20). MATLAB fails on `deconIter` `[]` (the wrapper at
`[] * ones(nd, 1)`, and RLdecon too).

**The port.** `rl_method` defaults to `'omw'` in every one of them, and `decon_iter` to None,
which resolves from the method (`decon.defaults`): 2 for OMW (in any case), 15 for 'simplified',
'original' and 'cudagen'. A value given always wins: `rl_method='omw', decon_iter=15` runs 15
iterations, `rl_method='simplified'` alone runs MATLAB's 15. An empty `deconIter` of any shape
(MATLAB's `[]`, a 1-by-0 array; MATLAB's `isempty`) counts as not given: a deliberate difference
from MATLAB's error, and the registry's `[]` <-> None of every parameter. `matlab_quirks` does not
restore MATLAB's defaults (as with DC2's padding: it reproduces MATLAB's bugs, not its defaults).
The other OMW parameters keep MATLAB's defaults (`wiener_alpha` 0.005, `otf_cum_thresh` 0.9,
`hann_win_bounds` (0.8, 1)). The low-level kernels (`decon_lucy`, `decon_lucy_omw`, their GPU
forms) have no default method or count: the function names the method and the iterations are
required; `deconvlucy` keeps MATLAB's NUMIT default of 10. `tools.fsc`'s iteration interval
(`iter_interval`) reads the iterations a decon saved and has no decon default of its own.

**Where the defaults resolve.** Each function resolves them first thing, where the call enters it
(before `parameters.json` is made from its values), and passes the resolved values on explicitly:
the dataset wrapper's function strings (`'deconIter',2,'RLMethod','omw'`), its Slurm jobs' task
records (`call.json`), `decon_file`'s calls of RLdecon and the large-file functions, and the in-place
controller's block tasks. So what a run records is what it ran, and a task never depends on its
own default. The MATLAB-name layer, `pk5d` and `pk5d-master` take the port's defaults, as they do
for DC2's `fftPadding`; the mapping table shows MATLAB's default beside the port's.

**With DC2 and DC4.** OMW pads axes with a prime factor above 13 and on a GPU runs on half spectra by
default, so the default call is OMW with 2 iterations with both.

**MATLAB's result.** Pass `rl_method='simplified'`, `decon_iter=15` and `fft_padding='none'`
(`'RLMethod', 'simplified', 'deconIter', 15, 'fftPadding', 'none'`; `--rl-method simplified
--decon-iter 15 --fft-padding none` with `pk5d`). For RLdecon (`rl_decon_file`), whose MATLAB
default method is already 'omw', pass `decon_iter=15`, `fft_padding='none'` and `gpu_spectra='full'`. Every oracle,
golden and demo comparison with MATLAB that left them out passes MATLAB's values (RLdecon's cases:
`deconIter` 15 only; `petakit5d.testing.matlab_defaults`); the comparisons are unchanged and stay
bit for bit.

**Resuming.** The dataset wrapper keeps results that exist. A dataset started without naming the
method under MATLAB or a port before this change ran RL with 15 iterations; calling the wrapper
again on it without naming the method deconvolves the files left with OMW and 2 iterations (and a
new generated PSF, `psfgen/<psf>_omw.tif`), so the result folder mixes the two methods, and its
`parameters.json` then names OMW. Name the method (and the iterations) the run started with to
resume it. A call that keeps results in a folder whose last call had other settings warns once
(DC6; `petakit5d:decon:resumedWithOtherSettings`): it names the folder, how many results
it keeps, and each setting that differs with its old and new value. It compares the settings that
the results depend on in the folder's `parameters.json` (the method, the iterations, the PSFs, the
background, the steps and pixel size, the erosion and masks, the output class, scale, offset and
damping, the flips, OMW's parameters, the large-file mode), per dataset and channel, before the
file is overwritten; not paths of logs, cluster settings or a method's unused parameters. So it
sees the last call only. The port's own options are recorded there too where they are not MATLAB's way (`fftPadding`
'mirror', OMW's default; `edgeFill` 'mean' or 'lines'; `gpuSpectra` 'half', of GPU calls and compared
between them), after MATLAB's fields; a call that runs MATLAB's way writes MATLAB's file byte for byte, and
`parameters.mat` always is MATLAB's. MATLAB's code only writes the file (its tests read single fields). A record without them ran MATLAB's way or
was made by 1.0.0rc3 or earlier, which didn't record them: the warning then says "'none' or not
recorded". So an OMW dataset that 1.0.0rc3 padded and this version resumes warns once about
`fftPadding`, though both pad; one of 1.0.0rc2 or MATLAB, which don't pad, is really mixed.
`matlab_quirks` is not recorded (a difference in it is not seen). The task records a cluster run left behind name their method and iterations, so jobs
of such a run that are still queued run what they were submitted with.

**Checked.** A call without the method or the iterations equals an explicit `'omw'` call with 2
iterations bit for bit through `rl_decon_file`, `decon_file` (in one piece, in memory and in
place), `decon_large_in_memory`, `decon_large_in_place` (and its block task called without them),
`decon_dataset` in local mode and in a Slurm job, the MATLAB-name layer, `pk5d` and `pk5d-master`
(`tests/decon/test_method_defaults.py`).
