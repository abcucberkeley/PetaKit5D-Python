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

## A task that starts without the wrapper's generated PSF (DC1; proposed by Y14, 2026-12-02)

**What MATLAB does.** XR_decon_data_wrapper generates each PSF once, before its tasks, at the
data's z step `dz` (`psf_gen_new(psf, dzPSF, dz, 1.5, 'masked')`, cropped to its support for
methods other than OMW), whatever `skewed` and `deconRotate` (the wrapper has no deskew option),
and writes it as `<result folder>/psfgen/<psf>_<RLMethod>.tif`. The RLdecon of its tasks
(XR_RLdeconFrame3D, the in-memory batches of RLdecon_large_in_memory, the in-place blocks of
RLdecon_for_zarr_block) reads that file. A task that starts without it (a job run alone, a file
removed, or a direct call of one of these functions from a script or the command line) generates
its own in MATLAB, at RLdecon's z step `dz sind(|SkewAngle|)` (RLdecon has no `objectiveScan`
from these callers), and an OMW back projector from it, saved under the name the wrapper's tasks
load (its name holds the OMW parameters, not the PSF), so later tasks load it too.
XR_RLdeconFrame3D also saves its own PSF (cropped to the data) under the wrapper's PSF name; the
in-memory batches and the in-place blocks generate it again in every batch.

**When the two differ.** psf_gen_new resamples only when the data's step is coarser than the
PSF's (`dz_data > dzPSF`), to `round(nz dzPSF / dz_data)` planes. With `dz <= dzPSF` neither the
wrapper (`dz`) nor RLdecon (`dz sind(|angle|)`, smaller) resamples, and a lone task's PSF is the
wrapper's bit for bit (only the extra psfgen file differs); with `dz > dzPSF` the wrapper
resamples and RLdecon resamples less or not at all, so the plane counts differ (unless they round
alike). Settings such as dz 0.25 um with dzPSF 0.1 um are in scope; `tests/decon/test_task_psf.py`'s
dz 0.2 with dzPSF 0.1 gives 16 planes from the wrapper against 29 from RLdecon's step.

**Why the wrapper's step, and the condition for the user to confirm.** `dz` as it is is the
right step if the PSF is measured with the same scan as the data (both steps then along the same
axis), which the port assumes and the user is asked to confirm; neither MATLAB path consults
`skewed`, and the wrapper, the path every production run takes, uses `dz` as it is.

**MATLAB's own quirk, kept: the method name's case.** The wrapper names its file with
`RLMethod` as given and crops by a case-sensitive test; XR_RLdeconFrame3D lowers the name, and
RLdecon looks for `<psf>_<lower-case method>.tif`. The quirk exists only on a case-sensitive file
system (Linux's): there, with 'OMW' or 'Simplified', MATLAB's tasks never find the wrapper's file
and make their own PSF, in every wrapper run. On a case-insensitive one (macOS' and Windows'
defaults) the two names are one file, and MATLAB's tasks and the port's read the wrapper's file
(for 'OMW' cropped, as the wrapper's crop test is case-sensitive). The port keeps both: its tasks
make the wrapper's PSF only for a method name given in lower case, and read whatever file the
file system gives for the lower-case name. The `wrapper_case.*` cases (MATLAB's references come
from Linux) are skipped where the test folder is case-insensitive; a pytest function checks
that case with a second name for the wrapper's file.

| Row | Where | MATLAB | The port (default) | Evidence |
|---|---|---|---|---|
| DC1 | `decon_file` (XR_RLdeconFrame3D), `decon_large_in_memory`, `decon_large_in_place`, `decon_zarr_block` with `psf_gen`, without `psfgen/<psf>_<method>.tif`: a job run alone, after the file was removed, or a direct call (scripts, the command line) | RLdecon's own PSF at `dz sind(\|angle\|)`, and the back projector, OTF and mask made from it | where RLdecon would generate its own, it first makes the wrapper's file with the wrapper's own function (`rl_decon_file`'s `task_psf`, `rl_file.make_task_psf`, `wrapper_psf`; a temporary name, never replacing a file that is there) and reads it, so its PSF, back projector and result are the wrapper's run's. A method name not in lower case keeps MATLAB's (above). `matlab_quirks=True` (`'matlab_quirks', true` in the MATLAB-name layer) gives MATLAB's everywhere. `rl_decon_file` (RLdecon called directly) is unchanged | cases `wrapper.*` of `tests/decon/test_task_psf.py`: MATLAB's wrapper (RL with a resampled PSF, OMW with `skewed` true and false, deconRotate, in-place RL and OMW with `skewed` true and false, in-memory) against the port's wrapper whose tasks start without the file, bit for bit on the exact backend; `wrapper_case.*` (whole runs with 'OMW' and 'Simplified', default mode) bit for bit; `lone_block.*` (RL, OMW with `skewed` true and false): MATLAB's lone block against the port's with `matlab_quirks`; the frame cases of `test_file.py` and `mem.psfgen_false`, `place.psfgen_false`, `place.existing` in the default mode, the other in-memory and in-place cases with `matlab_quirks`; the pytest functions |

**The choice for the user:**
- (a) MATLAB's behaviour everywhere: lone tasks and direct calls make RLdecon's own PSF (the port
  with `matlab_quirks` as its default);
- (b) as built: lone tasks and direct calls make the wrapper's PSF, MATLAB's case quirk kept, so
  every normal wrapper run is MATLAB's bit for bit;
- (c) the tasks always use the wrapper's PSF, also for a method name not in lower case (they
  would look for the wrapper's file under the name as given): whole wrapper runs with such a name
  then differ from MATLAB's.

**Side effects of the default** (each tested): the task's PSF is made where RLdecon would make
its own, so a call that RLdecon skips (every result there) or refuses (an unknown method; a block
or batch with a method name not in lower case) makes no file, as MATLAB's; a PSF the wrapper's
generation fails on (all zero) leaves no file, and RLdecon's own path goes on as MATLAB's lone
task does (it prints the error and uses the raw PSF); a write or rename of the task's file that
fails (a full disk, a read-only folder) raises, so the task fails rather than deconvolving with
RLdecon's own PSF. A lone task or direct call writes
`psfgen/<psf>_<method>.tif` where MATLAB's in-memory batches and in-place blocks write none, and
the frame task's file is the wrapper's (not cropped to the data); the wrapper's run rewrites it
anyway. A lone in-place controller on a cluster leaves the file to its blocks, so blocks that
start at once may each generate the PSF before one of them publishes it (the same PSF; a time
cost only).

Not covered: a task gets `dz` and `dzPSF` through the wrapper's function string (`%.10f`); since
the PSF depends on the steps only through `dz > dzPSF` and `round(nz dzPSF / dz)`, the rounding can
change a task-made PSF only at an exact rounding tie of that plane count. The in-place and
in-memory controllers' border PSF with `Deskew` (only a direct call sets it) keeps MATLAB's
`dz sind(SkewAngle)`.
