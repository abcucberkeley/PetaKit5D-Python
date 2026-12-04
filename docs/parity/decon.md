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
differ only in a 5% noise by at least 0.011 and 0.044, the cases above by 0.09 to 0.40. A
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
