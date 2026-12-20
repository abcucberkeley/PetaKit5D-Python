# Differences from MATLAB: stitching

All other stitching outputs are bit-identical to MATLAB. The 3D registration (the NCC of
`kernels.xcorr`) is bit-identical with the exact FFT backend and within decision record 0006 on the
permissive one (same integer shifts, peaks within 5e-3; measured 4.2e-7). The entries below are
for the 2D registration, which uses MathWorks' `normxcorr2`, for a stitch at another batch
size than the primary channel's, which the port refuses, and for a primary stitched again with
another layout, whose per-block information the port organizes again.

## normxcorr2 (approved 2026-11-18, parity row P13)

`petakit5d.stitch.xcorr.normxcorr2` is a new implementation of the Image Processing Toolbox
function, from its documentation and the method it cites (J. P. Lewis, "Fast Normalized
Cross-Correlation", 1995). MATLAB's function is MathWorks' code (black box): its FFTs and running
sums are its own, and its results change in the last bits with its thread count (up to 7e-16 between
1 and 4 threads for a 2304 x 54 template in a 2304 x 354 image). So the port's coefficients are not
MATLAB's bits.

| Output | Tolerance | Measured |
|---|---|---|
| `normxcorr2` coefficients | absolute 1e-7 | 2.6e-13 at most where the data have contrast (16 oracle cases and the probes; against the exact NCC of integer data MATLAB's error is up to 2.1e-13, the port's up to 2.6e-13); 9.2e-8 on 16-bit data at 2^15 with a contrast of 12, where it is MATLAB's own error (the port's is 1.6e-15 against the exact NCC) |
| 2D registration peaks (`max_xcorr`) | absolute 1e-7 | 5.3e-8 (offset data), 1e-13 elsewhere (87 pairs) |
| 2D registration shifts | 0 | 0 (87 of 87 pairs identical) |

Known differences, not covered by the tolerance (no case of the registration's oracle set has them):

1. **MATLAB loses a peak of 1 on offset data.** MATLAB sets coefficients to 0 where its rounding
   takes them beyond 1 (seen: a coefficient whose exact value is 1, at a template's own place in
   16-bit data at 2^15 with a contrast of 12; MATLAB kept 1 + 1.2e-8). The port's coefficients are
   exact to about 1e-15, so it keeps the peak. A 2D registration of such data would find the
   template's place in the port and another place in MATLAB.
2. **Flat and nearly flat windows.** Windows whose values are all equal give 0 in the port (found
   exactly). MATLAB gives rounding noise in them (up to 4e-7 in all-zero windows next to data with
   a contrast of 1e3, 2e-8 in windows of a constant 500) and, in windows whose variance is below the
   rounding of its sums (a variation of 1e-4 on 500), noise up to 0.45 or 0. A 2D registration
   whose whole window of allowed shifts is flat gives the first allowed shift in the port and a
   place of MATLAB's noise in MATLAB.

## Another batch size than the primary's (ST1; approved by the user 2026-12-19, the behaviour on 2026-12-17)

A secondary channel, and every volume of a run given a stitch information file
(`stitch_info_fullpath`, MATLAB's `stitchInfoFullpath`), blends with the primary's per-block
information: one JSON file per blending task,
`<stitchInfo>/<name>_task_size_<k>/stitch_block_info_blocks_<s>_<t>.json`, made for the
primary's batches. A stitch at another
`batch_size` names its tasks' files by its own batches.

**What MATLAB does** (`XR_stitching_frame_zarr_dev_v1` of the oracle tree, the same in its test
branch). With fewer batches than the primary's (a larger batch size), the files its tasks look
for do not exist; its job framework counts a task whose input is missing as done, so no batch is
blended, and the empty temporary result is published (and the dataset wrapper says "Stitching
result ... is generated"). With more batches (a smaller batch size), the tasks whose file exists
blend the primary's batches into theirs, the others nothing. Measured (4 tiles of 32 x 64 x 72,
the canvas 34 x 102 x 122, the primary at MATLAB's `batchSize` `[32 32 16]` or `[64 64 32]`, the
secondary at the other):

| Primary, secondary `batchSize` | `BlendMethod` | MATLAB's secondary |
|---|---|---|
| `[32 32 16]`, `[64 64 32]` | `none`, `feather` | all zero, no chunk file; no error, nothing about the mismatch (only `MATLAB:MKDIR:DirectoryExists`) |
| `[64 64 32]`, `[32 32 16]` | `none` | 52,224 nonzero voxels, 367,615 of the 384,000 tile voxels wrong |
| `[64 64 32]`, `[32 32 16]` | `feather` | fails in its first task (`zarr:inputError`, "Upper bound is invalid") |

The first row is the oracle case `frame.secondary.other_batch_size` (reference only).

**What the port does.** The frame refuses such a stitch before its block information and
stitched result are made (after the tile preparation, its pixel-size marker and the
`stitchInfo` folder); nothing is published. The error is a `StitchVolumeError` with
`petakit5d:stitch:batchSizeMismatch`, whose message names the batch size passed (and the one in
effect, when the stitched size, the tile sizes and the block size change it) and the primary's,
in MATLAB's `[y x z]` order, and says to stitch with the primary's batch size or to stitch the
primary again with this one. The checks, in order:

1. the batch size in the primary's block information file (`<name>_block_info_task_size_<k>.mat`,
   next to the stitch information file), when it is there and readable;
2. every per-block file of this stitch's tasks exists among the primary's (one listing per
   folder). When step 1 found the same batch size, missing files are refused with
   `petakit5d:stitch:blockInfoIncomplete` instead (an incomplete per-block folder, or one laid
   out for another `max_file_num_per_folder`);
3. without a readable block information file, or without the port's layout stamp in the
   primary's `block_flags/` (a folder of MATLAB or an earlier version, whose block information
   file can be newer than its per-block files; ST2), the first and last task files must hold this
   stitch's number of batches, and each entry's box in the stitched volume must be its tile,
   placed where the entry puts it (the primary's position, as the blending places it) and
   clipped to the stitched volume, cut to this stitch's batch with its border. Only these two
   files are checked.

Stitches that make their own block information (tiles or a stitched size other than the
primary's, MATLAB's `ownBlockInfo`) and `'separate'` blending are not affected.

**Results published before.** A result that 1.0.0rc2 or MATLAB published empty or wrong this way
is an existing result: a later run skips it ("already exist, skip it"). Delete such results by
hand before stitching again.

## A primary stitched again with another layout (ST2; approved by the user 2026-12-19)

A primary channel's per-block information (and that of a volume that makes its own) is made by
organizing tasks, each with a flag,
`<stitchInfo>/<name>_task_size_<k>/block_flags/stitch_block_info_task_size_<k>_blocks_<s>_<t>.mat`.
The flags and the per-block files are named by the task size and the batch numbers only. When a
primary whose result was removed is stitched again with another layout (batch size, stitched
size, tiles or overlaps) and these names are the same (for example `batch_size` `(16, 32, 64)`
and then `(16, 32, 112)` on a canvas of 34 x 102 x 122: 24 batches and a task size of 24 both
times), the earlier flags are there.

**What MATLAB does** (`stitch_process_block_info` of the oracle tree): it writes the new block
information file, its job framework finds the organizing flags and skips the tasks, and the
blending reads the earlier per-block files against the new block information. Measured by a
MATLAB run of the frame outside the oracle harness (not an oracle case: the harness records one
frame call per channel, this needs the primary twice; 4 tiles of 32 x 64 x 72, `batchSize`
`[32 64 16]`, the result removed, then `[32 112 16]`, then the secondary at `[32 112 16]`):

| `BlendMethod` | MATLAB's primary | MATLAB's secondary |
|---|---|---|
| `mean` | published, 179,199 of the 384,000 tile voxels wrong | published, 179,200 wrong |
| `feather` | fails (`MATLAB:sizeDimensionsMustMatch`) | fails the same way |

**What the port does.** The block information file does not show what the per-block files were
organized for: every run replaces it, also one that skips organizing (MATLAB, 1.0.0rc2), and a
secondary stitch of the primary's own volume (a pinned stitch information) writes it too. So the
port records the layout in a stamp, `block_flags/layout_<digest>.txt` (Python-only; MATLAB
ignores it), a digest of what organizing reads: the tiles' boxes in the stitched volume and in
the tiles, the overlaps and their half-overlap regions, the stitched size, the batch size and the
border. Without the stamp of this layout, before the new block information file replaces the old
one, the stamps, organizing flags and per-block files of this task size in the volume's own
per-block folder (and its `task_size_<k>_tasks_<a>_<b>/` subfolders; only files with these names,
with their temporary files `<name>_<uuid>`) are removed, in that order, so a run stopped in
between clears again; then the new stamp is written and organizing runs as for a first stitch. A
flag whose per-block files are not all there (removed by hand, or laid out for another
`max_file_num_per_folder`) is removed as well, and its task runs again. A run with the same
layout (a resumed or repeated run) keeps the flags and files and skips the organizing, as MATLAB
does. Folders without a stamp (made by MATLAB, 1.0.0rc2 or an earlier development version) are
organized again once, on their first stitch with the port, then kept. On Windows, a per-block
file another process has open cannot be removed: the stitch then fails with
`petakit5d:stitch:perBlockInfoInUse`, naming the file.

**Results published before.** A result that 1.0.0rc2 or MATLAB published wrong this way is an
existing result, which a later run skips. Before stitching such a dataset again, with the port
or with MATLAB, delete the wrong results and the primary's per-block folder
`<stitchInfo>/<name>_task_size_<k>/` (or the primary's stitch information file
`<stitchInfo>/<name>.mat`, so that its secondaries wait for it). The port's primary organizes a
folder without its stamp again by itself, but in a cluster run the secondaries do not wait for
it and may reach that folder first: the port refuses them where the folder's first and last
task files show another batch size (ST1's check 3), and MATLAB blends with it.

**After upgrading.** The first stitch of each primary with this version (no stamp yet) removes
and writes its per-block files once, also when they are right; secondaries blending with them
at that moment can be refused (`petakit5d:stitch:perBlockInfoMissing`) and are stitched again by
a later run. Later stitches with the same layout keep them.

**Deleting by hand.** To make the port organize a per-block folder again, delete the whole
folder (or its `block_flags/`), not only the flags: the stamp vouches for the per-block files
next to it, and a flag made by another tool after a partial deletion would be kept.

**Running at the same time.** Secondary channels of a cluster run whose primary's stitch
information file is already there (from the earlier stitching) do not wait for the primary and
may read its per-block files while it is stitched again. With another batch size they are
refused (ST1) whichever block information file they find, since the old per-block files are
removed before the new block information file is in place. With the same batch size and other
tile positions (a primary registered again), such a secondary uses the earlier stitch
information, in MATLAB and in the port alike; remove the primary's stitch information file too
before stitching it again with other positions, so that its secondaries wait for the new one.

**Blending without its per-block files.** The job framework counts a task whose input is missing as
done (MATLAB's rule, kept for every other workflow). MATLAB's blending therefore skips the batches
of a task whose per-block file is gone (removed while the volume was stitched, by the primary, or
this volume, stitched again at the same time) and publishes them empty. The port's stitch refuses
that instead: before the framework runs the blending tasks, each task without its flag must have its
per-block file, and after the framework reports them done, every task must have its flag; otherwise
the stitch fails with `petakit5d:stitch:perBlockInfoMissing`, which names a missing file, removes
the temporary result and its flags and publishes nothing. A task that fails with its per-block file
there gives the framework's error, as before. A resumed run whose tasks are done (their flags there)
skips them as before, with or without the per-block files; when another copy of the volume has
finished its tasks and removed their flags, this one leaves the result to it, and when that copy
failed (its flags and temporary result gone, no result) the stitch fails with
`petakit5d:stitch:otherCopyFailed`.