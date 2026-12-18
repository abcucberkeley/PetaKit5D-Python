# Differences from MATLAB: stitching

All other stitching outputs are bit-identical to MATLAB. The 3D registration (the NCC of
`kernels.xcorr`) is bit-identical with the exact FFT backend and within decision record 0006 on the
permissive one (same integer shifts, peaks within 5e-3; measured 4.2e-7). The entries below are
for the 2D registration, which uses MathWorks' `normxcorr2`, and for a stitch at another batch
size than the primary channel's, which the port refuses.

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

## Another batch size than the primary's (ST1; proposed, the behaviour approved by the user on 2026-12-17)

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
3. without a readable block information file, the first and last task files must hold this
   stitch's number of batches, and each entry's box in the stitched volume must be its tile,
   placed where the entry puts it (the primary's position, as the blending places it) and
   clipped to the stitched volume, cut to this stitch's batch with its border. Only these two
   files are checked.

Stitches that make their own block information (tiles or a stitched size other than the
primary's, MATLAB's `ownBlockInfo`) and `'separate'` blending are not affected.

**Results published before.** A result that 1.0.0rc2 or MATLAB published empty or wrong this way
is an existing result: a later run skips it ("already exist, skip it"). Delete such results by
hand before stitching again.
