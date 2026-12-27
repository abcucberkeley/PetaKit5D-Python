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
organized again once, on their first stitch with the port, then kept. An outdated flag or
per-block file that cannot be removed (on Windows, a file another process has open; a folder of
another user) fails the stitch with `petakit5d:stitch:perBlockInfoInUse`, naming the file and the
cause.

**Results published before.** A result that 1.0.0rc2 or MATLAB published wrong this way is an
existing result, which a later run skips. Before stitching such a dataset again, delete the
wrong results. With MATLAB, delete the primary's per-block folder
`<stitchInfo>/<name>_task_size_<k>/` too (or the primary's stitch information file
`<stitchInfo>/<name>.mat`, so that its secondaries wait for it): MATLAB's secondaries do not wait
for a primary stitched again and blend with that folder. The port's primary organizes a folder
without its stamp again by itself, and its secondaries wait for a primary stitched in the same
run (ST3). A secondary stitched in a run without its primary finds the folder as it is: the port
refuses it where the folder's first and last task files show another batch size (ST1's check 3).

**After upgrading.** The first stitch of each primary with this version (no stamp yet) removes
and writes its per-block files once, also when they are right; secondaries blending with them
at that moment can be refused (`petakit5d:stitch:perBlockInfoMissing`) and are stitched again by
a later run. Later stitches with the same layout keep them.

**Deleting by hand.** To make the port organize a per-block folder again, delete the whole
folder (or its `block_flags/`), not only the flags: the stamp vouches for the per-block files
next to it, and a flag made by another tool after a partial deletion would be kept.

**Running at the same time.** When their primary is stitched again in the same run, the port's
secondary channels wait until its new stitch information is there (ST3), so they do not read
its per-block files while it removes and writes them. A stitch outside that run (another run
started at the same time, or a stitch with the primary's stitch information given as
`stitch_info_fullpath`) still can. So can a job left over from an earlier run: if it writes the
primary's stitch information file after this run started, the file counts as this run's and the
secondaries start with it (as before this wait). Cancel an earlier run's jobs before stitching
again. With another batch
size it is refused (ST1) whichever block information file it finds, since the old per-block
files are removed before the new block information file is in place. With the same batch size
and other tile positions (a primary registered again), it uses the earlier stitch information,
as MATLAB does. MATLAB's secondaries never wait for a primary whose stitch information file is
there: with MATLAB, remove the primary's stitch information file before stitching it again, so
that its secondaries wait for the new one.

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

## A secondary channel started before its primary is stitched again (ST3; approved by the user 2026-12-21)

In the modes `'primaryFirst'` and `'primary'` (`xcorr_mode`), a secondary volume (another channel
or camera, and with `'primaryFirst'` another time point) is stitched with its primary's stitch
information file and per-block files. MATLAB's dataset wrapper (`XR_matlab_stitching_wrapper`;
`stitch.dataset`) makes it wait only until that file exists.

**What MATLAB does.** When a dataset is stitched again with its results removed and its stitch
information kept, every secondary finds the earlier file and starts at once (a cluster run
submits it in its first round) while the primary is still in its tile preparation and
registration:

- a secondary that blends before the primary removes and writes its per-block files again
  (ST2) publishes the earlier layout, as done;
- a secondary whose blending tasks straddle that moment gets some batches from the earlier
  per-block files and some from the new ones, and is published as done;
- at another batch size the port refuses such secondaries (ST1), each after its tile
  preparation.

A run in one local process stitches the primary first, so this needs a cluster run or a second
process. If the primary fails in every try, MATLAB's secondaries blend with the earlier file, or,
without one, the wrapper waits for it for ever. Measured with the port's wrapper before this
change, which schedules as MATLAB's does (4 tiles of 32 x 64 x 72, the canvas 34 x 102 x 122,
`batch_size` `(16, 32, 32)`, tile 2 moved by one voxel in x before the second stitching, the
primary stitched by a second process): the secondary published with the earlier layout, 127,079
of its 423,096 voxels different from a fresh stitch of the moved tiles.

**What the port does.** The port waits for the primary only while the stitch information file
is the earlier one. The primary is a volume of this run that makes the secondary's stitch
information file: with `'primaryFirst'` the first volume, with `'primary'` the primary channel's
volume of the secondary's time point, matched by the file's name (so MATLAB's name of the first
stack's file without camera names is kept). Before the primary's first try in the run (at its
first visit, before it is stitched or submitted; or else at a secondary's first look, for a
primary whose tiles are missing), the port records whether that file is there, and its
modification time. Then:

- **The earlier file, unchanged** (there before the primary's first try, with the same
  modification time): the secondary waits until the primary has finished (done, or its result
  there). The wait between rounds returns soon after the primary's result comes. Only the
  modification time is compared: the frame writes a new file and renames it, so this run's file
  has another time, while some file systems give an unchanged file a new inode number when their
  cache drops it. A file that is listed but cannot be read counts as the earlier one, and nothing
  is recorded for it then. Taking a new file for the earlier one only makes the secondary wait
  for the primary's result, and gives it up if the primary then fails.
- **A file of this run** (none before the primary's first try, or another modification time
  since): the secondary goes on, as in MATLAB. The frame writes that file after its per-block
  files, so they are final, also if the primary fails later.
- **No file yet** (a first stitch): the secondary waits for the file, as in MATLAB.
- **The primary given up** (its last try failed or was refused, or its processed tiles are
  missing) **with no file of this run** (none, or only the earlier one): each secondary counts
  a try per round, as for missing processed tiles. After `max_trial_num` tries it is given up
  with "The primary channel's result `<name>` was not made in this run, skip it!". Nothing is
  published for it and the run ends, where MATLAB blends with the earlier file or, without one,
  waits for ever.

In cluster mode with `master_compute` (the default), a secondary waiting for its primary is not
taken as the master's last volume, so the master stitches the primary itself (as it does for the
last volume) when the primary's job has not started, and the run does not wait on a job that
cannot start while the master runs. A first stitch is scheduled as in MATLAB: a secondary
waiting for the file is still the master's last volume.

A secondary whose own result is there is done, whatever its primary's state, also when the
stitch information file is not there (MATLAB, and the port before, waited for the file for ever).
With streaming, raw tiles are taken when they have not changed for a minute (parity row PL2,
[pipeline.md](pipeline.md)), and the run does not end while one is only too young.

With streaming, the tiles of a secondary waiting for its primary or for the file count as new
only in the round they come, not in its later rounds, so the limit of rounds without new tiles
(100 per tile of the list, 5 s each) counts from the last new tile of any volume, waiting ones
included. A primary whose tiles come later than that limit is not stitched, nor the volumes
waiting for it; the run ends, where MATLAB and the port before kept waiting (with an earlier
stitch information file the port before ended, its secondaries made from that file). When the
primary's tiles never come, the run ends after the limit too, where MATLAB, and the port before
without a stitch information file, waited for ever. A streaming run that ends at the limit with
volumes not done prints "No new tiles, streaming ends: `<n>` results not made: `<names>`" (the
first 20). A run in cluster mode that gives volumes up prints the same after "The stitching ends",
and the folder of the job logs, since a failed job's error does not reach the caller. A local run
that gives volumes up, such as those whose processed tiles are missing, prints the same line (MATLAB
and the port before said nothing), except within the local pipeline, which stitches after each file
and names the results not made at its own end. A local run whose primary raises an error ends with
that error, as before.

A resumed run whose primary had not finished (its result not there) now waits for it if the
earlier stitch information file is there; MATLAB, and the port before, started the secondaries
with that file.

A primary whose result is there but whose stitch information file was deleted is not stitched
again, so nothing makes the file. MATLAB's secondary waits for it for ever; the port's waits
until the file has been away for 120 s (shared storage can show it late) and is then given up, with a
message that names the file and the result (amendment of 2026-12-23). A job of the secondary's own that
is still queued or runs is waited for first. Delete the primary's result too, so that it is
stitched again and writes the file.

Unchanged, in local and cluster mode:
- a first stitch without streaming: the secondaries start once the primary has written the
  file, also when their tiles come after it (with streaming, the limit above applies);
- a resumed run whose primary has its result: no wait;
- a run with a given stitch information file (`'stitchInfo'`: no primary in the run), or with
  `'all'`;
- the scheduling order and messages otherwise.

Tests, all in `tests/stitch/test_dataset.py`:
- `test_a_secondary_waits_for_its_primary_stitched_again`: the race, reproduced with a second
  process and fixed, both modes;
- `test_cluster_mode_secondaries_wait_for_their_primary_stitched_again`;
- `test_cluster_mode_looks_for_the_primary_s_result_each_second`;
- `test_cluster_mode_a_first_stitch_starts_secondaries_with_the_stitch_info`;
- `test_cluster_mode_a_first_stitch_looks_for_the_stitch_info_each_second`;
- `test_cluster_mode_secondaries_of_a_primary_failing_after_its_stitch_info_are_stitched`;
- `test_cluster_mode_secondaries_of_a_failed_primary_end`;
- `test_secondaries_of_a_primary_without_its_tiles_end`;
- `test_a_finished_primary_without_its_tiles_keeps_its_secondaries`;
- `test_a_secondary_with_its_result_is_done_whatever_its_primary`;
- `test_streaming_ends_while_a_secondary_waits_for_its_primary`;
- `test_a_secondary_waits_only_for_its_own_stack_s_primary`;
- `test_a_resumed_run_does_not_wait_for_a_finished_primary`;
- `test_a_secondary_of_another_time_point_does_not_wait_for_this_one`;
- `test_cluster_mode_a_first_stitch_with_late_secondary_tiles`;
- `test_the_master_takes_over_a_primary_job_that_stays_pending`;
- `test_streaming_a_first_stitch_ends_without_the_primary_s_tiles`;
- `test_a_secondary_with_its_result_but_no_stitch_info_is_done`;
- `test_an_unchanged_stitch_info_counts_as_the_earlier_one`;
- `test_streaming_a_stitch_whose_secondary_s_tiles_come_first`.

**Results published before.** A secondary that MATLAB or an earlier version published with the
earlier layout is an existing result, which a later run skips: delete it by hand before
stitching again.

## Online stitching without streaming: the secondaries' stitch information file (ST4; approved by the user 2026-12-21)

With `online_stitch` and without `streaming`, in the modes `'primaryFirst'` and `'primary'`
(`xcorr_mode`), each result is named by its tile count (`..._004ntile`), and the frame names the
primary's stitch information file after its result (`stitchInfo/..._004ntile.mat`).

**What MATLAB does.** The secondaries look for the name without the tile count: with
`'primaryFirst'` the name `stitch_parse_image_list_information` makes (its z part is empty
without streaming), with `'primary'` the name the wrapper makes from the primary's tiles (its
z part `pz_str` has no tile count, while the volume's own `z_str` has one). That file is never
written, so on a first stitch a secondary is skipped each round without a try counted, and the
wrapper's loop, which ends only when every volume is done or out of tries, waits for ever. With
an earlier file of that name there (a stitch without `online_stitch`), the secondaries blend with
it instead of this run's. With `streaming`, online stitching takes `'all'`, where every volume is
its own primary, so this does not arise. MATLAB's `'primaryFirst'` check that a volume has as
many tiles as the primary is off with `onlineStitch`; its secondaries never got past the wait.

**What the port does.** The secondaries look for the primary's file by the name the frame
gives it: with `'primaryFirst'` the first volume's own name, with `'primary'` the primary's
name with `_NNNntile` and the tile count of the primary volume whose name is used (MATLAB's first
stack without camera names). With `'primaryFirst'`, a volume with another number of tiles than
the primary is skipped with "The number of tiles is different from the number of tiles in the
primary channel, skip it!", as without `online_stitch`: during an acquisition a channel or time
point with fewer tiles so far is the normal case, and it would otherwise reach the frame with the
primary's information and fail the run (`MATLAB:sizeDimensionsMustMatch`). The run ends, and each
volume is made or skipped as by a plain stitch, and equals it. Without `online_stitch`, and with
`'all'` or `'stitchInfo'`, the names are unchanged.

Tests, in `tests/stitch/test_dataset.py`:
- `test_online_stitch_without_streaming_finds_the_primary_s_stitch_info`, both modes;
- `test_online_stitch_skips_a_volume_with_fewer_tiles_than_the_primary`;
- `test_online_stitch_names_each_stack_s_stitch_info_by_its_tile_count` (two stacks of 4 and 3
  tiles).

## Tile matches that contradict each other (ST5)

**What MATLAB does.** `stitch_shift_assignment` fits the tiles' positions to the measured shifts of
all pairs at or above `xcorrThresh`, and never looks at how well they fit together. One wrong
match (a shift found at a wrong place of a dim or smooth overlap, with a correlation above the
threshold) is averaged into the positions of the tiles around it. With `'primaryFirst'` every time
point and channel gets them. In one real series a wrong pair out of 60 moved a whole column of
tiles in every time point, without a message.

**What the port does.** Before the assignment it checks the pairs that the method uses against
each other (`stitch.pair_check`), from their shifts and correlations alone; no image is read:
- a pair's misfit is the distance, in xy pixels, between its shift and the shift that the least
  squares of all other pairs give (equal weights). A pair that alone holds two parts of the tiles
  together has none and is never named;
- the limit along each axis is 40 px or, if more, 8 steps of the registration (the voxel size times
  `xcorr_downsample`), so that thick planes and coarse registration alone don't warn; pairs without
  a measurement (too little data in the overlap: shift 0, correlation 1) are not part of the check;
- while the largest misfit is above the limit, one pair is named and left out of the check, and the
  rest is solved again. It is the one with the lowest correlation among the pairs with at least
  three quarters of that misfit that hang together with it through shared tiles.

With `pair_check='warn'` (Python-only, the default) the named pairs are given in one warning
(`petakit5d:stitch:contradictingPairs`, the worst five) and listed in
`xcorr/<volume>/contradicting_pairs.json`. The assignment then runs on the same pairs as before:
the shifts, and every file MATLAB writes too, are the same with `'warn'` and `'none'`, also where the
check or its list fails: the log then says so in a line.
[guide/stitching.md](../guide/stitching.md) says how to read the warning and what to do.

**Limits.**
- A sample that moves between two tiles contradicts itself in the same way as a false match, so
  the port only warns. Leaving pairs out by these numbers would move tiles without evidence.
- In a 2 x 2 grid, or at a corner, every pair of the loop has the same misfit, and only the
  correlations tell them apart. The warning says where a neighbor may be the wrong one.
- A wrong pair that correlates as well as the rest can be missed or taken for a neighbor, and an
  error below the limit is not reported (more of them the coarser the registration: the guide has
  the numbers). No warning does not prove that the tiles are right.
- More than 4,000 connected tiles are not checked (the log says so).
- A run that finds the registration of an earlier one (`xcorr/<volume>.mat`) does not check it.

Tests, in `tests/stitch/test_pair_check.py`: the rule against a plain version of it, the made-up
grids, 1,000 random graphs whose parts stay connected, the shifts and solver inputs of the five
methods with and without the check, a series with one wrong pair (one warning, the same files), and
the warning at the end of a cluster run.

## A moved folder's distance maps (ST6)

With `blend_method='feather'`, a volume that reuses a primary's registration blends with the
primary's distance maps, whose absolute paths are in the primary's stitch information file
(`imdistFullpaths`, MATLAB's variable). After the folder of the primary's results was moved or
renamed, nothing is at these paths.

**What MATLAB does.** The frame passes the paths on as they are, so the block information and
the empty stitched volume are made and every blending task fails, in cluster mode as jobs with
their retries.

**What the port does.** The frame looks for the maps once, when it knows the tiles' sizes (after
the tile preparation, before this volume's block information), and refuses the stitch with
`petakit5d:stitch:distanceMapsMissing`. Nothing is published. The error names a missing map and the
stitch information file, and the ways out:
- move the folder back, or make a link to it at its old path;
- or stitch the primary again where it is now: delete its stitched result first; its registration
  (`xcorr/<name>.mat`) is used again, its maps and stitch information are made anew. Then stitch
  the other volumes.

A primary stitched with another blend method has no maps, and its file lists none: a feather
stitch that would need them (two of its tiles in one batch) is refused in the same way, with the
same identifier. Its ways out are the primary's blend method, or the primary stitched again with
`blend_method='feather'` after deleting its result.

The paths in the file stay MATLAB's. A volume whose tiles have other sizes than the primary's
makes maps of its own and is not refused, nor are the other blend methods. In cluster mode each
volume's job is refused by itself, with the error in its log.

Tests, in `tests/stitch/test_volume.py`:
- `test_a_moved_folder_s_distance_maps_are_missed_before_the_blending`, both ways out;
- `test_a_volume_with_distance_maps_of_its_own_does_not_need_the_primary_s`;
- `test_stitch_information_without_distance_maps_is_not_refused`;
- `test_a_feather_stitch_needs_a_primary_stitched_with_feather` and
  `test_a_feather_stitch_of_one_tile_needs_no_distance_maps`.

## The marker of a stitch that is refused, stopped or given up (ST7)

In local mode a run makes the marker `<result name>.tmp` before it stitches a volume; another run
that finds one younger than `unit_wait_time` minutes per tile waits for the volume's result. (In
cluster mode the master makes one for a registered primary it stitches itself.)

**What MATLAB does.** The marker is removed when the result is there. When the stitch ends with
an error (for example refused for its batch size, ST1), it stays, so the corrected call waits
until the marker is old enough.

**What the port does.** When the run ends without an error, is refused (an error of the port's
own, `petakit5d:stitch:<name>`) or is stopped by the user, it removes the markers it made of
volumes that are not done. After any other error, such as a damaged tile, they stay, as in MATLAB:
other local runs of the dataset then make the volumes after it first, instead of ending at the
same volume. It leaves alone what is not its own:
- an old marker that it took over from another process gets its earlier time back, so it holds up
  no run, as before;
- a marker written by another process since (another modification time than this run gave it, read
  from the opened file, since a network file system can show an earlier one for a minute), or
  made by it just before this run made its own, stays;
- so does the marker of a volume whose job is still running or pending.

A run that is killed leaves its marker, as MATLAB does.

Tests, in `tests/stitch/test_dataset.py`:
- `test_a_refused_stitch_leaves_no_marker`;
- `test_a_refused_stitch_gives_back_a_marker_it_took_over`;
- `test_a_marker_of_an_earlier_try_is_this_run_s`;
- `test_given_up_volumes_leave_no_marker`;
- `test_a_marker_another_process_wrote_since_stays`;
- `test_a_marker_that_comes_in_the_meantime_is_not_this_run_s`;
- `test_a_marker_another_machine_wrote_stays_though_stat_does_not_show_it`;
- `test_a_run_s_own_marker_is_known_though_stat_is_late`;
- `test_a_stitch_that_the_user_stops_leaves_no_marker`;
- `test_other_runs_go_on_after_a_volume_that_failed`;
- `test_cluster_mode_a_refused_primary_leaves_no_marker`.

## Processed tiles in another format than the raw files (ST8; bug fix)

**What MATLAB does.** `stitch_parse_image_list_information.m` checks the image list against the raw
files in the format of `zarrFile`, which is the processed tiles' format. If the raw files have the other
one, it lists the processed tiles instead and drops every tile that isn't there yet. The pipeline
(`XR_microscopeAutomaticProcessing`) with `saveZarr` and raw tiffs starts its stitching after the first
tile's deskew, so the volume is made of that tile alone, and since the file is then there, it counts as
done. With `streaming` in jobs the stitching waits for raw files of that name until its limit.

**What the port does.** Raw files count in either format, also where both are there (a folder half
converted). A processed tile that isn't there yet is waited for, as with equal formats. The volume is the
one of tiffs throughout, for every combination. Volumes without any processed tile are left out, as in
MATLAB, unless the pipeline still makes tiles.

**Check older results** (also of the port up to 1.0.0rc3), of the pipeline with `save_zarr=True` and raw
tiffs, or with raw zarr files and `save_zarr=False`: without jobs a volume as small as one tile, with jobs
one that lacks any of its tiles ([guide/stitching.md](../guide/stitching.md) says how to see and repair it).

The oracle case `save_zarr_stitch` keeps MATLAB's one tile: the test gives the port MATLAB's listing
there, so that the rest is still compared.

Tests: `test_tiles_of_the_other_format_are_all_stitched` and
`test_streaming_finds_raw_tiles_of_the_other_format` in `tests/pipeline/test_automatic.py`,
`test_processed_tiles_of_a_folder_without_its_last_separator` in `tests/stitch/test_dataset.py`.

## Zarr tiles processed without copies (ST9; a faster way, same volume)

**What MATLAB does.** `stitch_process_tiles.m` writes a processed copy of every tile to
`zarr_processed/` when there is a tile function or a box. The registration, the distance maps
and the blending then read the copies.

**What the port does.** For zarr tiles and a processing that works voxel by voxel, these steps read the
raw tiles and process each part in memory (`stitch.tile_source`, `stitch.tile_functions.BlockFunction`).
Nothing is written to `zarr_processed/`. The part equals the same part of the copy, bit for bit:

- the fixed images are cut to the part, and the flat field is prepared once for the whole plane (its
  largest value and its lower bound are the plane's);
- the order is the copy's: the input box, the flip, the output box, the function (its images are for the
  planes that are left);
- the result is cast to the tile's class as `process_zarr_tile` casts it (values over the class's end wrap);
- MATLAB's class functions round a single number otherwise than an array, so a part of one voxel is
  read with a neighbour;
- an edge erosion (`erodeVolumeBy2DProjection.m`) needs of the whole tile only the eroded projection
  along y, a `(z, x)` mask, and its first and last rows. The mask is made of the tile as the function has
  it there (after the flip, the boxes and the steps inside the erosion): the projection of the chunks in
  the middle along y first, then of the others only where it isn't above 0 yet. A part is multiplied by its
  piece of the mask, as MATLAB multiplies the tile (NaN and Inf stay NaN where the mask is 0). A tile of
  one slice is an image, which the erosion leaves as it is, also one that `tile_out_bbox` leaves of a
  thicker tile (up to 1.0.0rc4 the port's copy of such a tile was eroded to 0).

**The masks** are kept in `<result folder>/tmp/edge_masks_<volume>/` until the volume is done, one file a
tile, for the tasks that read parts of the same tile. The first task that needs one makes it, or
the one that reads the whole tile. The file's name is a digest of the raw tile, its times, the boxes, the
flip, the function and its images' times: after a change of one of these another mask is made. A file is
written under another name and renamed, so it is whole or not there; two jobs that make the same mask
write the same file. A stitching that was killed leaves the folder to the next one of the volume, which
removes it.

**When copies are written.** With `save_processed_tiles=True` always, as in MATLAB. By default where the
processing needs whole tiles (a resampling, a Python function) or where the tiles are read by path
(`large_file`, `'separate'`, `stitch_mip`), and where the function fails on a trial array, so that
MATLAB's error comes from the tile preparation as before. Also for tiles compressed with
gzip in chunks of several planes, because the stitching was measured slower without the copies there
([guide/stitching.md](../guide/stitching.md)). Copies that every tile already has are used.

**The files.** The block information file `stitchInfo/<name>_block_info_task_size_<n>.mat` has the copies'
names in `tileFns`, as MATLAB's, and one more variable, `tileSources`, with the raw tiles, their boxes and
function. `imdist/<name>/parameters.mat` has it too, and `xcorr/<name>/tile_sources.txt` the same text:
distance maps and registration results of raw tiles that were changed since are made again, and so are a
volume's maps where one of the two stitchings used processed copies and the other raw tiles (the file
doesn't say what copies were made of), or where that file is gone. A finished registration is
kept when only the function or its images were changed, as it is with copies.

Where copies are stitched after a registration of raw tiles, that registration is kept only if the copies
are of the tiles that were registered, by the files' times: copies made since then of tiles that are as
they were or that changed only after the copy, and older copies of tiles not touched since. Otherwise the
tiles are registered again. Up to 1.0.0rc4 a finished one was kept without a look, so copies of a changed
tile were stitched with the shifts of the tile before. A registration made of copies in the place of such a
one is not taken for the raw tiles either: they are registered again when they are stitched next.

**The size of the blending tasks.** In cluster mode a blending task that also processes the tiles has 10
batches of 512 x 512 x 512 instead of MATLAB's 20 (at most 5,000 jobs, as before), so that the processing
is spread over more jobs. The names of the block information files (`_task_size_<n>`) follow. A secondary
channel takes the size of its primary, also one that was stitched with copies or by an earlier version.
Without jobs the size is MATLAB's.

**In the pipeline** (`automatic_processing`, `save_processed_tiles`) the option is passed on to the
stitching, whose only processing there is the edge erosion. Up to 1.0.0rc4 that counted as a step that needs
whole tiles, and copies were written; `DSR/zarr_processed/` is missing now for deskewed zarr tiles.

**A tile that goes away.** The job framework counts a task whose input is missing as done, as MATLAB's
does. The raw tiles, and the function's images, are therefore looked at after the registration, in each
blending task and before the volume is published: the times of the images, of each tile's folder and of its
metadata must be those of the start. Otherwise the stitching ends with `petakit5d:stitch:tileChanged`. A tile
that is replaced or removed changes its folder, and so does a chunk file that comes or goes beside the
metadata. Chunks rewritten in their files, or in folders inside the tile's folder (`/` between the chunk
numbers), don't, and are not noticed.

Tests: `tests/stitch/test_tile_source.py` (parts against `process_zarr_tile`'s copy),
`tests/stitch/test_no_copies.py` (volumes, restarts, removed tiles, cluster mode, memory) and
`tests/stitch/test_edge_masks.py` (the edge erosion).

## A secondary with other tiles than its primary (ST10; a warning)

A warning, 2026-12-24 (standing permission of 2026-12-21 for reviewed fixes).

**What MATLAB does.** With `'primaryFirst'` and `'primary'` a secondary volume (another channel or time
point) takes its tiles' shifts, and the places of the tiles in the blocks, from the primary's stitch
information, by the tiles' order. Only the numbers of tiles are compared. If the primary lacks one tile
and the secondary another, the tiles between them get another tile's shift, and where a gap in the grid
moves, another tile's place. At most there is the general warning that the overlap matrix differs.

**What the port does.** The same volume, tasks and files. The dataset function compares the tile
indices (x, y, z and the folder, by the folders' order) of the two volumes in the list's order, with
`xcorr_shift` and without it (the tiles take the primary's places in the blocks then too: in a strip of
4 tiles one landed a tile's step off), and warns once a volume
(`petakit5d:stitch:otherTiles`), in the process that calls it. The warning names the first tile that
differs; the same tiles in another order are warned of too. It is not given

- with `xcorr_mode='all'`, where every volume is registered by itself;
- with a stitch information file of your own (`stitch_info_fullpath`): the image list doesn't hold its tiles;
- where the volumes have no tile index in common (each numbers its tiles by itself), or one of them has
  an index twice.

A volume that is warned of can still be right: where only tiles at the ends of a strip lack and no
shifts are measured, for example.

**What to do.** Give both volumes the same tiles, or register every volume by itself
(`xcorr_mode='all'`), and stitch into another result folder: existing results are kept.

Tests: `test_a_secondary_with_other_tiles_than_its_primary_warns`,
`test_a_later_time_point_with_other_tiles_warns_once`,
`test_a_secondary_with_its_primarys_tiles_does_not_warn` and
`test_the_result_of_a_secondary_with_other_tiles_is_as_before` in `tests/stitch/test_dataset.py`.
