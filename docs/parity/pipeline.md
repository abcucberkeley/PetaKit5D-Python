# The microscope pipeline: differences from MATLAB

`petakit5d.pipeline.automatic_processing` (`XR_microscopeAutomaticProcessing`). The quirks it
keeps are listed in its module's docstring. The rows are indexed in [index.md](index.md).

## The end of a streaming run (PL1; approved under the user's standing approval of bug fixes, 2026-12-21)

With `streaming` (the default) the pipeline looks for new files after each round, and is meant to
end once an acquisition is over. MATLAB ends when every file is done, `maxWaitLoopNum` rounds
without work (default 10) have passed and its newest files are `maxModifyTime` minutes old (default
10). But it takes that age only when a look finds new files, and it is the age of the N-th newest
file for N channel patterns (the third newest with the default ones). So:
- when the files were younger at that look and no other comes, the run never ends. MATLAB pauses
  (30 s) only in the first `maxWaitLoopNum` rounds without work: after them it looks for files
  again and again, on a full core, and prints lines at each look. A run started before its first
  files come does so too;
- when they were older, the run ends after the rounds without work, also while files still come:
  with the default patterns, one channel and a file every 5.5 minutes, after 3 of 13 files.

1.0.0rc2 did the same. The port ends a run when every file is done, `max_wait_loop_num` rounds
without work have passed and no new file has come to any data folder for `max_modify_time`
minutes: no look found one, or left one out as too recent (younger than `min_modify_time`, times
the files of a volume in parts). The minutes are those of the computer's clock, not of the files'
times, so files copied in with their old times count from when they come. Every round without work
waits 30 s. So:
- with the defaults, a run ends once no new file has come for 10 minutes, and files that come less
  than `max_modify_time` minutes apart are all processed;
- as in MATLAB, a data folder whose newest files (the N-th newest) are `max_modify_time` minutes old
  at the start counts as complete until a new file comes: such a run ends after
  `max_wait_loop_num` rounds without work (5 minutes);
- where a run of MATLAB's ends with all files processed, the port's processes the same files,
  unless more than `max_modify_time` minutes passed between two of them, and can end up to about
  `max_modify_time` minutes later;
- an acquisition with more than `max_modify_time` minutes between two files can end between them
  (when everything is processed by then), and later files are not processed; MATLAB's may go on,
  for the reason above. Give such an acquisition a larger `max_modify_time`;
- a data folder without any file yet, also one of several, is waited for until the run is
  stopped, as in MATLAB;
- a run whose raw files are moved away ends, too. In a folder whose only files are removed before
  they were taken, the run waits for the next one, as in any folder without files;
- for data that are complete, `streaming=False` ends as soon as they are processed.

Measured on one small file, just written, with the default settings: the port before the change
was stopped after 25 minutes with 21 million printed lines. On a virtual clock, 320 random
acquisitions with less than 10 minutes between the files that come to a folder during the run (1
to 3 patterns, 1 or 2 folders, volumes in parts, late copies, slow rounds, queued jobs, the jobs of
172 of them simulated): before the change 114 ended, 6 of them with files left; after it all end
with every file processed.

Tests, in `tests/pipeline/test_automatic.py`:
- `test_streaming_ends_when_no_new_file_comes`;
- `test_streaming_ends_as_matlabs_when_the_files_are_old`;
- `test_streaming_goes_on_when_files_come_after_old_ones`;
- `test_streaming_goes_on_while_files_come`;
- `test_streaming_goes_on_after_a_gap_while_files_are_processed`;
- `test_streaming_ends_in_a_gap_longer_than_max_modify_time`;
- `test_streaming_ends_when_the_raw_files_are_moved_away`;
- `test_streaming_waits_for_the_first_files`.

## Files that another machine still writes (PL2)

A streaming run must leave alone a file that the microscope's computer is still writing. MATLAB
leaves the files that changed in the last `minModifyTime` minutes for a later look, but takes such
a file in these cases:
- **the N-th newest file is old enough** (N channel patterns): then it takes every file. With the
  default 3 patterns, one channel and a file every 40 s, that is each look, the file of this second
  included;
- **the listing shows an old time:** on network storage it can be that of up to about a minute ago;
- **SIM deskew:** it leaves out the newest file only, whatever the age of the others;
- **stitching with `streaming`:** a tile is taken as soon as it exists.

What a TIFF file cut short gives depends on its layout. With 60 slices cut to a third of the
bytes: written slice by slice, each with its directory after it, it reads as 19 slices without an
error; with the first directory before the slices and the others after them, as one slice; a
compressed stack of the port's own writer stops the run with an error. In the first two cases the
result was wrong without a word.

In the port:
- no file younger than `min_modify_time` is taken (SIM: `unit_wait_time`, both stages; raw tiles
  of `stitch.dataset`: 1 minute, as MATLAB's function has no parameter for it). MATLAB's rule for
  the N-th newest file is kept beside it, so a volume in several parts still waits longer;
- the age is the file server's: each file about to be taken is opened, and the choice is made
  again with its time and size. This happens once in a run for each file, not at each look
  (again only if it was found too recent);
- the run does not end while a file is only too young, whatever `max_modify_time`,
  `max_wait_loop_num` or the stitching's limit of rounds without new tiles;
- a time that can't be right doesn't count: a file dated ahead of this machine's clock, or one that
  came or changed after the look before and is dated earlier than that look (the file server's clock
  is behind, or a copy gave it its old time), counts from the first look that saw this time, this
  size and the storage's own time of the last change (`ctime`; NTFS's change time on Windows), which
  a write moves also where it leaves the size and the time is set back. That time also moves without
  a write (a change of mode or owner, a hard link, a rename, a backup that puts access times back or
  clears Windows' archive bit): each makes such a file wait `min_modify_time` once more. A tool that
  does it more often than every `min_modify_time` minutes keeps the file from being taken and the run
  from ending: stop the tool, or start the run again (the files there at the start aren't affected);
- a file held back for 10 times `min_modify_time` (at least 10 minutes) that still keeps changing is
  named once, with what changes: its size, its time or its change time
  (`petakit5d:jobs:fileHeldBack`; those of one look in one warning). A file that grows (a zarr folder:
  that gets more entries) is still being written, as a large stack is for longer than that: the
  minutes count from the last look that saw it larger than ever. One that never stops growing, as
  something appends to it, is named once it has been held back for 10 times as long (100 times
  `min_modify_time`, at least 100 minutes). A file that has its full size from the start
  can't be seen to grow. When files are taken stays the same;
- a file just begun, whose header can't be read yet, is left for later; it ended the run before;
- a zarr folder's time is that of the last change of its own entries (the chunk files directly
  in it, or their first folders), also in MATLAB: it says nothing about deeper folders, and
  neither does the time of `.zarray`, which is written first;
- processed tiles (`processed_dir_str`) are published by a rename: they are taken when they
  exist;
- on Windows the times stay those of the listing.

`min_modify_time` 0 takes every file at once; an infinite one is refused (MATLAB's run never ends).
Without `streaming` every file is taken as it is, as in MATLAB.

What the port can't see, so that a file still being written is taken:
- **a writer that pauses** for longer than `min_modify_time` (a slow scan that writes each slice when
  it comes, a copy that stalls). Give a `min_modify_time` longer than the longest pause;
  `stitch.dataset`'s minute is fixed: for a slower writer stitch when the tiles are complete;
- **a writer that shows in none of the file's times nor in its size:** the file has its whole size
  and an old time from the start, is filled in after, and is on a file system without change times
  (FAT, some network shares). It waits `min_modify_time`, not longer;
- **a file that is there at the start of the run and is dated old while it is still written:** the
  file server's clock is behind this machine's (a microscope's own computer that shares its disk,
  for example), or a copy gave the file its old time first. Such a run is started before the first
  file comes, or when the acquisition or the copy is done. (`cp -p`, `rsync` and Python's
  `shutil.copy2` set the time last: their system calls on Linux were looked at. Other programs,
  those of Windows too, were not.)

Tests: in `tests/pipeline/test_filenames.py`
`test_no_file_younger_than_the_limit_is_taken`,
`test_a_file_dated_ahead_of_the_clock_is_not_waited_for_until_then`,
`test_a_file_just_begun_does_not_end_a_streaming_run`,
`test_a_file_still_written_waits_though_stat_shows_it_old`,
`test_a_part_still_written_leaves_its_volume_though_stat_shows_it_old`,
`test_a_zarr_folder_just_changed_waits_though_stat_shows_it_old`,
`test_files_that_become_the_choice_are_opened_too` and `test_old_files_are_opened_once_in_a_run`;
in `tests/pipeline/test_automatic.py`
`test_streaming_takes_every_file_and_none_too_young`,
`test_streaming_waits_for_a_file_still_written_though_stat_shows_it_old`,
`test_streaming_counts_a_new_file_with_an_old_time_from_when_it_came` and
`test_streaming_opens_each_file_once`; in `tests/jobs/test_files.py`
`test_a_write_that_leaves_an_old_time_and_the_size_is_seen`; in `tests/sim/test_sim_recon.py`
`test_streaming_counts_a_new_file_with_an_old_time_from_when_it_came`,
`test_streaming_takes_no_file_too_young_and_ends_with_every_file`,
`test_streaming_leaves_a_file_still_written_though_stat_shows_it_old` and
`test_streaming_opens_old_files_once`; in `tests/stitch/test_dataset.py`
`test_streaming_waits_until_raw_tiles_are_a_minute_old`,
`test_streaming_a_raw_tile_that_stat_shows_old_waits` and
`test_streaming_takes_processed_tiles_at_once`.

## A deskewed tile that is gone before its stitching (PL3; bug fix)

Without jobs (`parse_cluster=False`) the pipeline stitches a file's volume once its deskewed tile
is there.

**What MATLAB does.** A tile that was removed after its deskew is waited for without an end: the
file counts as deskewed, so nothing makes the tile again. The same holds for a file whose deskew
used up its tries.

**What the port does.** Such a file's stitching is given up, with one warning that names the file
and the tile, and the run ends. A tile that was made has to be away for 120 s first, since shared
storage can show a file late or fail to look at one for a moment. In a dataset with several tiles,
a file whose own tile is there still runs the dataset's stitching, without a result; once every
file's deskew is done, that uses up the stitching's one try, and the run ends without the 120 s and
this warning. In every case the end of the run names the results not made ("The processing ends:
`<n>` results not made: `<names>`"), as with jobs.

Test: `test_local_run_ends_when_a_deskewed_tile_is_removed` in `tests/pipeline/test_automatic.py`,
also with tiles that are there again after 60 s.

**A deskew without a result and without an error** (without jobs). In MATLAB the first stitching of
a call sets `maxTrialNum` to 1 for the deskews too. A deskew that failed once is then given up, and
with it its stitching, also if a later round makes the tile after all. While streaming the rounds go
on until no file comes any more, and run such a deskew again in them, about once a minute, whatever
`maxTrialNum` says. The port did the same up to 1.0.0rc4. Now:

- every deskew has `max_trial_num` tries, and the run doesn't end before they are used up; the
  stitching of a data path still has one, once all its files are deskewed or given up;
- a tile that is there only after its stitching was given up (another process made it) is stitched
  while the run goes on: its data path's stitching gets its try again;
- the end of the run names what wasn't made, as before.

An error in the deskew ends the run at once, as in MATLAB.

Tests: `test_streaming_tries_a_deskew_without_result_max_trial_num_times`,
`test_a_tile_made_by_a_later_try_is_stitched`, `test_a_streaming_run_ends_after_all_tries`.

**A raw file that is not there** (with and without jobs). MATLAB counts it as done at the
first look that misses it, and says nothing. The port does so at once only if its results are there
(the stitched one, or the deskewed one where nothing is stitched). Otherwise the file is given up
once it has been away for 120 s and no job of it is left, with one warning per data folder that
names such files.

Test: `test_a_raw_file_that_is_not_there`.

## The values the stitching gets from the pipeline (PL4; bug fix)

**What MATLAB does.** With `stitch` the pipeline deskews with the call's `xyPixelSize`, `dz` and
`skewAngle`, but calls its stitching without them (`XR_microscopeAutomaticProcessing.m`, the
function string of `XR_matlab_stitching_wrapper`). The stitching then uses its own defaults, 0.108 um,
0.5 um and 32.45 degrees. It places the tiles at their stage positions divided by the pixel size, so
at another pixel size every tile is in the wrong place, without a message. With pixels of 0.0855 um a
step of 200 um puts the next tile 1852 voxels away instead of 2339. The pipeline doesn't register
the tiles by default, and 487 voxels are more than the registration may move them. `outputAxisOrder`
isn't passed either: tiles saved in another axis order than `yxz` are placed along the wrong axes.

**What the port does.** The stitching gets all four, in every way it is run (in the process, as a job,
with `streaming`, with `online_stitch`): `dz` as the deskew has it (the encoder's with
`dz_from_encoder`), and the resample factor in the tiles' axis order. 1.0.0rc3 and earlier did as
MATLAB does.

**What changes.**
- Nothing at 0.108 um and 32.45 degrees with the default axis order, but the `dz` recorded in the
  stitching's `parameters.json` and `parameters.mat`.
- At another pixel size: the size of the stitched volume and the place of every tile.
- `skew_angle`: only the place of tiles whose setting file says that they were scanned in the other
  direction (`parse_setting_file`). `dz`: no voxel, as the tiles are deskewed and rotated.

How to find out whether an old result has this fault: [guide/stitching.md](../guide/stitching.md),
"Stitching in the microscope pipeline". A run that finds volumes placed with another voxel size
(`xp`, `yp`, `zp` of the first stitch information file) warns (`petakit5d:stitch:otherVoxelSize`): it
keeps them, and with 'primaryFirst' its new volumes take their places of the tiles.

Not passed on, because it would be wrong: `objective_scan` (the deskewed and rotated tiles are in stage
coordinates; the stitching's option of that name is for tiles that are not) and `input_bbox` (the
deskew has cut the tiles already).

Tests, in `tests/pipeline/test_automatic.py`:
`test_the_stitching_gets_the_pixel_size_the_z_step_and_the_angle` (0.0855, 0.108 and 0.216 um, against
a call of `stitch_dataset`), `test_every_stitching_gets_the_deskews_values` and
`test_the_stitching_gets_the_axis_order_of_the_deskewed_tiles`.

## The format of the raw files (PL5)

**What MATLAB does.** `zarrFile` is false unless it is given. On a folder of zarr files the decon prints
two warnings, then "All output files (0 / 0) are finished!", and returns, as does the pipeline; the
deskew ends with "Index exceeds the number of array elements", the stitching with "The tiles do not
exist!". The same happens with tiffs and `zarrFile` true, and with channel patterns that match no file.

**What the port does.** `zarr_file` is None by default (`[]` in the MATLAB-name layer):
- Only zarr files match the channel patterns: they are taken, with one line. Otherwise tiff, as in
  MATLAB; one line if zarr files match too.
- `stitch_dataset` with `processed_dir_str` goes by the processed tiles, or by the raw ones while none
  is there.
- An explicit true or false always wins. If only the other format is there, the error says so.
- No folder has a file to work on: an error (`petakit5d:pipeline:noInputFiles`), before any folder is
  made or, with `overwrite`, removed. One folder among several: a warning, and the others are done.
  The pipeline and the decon end as MATLAB's, with its warnings, where results of an earlier run are
  there (a finished run again, its raw files moved away) and `overwrite` doesn't ask for them anew.
- With `streaming` the files may come later: no error, and the format is that of the first files seen.
  Tiffs that come after zarr files are taken from then on.

The results' format is `save_zarr`'s, whatever the input's.

Tests: `test_the_format_of_the_raw_files_is_found`, `test_both_formats_are_there`,
`test_no_file_to_work_on` and `test_streaming_takes_the_format_that_comes` in
`tests/pipeline/test_automatic.py`, `test_zarr_files_are_found_without_zarr_file` in
`tests/decon/test_dataset.py`, `test_the_format_of_the_tiles_is_found` in `tests/stitch/test_dataset.py`.

## A setting file that contradicts the call (PL6)

A wrong `dz` or a missed flip gives a wrong volume without a message. The microscope's setting file
beside a stage scan holds the stage interval. The port reads the one of each folder's first file and
warns when the interval is more than 1 % off `dz`, or when its sign isn't `flip_zstack`'s (a negative
interval is a flipped stack, the rule of `parse_setting_file`). It changes nothing. It isn't done for
`objective_scan` and `z_stage_scan`, and `stitch_dataset` doesn't do it: `dz` moves no tile that is
deskewed and rotated.

Test: `test_a_setting_file_that_contradicts_the_call`.

## The job options of the pipeline's stitching (PL7)

`master_compute` and `job_log_dir` reach the jobs of the pipeline's stitching, as they reach its deskew
jobs. Test: `test_the_stitching_gets_the_job_options`.

## A tile without its setting file (PL8; bug fix)

**What MATLAB does.** With `parseSettingFile` the sign of the stage interval in a tile's setting file
says in which direction it was scanned: the deskew flips its slices, and the stitching moves its
place. A tile without a setting file counts as not flipped in both, whatever `flipZstack` and the
other tiles say; a later version of its pipeline (and the port before this change) takes
`flipZstack` in the deskew only. While streaming, `flipZstack` becomes the last deskewed file's
direction. So a tile of a dataset scanned backwards had its slices in the wrong order, or lay about
69 pixels off, with only a warning that its setting values are NaN.

**What the port does.** Such a tile goes as the other tiles of its time point and channel (the same
folder, prefix, iteration, camera, channel and stack in the names) that have a setting file, where
all of them agree. Where they differ, or none has one, it goes as the call's `flip_zstack`. If that is
off and none has one, it is still flipped where all other files of its channel in the folder (for the
stitching: in the image list) that have a setting file are: a series scanned backwards. One
warning ("No setting file found for ...") names the tiles and what they were taken for. The deskew, the
stitching and the decon use the same rule. `stitch_dataset` has the Python-only parameter
`flip_zstack` for it, which the pipeline sets; it does nothing without `parse_setting_file`. With all
setting files there no voxel changes.

While streaming, a tile can come before the others of its volume and before its own setting file. It
is taken when its time has come, as before; if the setting files that come later give it the other
direction, one warning names it (`petakit5d:pipeline:lateSettingFile`): process it again then. What
a setting file said holds for the run, also when the file is moved away or can't be read any more
(however long, without a wait), and for the stitching that the pipeline does in its own process. One
that can be read and says something else counts. Of a file that several tiles share, only those that
came after it broke wait for it. A tile whose setting
file is there but still being written (it can't be parsed, and was changed less than two minutes ago)
waits, as one that is itself still being written (PL2): no direction is guessed and nothing is made
of it, the run doesn't end, and the next look reads the file again. A tile without a setting file of
the same time point and channel waits with it, since it goes as that one; the other tiles don't wait.
The stitching waits with the whole volume. In the pipeline's own process (without a cluster) it
leaves the volume, and in `'primaryFirst'` and `'primary'` mode those that need it, for the next
round, which is no try: the pipeline goes on with its other files, and stitches the volume once the
file can be read. A setting file that keeps changing and still can't be
read after 20 minutes is named once, as such an image is (`petakit5d:jobs:fileHeldBack`), also one
that grows, and the run goes on waiting. Up to 1.0.0rc4 a file that can't be parsed ended the run with `MATLAB:badsubscript`,
as it does MATLAB's. One that is older still gives that error (while streaming, with the file's
name), and so does any without streaming, at once, also where the file of a tile that had none
comes between the deskew and the stitching. MATLAB's rule for new files
(the last file's direction) is gone; for a series scanned backwards the rule above gives the same.

Not covered: a tile that is in the folder but not in the image list counts for the deskew and not
for the stitching.

Tests: `test_a_tile_without_a_setting_file_goes_as_the_others_of_its_volume`,
`test_a_known_stage_interval_holds_when_its_setting_file_cant_be_read`,
`test_a_shared_setting_file_that_breaks_holds_back_the_unknown_images_only` and
`test_a_time_point_without_setting_files_goes_as_a_series_scanned_backwards` in
`tests/pipeline/test_filenames.py`;
`test_a_volume_without_setting_files_goes_as_a_series_scanned_backwards`,
`test_a_tile_waits_while_its_setting_file_is_written`,
`test_a_tile_without_a_setting_file_waits_for_its_neighbours`,
`test_a_setting_file_that_keeps_changing_is_named_once`,
`test_a_setting_file_no_image_waits_for_is_not_named`,
`test_a_tile_without_its_setting_file_has_its_place`,
`test_tiles_without_any_setting_file_go_by_flip_zstack`,
`test_the_stitching_gets_flip_zstack_with_the_setting_files_only`,
`test_a_setting_file_that_goes_after_its_tile_is_deskewed_changes_nothing`,
`test_a_setting_file_that_breaks_after_its_tile_is_deskewed_changes_nothing`,
`test_a_setting_file_that_breaks_between_the_deskew_and_the_stitching`,
`test_the_pipelines_own_stitching_leaves_a_volume_that_waits`,
`test_the_pipeline_goes_on_while_its_stitching_waits_for_a_setting_file`,
`test_a_volume_that_cant_be_made_beside_one_that_waits_is_given_up`,
`test_a_volume_left_waiting_is_named_when_its_files_go` and
`test_a_streaming_run_names_a_tile_whose_direction_became_known_too_late` in
`tests/pipeline/test_automatic.py`; `test_setting_files_flip_tiles` in `tests/stitch/test_dataset.py`.

## Stitching volumes that aren't saved (PL9)

With `save_3d_stack=False` the deskew leaves empty result files, and the pipeline's stitching stopped
at the first one with "not a TIFF file" (MATLAB: in its reader). The port refuses `stitch=True` with
it before a result folder is made or removed (`petakit5d:pipeline:noVolumesToStitch`), with
`stitch_mip` too, which stopped in the same way (the stitching reads the size of the volumes). A run
is not refused when an earlier one saved the deskewed volume of every file that is there at its start,
and `overwrite` keeps them: they are stitched, as before. (A file that comes later while streaming
still gets an empty one, at which the stitching stops.)

Tests: `test_volumes_that_are_not_saved_are_not_stitched`,
`test_volumes_that_an_earlier_run_saved_are_stitched`.

## An image list that comes after the tiles (PL10; bug fix)

**What MATLAB does.** With `streaming` the image lists aren't looked for at the start. The first tile's
stitching reads its list, and if that isn't there yet the run ends with an error.

**What the port does.** The stitching of a data path waits for its list, as the run waits for tiles; the
deskew goes on. A list that comes during the run is read once it has stayed the same for
`min_modify_time` minutes, so that no half-written one is read; one that is there at the start is
taken as it is. A list that something keeps changing is read as it is once it has been there for 10
times that long (at least 10 minutes), so that the run ends; later lines are read as below.

Waiting for a list doesn't keep the run going: without it the run ends when one without stitching
would (PL1). It then names the list (`petakit5d:pipeline:imageListMissing`), counts the volumes as
not made, and `pk5d` ends with exit status 1. What was processed is kept for the next call.

Unchanged: a run without `streaming` (a missing list switches the stitching off, with a warning), lists that
the pipeline makes itself (`generate_image_list`), and fewer lists than data paths (an error).

Not covered: a list that gets more lines after it was read (tiles are added while the acquisition runs) is
read again by each later stitching of the data path, as before, without a wait.

Tests, in `tests/pipeline/test_automatic.py`: `test_streaming_waits_for_the_image_list`,
`test_streaming_ends_without_the_image_list`, `test_streaming_reads_a_list_that_keeps_changing`,
`test_streaming_in_cluster_mode_waits_for_the_image_list`,
`test_a_list_missing_without_streaming_is_as_before`.

## A killed call's temporary tiff (PL11; bug fix)

Tiff results are written as `<name>_<uuid>.tif` and then renamed to `<name>.tif`. A call that is killed
between the two leaves the temporary file beside the results.

**What MATLAB does.** The next step on that folder lists it as one more file and processes it: a
second copy of a volume, or one cut short.

**What the port does.** The listings of the pipeline's functions (`parse_dataset_filenames`) and of the
tools (`parse_image_filenames`) leave such a file out, with one warning that names it
(`petakit5d:pipeline:temporaryFilesLeftOut`; once in a streaming run). It is not deleted. The rule is
strict, so that no real file is left out. All of these must hold:
- the name ends with `_`, a version-4 UUID in lower case (36 characters with its dashes) and `.tif`;
- `<name>.tif` is in the same folder;
- that file was not written before the other one, as after a call that made the result again.

So a killed call's file is still listed, as in MATLAB, until its result is made; so is one on Windows,
where the UUID is cut to 4 characters that any name can end with, and a temporary zarr array. A user's
own `<name>_<uuid>.tif` is left out only beside a `<name>.tif` that is as new or newer; rename it then.

The image list made from the tiles' names (`generate_image_list_from_tile_positions`) leaves it out
too: the stitching would wait for a processed tile that no step makes any more.

Not covered: functions with a listing of their own (the other `stitch` lists, `crop_dataset`,
`fft_spectrum`, FSC, PSF analysis, partial volumes, N5, tiff-to-zarr from one folder, SIM) and the
Imaris conversion, whose writer lists the files itself.

Tests: `tests/pipeline/test_filenames.py` (`test_a_killed_calls_temporary_tiff_is_left_out`,
`test_no_other_file_is_left_out`, `test_a_streaming_run_names_a_temporary_tiff_once`).
