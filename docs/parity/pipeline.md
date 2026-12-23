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
- a run whose raw files are moved away ends, too, and a file dated in the future is waited for until
  that time;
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

## A deskewed tile that is gone before its stitching (PL3; bug fix, proposed)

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
