# Stitching: MIPs, the check of the tile matches, processed tiles, memory, the pipeline

## The MIPs of the result

The stitching (`stitch.stitch_dataset`, MATLAB's `XR_matlab_stitching_wrapper`, and
`stitch.stitch_volume`, MATLAB's `XR_stitching_frame_zarr_dev_v1`) saves maximum intensity
projections of each stitched volume in `<result folder>/MIPs/` with `save_mip` (MATLAB's
`saveMIP`, on by default), named after the result:

| volume | MIPs | made from |
|---|---|---|
| up to half of the memory | `<name>_MIP_z.tif` | the z MIPs the blending tasks save per batch (merged at the end) |
| more than half of the memory | `<name>_MIP_y.tif`, `_MIP_x.tif`, `_MIP_z.tif` and the MIP slabs `<name>_{y,x,z}.zarr` | `tools.mip.mip_zarr` (MATLAB's `XR_MIP_zarr`) of the result, next to the result (`<folder of result_path>/MIPs/`) |

These are MATLAB's files and values. MATLAB's stitching has no option for y and x MIPs of a
volume that fits half of the memory; the port adds one:

- **`mip_axis`** (Python-only; `--mip-axis` with `pk5d`, `mipAxis` in the MATLAB-name layer): the
  axes of the MIPs, flags in `(z, y, x)` as `mip_zarr`'s `axis` (in the MATLAB-name layer
  MATLAB's `[y x z]`, as `XR_MIP_zarr`'s `axis`). The default `(1, 0, 0)` is MATLAB's z MIP, and
  the stitch then runs exactly as MATLAB's, also for volumes over half of the memory.
  - With y or x, `mip_zarr` makes them: the files it would give on the stitched result
    (`<name>_MIP_y.tif`, `_MIP_x.tif` and the slabs `<name>_{y,x,z}.zarr`), with the same values.
  - They go next to the z MIP, in `<result folder>/MIPs/` (MATLAB's folder of the z MIP: the
    tiles' folder and the name of the result's folder), also when `result_path` is elsewhere,
    and are named after the result as the z MIP is (also for a `result_path` without `.zarr`).
  - Without z, no `<name>_MIP_z.tif` is saved (`(0, 1, 1)`: y and x only).
  - Volumes over half of the memory get y, x and z whatever `mip_axis` says (with y or x asked
    for, in `<result folder>/MIPs/` too).
  - A stitch that makes a new result replaces the MIP tiffs it asks for and the slabs of an
    earlier result of the same name, as it replaces the z MIP.
  - It changes nothing without `save_mip`.
  - The online stitch, when it removes a result of fewer tiles, also removes that result's y and
    x MIPs and slabs if `mip_axis` asks for y or x (without, it leaves them, as MATLAB does).
  - Two stitches of the same result at the same time are not supported (with or without
    `mip_axis`).

**Without reading the result again.** With y or x asked for, the blending tasks also save the y,
x and z MIPs of their batches in their flags, and `mip_zarr` merges its slabs from them in the
stitching process instead of reading the result, when the merge fits half of that process's
memory (`tools.mip.merge_memory` of the result, checked before blending; in cluster mode the
memory of the stitching job as it is sized). Otherwise the tasks save no such MIPs and `mip_zarr`
reads the result, as `XR_MIP_zarr` does: in cluster mode it then submits a round of MIP jobs that
read the whole result, and with the merge it submits none. The same reading happens when the
blending tasks' MIPs can't be merged (a stitch resumed with the flags of an earlier run that saved
none). The blending tasks' MIPs run on the task's threads, as its other kernels.

## The warning about contradicting tile matches

The registration measures a shift for each pair of overlapping tiles and fits the tiles' positions
to them. One wrong match can move a whole row or column of tiles, and with
`xcorr_mode='primaryFirst'` in every time point. So the port checks whether the measured shifts fit
together, and warns where one doesn't (MATLAB says nothing; parity row ST5,
[parity/stitch.md](../parity/stitch.md)):

```text
<volume>: 1 of 38 measured tile matches contradicts the others by more than 40 px: a wrong match,
which misplaces tiles, or a sample that moved between the tiles, which looks the same here. Check
the stitched volume at these tiles (index x, y, z; shifts in voxels):
  (2, 3, 0) and (3, 3, 0): correlation 0.41, off by 92 px, shift x, y, z (88, -29, 1), by the
  others (4, 8, 1); it moves tiles by up to 35 px
```

- **`pair_check`** (Python-only; `--pair-check` with `pk5d`, `pairCheck` in the MATLAB-name layer;
  `stitch_dataset`, `stitch_volume`): `'warn'` (the default) or `'none'` (no check). **The results
  are the same with both:** no pair is left out, no tile is moved. If the check or its list fails
  (a full disk, a read-only folder), the stitching goes on and a line in the log says why.
- There is one warning for each volume that is registered (with `'primaryFirst'` the primary only),
  with the worst five pairs. In cluster mode it is in the log of the volume's job, and the run
  repeats it at its end (`automatic_processing` in cluster mode runs the stitching in a job: look
  in that job's log). Its identifier is `petakit5d:stitch:contradictingPairs`.
- **The limit** along each axis is 40 xy pixels or, if that is more, 8 steps of the registration:
  the voxel size times `xcorr_downsample`. Planes of 1 µm with xy pixels of 0.108 µm give 74 px
  along z, a downsampling of 8 gives 64 px. Smaller errors are not reported. On made-up grids whose
  good matches err by up to a step (sd), a match wrong by 60 to 200 px in xy was named in every
  grid at a limit of 40 px in xy, in 95 to 98 % at 64 px (all those above 100 px), and in half at
  128 px (a downsampling of 16). Matches that err by 2 planes of 1 µm (sd) still give warnings.
- Pairs whose overlap has too little data to measure a shift are not part of the check; the log
  gives their number.
- All of the pairs are in `<result folder>/xcorr/<volume>/contradicting_pairs.json`: tile numbers
  (from 0, in the image list's order), indices and file names, correlation, measured and predicted
  shift (x, y, z voxels), misfit (xy pixels, and in units of the limit), movement (xy pixels), and
  the `rivals`, neighboring pairs that could be the wrong one instead (`clear`: they all correlate
  better by 0.1 or more). Without contradictions there is no such file.

**What to do.** Look at the stitched volume at the seams of the tiles named. A sample that moved
between two tiles gives the same warning as a false match; then the match is right and there may be
nothing to correct. The numbers alone can't tell the two apart.

## The warning about other tiles than the primary's

With `xcorr_mode='primaryFirst'` or `'primary'` the other channels, and with `'primaryFirst'` the
later time points, take the tiles' shifts and places from the primary volume, by the tiles' order,
also without `xcorr_shift`. If the primary lacks one tile and such a volume another, the numbers of
tiles are equal, and tiles can get another tile's shift or place. The stitching warns
(`petakit5d:stitch:otherTiles`; parity row ST10) and names the first tile that differs; the result is
as without the warning, and 1.0.0rc4 and older gave none. Give both volumes the same tiles, or
register each volume by itself (`xcorr_mode='all'`), and stitch into another result folder: existing
results are kept.

## Processed tiles without copies

A flat-field correction, a dark subtraction, a crop or an edge erosion of the tiles
(`process_fun_path`, `input_bbox`, `tile_out_bbox`, `edge_artifacts`) is applied before the tiles are
used. MATLAB writes a processed copy of every tile to `zarr_processed/` in the tiles' folder first.
For **zarr tiles** the port reads the raw tiles instead and processes each part in memory as it is
needed. The stitched volume, MIPs, shifts and distance maps are the same (parity row ST9,
[parity/stitch.md](../parity/stitch.md)); the copies, about as large as the tiles, are not written.
A line in the log says which way was taken.

- **To get the folder back** give **`save_processed_tiles=True`** (Python-only;
  `--save-processed-tiles true` with `pk5d`, `'saveProcessedTiles', true` in the MATLAB-name layer;
  `stitch_dataset`, `stitch_volume`).
- **By default (`None`)** copies are still written where they are needed or faster, and the log says why:
  - a resampling or a Python function, which need the whole tile;
  - `large_file`, `blend_method='separate'`, and `stitch_mip`, which read the tiles by path;
  - tiles compressed with gzip in chunks of several planes, which are faster with copies (below).
- If every tile already has its copy in the folder, those are used, as before. Copies of some of the
  tiles only are left alone and not used.
- **`False`** never uses copies: where the processing or the tiles' use needs them it is an error
  (`petakit5d:stitch:copiesNeeded`).
- **Tiff tiles** are converted to zarr first, as before (with `False` that is an error too).

**Leave the raw tiles and the function's images in place until the stitching ends.** If one is
removed or changed meanwhile, the stitching ends with an error that names it
(`petakit5d:stitch:tileChanged`, or in a task that was reading it the reader's error), and no volume
is published. Run it again once the file is back. Voxels rewritten inside the files of a tile that stays in
place are not noticed: don't write into tiles that are being stitched.

**An edge erosion** (`edge_artifacts`, or `erodeVolumeBy2DProjection` in a tile function) sets the edges
of a tile's projection along y to 0, so it needs a mask of the whole tile. The first task that
reads a part of the tile makes it, from as few chunks as show it, and saves it (a small file, a bit per column) in
`<result folder>/tmp/edge_masks_<volume>/`. The folder is removed when the volume is done. A stitching that
was stopped leaves it: the next one takes the masks of the tiles and settings that are as they were and
removes the folder; if you don't stitch the volume again, delete it. Delete it also before you stitch
again if voxels were rewritten inside a tile's files since: that is not noticed (above).

**Memory.** The part of a tile that several batches of a blending task need is kept until the last
of them. A task's memory request includes these parts, as far as they fit the CPUs that it has
anyway. What does not fit is read again for each batch: slower, with the same result.

**On a cluster** a blending task that also processes the tiles blends 10 batches of 512 x 512 x 512
instead of 20, so that the processing is spread over more jobs.

**Without jobs, tiles with chunks of 500 x 500 x 500 can take a little longer.** In a test on 8 CPUs with
12 made-up tiles of 601 x 1800 x 512 and a dark subtraction the stitching took 1.00, 1.06 and 1.11 times
as long as with the copies, on three machines; with chunks of 256 x 256 x 256 it took 0.99 to 1.03 times.
`save_processed_tiles=True` avoids it. A measured time point of 72 smaller tiles took 0.65 times.
An edge erosion alone was faster there too: 0.66 and 0.79 times with 18 made-up tiles of 275 x 2048 x 1542, on two
machines.

**Tiles compressed with gzip get copies by default if their chunks have several planes.** gzip decodes a
chunk with one thread, and the blending reads one tile after another. In a test without jobs (8 CPUs, 18
made-up tiles of 256 x 512 x 512, flat field, registration, `'feather'`) the stitching took 1.36 to 1.48
times as long without the copies with chunks of 256 x 256 x 256, and 2.4 to 2.5 times with one chunk a tile.
With one chunk a plane it took 1.02 to 1.05 times, so those tiles are read without copies, as blosc's are
(zstd and one chunk a tile: not slower). `save_processed_tiles=False` leaves the copies out for gzip too.

## Memory for the distance maps

With `blend_method='feather'` each blending task reads the parts of the tiles' distance maps where
its batches' tiles overlap. The part that a task would read more than once is read once and kept in
memory while the task runs; the results are the same. It takes at most as much memory again as the
task asks for (20 bytes per voxel of a batch and per byte of the data type: 5 GB for `uint16`
batches of 512 x 512 x 512), and at most a quarter of what the task leaves of the process's memory.
What does not fit is read from the files batch by batch.

## A dataset that was moved

The stitch information file `stitchInfo/<name>.mat` has the full paths of the distance maps in
`imdist/`, as MATLAB writes them. To reuse a registration after its folder was moved or renamed, make a
link to the folder at its old path, or stitch the primary channel again at the new place (delete
its stitched result first; its registration in `xcorr/` is used again). Otherwise a feather stitch
ends with `petakit5d:stitch:distanceMapsMissing` (parity row ST6).

## Stitching in the microscope pipeline

`automatic_processing` with `stitch=True` deskews and rotates the tiles, then stitches them with
`stitch_dataset`, with the same pixel size, z step and angle.

**It is the quick look during acquisition:** by default it neither registers nor blends the tiles
(`xcorr_shift=False`, `blend_method="none"`, `edge_artifacts=2`), while `stitch_dataset` does both
(`xcorr_shift=True`, `blend_method="feather"`, `edge_artifacts=0`). For the final volume call
`stitch_dataset` on the deskewed tiles, with a `result_dir_name` of its own, with
`processed_dir_str="DSR"`, `dsr=True`, the pipeline's `xy_pixel_size`, `dz`, `skew_angle` and
`axis_order`, and `resample_type="isotropic"`: its default, `"xy_isotropic"`, takes the deskewed
tiles for ones with another voxel size in z, and places tiles at different z wrongly. (If the pipeline
got a `resample_factor`, give that instead.)

`save_processed_tiles` is passed on to the stitching (section "Processed tiles without copies"). The only
processing the pipeline asks of its stitching is the edge erosion (`edge_artifacts=2` by default).
Deskewed zarr tiles (`save_zarr=True`) are eroded as they are read, without copies in
`DSR/zarr_processed/`; `True` has them written, as MATLAB does. Up to 1.0.0rc4 they were always written.
With `edge_artifacts=0` nothing is processed, and the option changes nothing. Deskewed tiffs, the
pipeline's default, are converted to zarr first (`DSR/zarr/`), and `False` is an error for them.

**For data that is complete, give `streaming=False`.** The default, `streaming=True`, waits for files of
an acquisition that still runs: on a finished folder it takes about 5 minutes longer.

**Tiles scanned in both directions** need `parse_setting_file=True`: each tile's setting file says how it
was scanned. A tile without one is taken as the other tiles of its time point and channel, or as
`flip_zstack` if they differ or have none (flipped too, if all others of the channel are), with a
warning that names it (parity row PL8, [parity/pipeline.md](../parity/pipeline.md)). Up to 1.0.0rc3 the stitching took it as not flipped: if an
older log says "No setting file found", look at that tile in the volume.

**Check older results.** Up to 1.0.0rc3, and in MATLAB, the pipeline didn't tell its stitching the pixel
size, so it placed the tiles as if a pixel were 0.108 um (parity row PL4,
[parity/pipeline.md](../parity/pipeline.md)). A volume stitched by `stitch_dataset` itself with the right
`xy_pixel_size` doesn't have this fault. In the folder of a stitched volume (`matlab_stitch/` or
`matlab_stitch_<blend method>/`):

- `stitchInfo/<volume>.mat` holds the voxel size the volume was placed with as `xp`, `yp` and `zp` (the
  pixel size times the resample factor). **If they come from 0.108 and the camera's pixels are another
  size, the tiles are in the wrong places**, also those of the volumes without a file of their own: by
  default only the first volume has one, and the others take the tiles' places from it.
- `parameters.json` (`"xyPixelSize"`) and the empty file `px<x>_py<y>_pz<z>` say the same, but only of
  the last run: a run that went on with this version writes them again and keeps the older volumes.
  Such a run warns (`petakit5d:stitch:otherVoxelSize`; on a cluster in the stitching job's log), and
  with the default `xcorr_mode="primaryFirst"` the volumes that it adds are wrong too.
- `"skewAngle"` there matters only for datasets whose tiles were scanned in both directions
  (`parse_setting_file`), and `"dataOrder"` only with an `output_axis_order` of your own: it must name
  the same axes (MATLAB's `y,x,z` is the default).
- `"dz"` may be wrong too, but it changes no voxel of these volumes.

To repair such a dataset, make the same pipeline call again (`stitch=True`, the image lists and all other
options as before) with `streaming=False` and `overwrite=(False, False, True)`: it stitches again and
keeps the deskewed tiles. **It first removes the whole folder of the stitched volumes, with everything
in it:** a deconvolution, Imaris files or notes in there are gone. Rename the folder before, if you want
to compare or keep something. Without the image lists nothing is stitched, but the folder is removed all
the same. Without `overwrite` the finished volumes are kept as they are. What was made from the wrong
volumes (deconvolved, cropped, converted) has to be made again.

**A volume without some of its tiles.** Up to 1.0.0rc3, and in MATLAB, the pipeline left out the tiles
that weren't deskewed yet when the stitching started, if the deskewed tiles' format wasn't the raw files'
(`save_zarr=True` with raw tiffs): without jobs all but the first one, so that the volume is as small as
one tile; with jobs any of them, so that the volume can have its full size and an empty place. For a
volume with a stitch information file of its own, the number of rows of `overlap_matrix` in it is the
number of tiles that were stitched; look at the others for empty places. The same repair helps (parity
row ST8, [parity/stitch.md](../parity/stitch.md)).
