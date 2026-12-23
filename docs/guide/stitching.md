# Stitching: the MIPs of the result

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

- **`mip_axis`** (Python-only; `mipAxis` in the MATLAB-name layer and on the command line): the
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

# Stitching: memory for the distance maps

With `blend_method='feather'` each blending task reads the parts of the tiles' distance maps where
its batches' tiles overlap. The part that a task would read more than once is read once and kept in
memory while the task runs; the results are the same. It takes at most as much memory again as the
task asks for (20 bytes per voxel of a batch and per byte of the data type: 5 GB for `uint16`
batches of 512 x 512 x 512), and at most a quarter of what the task leaves of the process's memory.
What does not fit is read from the files batch by batch.

# Stitching: a dataset that was moved

The stitch information file `stitchInfo/<name>.mat` has the full paths of the distance maps in
`imdist/`, as MATLAB writes them. To reuse a registration after its folder was moved or renamed, make a
link to the folder at its old path, or stitch the primary channel again at the new place (delete
its stitched result first; its registration in `xcorr/` is used again). Otherwise a feather stitch
ends with `petakit5d:stitch:distanceMapsMissing` (parity row ST6).
