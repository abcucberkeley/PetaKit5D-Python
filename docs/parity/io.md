# Differences from MATLAB: io

The port reads and writes MATLAB's files (tiff and zarr through cpp-tiff and cpp-zarr); the file
format choices are rows F1, F2 and F8 of the [index](index.md) (decision record
[0004](../decisions/0004-io-bindings.md)). This page holds the io functions' rows beyond those.

## The arguments blocks of readtiff, writetiff, readzarr, writezarr and createzarr (A1; approved by the user 2026-11-25)

The five wrappers declare their inputs in `arguments` blocks (`range (1, :) {mustBeNumeric,
mustBeFinite}`, `groupWrite (1, 1) logical`, `filepath char`, ...: 11 declarations of 36
parameters). MATLAB converts a value to the declared class and size before the wrapper runs, then
validates it. The MATLAB-name layer (`petakit5d.matlab`, and the command line) does the same
since 2026-11-22 (`params/declarations.py`): a vector of any orientation (a column, 1x1xN) and
`[]` are made rows, numbers are made logical values (0 false, other numbers true), and MATLAB's
errors are raised with its identifiers and messages (a flag of two elements
`MATLAB:validation:IncompatibleSize`, NaN for a flag `MATLAB:validation:UnableToConvert`, a
matrix as a range, a box or a size `IncompatibleSize`, NaN or Inf in a range or a box
`MATLAB:validators:mustBeFinite`, `'LZW'` as the compression `MATLAB:validators:mustBeMember`).
The snake_case functions are unchanged. Of MATLAB's conversions, the user decided on 2026-11-22 to
leave out those that only hide mistakes; the port refuses those values with an error of its own:

| Row | Where | MATLAB | The port | Evidence |
|---|---|---|---|---|
| A1 | the MATLAB-name layer of `readtiff`, `writetiff`, `readzarr`, `writezarr` and `createzarr` | for a `char` declaration (the file paths, `dtype`, `order`, `compressor`, `dimSeparator`, `Compression`, `Mode`): numbers are taken as the characters of their codes (truncated, saturated at 0 and 65535, NaN 0), so `writetiff(img, 65)` writes a file named `A`, `'dimSeparator', 47` makes an array with the separator `'/'` and `[]` is `''`; a cell of char arrays is made a char matrix of its texts (`{'c.tif'}` is `'c.tif'`, `{}` is `''`); a function handle is taken as its name (`writetiff(img, @sin)` writes `sin`). For a `logical` declaration (the flags, writezarr's `sparseData` and `create`): characters are taken as true, all but `char(0)` (`'a'` and `'0'` are true). Where the converted value fails a later check, MATLAB raises that check's error (`IncompatibleSize`, `mustBeMember`) | refuses each of these values with `ConversionRefusedError` (`petakit5d:params:conversionRefused`), before the wrapper writes anything; every other value is taken, converted or refused as MATLAB's arguments block does, with MATLAB's identifiers and messages (`MatlabValidationError`) | `tests/params/test_declarations.py` (oracle job 4642229): per declaration, the values the port converts as MATLAB does (`decl.<key>`, 13 cases of 47 to 106 values, the same outcome for each in every form the registry takes) and the values it refuses (`decl.<key>.refused`, 8 cases of 21 to 39 values: MATLAB's outcomes recorded, none `UnableToConvert`, the port's refusal checked); `tests/io/test_io_arguments.py`: the wrappers themselves, 20 calls whose conversions or errors the port copies, and 8 it refuses (`args.refused.*`: the files MATLAB writes recorded, nothing written by the port) |

## Zarr v3 arrays in MATLAB's layout (A2, approved 2026-12-02)

MATLAB's arrays are `(y, x, z)` in Fortran order: shape `[ny, nx, nz]`. In Zarr v2 the port
tells them from its own `(z, y, x)` arrays by `"order": "F"`. MATLAB's `writezarr` and
`createzarr` write Zarr v2 only, with `shardSize` too (a v2 `.zarray` in order F with a
`sharding_indexed` codec; recorded by the oracle cases `zarr_writezarr_*`), so MATLAB's default
output is not Zarr v3. A Zarr v3 array in MATLAB's layout has a `transpose` codec that reverses the
axes (`[2, 1, 0]`; `[1, 0]` for an image). cpp-zarr writes one in order F with Zarr v3: its Python
`write_zarr(order='F', zarr_format=3)`, with `shards` or not; MATLAB's mex called with
`'zarr_format', 3` (`createZarrFile`, then `parallelWriteZarr`; cases `zarr_mex_format3_*`); and
MATLAB's `convertZarrToV3`, which turns its v2 arrays into v3 in place (cases `zarr_v3_*`).
zarr-python writes one when it is given a transpose codec. Where the transpose sits follows
cpp-zarr's reader rule: at the top of the codecs, or, in a sharded array, at the top of the
`sharding_indexed` codec's inner codecs.
The port reads these arrays as it reads MATLAB's v2 arrays: `get_image_size` and `get_zarr_info`
give `(z, y, x)` sizes (`axes` `'yxz'`, `order` `'F'`), and `read_zarr` (whole, by boxes, into
`out`) gives the `(z, y, x)` array with one transposing pass in the read's own buffer (one
volume in memory). Region writes into them are refused, as into MATLAB's v2 arrays.

The port's rule is cpp-zarr's, with one difference:

| A transpose codec | cpp-zarr 1.8.1 to 1.8.4 | the port |
|---|---|---|
| none, the identity (`[0, 1, 2]`, `"C"`) | C order | the port's `(z, y, x)` |
| the reversal (`[2, 1, 0]`, `"F"`), at the top or inside the shards | F order | MATLAB's `(y, x, z)` |
| another permutation (`[1, 0, 2]`, ...) | read as the array of its shape | refused: `ZarrLayoutError` (a `ValueError`, `petakit5d:io:unsupportedLayout`, also exported from `petakit5d.io`) |
| outside the shards of a sharded array, two of them, after the bytes codec, an order that is not a permutation of the axes; shards inside shards | refused | refused, also for sizes and info |

Only `read_zarr` takes `axes=` (`'zyx'` or `'yxz'`) to read a refused array whose axes the caller
knows. `get_image_size`, `get_zarr_info` and `get_image_dtype` take none, and every pipeline
(deskew, stitching, crop, resample, the Imaris conversion) takes the sizes first, so such an array
must be resaved as a `(z, y, x)` array before a pipeline reads it.

As with Zarr v2's `"order": "F"`, the rule takes every array whose transpose reverses the axes
for MATLAB's `(y, x, z)`, whoever wrote it: a `(z, y, x)` array that another writer stored with a
reversing transpose (tensorstore's order `"F"`, a zarr-python `TransposeCodec`) is read with its
axes reversed, without an error; `read_zarr(..., axes='zyx')` reads it as it is. cpp-zarr's and
zarr-python's own Zarr v3 defaults add no transpose. An array of one axis is the same in either
order and read as it is (also cpp-zarr's v2 default, order F).

| Row | Where | MATLAB | The port | Evidence |
|---|---|---|---|---|
| A2 | `get_image_size`, `get_zarr_info`, `read_zarr`, `read_zarr_matlab_layout` and region writes on a Zarr v3 array with a transpose codec other than the identity and the reversal | `readzarr` returns the array of its shape (MATLAB takes every shape as `[ny, nx, nz]`; from cpp-zarr's reader code, which is the same in the oracle tree's 1.7.3 and in 1.8.1 to 1.8.4, not from an oracle case); an array cpp-zarr does not read fails, unless Python is loaded in MATLAB, when `readzarr` falls back to zarr-python; `getImageSize` and `getZarrInfo` read `.zarray` only and fail on every v3 array | refused (`petakit5d:io:unsupportedLayout`): which axis is z, y or x is not known, and the port does not guess; `read_zarr(..., axes='zyx')` or `'yxz'` reads it, and the pipelines need it resaved | `tests/io/test_zarr_v3_layout.py`: four other orders refused (sharded and not) where cpp-zarr reads them, ten placements cpp-zarr refuses refused (nested shards included); oracle cases `zarr_v3_*` (MATLAB's `writezarr`, `convertZarrToV3` and `readzarr`, with and without `shardSize`, by boxes) and `zarr_mex_format3_*` (the mex with `'zarr_format', 3`): the port's reads and MATLAB's `zarr.json` text equal |

## Names that MATLAB's parser ignores (PM1)

Bug fix, 2026-12-23 (standing permission of 2026-12-21 for reviewed fixes). Six of the functions have a MATLAB parser with
`KeepUnmatched`, which ignores a name it doesn't know, so a misspelt option runs with its default:
`XR_loadConditionData3D(..., 'PixleSize', 0.2)` loads with 0.108 um. The MATLAB-name layer and the
command line warn once a call (`petakit5d:params:unknownOption`) with the names and, for each, the
nearest option. It stays a warning. The start of a name that fits one option only (`'PixelSiz'`) is
taken for it, as in MATLAB. The snake_case functions refuse unknown names, as before.

## Text for a flag without a check (PM2; bug fix)

A flag that MATLAB checks with `@islogical` refuses text, and the compiled master's parser files read
its string with `str2num`, so that `false` is false (all 58 of these parser files in the stored
extract). 35 flags of 19 functions had no check in the port, and each text counted as true there,
`'false'` too, in `pk5d-master` as in the MATLAB-name layer and the Python functions (with `pk5d`
only text that is no JSON, such as `False`):

- Python-only options of functions that MATLAB's master has, which knows no such names:
  `FFCorrection` of `XR_unmix_channels_zarr`, `unmix_channels_block` and
  `unmix_channels_gaussian_block`; `parseCluster` and `masterCompute` of
  `XR_bioformats_to_tiff_or_zarr_wrapper`; `matlab_quirks` of `XR_decon_data_wrapper`,
  `XR_RLdeconFrame3D` and `RLdecon_for_zarr_block`; `localWorkerNumTiles` of
  `XR_stitching_frame_zarr_dev_v1`.
- Options of functions that MATLAB's master doesn't have (no parser file; it answers "The parser for
  function ... does not exist!"): seven flags each of `XR_runDetection3D` and
  `XR_runDetection3D_frame_parallel` (third-party code, whose own checks the port doesn't keep), the
  latter's `parseCluster`, `DisplayAll` of `plotIntensityCohorts`, three of
  `processFFCorrectionFrame`, `zarrFile` of `constructXmlFile`, and `matlab_quirks` of
  `RLdecon_large_in_memory`, `RLdecon_large_in_place`, `deskewData`, `rotateTracks3D` and
  `XR_runDetTrack3d`; and `skewed` of `omw_backprojector_generation` (true, false or `[]`), a
  required argument.

So no string has another meaning in MATLAB's compiled master. The port now reads the string of such a
flag as that of any other flag (`true`, `false`, `1`, `0`), and refuses other text
(`petakit5d:params:conversionRefused`; blanks alone too), as it does text for the flags of the
`arguments` blocks (A1).
Numbers, `[]` and empty text (`''`, `""`) count as before. MATLAB itself takes text as true where its function has no
check (`processFFCorrectionFrame`, `constructXmlFile`, `DisplayAll`).

Tests: `test_text_for_a_flag_without_a_check_is_no_true` and
`test_the_three_ways_in_treat_the_text_alike` in `tests/params/test_spec.py`.

## The channels of Bio-Formats files (`io.bioformats`, BF1)

Bug fix, 2026-12-23 (standing permission of 2026-12-21 for reviewed fixes). MATLAB's converters deal a file's planes to
`nChannels` channels, 2 unless it is given, whatever the file has: a file of 3 channels and 4 time
points gives two files of 6 slices each, `ch0` with channel 0 of the first time point, channel 2 of
it, channel 1 of the next one, and so on. Only a number of planes that 2 doesn't divide fails. The
port takes each file's own number (each position's of an ND2 file with several, each scene's of a CZI
file), read before the voxels. `n_channels` can still be given; a number that isn't the file's is an
error before anything is read or written: MATLAB's where the planes don't divide
(`MATLAB:getReshapeDims:notDivisible`), else `petakit5d:bioformats:channelCount`. A result that is
there with another size than the file's is refused (`petakit5d:bioformats:otherResult`), not
kept beside the right ones; how to recognise such results:
[guide/index.md](../guide/index.md#files-converted-from-nd2-and-czi-before).
