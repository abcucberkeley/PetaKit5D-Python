# Tile functions

The stitching and the tiff/zarr conversion can run a function on every tile before they use it:
a flat-field correction, a dark subtraction, an edge erosion. MATLAB PetaKit5D keeps such a
function as MATLAB code; the port reads the common forms of that code and runs them with its own
functions, with MATLAB's results. It never evaluates MATLAB code.

## Where they are taken

- **Function files**, one per channel pattern: `process_fun_path` (MATLAB's `processFunPath`)
  of the stitching (`stitch.stitch_dataset`, MATLAB's `XR_matlab_stitching_wrapper`; and
  `stitch.stitch_volume`) and of the conversion (`io.convert.tiff_to_zarr_dataset`, MATLAB's
  `XR_tiffToZarr_wrapper`). A `.mat` file holds the code as the text variable `usrFun` (and
  optionally `keywords`), a `.txt` file on its first line. Files MATLAB wrote are read as they
  are.
- **A setting**: `usr_fcn` (MATLAB's `usrFcn`) of the conversion and the tile steps, as MATLAB
  code text, a Python callable or an import path.
- **The MATLAB-name layer** (`petakit5d.matlab`) takes the same texts and files as MATLAB.

## The forms read

Whitespace may go anywhere, and the variable may have any name:

```
@(x) EXPR
EXPR := x
      | erodeVolumeBy2DProjection(EXPR, esize)
      | processFFCorrectionFrame(EXPR, LSImage, BackgroundImage, constOffset, ...)
      | uint8(EXPR) | uint16(EXPR) | single(EXPR) | double(EXPR)
      | max(EXPR, n) | min(EXPR, n)
      | imread('file.tif')
      | EXPR + n | EXPR - n | n + EXPR | n - EXPR | EXPR + EXPR | EXPR - EXPR | (EXPR)
```

`n` is a number. `erodeVolumeBy2DProjection` and `processFFCorrectionFrame` take the volume
(or something made of it) first and constants after it; the class functions take any array
(the volume, an image, or what is made of them); `max` and `min` take an array and then a
number; `imread` takes a file name; `+` and `-` take any two operands. The whole function must
use the volume. Examples:

```
@(x)erodeVolumeBy2DProjection(x,2)
@(x)erodeVolumeBy2DProjection(processFFCorrectionFrame(x,'ff.tif','bg.tif',1,0.4,false),1)
@(x)uint16(max(single(x)-single(imread('dark.tif')),0)+1)
```

The last one subtracts a camera's mean dark image (a 2-D tiff the size of a tile's plane) from
every plane, sets negative results to 0, adds 1 and stores the tile as uint16.

### MATLAB's rules

The functions follow MATLAB's classes and arithmetic, bit for bit:

- `+` and `-` of two arrays expand an image `(y, x)` along z (MATLAB's implicit expansion);
  an image of another size raises MATLAB's error `MATLAB:sizeDimensionsMustMatch`. Integers
  combine only with integers of the same class or a number (`MATLAB:mixedClasses`), so a uint16
  tile minus a single image needs `single(...)` on both, as above.
- An integer result rounds half away from zero and saturates; `uint8` and `uint16` of a single
  array round as MATLAB does (`floor(|x| + 0.5)` in single), NaN becomes 0.
- `max(x, 0)` leaves NaN out: a NaN in the dark gives 0 there, and 1 after `+ 1`. On a tie of
  0 and -0 the array's value is kept, as in MATLAB.
- `imread` reads a tiff's first page in its own class (a uint16 or double dark works;
  `single(...)` converts it). A file that is missing or not a tiff raises MATLAB's error.
- A relative name is relative to the current folder. MATLAB also searches its path; the port
  doesn't. Cluster tasks run in their own working folders, so give the dark's absolute path for
  cluster runs.

A parsed function reads each image at its first call and keeps it for its later calls (useful
when your own code applies one parsed function to many arrays). The conversion and the
stitching's tile preparation parse the function for each tile, so they read the image for each
tile, as MATLAB does. A stitching that processes its zarr tiles as it reads them
([stitching.md](stitching.md)) reads the image once per task.

## Other functions

Any other MATLAB code raises `NotImplementedError` with the identifier
`petakit5d:convert:matlabCodeFunction` when the function is read. Give a Python function
instead, by import path (`"package.module:function"`, called with the tile) or as a record of
its arguments, in the setting or in the function file:

```
{"func": "numpy:add", "args": [5]}
```

Tiles are NumPy arrays in `(z, y, x)` order; a function returns the processed array.
