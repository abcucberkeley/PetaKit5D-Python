# The Imaris conversion

`petakit5d.tools.imaris_conversion_dataset` (MATLAB's `XR_imaris_conversion_data_wrapper`)
converts each dataset (a folder of TIFF files or zarr arrays) to one Imaris file. It calls
Parallel_Imaris_Writer's Python API, where MATLAB runs the converter's command line.

## Install

The conversion needs Parallel_Imaris_Writer 1.4.0 or newer, the `imaris` extra:

```
pip install "petakit5d[imaris]"
```

(For a release candidate of PetaKit5D-Python, `pip install --pre "petakit5d[imaris]"`; from a clone,
`pip install ".[imaris]"`: [install.md](install.md).)

Parallel_Imaris_Writer 1.4.0 is on PyPI as wheels for CPython 3.9 to 3.15 on Linux x86-64
(manylinux_2_28), macOS ARM (13 or newer) and Windows x86-64, and for the free-threaded 3.14t and
3.15t on Linux and macOS, so the extra installs wherever PetaKit5D-Python does.

Without it the rest of the package works; the conversion raises an `ImportError` with this line
before it makes anything. `petakit5d.tools.imaris_available()` tells whether it is installed,
without importing it.

## The call

```python
from petakit5d.tools import imaris_conversion_dataset

imaris_conversion_dataset(
    "/mnt/projects/embryo_2024/DSR/",
    channel_patterns=("CamA_ch0", "CamB_ch0"),
    pixel_sizes=(0.2, 0.108, 0.108),  # (dz, dy, dx) in um
    block_size=(64, 64, 64),
    parse_cluster=False,
)
```

The same call by MATLAB's names and values:

```python
from petakit5d import matlab

matlab.XR_imaris_conversion_data_wrapper(
    "/mnt/projects/embryo_2024/DSR/",
    "channelPatterns",
    ["CamA_ch0", "CamB_ch0"],
    "pixelSizes",
    [0.108, 0.108, 0.2],  # [y x z]
    "parseCluster",
    False,
)
```

and from the command line ([cli.md](../cli.md)):

```
pk5d imaris_conversion_dataset /mnt/projects/embryo_2024/DSR/ \
    --channel-patterns '["CamA_ch0", "CamB_ch0"]' --parse-cluster false
```

- **The files:** in each folder the `.tif` files (or `.zarr` arrays with `zarr_file=True`) whose
  names contain a channel pattern. Each pattern is one channel, in the order given; its files,
  sorted by full path (in a dataset of several folders, by folder path first), are the time
  points. The time between time points comes from the
  `<n>msecAbs` part of the names.
- **The result:** `<folder>/<result_dir_name>/<name>.ims` (`imaris` by default), named after the
  first file, with `parameters.json`, `parameters.mat` and `timepoints.txt`, as MATLAB writes
  them. A list of folders is a list of datasets; a list inside the list is one dataset in
  several folders (its file goes into the first). An existing result is kept, unless
  `overwrite=True` removes the result folder first.
  On Windows the folders are used with `/` for `\` (as MATLAB's wrapper does, and as the
  port does with every path: [platforms](../platforms.md), "Path separators"), so the result's
  paths, `timepoints.txt`, `parameters.json` and the messages show them that way.
- **Axes:** `pixel_sizes`, `block_size` and `process_block_size` are (z, y, x), `input_bbox`
  is (z0, y0, x0, z1, y1, x1), 0-based, end excluded. Imaris X is the image's y and Imaris Y its
  x, Imaris Z its z, as Parallel_Imaris_Writer's command line writes them.
- **Inputs:** TIFF files, MATLAB's Zarr v2 arrays (`[ny nx nz]`, order F) and the port's own
  (`(z, y, x)`, order C, also its sharded Zarr v3 arrays) give the same file. The port tells
  each array's layout from its metadata and passes it to the writer; the arrays of one dataset
  must have one layout. Zarr v3 arrays in MATLAB's layout (a transpose codec reversing the axes,
  as MATLAB's mex writes them with `'zarr_format', 3`) are converted as its Zarr v2 arrays; a
  Zarr v3 array of another axis order is refused: resave it first.
- **ImageJ stacks:** a stack saved as one uncompressed TIFF directory followed by its slices
  (ImageJ, Fiji and tifffile's `imagej=True` save stacks of 4 GiB or more so; tifffile's
  `truncate=True`, any stack) is converted with all its slices. Parallel_Imaris_Writer 1.3.1 and
  earlier converted its first slice only, with no error, so `.ims` files made from such stacks
  before 1.4.0 (with an earlier PetaKit5D-Python or Parallel_Imaris_Writer) hold one slice:
  convert them again.
- **Types:** uint8, uint16, uint32 and single (float32). Other types raise before anything is
  written: convert them to uint16 or single first.
- **A box** (`input_bbox`) crops every time point and channel, TIFF and zarr alike.

## Memory, threads and the cluster

- One dataset is one task of the job framework ([cluster.md](cluster.md)): in local mode the
  datasets one after another; on a cluster one job per dataset with `cpus_per_task` CPUs, except
  that a single dataset with `master_compute` (the default) is converted in the calling process.
  The conversion uses the CPUs the process may run on. Parallel_Imaris_Writer's wheels bundle
  GCC's OpenMP runtime: on Linux the same file as cpp-tiff's and cpp-zarr's, so a process has one;
  on macOS and Windows a copy of its own beside theirs, which works but is a second runtime.
- The writer holds one time point of one channel at a time, plus compressed blocks waiting to
  be written. `process_block_size` (Python only) bounds the voxels of a time point held at once
  (TIFF files only along z), for data whose time points do not fit the job's memory.
- Writing one file from many jobs (Parallel_Imaris_Writer's cluster steps, one job per time
  point and channel) is not part of this function yet.

## Errors

Every dataset of the call is checked first; these are raised before anything is made for any
of them:

| Identifier | When |
|---|---|
| `XR_imaris_conversion_data_wrapper:sizeMismatch` | MATLAB's: the files of a dataset differ in size, or do not all contain `input_bbox` |
| `petakit5d:imaris:converterPath` | `converter_path` is not empty: the port runs no converter binary |
| `petakit5d:imaris:unsupportedType` | an input is not uint8, uint16, uint32 or single |
| `petakit5d:imaris:typeMismatch` | the inputs of a dataset differ in type |
| `petakit5d:imaris:mixedLayouts` | a dataset has zarr arrays of both layouts |
| `petakit5d:imaris:unsupportedLayout` | a Zarr v3 array whose axes the port does not tell (a transpose codec other than the identity and the reversal, or one cpp-zarr does not read) |
| `petakit5d:imaris:badBbox` | a box the writer cannot crop to (a start below 0, an end not after its start, an open end, a single file smaller than the box) |
| `petakit5d:imaris:badValue` | `pixel_sizes` not three positive numbers, `block_size` or `process_block_size` not three whole numbers of at least 1 |
| `petakit5d:imaris:inputFiles` | the writer's rules for the file set: a pattern without files, a file of two patterns, channels with different numbers of files |

A folder without any matching file gives MATLAB's warning and is skipped.

A conversion that fails anyway (a truncated chunk, a full disk) runs once wherever it runs in the
calling process (local mode, and on a cluster a single dataset with `master_compute`); as Slurm
jobs it gets the framework's three tries. The call then raises `petakit5d:imaris:notConverted`, naming
each `.ims` that was not written and its cause, in local and cluster mode alike. The result folder
keeps its `parameters.json` and `parameters.mat`; there is no `.ims` and no new `timepoints.txt`
line, and the writer removes its temporary file. A conversion killed from outside (a job's time
limit) can leave the writer's `<name>_<uuid>_<8 hex>.ims` and `.ims.partial`: remove them before
converting again. If only the last steps fail after a complete conversion (appending to
`timepoints.txt`, publishing the file), the finished file is removed, and a `timepoints.txt` block
may stay. In cluster mode the Slurm check makes the job log folder (`<data path>/job_logs` when
`job_log_dir` does not exist) before the datasets are checked, as MATLAB does.

## What differs from MATLAB

MATLAB's wrapper runs the converter it bundles, Parallel_Imaris_Writer 1.1.0. The port's file is
1.4.0's (1.2.0's, 1.3.0's and 1.3.1's but for the writer's version and the ImageJ stacks above),
which MATLAB's wrapper also writes when it is given 1.4.0's command line as its `converterPath`;
the port's files equal those. Against the
bundled converter's files the voxels are the same, but 1.2.0 and later record the image's true
size (1.1.0 padded it to the blocks, and its histograms and thumbnail counted the padding), name
the channels after their patterns, take the time points from the file names and the start from
the first file, and write their own creator and version. MATLAB refuses a box with TIFF input, which the bundled
converter cropped wrong; the port converts it. Details: [../parity/tools.md](../parity/tools.md),
"Imaris conversion", and [../migration.md](../migration.md).
